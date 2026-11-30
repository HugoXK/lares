"""Witnesses for the usage-ledger isolation and pricing fixes (#175 B1-B3).

Three defects, one file:

* B1 — a leaf gateway is shared between concurrent requests, so the provider
  usage cannot travel on the instance. These tests pin the per-call
  ``contextvar`` sink and prove that a concurrent write to the instance fields
  cannot bill the other request.
* B2 — the cost series must not carry a tenant label on unauthenticated
  ``/metrics``, and the provider-controlled model name must stay inside the
  price book's keys.
* B3 — DeepSeek reports cached prompt tokens as ``prompt_cache_hit_tokens``;
  reading only ``prompt_tokens_details.cached_tokens`` silently billed cache
  hits at the full rate.
"""

import json
import threading
import unittest
from unittest import mock

from lares.llm import OpenAICompatibleGateway, _normalize_usage
from lares.persona import PersonaSpec
from lares.repository import InMemoryRepository
from lares.usage import (
    ObservedGateway,
    PriceBook,
    UsageRecorder,
    cost_micros,
    estimate_tokens,
    leaf_usage,
    publish_leaf_usage,
    usage_context,
)

SPEC = PersonaSpec.from_card({"name": "Aurelia", "system_prompt": "Stay in character."})
# _prompt_text() joins just the user text here: 400 characters -> 100 estimated
# prompt tokens, which is deliberately different from every provider number used
# below so an estimate can never be mistaken for a provider report.
TEXT = "x" * 400


class _Metrics:
    """Minimal recorder for ``Metrics.inc`` calls."""

    def __init__(self):
        self.series = []

    def inc(self, name, value=1, labels=None):
        self.series.append((name, value, dict(labels or {})))


class _SharedLeaf:
    """One leaf, shared by two threads, reporting per-call usage.

    It writes the instance fields first and publishes afterwards, which is the
    order the real gateway uses: the fields are a convenience mirror, the sink
    is what the caller reads. ``barrier`` forces both threads to have
    overwritten the shared fields before either publishes.
    """

    provider = "openai-compatible"
    model = "deepseek-chat"

    def __init__(self, barrier=None, publish=True):
        self.last_usage = None
        self.last_model = None
        self._barrier = barrier
        self._publish = publish

    def reply(self, spec, memories, user_text, history=()):
        tokens = int(user_text)
        usage = {"prompt_tokens": tokens, "completion_tokens": tokens // 2}
        served = f"served-for-{user_text}"
        # Mirror the real gateway: write the shared fields, then publish the
        # values of *this* call (a local, never a re-read of the shared field).
        self.last_usage = usage
        self.last_model = served
        if self._barrier is not None:
            self._barrier.wait(timeout=5)
        if self._publish:
            publish_leaf_usage(self, served, usage)
        return "answer"


class _SilentLeaf:
    """A leaf that never publishes; its instance fields are poison."""

    provider = "openai-compatible"
    model = "deepseek-chat"

    def __init__(self):
        self.last_usage = {"prompt_tokens": 999_999, "completion_tokens": 999_999}
        self.last_model = "served-for-someone-else"

    def reply(self, spec, memories, user_text, history=()):
        return "answer"


class _LateWriter:
    """Publishes its own usage, then another request's write lands on the instance."""

    provider = "openai-compatible"
    model = "deepseek-chat"

    def __init__(self):
        self.last_usage = None
        self.last_model = None

    def reply(self, spec, memories, user_text, history=()):
        publish_leaf_usage(
            self, "deepseek-chat", {"prompt_tokens": 3, "completion_tokens": 4}
        )
        self.last_usage = {"prompt_tokens": 99_999, "completion_tokens": 99_999}
        self.last_model = "served-for-other-tenant"
        return "answer"


class _StreamingLeaf:
    """Streams chunks, then publishes its own usage (or nothing at all)."""

    provider = "openai-compatible"
    model = "deepseek-chat"

    def __init__(
        self,
        chunks,
        *,
        fail_after=None,
        usage=None,
        served="served-for-outer",
        publish=True,
    ):
        self.chunks = list(chunks)
        self.fail_after = fail_after
        self.usage = usage
        self.served = served
        self.publish = publish
        self.last_usage = None
        self.last_model = None

    def stream_reply(self, spec, memories, user_text, history=()):
        for index, chunk in enumerate(self.chunks):
            if self.fail_after is not None and index == self.fail_after:
                raise RuntimeError("provider stream failed")
            yield chunk
        if self.publish:
            publish_leaf_usage(self, self.served, self.usage)


class LeafUsageIsolationTests(unittest.TestCase):
    """B1: usage belongs to the call, not to the gateway instance."""

    def setUp(self):
        self.repo = InMemoryRepository()
        self.recorder = UsageRecorder(self.repo, clock=lambda: 100.0)

    def test_two_concurrent_calls_never_bill_each_others_tokens(self):
        leaf = ObservedGateway(_SharedLeaf(barrier=threading.Barrier(2)), self.recorder)

        def run(text):
            leaf.reply(SPEC, (), text)

        threads = [
            threading.Thread(target=run, args=(text,)) for text in ("100", "7")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
            self.assertFalse(thread.is_alive())

        rows = self.repo.list_usage_records()
        self.assertEqual(len(rows), 2)
        billed = {
            (row["prompt_tokens"], row["completion_tokens"], row["model"], row["estimated"])
            for row in rows
        }
        self.assertEqual(
            billed,
            {(100, 50, "served-for-100", 0), (7, 3, "served-for-7", 0)},
        )

    def test_dirty_instance_fields_never_bill_the_next_call(self):
        leaf = ObservedGateway(_SilentLeaf(), self.recorder)
        leaf.reply(SPEC, (), TEXT)

        row = self.repo.list_usage_records()[0]
        self.assertEqual(
            row["estimated"],
            1,
            "a silent leaf must be estimated, never billed from another call's mirror",
        )
        self.assertEqual(row["prompt_tokens"], estimate_tokens(TEXT))
        self.assertEqual(row["completion_tokens"], estimate_tokens("answer"))
        self.assertEqual(row["model"], "deepseek-chat")  # configured model, not last_model

    def test_the_sink_beats_a_later_write_to_the_instance(self):
        leaf = ObservedGateway(_LateWriter(), self.recorder)
        leaf.reply(SPEC, (), "hello")

        row = self.repo.list_usage_records()[0]
        self.assertEqual(row["prompt_tokens"], 3)
        self.assertEqual(row["completion_tokens"], 4)
        self.assertEqual(row["model"], "deepseek-chat")
        self.assertEqual(row["estimated"], 0)

    def test_a_context_sink_does_not_leak_into_a_bare_thread(self):
        # A sink follows a task, not a thread: run_in_executor does not copy the
        # context (asyncio.to_thread does). A leaf call dispatched that way sees
        # no sink, so it can publish only to its own instance mirror and can
        # never overwrite the parent's numbers.
        leaf = _SharedLeaf()
        errors = []

        def run():
            try:
                leaf.reply(SPEC, (), "100")
            except Exception as error:  # pragma: no cover - surfaced below
                errors.append(error)

        with leaf_usage() as outer:
            outer["model"] = "parent-model"
            thread = threading.Thread(target=run)
            thread.start()
            thread.join(10)

        self.assertEqual(errors, [])
        self.assertEqual(dict(outer), {"model": "parent-model"})
        self.assertEqual(leaf.last_usage, {"prompt_tokens": 100, "completion_tokens": 50})


class StreamSinkDetachTests(unittest.TestCase):
    """F2: consumer code between chunks never publishes into this call's row."""

    def setUp(self):
        self.repo = InMemoryRepository()
        self.recorder = UsageRecorder(self.repo, clock=lambda: 100.0)

    def test_consumer_publish_then_inner_error_bills_own_estimate(self):
        outer = ObservedGateway(
            _StreamingLeaf(["first ", "second "], fail_after=1), self.recorder
        )
        intruder = _SilentLeaf()
        stream = outer.stream_reply(SPEC, (), TEXT)
        self.assertEqual(next(stream), "first ")
        publish_leaf_usage(
            intruder,
            "served-for-someone-else",
            {"prompt_tokens": 999_999, "completion_tokens": 999_999},
        )
        with self.assertRaises(RuntimeError):
            next(stream)

        rows = self.repo.list_usage_records()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["estimated"], 1)
        self.assertEqual(row["status"], "error")
        self.assertEqual(row["prompt_tokens"], estimate_tokens(TEXT))
        self.assertEqual(row["completion_tokens"], estimate_tokens("first "))
        self.assertNotIn(999_999, (row["prompt_tokens"], row["completion_tokens"]))
        self.assertEqual(row["model"], "deepseek-chat")
        self.assertNotEqual(row["model"], "served-for-someone-else")
        # The mirror is still written for single-call probes.
        self.assertEqual(intruder.last_model, "served-for-someone-else")

    def test_consumer_publish_does_not_displace_successful_outer_usage(self):
        outer = ObservedGateway(
            _StreamingLeaf(
                ["hello ", "world"],
                usage={"prompt_tokens": 10, "completion_tokens": 5},
            ),
            self.recorder,
        )
        intruder = _SilentLeaf()
        stream = outer.stream_reply(SPEC, (), TEXT)
        self.assertEqual(next(stream), "hello ")
        publish_leaf_usage(
            intruder,
            "served-for-someone-else",
            {"prompt_tokens": 999_999, "completion_tokens": 999_999},
        )
        self.assertEqual(list(stream), ["world"])

        row = self.repo.list_usage_records()[0]
        self.assertEqual(row["estimated"], 0)
        self.assertEqual(row["prompt_tokens"], 10)
        self.assertEqual(row["completion_tokens"], 5)
        self.assertEqual(row["model"], "served-for-outer")
        self.assertNotEqual(row["prompt_tokens"], 999_999)

    def test_stream_without_publish_uses_text_estimates(self):
        outer = ObservedGateway(
            _StreamingLeaf(["hello ", "world"], publish=False), self.recorder
        )
        self.assertEqual("".join(outer.stream_reply(SPEC, (), TEXT)), "hello world")

        row = self.repo.list_usage_records()[0]
        self.assertEqual(row["estimated"], 1)
        self.assertEqual(row["prompt_tokens"], estimate_tokens(TEXT))
        self.assertEqual(row["completion_tokens"], estimate_tokens("hello world"))
        # A no-publish row carries this call's text estimate, not zero counts.
        self.assertGreater(row["prompt_tokens"], 0)
        self.assertGreater(row["completion_tokens"], 0)

    def test_stream_with_model_only_publish_is_still_estimated(self):
        outer = ObservedGateway(
            _StreamingLeaf(["hello ", "world"], usage=None), self.recorder
        )
        self.assertEqual("".join(outer.stream_reply(SPEC, (), TEXT)), "hello world")

        row = self.repo.list_usage_records()[0]
        self.assertEqual(row["estimated"], 1)
        self.assertEqual(row["model"], "served-for-outer")
        self.assertEqual(row["prompt_tokens"], estimate_tokens(TEXT))
        self.assertEqual(row["completion_tokens"], estimate_tokens("hello world"))

    def test_empty_prompt_and_reply_estimate_to_zero(self):
        outer = ObservedGateway(
            _StreamingLeaf([""], publish=False), self.recorder
        )
        self.assertEqual("".join(outer.stream_reply(SPEC, (), "")), "")

        row = self.repo.list_usage_records()[0]
        self.assertEqual(row["estimated"], 1)
        self.assertEqual((row["prompt_tokens"], row["completion_tokens"]), (0, 0))

    def test_abandoned_stream_bills_the_delivered_lower_bound(self):
        outer = ObservedGateway(_StreamingLeaf(["one ", "two"]), self.recorder)
        stream = outer.stream_reply(SPEC, (), TEXT)
        self.assertEqual(next(stream), "one ")
        stream.close()

        rows = self.repo.list_usage_records()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["estimated"], 1)
        self.assertEqual(row["error_class"], "client_disconnect")
        self.assertEqual(row["completion_tokens"], estimate_tokens("one "))
        self.assertLess(row["completion_tokens"], estimate_tokens("one two"))


class InterleavedStreamTests(unittest.TestCase):
    """N1: two streams interleaved in one context keep their own rows.

    Each generator is suspended at its ``yield`` while the other one runs, so
    the only thing that keeps the rows apart is the per-yield sink detach in
    ``stream_reply`` -- not the instance mirror, which both leaves share.
    """

    def setUp(self):
        self.repo = InMemoryRepository()
        self.recorder = UsageRecorder(self.repo, clock=lambda: 100.0)

    def test_interleaved_streams_bill_their_own_usage(self):
        first = ObservedGateway(
            _StreamingLeaf(
                ["a1 ", "a2"],
                usage={"prompt_tokens": 11, "completion_tokens": 7},
                served="served-A",
            ),
            self.recorder,
        )
        second = ObservedGateway(
            _StreamingLeaf(
                ["b1 ", "b2"],
                usage={"prompt_tokens": 21, "completion_tokens": 13},
                served="served-B",
            ),
            self.recorder,
        )
        stream_a = first.stream_reply(SPEC, (), "alpha")
        stream_b = second.stream_reply(SPEC, (), "bravo")

        # advance A, advance B, finish A, finish B.
        self.assertEqual(next(stream_a), "a1 ")
        self.assertEqual(next(stream_b), "b1 ")
        self.assertEqual(list(stream_a), ["a2"])
        self.assertEqual(list(stream_b), ["b2"])

        rows = self.repo.list_usage_records()
        self.assertEqual(len(rows), 2)
        # Row order is the ledger's business (same clock tick, id tie-break),
        # so index by the served model this call published.
        by_model = {row["model"]: row for row in rows}
        self.assertEqual(sorted(by_model), ["served-A", "served-B"])
        a_row = by_model["served-A"]
        b_row = by_model["served-B"]
        self.assertEqual(
            (a_row["prompt_tokens"], a_row["completion_tokens"]), (11, 7)
        )
        self.assertEqual(
            (b_row["prompt_tokens"], b_row["completion_tokens"]), (21, 13)
        )
        # Both calls completed normally, so neither row is an estimate.
        self.assertEqual(a_row["estimated"], 0)
        self.assertEqual(b_row["estimated"], 0)


class MetricsLabelTests(unittest.TestCase):
    """B2: no tenant label, and no unbounded provider-controlled model label."""

    def test_cost_series_carries_no_tenant_and_a_bounded_model(self):
        metrics = _Metrics()
        recorder = UsageRecorder(
            InMemoryRepository(), metrics=metrics, clock=lambda: 100.0
        )
        with usage_context(tenant_id="tenant-a"):
            recorder.record_attempt(
                provider="openai-compatible",
                model="served-for-tenant-b",
                prompt_tokens=1_000_000,
                completion_tokens=0,
            )

        cost = [item for item in metrics.series if item[0] == "lares_cost_micros_total"]
        self.assertEqual(len(cost), 1)
        self.assertNotIn("tenant", cost[0][2])
        self.assertNotIn("tenant-a", json.dumps(cost[0][2]))
        self.assertEqual(cost[0][2]["model"], "*")

        tokens = [item for item in metrics.series if item[0] == "lares_tokens_total"]
        self.assertEqual({item[2]["model"] for item in tokens}, {"*"})
        self.assertNotIn("tenant-a", json.dumps([item[2] for item in tokens]))

    def test_known_and_routed_models_keep_their_price_book_label(self):
        book = PriceBook()
        self.assertEqual(book.label("deepseek-chat"), "deepseek-chat")
        self.assertEqual(book.label("deepseek/deepseek-chat"), "deepseek-chat")
        self.assertEqual(book.label(""), "*")
        self.assertEqual(book.label("evil-" + "x" * 200), "*")


class _Response:
    def __init__(self, payload):
        self._data = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class ProviderCachedTokenTests(unittest.TestCase):
    """B3: both documented cached-token shapes, priced once and only once."""

    def test_deepseek_cache_hit_tokens_are_parsed_and_priced_once(self):
        usage = _normalize_usage(
            {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_cache_hit_tokens": 400,
                "prompt_cache_miss_tokens": 600,
            }
        )
        self.assertEqual(usage["cached_tokens"], 400)
        # hit + miss == prompt_tokens; the cache hit is billed at the cached
        # rate and never counted twice: 162 + 11 + 220 micros.
        _, price = PriceBook().price("deepseek-chat")
        self.assertEqual(
            cost_micros(
                1000, 200, price, cached_tokens=usage["cached_tokens"]
            ),
            393,
        )

    def test_openai_nested_shape_is_still_read(self):
        usage = _normalize_usage(
            {
                "prompt_tokens": 1000,
                "completion_tokens": 0,
                "prompt_tokens_details": {"cached_tokens": 400},
            }
        )
        self.assertEqual(usage["cached_tokens"], 400)

    def test_cached_tokens_never_exceed_the_prompt(self):
        usage = _normalize_usage(
            {"prompt_tokens": 100, "prompt_cache_hit_tokens": 900}
        )
        self.assertEqual(usage["cached_tokens"], 100)
        _, price = PriceBook().price("deepseek-chat")
        self.assertEqual(cost_micros(100, 0, price, cached_tokens=100), 3)

    def test_malformed_details_do_not_raise(self):
        usage = _normalize_usage({"prompt_tokens": 10, "prompt_tokens_details": "nope"})
        self.assertEqual(usage["cached_tokens"], 0)
        self.assertIsNone(_normalize_usage(None))
        self.assertIsNone(_normalize_usage({"model": "x"}))

    def test_reply_publishes_provider_usage_and_bills_the_cached_rate(self):
        gateway = OpenAICompatibleGateway(
            "http://provider.invalid", "key", "deepseek-chat"
        )
        payload = {
            "model": "deepseek-chat",
            "choices": [{"message": {"content": "hi"}}],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_cache_hit_tokens": 400,
            },
        }
        repo = InMemoryRepository()
        recorder = UsageRecorder(repo, clock=lambda: 100.0)
        observed = ObservedGateway(gateway, recorder)

        with mock.patch("lares.llm.urllib.request.urlopen", return_value=_Response(payload)):
            with leaf_usage() as sink:
                gateway.reply(SPEC, (), "hello")
            self.assertEqual(sink["cached_tokens"], 400)
            self.assertEqual(gateway.last_usage["cached_tokens"], 400)
            observed.reply(SPEC, (), "hello")

        row = repo.list_usage_records()[0]
        self.assertEqual(row["estimated"], 0)
        self.assertEqual(row["prompt_tokens"], 1000)
        self.assertEqual(row["completion_tokens"], 200)
        self.assertEqual(row["cached_tokens"], 400)
        self.assertEqual(row["cost_micros"], 393)


if __name__ == "__main__":
    unittest.main()
