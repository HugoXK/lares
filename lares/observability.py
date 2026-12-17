"""Structured logging, request IDs, and Prometheus-style metrics."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from collections import defaultdict
from contextvars import ContextVar
from typing import Any, Dict, Iterable, Mapping, Optional

from .pii import redact as redact_pii
from .promptguard import redact_canaries

request_id_var: ContextVar[str] = ContextVar("lares_request_id", default="-")


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex[:16]


def _safe_log_redact(value: str) -> str:
    """Apply the log PII policy; never fall back to the raw value.

    A redactor failure must not turn every log line that contains an unusual
    string into a request failure, and it must not become the one path that
    prints the unredacted value.
    """

    try:
        return redact_pii(str(value), "logs")[0]
    except Exception:
        return "[redaction-failed]"


def _redact_log_value(value: Any) -> Any:
    if isinstance(value, str):
        return _safe_log_redact(value)
    if isinstance(value, Mapping):
        return {
            _safe_log_redact(str(key)): _redact_log_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_log_value(item) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts": round(time.time(), 6),
            "level": record.levelname,
            "logger": record.name,
            "message": _safe_log_redact(record.getMessage()),
            "request_id": request_id_var.get("-"),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(_redact_log_value(fields))
        if record.exc_info:
            payload["exception"] = _safe_log_redact(
                self.formatException(record.exc_info)
            )
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class PlainFormatter(logging.Formatter):
    """The non-JSON formatter, with the same redaction as the JSON one.

    ``LARES_LOG_JSON=false`` is a documented operator toggle (OPERATIONS.md:26),
    so the plain path is a supported surface, not a debug extra: it runs the
    formatted line (message and exception text included) through the same
    fail-closed redaction the JSON formatter uses.
    """

    def format(self, record: logging.LogRecord) -> str:
        return _safe_log_redact(super().format(record))


def configure_logging(level: str = "INFO", json_format: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter()
        if json_format
        else PlainFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


def _redact_canary_fields(value: Any) -> Any:
    if isinstance(value, str):
        return redact_canaries(value)
    if isinstance(value, dict):
        return {key: _redact_canary_fields(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_redact_canary_fields(item) for item in value)
    return value


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    logger.info(
        redact_canaries(message),
        extra={"fields": _redact_canary_fields(fields)},
    )


def critical_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    """A security-relevant event, always at CRITICAL, never carrying a canary."""

    logger.critical(
        redact_canaries(message),
        extra={"fields": _redact_canary_fields(fields)},
    )


def series(name: str, labels: Optional[Mapping[str, Any]] = None) -> str:
    """The exposition spelling of one series: ``name{key="value"}``.

    Public because a caller that builds a whole family at once (the queue
    gauges) has to produce the same strings ``inc``/``gauge`` will look up —
    composing labels by hand is how a metric ends up in a second dialect.
    """

    return name + _label_string(labels)


def _label_string(labels: Optional[Mapping[str, Any]]) -> str:
    if not labels:
        return ""
    parts = []
    for key in sorted(labels):
        value = str(labels[key]).replace("\\", "\\\\").replace('"', '\\"')
        parts.append(f'{key}="{value}"')
    return "{" + ",".join(parts) + "}"


def _base_name(series: str) -> str:
    return series.split("{", 1)[0]


def _suffixed(series: str, suffix: str) -> str:
    """``name_sum`` / ``name_bucket`` without splitting the label block.

    A summary or histogram's series set is named ``name{labels}``; the suffix
    belongs to the metric name, before the braces. Appending it after the
    closing brace renders ``name{...}_sum``, which Prometheus does not parse.
    """

    base = _base_name(series)
    return base + suffix + series[len(base):]


def _with_extra_label(labels: str, key: str, value: str) -> str:
    """Add one label to an existing ``{...}`` block, preserving the others."""

    inner = labels[1:-1] if labels else ""
    pair = f'{key}="{value}"'
    return "{" + (inner + "," + pair if inner else pair) + "}"


REQUEST_LATENCY_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
)
RETRIEVAL_LATENCY_BUCKETS = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
)
# Time to first token, bounded where the two tier thresholds sit (1.5s standard,
# 1.0s enterprise) so the p95 the SLO reads is an exact bucket and not an
# interpolation across it (CR at c577ab62, F2).
TTFT_BUCKETS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 5.0)
AUDIT_LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0)


class Metrics:
    """A small, dependency-free metrics registry.

    Renders Prometheus text exposition. Counters and histograms are monotonic;
    gauges are last-write-wins.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = defaultdict(float)
        self._hist_sum: Dict[str, float] = defaultdict(float)
        self._hist_count: Dict[str, int] = defaultdict(int)
        # ``observe`` is a summary (sum/count); ``histogram`` adds cumulative
        # buckets so Prometheus can compute a real p95 instead of an average.
        self._bucket_bounds: Dict[str, tuple] = {}
        self._bucket_counts: Dict[str, list] = defaultdict(list)
        self._histograms: set = set()

    def inc(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[Mapping[str, Any]] = None,
    ) -> None:
        series = name + _label_string(labels)
        with self._lock:
            self._counters[series] += value

    def gauge(
        self,
        name: str,
        value: float,
        labels: Optional[Mapping[str, Any]] = None,
    ) -> None:
        series = name + _label_string(labels)
        with self._lock:
            self._gauges[series] = value

    def replace_family(self, name: str, members: Mapping[str, float]) -> None:
        """Install ``members`` as the complete set of gauges named ``name``.

        A gauge is last-write-wins, so a scrape-time family needs a way to say
        "this series no longer exists": without the drop, a priority level that
        drained keeps reporting its final depth forever, and an operator reads
        a stalled queue that is actually empty.
        """

        with self._lock:
            for existing in [
                key for key in self._gauges if _base_name(key) == name
            ]:
                if existing not in members:
                    del self._gauges[existing]
            self._gauges.update(members)

    def observe(
        self,
        name: str,
        value: float,
        labels: Optional[Mapping[str, Any]] = None,
    ) -> None:
        series_name = name + _label_string(labels)
        with self._lock:
            self._hist_sum[series_name] += value
            self._hist_count[series_name] += 1

    def histogram(
        self,
        name: str,
        value: float,
        buckets: Iterable[float],
        labels: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Record one observation in cumulative buckets for ``_bucket``/p95.

        ``observe`` only exposes a sum and a count, so a "p95" built on it is
        really an average. A histogram keeps the buckets Prometheus'
        ``histogram_quantile`` needs. The bucket set is fixed per series:
        changing it after the first write would mix incompatible observations,
        so a second, different set is a programming error, not a merge.
        """

        series_name = name + _label_string(labels)
        bounds = tuple(float(bound) for bound in sorted(set(buckets)))
        with self._lock:
            existing = self._bucket_bounds.get(series_name)
            if existing is None:
                self._bucket_bounds[series_name] = bounds
                self._bucket_counts[series_name] = [0] * len(bounds)
                self._histograms.add(series_name)
            elif existing != bounds:
                raise ValueError(
                    f"histogram {name} was already created with other buckets"
                )
            counts = self._bucket_counts[series_name]
            observed = float(value)
            for index, bound in enumerate(bounds):
                if observed <= bound:
                    counts[index] += 1
            self._hist_sum[series_name] += observed
            self._hist_count[series_name] += 1

    def render(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            hist_sum = dict(self._hist_sum)
            hist_count = dict(self._hist_count)
            bucket_bounds = dict(self._bucket_bounds)
            bucket_counts = {key: list(value) for key, value in self._bucket_counts.items()}
            histograms = set(self._histograms)

        lines = []
        emitted = set()

        for series, value in sorted(counters.items()):
            base = _base_name(series)
            if base not in emitted:
                lines.append(f"# TYPE {base} counter")
                emitted.add(base)
            lines.append(f"{series} {value:g}")

        for series, value in sorted(gauges.items()):
            base = _base_name(series)
            if base not in emitted:
                lines.append(f"# TYPE {base} gauge")
                emitted.add(base)
            lines.append(f"{series} {value:g}")

        for series, counts in sorted(bucket_counts.items()):
            base = _base_name(series)
            if base not in emitted:
                lines.append(f"# TYPE {base} histogram")
                emitted.add(base)
            labels = series[len(base):]
            for bound, count in zip(bucket_bounds[series], counts):
                lines.append(
                    f"{base}_bucket"
                    f"{_with_extra_label(labels, 'le', f'{bound:g}')} {count}"
                )
            total = hist_count.get(series, 0)
            lines.append(
                f"{base}_bucket"
                f"{_with_extra_label(labels, 'le', '+Inf')} {total}"
            )
            lines.append(f"{_suffixed(series, '_sum')} {hist_sum.get(series, 0.0):g}")
            lines.append(f"{_suffixed(series, '_count')} {total}")

        for series, total in sorted(hist_sum.items()):
            if series in histograms:
                continue
            base = _base_name(series)
            if base not in emitted:
                lines.append(f"# TYPE {base} summary")
                emitted.add(base)
            count = hist_count.get(series, 0)
            lines.append(f"{_suffixed(series, '_sum')} {total:g}")
            lines.append(f"{_suffixed(series, '_count')} {count}")

        return "\n".join(lines) + ("\n" if lines else "")


class Timer:
    """Context manager that records a duration observation."""

    def __init__(
        self,
        metrics: Metrics,
        name: str,
        labels: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.metrics = metrics
        self.name = name
        self.labels = labels
        self.started = 0.0

    def __enter__(self) -> "Timer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.metrics.observe(self.name, time.perf_counter() - self.started, self.labels)


def count_by_status(statuses: Iterable[int]) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for status in statuses:
        bucket = f"{status // 100}xx"
        result[bucket] = result.get(bucket, 0) + 1
    return result
