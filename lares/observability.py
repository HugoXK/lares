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


def configure_logging(level: str = "INFO", json_format: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter()
        if json_format
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    logger.info(message, extra={"fields": fields})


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
        series = name + _label_string(labels)
        with self._lock:
            self._hist_sum[series] += value
            self._hist_count[series] += 1

    def render(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            hist_sum = dict(self._hist_sum)
            hist_count = dict(self._hist_count)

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

        for series, total in sorted(hist_sum.items()):
            base = _base_name(series)
            if base not in emitted:
                lines.append(f"# TYPE {base} summary")
                emitted.add(base)
            count = hist_count.get(series, 0)
            lines.append(f"{series}_sum {total:g}")
            lines.append(f"{series}_count {count}")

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
