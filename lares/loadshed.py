"""Admission control and the degradation ladder (#60 / P57).

Two mechanisms, one module because they answer the same question in the same
place — the turn path — and both have to be visible on the response:

* an admission controller bounds how many model turns run at once, globally and
  per tenant, so load produces a bounded ``429`` instead of an unbounded queue;
* a ladder sheds expensive work in a fixed order (``full`` -> ``no_rerank`` ->
  ``no_graph``) when turn latency or queue age says the service is saturated,
  and only steps back down after a cooldown, so it cannot oscillate.

Everything here is deterministic given the clock, which is what makes the
hysteresis testable without sleeping. Read routes never pass through this
module: shedding a memory read would hide data instead of protecting the
expensive path.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Optional

PHASES = ("full", "no_rerank", "no_graph")

DEFAULT_MAX_INFLIGHT = 32
DEFAULT_TENANT_SHARE = 0.5
DEFAULT_SHED_COOLDOWN = 60.0
DEFAULT_LATENCY_THRESHOLD = 2.5
DEFAULT_QUEUE_AGE_THRESHOLD = 120.0
LATENCY_WINDOW = 64


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    return max(1, int(_env_float(name, float(default))))


@dataclass(frozen=True)
class AdmissionConfig:
    max_inflight: int = DEFAULT_MAX_INFLIGHT
    tenant_share: float = DEFAULT_TENANT_SHARE
    cooldown: float = DEFAULT_SHED_COOLDOWN
    latency_threshold: float = DEFAULT_LATENCY_THRESHOLD
    queue_age_threshold: float = DEFAULT_QUEUE_AGE_THRESHOLD

    @classmethod
    def from_env(cls) -> "AdmissionConfig":
        share = _env_float("LARES_TENANT_SHARE", DEFAULT_TENANT_SHARE)
        return cls(
            max_inflight=_env_int("LARES_MAX_INFLIGHT", DEFAULT_MAX_INFLIGHT),
            tenant_share=min(1.0, max(0.01, share)),
            cooldown=max(0.0, _env_float("LARES_SHED_COOLDOWN", DEFAULT_SHED_COOLDOWN)),
            latency_threshold=max(
                0.0, _env_float("LARES_SHED_LATENCY", DEFAULT_LATENCY_THRESHOLD)
            ),
            queue_age_threshold=max(
                0.0,
                _env_float("LARES_SHED_QUEUE_AGE", DEFAULT_QUEUE_AGE_THRESHOLD),
            ),
        )


class Overloaded(Exception):
    """A turn was refused by admission control; ``retry_after`` is in seconds."""

    def __init__(self, retry_after: float = 1.0) -> None:
        super().__init__("overloaded")
        self.retry_after = max(1, int(math.ceil(retry_after)))


class AdmissionController:
    """A global in-flight cap plus a per-tenant share of it.

    ``try_acquire`` never blocks: under pressure the caller must return 429,
    because a turn that waits for a slot is a turn that has already failed
    slowly.
    """

    def __init__(
        self,
        config: Optional[AdmissionConfig] = None,
        *,
        metrics: Optional[Any] = None,
    ) -> None:
        self.config = config or AdmissionConfig.from_env()
        self.metrics = metrics
        self._lock = threading.Lock()
        self._inflight = 0
        self._tenants: Dict[str, int] = {}
        self._shed = 0

    @property
    def tenant_cap(self) -> int:
        return max(
            1, int(math.floor(self.config.max_inflight * self.config.tenant_share))
        )

    def try_acquire(self, tenant: str) -> bool:
        tenant = str(tenant or "default")
        with self._lock:
            if self._inflight >= self.config.max_inflight:
                self._shed += 1
                self._count_shed("global")
                return False
            if self._tenants.get(tenant, 0) >= self.tenant_cap:
                self._shed += 1
                self._count_shed("tenant")
                return False
            self._inflight += 1
            self._tenants[tenant] = self._tenants.get(tenant, 0) + 1
        if self.metrics is not None:
            self.metrics.gauge("lares_inflight_turns", self._inflight)
        return True

    def _count_shed(self, reason: str) -> None:
        if self.metrics is not None:
            self.metrics.inc("lares_shed_total", labels={"reason": reason})

    def release(self, tenant: str) -> None:
        tenant = str(tenant or "default")
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            remaining = self._tenants.get(tenant, 0) - 1
            if remaining > 0:
                self._tenants[tenant] = remaining
            else:
                self._tenants.pop(tenant, None)
            inflight = self._inflight
        if self.metrics is not None:
            self.metrics.gauge("lares_inflight_turns", inflight)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "in_flight": self._inflight,
                "max_inflight": self.config.max_inflight,
                "tenant_share": self.config.tenant_share,
                "tenant_cap": self.tenant_cap,
                "tenants": dict(self._tenants),
                "shed": self._shed,
            }


class DegradationLadder:
    """``full -> no_rerank -> no_graph`` with hysteresis on the way back.

    Escalation is immediate when a threshold trips; recovery steps down one
    rung at a time and only after ``cooldown`` seconds below both thresholds,
    so a workload hovering at the boundary cannot flap the ladder.
    """

    def __init__(
        self,
        config: Optional[AdmissionConfig] = None,
        *,
        metrics: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or AdmissionConfig.from_env()
        self.metrics = metrics
        self._clock = clock
        self._lock = threading.Lock()
        self._phase = "full"
        self._changed_at = self._clock()
        self._below_since: Optional[float] = None
        self._latencies: Deque[float] = deque(maxlen=LATENCY_WINDOW)
        if self.metrics is not None:
            for candidate in PHASES:
                self.metrics.gauge(
                    "lares_degraded",
                    1.0 if candidate == "full" else 0.0,
                    labels={"phase": candidate},
                )

    # ------------------------------------------------------------- internals
    def _set_phase(self, phase: str) -> None:
        if phase == self._phase:
            return
        self._phase = phase
        self._changed_at = self._clock()
        self._below_since = None
        if self.metrics is not None:
            for candidate in PHASES:
                self.metrics.gauge(
                    "lares_degraded", 1.0 if candidate == phase else 0.0,
                    labels={"phase": candidate},
                )

    def _p95(self) -> Optional[float]:
        values = sorted(self._latencies)
        if not values:
            return None
        index = max(0, int(math.ceil(0.95 * len(values))) - 1)
        return values[index]

    # ---------------------------------------------------------------- public
    def observe(
        self,
        latency: Optional[float] = None,
        oldest_pending: Optional[float] = None,
    ) -> str:
        """Record one turn and return the phase the service is now in."""

        with self._lock:
            now = self._clock()
            if latency is not None:
                self._latencies.append(max(0.0, float(latency)))
            p95 = self._p95()
            hot = (
                p95 is not None
                and self.config.latency_threshold > 0
                and p95 >= self.config.latency_threshold
            ) or (
                oldest_pending is not None
                and self.config.queue_age_threshold > 0
                and oldest_pending >= self.config.queue_age_threshold
            )
            if hot:
                index = PHASES.index(self._phase)
                self._set_phase(PHASES[min(len(PHASES) - 1, index + 1)])
                return self._phase
            if self._phase == "full":
                return self._phase
            if self._below_since is None:
                self._below_since = now
                return self._phase
            if now - self._below_since >= self.config.cooldown:
                index = PHASES.index(self._phase)
                self._set_phase(PHASES[max(0, index - 1)])
            return self._phase

    def phase(self) -> str:
        with self._lock:
            return self._phase

    def allows_rerank(self) -> bool:
        return self.phase() == "full"

    def allows_graph(self) -> bool:
        return self.phase() in ("full", "no_rerank")

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "phase": self._phase,
                "changed_at": self._changed_at,
                "p95_latency": self._p95(),
                "latency_threshold": self.config.latency_threshold,
                "queue_age_threshold": self.config.queue_age_threshold,
                "cooldown": self.config.cooldown,
            }


class LoadShedder:
    """The two halves together, which is all a caller needs."""

    def __init__(
        self,
        config: Optional[AdmissionConfig] = None,
        *,
        metrics: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or AdmissionConfig.from_env()
        self.admission = AdmissionController(self.config, metrics=metrics)
        self.ladder = DegradationLadder(self.config, metrics=metrics, clock=clock)
        self.metrics = metrics

    def admit(self, tenant: str) -> None:
        if not self.admission.try_acquire(tenant):
            raise Overloaded(1.0)

    def release(self, tenant: str) -> None:
        self.admission.release(tenant)

    def record(self, latency: float, oldest_pending: Optional[float] = None) -> str:
        return self.ladder.observe(latency, oldest_pending)

    def phase(self) -> str:
        return self.ladder.phase()

    def health(self) -> Dict[str, Any]:
        return {
            "phase": self.ladder.phase(),
            "admission": self.admission.snapshot(),
        }

    def snapshot(self) -> Dict[str, Any]:
        return {"ladder": self.ladder.snapshot(), "admission": self.admission.snapshot()}
