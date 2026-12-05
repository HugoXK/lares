"""Admission control and saturation shedding (#60 / P57).

One mechanism, one place, because both halves answer the same question on the
same path — the model turn:

* an admission controller bounds how many turns run at once, globally and per
  tenant, so load produces a bounded ``429`` instead of an unbounded queue;
* a saturation gate lowers that ceiling while the service is slow and restores
  it only after a cooldown, so the service sheds harder under pressure without
  oscillating.

This build has exactly one rung: shed on saturation. There is no optional
expensive step to switch off — the retrieval path has no rerank and no graph
expansion (``memory._components_from_tokens`` records ``graph: None`` because
the signal does not exist yet), so a multi-rung ladder would be a state machine
that removes no work. Rungs land when there is work for them to remove.

Read routes never pass through this module: shedding a memory read would hide
data instead of protecting the expensive path.

Configuration, all from the environment:

* ``LARES_MAX_INFLIGHT`` (default 32, minimum 1) — the global in-flight cap;
* ``LARES_TENANT_SHARE`` (default 0.5) — one tenant's fraction of the cap;
* ``LARES_SHED_LATENCY`` (default 2.5 seconds) — turn latency at or above
  which the gate sheds; ``0`` disables saturation shedding entirely;
* ``LARES_SHED_COOLDOWN`` (default 60 seconds) — how long latency must stay
  continuously below the threshold before the ceiling is restored;
* ``LARES_SHED_FRACTION`` (default 0.5) — the fraction of the cap admitted
  while shedding.

Metering is bookkeeping and cannot fail a turn: every metric call is guarded,
so ``release`` and ``record`` never raise inside a caller's ``finally`` and can
never replace a turn's own result or exception.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, Optional

OK = "ok"

SHEDDING = "shedding"

PHASES = (OK, SHEDDING)

DEFAULT_MAX_INFLIGHT = 32
DEFAULT_TENANT_SHARE = 0.5
DEFAULT_SHED_COOLDOWN = 60.0
DEFAULT_SHED_LATENCY = 2.5
DEFAULT_SHED_FRACTION = 0.5
LATENCY_WINDOW = 64
# Consecutive at-or-above samples that close the gate: one outlier must not.
HOT_SAMPLES = 3


class AdmissionConfigError(ValueError):
    """An ``LARES_*`` admission value that cannot mean what it says.

    ``inf`` and ``nan`` parse as floats but are not limits: ``int(inf)`` raises
    at construction and ``nan >= threshold`` is always false, so a typo would
    silently disable the rung instead of bounding it. Refuse them by name.
    """


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value):
        raise AdmissionConfigError(
            f"{name} must be a finite number, got {raw.strip()!r}"
        )
    return value


def _env_int(name: str, default: int) -> int:
    return max(1, int(_env_float(name, float(default))))


def _meter(metrics: Optional[Any], method: str, *args: Any, **kwargs: Any) -> None:
    """Emit one metric if anyone is listening.

    A metrics backend that raises must not fail a turn: this module is called
    from a ``finally`` on the request path, where an exception would replace
    the turn's result.
    """

    if metrics is None:
        return
    try:
        getattr(metrics, method)(*args, **kwargs)
    except Exception:  # noqa: BLE001 - metering must never fail a turn
        return


@dataclass(frozen=True)
class AdmissionConfig:
    max_inflight: int = DEFAULT_MAX_INFLIGHT
    tenant_share: float = DEFAULT_TENANT_SHARE
    cooldown: float = DEFAULT_SHED_COOLDOWN
    shed_latency: float = DEFAULT_SHED_LATENCY
    shed_fraction: float = DEFAULT_SHED_FRACTION

    @classmethod
    def from_env(cls) -> "AdmissionConfig":
        share = _env_float("LARES_TENANT_SHARE", DEFAULT_TENANT_SHARE)
        fraction = _env_float("LARES_SHED_FRACTION", DEFAULT_SHED_FRACTION)
        return cls(
            max_inflight=_env_int("LARES_MAX_INFLIGHT", DEFAULT_MAX_INFLIGHT),
            tenant_share=min(1.0, max(0.01, share)),
            cooldown=max(0.0, _env_float("LARES_SHED_COOLDOWN", DEFAULT_SHED_COOLDOWN)),
            shed_latency=max(
                0.0, _env_float("LARES_SHED_LATENCY", DEFAULT_SHED_LATENCY)
            ),
            shed_fraction=min(1.0, max(0.01, fraction)),
        )


class Overloaded(Exception):
    """A turn was refused; ``reason`` says which bound refused it.

    ``retry_after`` is in whole seconds, for the ``Retry-After`` header: while
    the gate is shedding it is the rest of the cooldown, because a retry before
    then is refused again by design; when only the in-flight cap is full it is
    one second, because one finishing turn frees a slot.
    """

    def __init__(self, retry_after: float = 1.0, reason: str = "global") -> None:
        super().__init__("overloaded")
        self.retry_after = max(1, int(math.ceil(retry_after)))
        self.reason = reason


class AdmissionController:
    """A global in-flight cap plus a per-tenant share of it.

    ``try_acquire`` never blocks: under pressure the caller must return 429,
    because a turn that waits for a slot is a turn that has already failed
    slowly. It returns ``None`` when the turn was admitted, otherwise the
    reason it was shed — ``global``, ``tenant``, or ``saturated`` when the
    reduced ceiling the gate imposed is what refused it.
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

    def tenant_cap_for(self, ceiling: Optional[int] = None) -> int:
        """The per-tenant share of the effective cap, shed ceiling included.

        ``try_acquire`` has always used the narrowed cap; reporting the share
        of the *configured* cap in the snapshot made an operator read a larger
        per-tenant allowance than the gate was enforcing.
        """

        cap = self._narrow(ceiling)
        return max(1, int(math.floor(cap * self.config.tenant_share)))

    @property
    def tenant_cap(self) -> int:
        """The configured share, before a shed ceiling narrows it."""

        return self.tenant_cap_for()

    def _narrow(self, ceiling: Optional[int]) -> int:
        if ceiling is None:
            return self.config.max_inflight
        return max(1, min(int(ceiling), self.config.max_inflight))

    def try_acquire(self, tenant: str, ceiling: Optional[int] = None) -> Optional[str]:
        tenant = str(tenant or "default")
        cap = self._narrow(ceiling)
        share = max(1, int(math.floor(cap * self.config.tenant_share)))
        with self._lock:
            if self._inflight >= cap:
                self._shed += 1
                reason = "saturated" if cap < self.config.max_inflight else "global"
                in_flight = self._inflight
            elif self._tenants.get(tenant, 0) >= min(share, cap):
                self._shed += 1
                reason = "tenant"
                in_flight = self._inflight
            else:
                self._inflight += 1
                self._tenants[tenant] = self._tenants.get(tenant, 0) + 1
                in_flight = self._inflight
                reason = None
        if reason is not None:
            _meter(self.metrics, "inc", "lares_shed_total", labels={"reason": reason})
            return reason
        _meter(self.metrics, "gauge", "lares_inflight_turns", in_flight)
        return None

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
        _meter(self.metrics, "gauge", "lares_inflight_turns", inflight)

    def snapshot(self, ceiling: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            return {
                "in_flight": self._inflight,
                "max_inflight": self.config.max_inflight,
                "tenant_share": self.config.tenant_share,
                "tenant_cap": self.tenant_cap_for(ceiling),
                "tenants": dict(self._tenants),
                "shed": self._shed,
            }


class SaturationGate:
    """One rung: while turn latency is high, admit fewer turns.

    ``HOT_SAMPLES`` consecutive turns at or above ``shed_latency`` close the
    gate; one outlier cannot. The ceiling then drops to ``shed_fraction`` of
    the configured cap, so further turns are shed earlier and the work already
    in flight can drain. The gate reopens only after the *newest* observation
    has stayed below the threshold for ``cooldown`` seconds of injected-clock
    time — not after a number of samples, and not after a p95 window ages a
    spike out. Any at-or-above sample restarts that timer, which is what stops
    it flapping at the boundary. The latency window is retained only for
    reporting; it never delays the promised reopen.

    ``shed_latency = 0`` disables the rung: the gate stays ``ok`` and admission
    keeps the full cap.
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
        self._phase = OK
        self._changed_at = self._clock()
        self._below_since: Optional[float] = None
        self._hot_streak = 0
        self._latencies: Deque[float] = deque(maxlen=LATENCY_WINDOW)
        self._publish()

    # ------------------------------------------------------------- internals
    def _publish(self) -> None:
        for candidate in PHASES:
            _meter(
                self.metrics,
                "gauge",
                "lares_degraded",
                1.0 if candidate == self._phase else 0.0,
                labels={"phase": candidate},
            )

    def _set_phase(self, phase: str) -> None:
        if phase == self._phase:
            return
        self._phase = phase
        self._changed_at = self._clock()
        self._below_since = None
        self._hot_streak = 0
        self._publish()

    def _p95(self) -> Optional[float]:
        values = sorted(self._latencies)
        if not values:
            return None
        index = max(0, int(math.ceil(0.95 * len(values))) - 1)
        return values[index]

    def _ceiling(self) -> int:
        return max(
            1,
            int(math.floor(self.config.max_inflight * self.config.shed_fraction)),
        )

    # ---------------------------------------------------------------- public
    def observe(self, latency: float) -> str:
        """Record one turn's latency and return the phase we are now in.

        Entry needs ``HOT_SAMPLES`` consecutive at-or-above samples, so one
        cold start or one large prompt cannot stop every model turn for a
        whole cooldown. Once the gate is shut, the newest observation decides
        whether the current sample is cool: only a fresh at-or-above sample
        restarts the cooldown, and a sample below the threshold starts (or
        continues) it. Recovery is therefore governed by the injected clock,
        independent of how many samples arrive — a quiet tenant reopens after
        ``cooldown`` seconds, not after enough fast turns to age a spike out of
        the reporting window.
        """

        with self._lock:
            now = self._clock()
            sample = max(0.0, float(latency))
            self._latencies.append(sample)
            hot = self.config.shed_latency > 0 and sample >= self.config.shed_latency
            self._hot_streak = self._hot_streak + 1 if hot else 0
            if self._phase == OK:
                if hot and self._hot_streak >= HOT_SAMPLES:
                    self._set_phase(SHEDDING)
                return self._phase
            if hot:
                # Renewed heat restarts the cooldown. ``_set_phase`` returns
                # early when the phase is already SHEDDING, so the stale
                # streak has to be cleared here or the gate would reopen on a
                # clock that started before the last hot sample.
                self._below_since = None
                return self._phase
            if self._below_since is None:
                self._below_since = now
                return self._phase
            if now - self._below_since >= self.config.cooldown:
                self._set_phase(OK)
            return self._phase

    def phase(self) -> str:
        with self._lock:
            return self._phase

    def ceiling(self) -> Optional[int]:
        """The in-flight cap admission must use, or ``None`` for the full cap."""

        with self._lock:
            return self._ceiling() if self._phase == SHEDDING else None

    def remaining(self) -> float:
        """Seconds until the shed window can reopen; ``0`` when it is open.

        Reads the same clock the reopen does (the cooling streak), not the
        phase-change instant: with a stale streak the two disagreed and
        ``Retry-After`` promised a retry the gate then refused. No streak yet
        means the earliest reopen is a full cooldown away.
        """

        with self._lock:
            if self._phase != SHEDDING:
                return 0.0
            if self._below_since is None:
                return max(0.0, self.config.cooldown)
            elapsed = self._clock() - self._below_since
            return max(0.0, self.config.cooldown - elapsed)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "phase": self._phase,
                "changed_at": self._changed_at,
                "p95_latency": self._p95(),
                "latency_threshold": self.config.shed_latency,
                "shed_fraction": self.config.shed_fraction,
                "cooldown": self.config.cooldown,
                "ceiling": self._ceiling() if self._phase == SHEDDING else None,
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
        self.gate = SaturationGate(self.config, metrics=metrics, clock=clock)
        self.metrics = metrics

    def admit(self, tenant: str) -> None:
        reason = self.admission.try_acquire(tenant, self.gate.ceiling())
        if reason is not None:
            raise Overloaded(self.retry_after(), reason)

    def retry_after(self) -> float:
        remaining = self.gate.remaining()
        return remaining if remaining > 0 else 1.0

    def release(self, tenant: str) -> None:
        self.admission.release(tenant)

    def record(self, latency: float) -> str:
        return self.gate.observe(latency)

    def phase(self) -> str:
        return self.gate.phase()

    def health(self) -> Dict[str, Any]:
        return {
            "phase": self.gate.phase(),
            "admission": self.admission.snapshot(self.gate.ceiling()),
            "gate": self.gate.snapshot(),
        }

    def snapshot(self) -> Dict[str, Any]:
        return self.health()
