"""#49 (P46): one residency enforcement point for tenant text.

A tenant is pinned to one region by ``LARES_TENANT_REGIONS``, a JSON object such
as ``{"t1": "eu", "t2": "us"}``. A request that explicitly declares a different
region for a pinned tenant is refused before the route writes a message row.
An undeclared request is allowed: residency pins *where the data lives*, not a
new mandatory header that would break every existing client.

The repository has no ``tenants`` table in this build, so the pin source is
configuration. ``ResidencyPolicy`` is the seam: a database-backed source is a
later construction-time swap, not a change at the route.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping, Optional

from .crypto import CryptoError, tenant_name
from .errors import ApiError

REGION_HEADER = "X-Lares-Region"
TENANT_REGIONS_ENV = "LARES_TENANT_REGIONS"
_REGION_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")


def _region(value: Any, *, where: str) -> str:
    text = str(value or "").strip().lower()
    if not _REGION_RE.match(text):
        raise ValueError(
            "%s must be 1-32 characters of letters, digits, or dash" % where
        )
    return text


class ResidencyPolicy:
    """Per-tenant region pins, loaded once at application construction."""

    def __init__(self, regions: Optional[Mapping[str, Any]] = None) -> None:
        cleaned = {}
        for tenant, region in (regions or {}).items():
            try:
                name = tenant_name(str(tenant))
            except CryptoError as error:
                raise ValueError("invalid tenant in %s: %s" % (TENANT_REGIONS_ENV, error))
            cleaned[name] = _region(region, where="region for tenant %r" % name)
        self._regions = cleaned

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ResidencyPolicy":
        source = os.environ if env is None else env
        raw = source.get(TENANT_REGIONS_ENV)
        if not raw:
            return cls({})
        try:
            document = json.loads(raw)
        except ValueError as error:
            raise ValueError("%s is not JSON: %s" % (TENANT_REGIONS_ENV, error))
        if not isinstance(document, dict):
            raise ValueError("%s must be a JSON object" % TENANT_REGIONS_ENV)
        return cls(document)

    def region_of(self, tenant_id: str) -> Optional[str]:
        return self._regions.get(str(tenant_id))

    def assert_region(self, tenant_id: str, request_region: Optional[str]) -> None:
        """Refuse an explicit cross-region request; allow an undeclared one."""

        pinned = self.region_of(tenant_id)
        if pinned is None:
            return
        declared = str(request_region or "").strip()
        if not declared:
            return
        try:
            requested = _region(declared, where="%s" % REGION_HEADER)
        except ValueError as error:
            raise ApiError(400, "invalid_region", str(error))
        if requested != pinned:
            raise ApiError(
                403,
                "residency_mismatch",
                "tenant %r is pinned to region %r; request declared %r"
                % (tenant_id, pinned, requested),
                extra={"region": pinned, "requested_region": requested},
            )


def request_region(headers: Mapping[str, str]) -> Optional[str]:
    """The declared region header, matched case-insensitively."""

    for name, value in headers.items():
        if str(name).lower() == REGION_HEADER.lower():
            return str(value)
    return None
