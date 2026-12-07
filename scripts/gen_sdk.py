#!/usr/bin/env python3
"""Generate the stdlib-only Python SDK from ``lares/openapi.json``.

The generated package lives in ``sdks/python`` and is committed. ``--check``
re-renders it in memory and fails when a generated file is missing or differs,
so a hand edit or a stale spec cannot survive CI.

Usage::

    python3 scripts/gen_sdk.py
    python3 scripts/gen_sdk.py --check
    python3 scripts/gen_sdk.py --spec path/to/openapi.json --out /tmp/sdk
"""

from __future__ import annotations

import argparse
import hashlib
import json
import keyword
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "lares" / "openapi.json"
DEFAULT_OUT = ROOT / "sdks" / "python"
SPEC_LABEL = "lares/openapi.json"

SUPPORTED_METHODS = ("get", "put", "post", "patch", "delete")
PATH_ITEM_METADATA = frozenset(
    {"parameters", "summary", "description", "servers", "$ref"}
)


class SpecError(ValueError):
    """The OpenAPI document cannot be turned into a safe SDK."""


@dataclass(frozen=True)
class Parameter:
    name: str
    json_name: str
    annotation: str
    required: bool
    location: str


@dataclass(frozen=True)
class Operation:
    method: str
    path: str
    name: str
    path_params: Tuple[Parameter, ...]
    query_params: Tuple[Parameter, ...]
    has_body: bool
    body_required: bool
    summary: str


def _snake(name: str) -> str:
    first = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    second = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", first)
    return second.replace("-", "_").replace(".", "_").lower()


def _safe_identifier(name: str) -> str:
    candidate = re.sub(r"\W", "_", _snake(name))
    if not candidate:
        candidate = "value"
    if candidate[0].isdigit():
        candidate = "_" + candidate
    if keyword.iskeyword(candidate):
        candidate += "_"
    return candidate


def _resolve(spec: Mapping[str, Any], value: Any) -> Any:
    seen: Set[str] = set()
    while isinstance(value, Mapping) and "$ref" in value:
        reference = value["$ref"]
        if not isinstance(reference, str) or not reference.startswith("#/"):
            raise SpecError(f"only local $ref values are supported: {reference!r}")
        if reference in seen:
            raise SpecError(f"cyclic $ref: {reference}")
        seen.add(reference)
        node: Any = spec
        for part in reference[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or part not in node:
                raise SpecError(f"unresolved $ref: {reference}")
            node = node[part]
        value = node
    return value


def _ref_name(schema: Mapping[str, Any]) -> str:
    reference = schema["$ref"]
    if not isinstance(reference, str) or "/" not in reference:
        raise SpecError(f"invalid $ref: {reference!r}")
    return reference.rsplit("/", 1)[-1]


def _optional_annotation(annotation: str) -> str:
    if annotation == "Any" or annotation.startswith("Optional["):
        return annotation
    return f"Optional[{annotation}]"


def _annotation(schema: Any, *, nullable: bool = False) -> str:
    if not isinstance(schema, Mapping):
        return "Any"
    if "$ref" in schema:
        annotation = _ref_name(schema)
    elif "oneOf" in schema or "anyOf" in schema:
        key = "oneOf" if "oneOf" in schema else "anyOf"
        members = [_annotation(item) for item in schema[key]]
        annotation = "Union[" + ", ".join(dict.fromkeys(members)) + "]"
    elif "enum" in schema:
        values = ", ".join(repr(value) for value in schema["enum"])
        annotation = f"Literal[{values}]"
    else:
        kind = schema.get("type")
        if kind == "array":
            annotation = f"List[{_annotation(schema.get('items', {}))}]"
        elif kind == "object":
            annotation = "Dict[str, Any]"
        elif kind == "integer":
            annotation = "int"
        elif kind == "number":
            annotation = "float"
        elif kind == "boolean":
            annotation = "bool"
        elif kind == "string":
            annotation = "str"
        else:
            annotation = "Any"
    if nullable or schema.get("nullable") is True:
        if annotation != "Any":
            annotation = f"Optional[{annotation}]"
    return annotation


def _parameter(spec: Mapping[str, Any], raw: Any, path: str) -> Parameter:
    parameter = _resolve(spec, raw)
    if not isinstance(parameter, Mapping):
        raise SpecError(f"parameter is not an object on {path}")
    location = parameter.get("in")
    if location not in ("path", "query"):
        # Header and cookie parameters are transport concerns; the SDK owns
        # them through ``headers`` rather than a method argument.
        name = str(parameter.get("name", "?"))
        raise SpecError(
            f"unsupported parameter location {location!r} for {name!r} on {path}"
        )
    name = parameter.get("name")
    if not isinstance(name, str) or not name:
        raise SpecError(f"parameter without a name on {path}")
    schema = parameter.get("schema", {})
    required = bool(parameter.get("required")) or location == "path"
    return Parameter(
        name=_safe_identifier(name),
        json_name=name,
        annotation=_annotation(schema),
        required=required,
        location=location,
    )


def _parameters(
    spec: Mapping[str, Any], raw: Any, path: str
) -> List[Parameter]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise SpecError(f"parameters must be a list on {path}")
    return [_parameter(spec, item, path) for item in raw]


def _method_name(method: str, path: str, params: Sequence[Parameter]) -> str:
    by_json_name = {parameter.json_name: parameter.name for parameter in params}
    parts = [method]
    for segment in path.strip("/").split("/"):
        if not segment:
            continue
        if segment == "v1":
            continue
        match = re.fullmatch(r"\{([^{}]+)\}", segment)
        if match:
            parts.extend(("by", by_json_name.get(match.group(1), _safe_identifier(match.group(1)))))
        else:
            parts.append(_safe_identifier(segment))
    return "_".join(parts)


def build_operations(spec: Mapping[str, Any]) -> List[Operation]:
    paths = spec.get("paths")
    if not isinstance(paths, Mapping):
        raise SpecError("OpenAPI document has no paths object")
    operations: List[Operation] = []
    names: Dict[str, str] = {}
    for path, path_item in paths.items():
        if not isinstance(path, str) or not path.startswith("/"):
            raise SpecError(f"path {path!r} must start with '/'")
        if not isinstance(path_item, Mapping):
            raise SpecError(f"path item {path!r} is not an object")
        path_parameters = _parameters(
            spec, path_item.get("parameters"), path
        )
        placeholders = re.findall(r"\{([^{}]+)\}", path)
        for raw_method, raw_operation in path_item.items():
            method = str(raw_method).lower()
            if method in PATH_ITEM_METADATA:
                continue
            if method not in SUPPORTED_METHODS:
                raise SpecError(
                    f"unsupported HTTP method {method.upper()} {path}"
                )
            if not isinstance(raw_operation, Mapping):
                raise SpecError(f"operation {method.upper()} {path} is not an object")
            merged: Dict[Tuple[str, str], Parameter] = {
                (parameter.location, parameter.json_name): parameter
                for parameter in path_parameters
            }
            for parameter in _parameters(
                spec, raw_operation.get("parameters"), path
            ):
                merged[(parameter.location, parameter.json_name)] = parameter
            parameters = list(merged.values())
            declared = {
                parameter.json_name
                for parameter in parameters
                if parameter.location == "path"
            }
            missing = sorted(set(placeholders) - declared)
            if missing:
                raise SpecError(
                    f"path parameters not declared on {path}: {', '.join(missing)}"
                )
            query_params = tuple(
                parameter for parameter in parameters if parameter.location == "query"
            )
            path_params = tuple(
                parameter for parameter in parameters if parameter.location == "path"
            )
            seen_query: Set[str] = set()
            for parameter in query_params:
                if parameter.json_name in seen_query:
                    raise SpecError(
                        f"duplicate query parameter {parameter.json_name!r} on {path}"
                    )
                seen_query.add(parameter.json_name)
            name = _method_name(method, path, path_params)
            if name in names:
                raise SpecError(
                    f"SDK method {name!r} generated twice: {names[name]}, {method.upper()} {path}"
                )
            names[name] = f"{method.upper()} {path}"
            request_body = raw_operation.get("requestBody")
            resolved_body = _resolve(spec, request_body) if request_body else None
            has_body = request_body is not None
            body_required = bool(
                resolved_body.get("required")
                if isinstance(resolved_body, Mapping)
                else False
            )
            summary = raw_operation.get("summary") or f"{method.upper()} {path}"
            operations.append(
                Operation(
                    method=method.upper(),
                    path=path,
                    name=name,
                    path_params=path_params,
                    query_params=query_params,
                    has_body=has_body,
                    body_required=body_required,
                    summary=str(summary),
                )
            )
    return operations


def _header(spec: Mapping[str, Any], spec_raw: bytes) -> str:
    version = spec.get("info", {}).get("version", "unknown")
    digest = hashlib.sha256(spec_raw).hexdigest()
    return (
        "# This file is generated by scripts/gen_sdk.py. Do not edit by hand.\n"
        f"# Source: {SPEC_LABEL}\n"
        f"# OpenAPI version: {version}\n"
        f"# Spec SHA-256: {digest}\n"
    )


def _models_source(spec: Mapping[str, Any], header: str) -> str:
    schemas = spec.get("components", {}).get("schemas", {})
    imports = ["from __future__ import annotations", "", "from dataclasses import dataclass"]
    schema_text = json.dumps(schemas)
    typing_names = ["Any", "Dict", "List", "Mapping", "Optional", "Sequence"]
    if '"enum"' in schema_text:
        typing_names.append("Literal")
    if any(
        isinstance(prop, Mapping) and ("oneOf" in prop or "anyOf" in prop)
        for schema in schemas.values()
        for prop in (schema.get("properties") or {}).values()
    ):
        typing_names.append("Union")
    imports.append("from typing import " + ", ".join(sorted(typing_names)))
    imports.extend(
        [
            "",
            "",
            "def _require_keys(",
            "    data: Mapping[str, Any], model: str, keys: Sequence[str]",
            ") -> None:",
            "    missing = [key for key in keys if key not in data or data[key] is None]",
            "    if missing:",
            "        raise ValueError(f\"{model} requires: {', '.join(missing)}\")",
            "",
            "",
            "def _as_mapping(value: Any, field: str) -> Mapping[str, Any]:",
            "    if not isinstance(value, Mapping):",
            "        raise ValueError(f\"{field} must be an object\")",
            "    return value",
            "",
            "",
            "def _as_list(value: Any, field: str) -> List[Any]:",
            "    if not isinstance(value, list):",
            "        raise ValueError(f\"{field} must be a list\")",
            "    return value",
            "",
            "",
            "def _to_json(value: Any) -> Any:",
            "    if hasattr(value, \"to_dict\"):",
            "        return value.to_dict()",
            "    if isinstance(value, list):",
            "        return [_to_json(item) for item in value]",
            "    if isinstance(value, Mapping):",
            "        return {key: _to_json(item) for key, item in value.items()}",
            "    return value",
            "",
            "",
        ]
    )
    lines = imports
    model_names: List[str] = []
    for name, raw_schema in schemas.items():
        schema = _resolve(spec, raw_schema)
        if not isinstance(schema, Mapping):
            raise SpecError(f"schema {name} is not an object")
        properties = schema.get("properties") or {}
        required = tuple(schema.get("required") or ())
        if not isinstance(properties, Mapping):
            raise SpecError(f"schema {name} properties must be an object")
        model_names.append(name)
        lines.extend(["@dataclass(kw_only=True)", f"class {name}:"])
        description = str(schema.get("description") or f"OpenAPI schema {name}.")
        description = description.replace('"""', "'''")
        lines.append(f'    """{description}"""')
        lines.append("")
        fields: List[Tuple[str, str]] = []
        for json_name, raw_property in properties.items():
            prop = _resolve(spec, raw_property)
            if not isinstance(prop, Mapping):
                raise SpecError(f"property {name}.{json_name} is not an object")
            field_name = _safe_identifier(json_name)
            annotation = _annotation(prop)
            if json_name not in required:
                annotation = _optional_annotation(annotation)
                lines.append(f"    {field_name}: {annotation} = None")
            else:
                lines.append(f"    {field_name}: {annotation}")
            fields.append((json_name, field_name))
        lines.extend(["", "    @classmethod", f'    def from_dict(cls, data: Mapping[str, Any]) -> "{name}":'])
        lines.append(
            f'        _require_keys(data, "{name}", {required!r})'
        )
        groups = []
        for group in schema.get("oneOf") or ():
            group_required = (
                tuple(group.get("required") or ())
                if isinstance(group, Mapping)
                else ()
            )
            if group_required:
                groups.append(
                    "("
                    + " and ".join(
                        f"data.get({key!r}) is not None"
                        for key in group_required
                    )
                    + ")"
                )
        if groups:
            names = ", ".join(
                key
                for group in schema.get("oneOf") or ()
                if isinstance(group, Mapping)
                for key in (group.get("required") or ())
            )
            lines.append(f"        if not ({' or '.join(groups)}):")
            lines.append(
                f'            raise ValueError("{name} requires one of: {names}")'
            )
        lines.append("        return cls(")
        for json_name, field_name in fields:
            prop = _resolve(spec, properties[json_name])
            source = f"data[{json_name!r}]"
            if json_name not in required:
                source = f"data.get({json_name!r})"
                expr = _from_expression(prop, source, json_name)
                lines.append(f"            {field_name}=(")
                lines.append("                None")
                lines.append(f"                if {source} is None")
                lines.append(f"                else {expr}")
                lines.append("            ),")
            else:
                expr = _from_expression(prop, source, json_name)
                lines.append(f"            {field_name}={expr},")
        lines.extend(
            [
                "        )",
                "",
                "    def to_dict(self) -> Dict[str, Any]:",
                "        payload: Dict[str, Any] = {}",
            ]
        )
        for _json_name, field_name in fields:
            lines.append(f"        if self.{field_name} is not None:")
            lines.append(f'            payload["{_json_name}"] = _to_json(self.{field_name})')
        lines.extend(["        return payload", "", ""])
    lines.append("__all__ = [")
    for name in sorted(model_names):
        lines.append(f'    "{name}",')
    lines.append("]")
    lines.append("")
    return header + "\n".join(lines)


def _from_expression(schema: Any, source: str, field: str) -> str:
    if not isinstance(schema, Mapping):
        return source
    if "$ref" in schema:
        return f"{_ref_name(schema)}.from_dict(_as_mapping({source}, {field!r}))"
    kind = schema.get("type")
    if kind == "array":
        item = _from_expression(schema.get("items", {}), "item", field)
        return f"[{item} for item in _as_list({source}, {field!r})]"
    if kind == "object":
        return f"dict(_as_mapping({source}, {field!r}))"
    return source


ERRORS_SOURCE = '''class LaresError(Exception):
    """Base class for every error raised by the SDK."""


def _redact_headers(headers: Optional[Mapping[str, str]]) -> Dict[str, str]:
    if not headers:
        return {}
    secret = {"authorization", "proxy-authorization", "x-api-key", "cookie", "set-cookie"}
    return {
        key: "<redacted>" if key.lower() in secret else value
        for key, value in headers.items()
    }


class LaresApiError(LaresError):
    """A non-2xx response, with the server's error envelope."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        request_id: Optional[str] = None,
        retryable: bool = False,
        headers: Optional[Mapping[str, str]] = None,
        request_headers: Optional[Mapping[str, str]] = None,
        payload: Any = None,
    ) -> None:
        self.status = status
        self.code = code
        self.message = message
        self.request_id = request_id
        self.retryable = retryable
        self.headers = dict(headers or {})
        self.request_headers = dict(request_headers or {})
        self.payload = payload
        super().__init__(f"{status} {code}: {message}")

    def __repr__(self) -> str:
        return (
            "LaresApiError("
            f"status={self.status!r}, code={self.code!r}, message={self.message!r}, "
            f"request_id={self.request_id!r}, retryable={self.retryable!r}, "
            f"request_headers={_redact_headers(self.request_headers)!r})"
        )


class LaresConnectionError(LaresError):
    """The transport could not reach the server."""


class LaresPaginationError(LaresError):
    """A cursor listing looped, was malformed, or exceeded its page cap."""


class LaresProtocolError(LaresError):
    """A response did not match the wire contract."""
'''


def _errors_source(header: str) -> str:
    return (
        header
        + "from __future__ import annotations\n\n"
        + "from typing import Any, Dict, Mapping, Optional\n\n\n"
        + ERRORS_SOURCE
        + "\n\n__all__ = [\n"
        + '    "LaresApiError",\n'
        + '    "LaresConnectionError",\n'
        + '    "LaresError",\n'
        + '    "LaresPaginationError",\n'
        + '    "LaresProtocolError",\n'
        + "]\n"
    )


CLIENT_STATIC = '''class Response:
    """A transport-independent HTTP response."""

    def __init__(
        self,
        status: int,
        headers: Optional[Mapping[str, str]] = None,
        body: bytes = b"",
    ) -> None:
        self.status = status
        self.headers = dict(headers or {})
        self.body = body


class Transport(Protocol):
    def request(
        self,
        method: str,
        path: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        body: Any = None,
        timeout: Optional[float] = None,
    ) -> Response:
        ...


def _header(headers: Mapping[str, str], name: str) -> Optional[str]:
    for key, value in headers.items():
        if key.lower() == name.lower():
            return value
    return None


def _quote(value: Any) -> str:
    if value is None:
        raise ValueError("path parameter cannot be None")
    return urllib.parse.quote(str(value), safe="")


def _encode_query(query: Mapping[str, Any]) -> str:
    pairs: List[Tuple[str, str]] = []
    for key, value in query.items():
        if value is None:
            continue
        if isinstance(value, bool):
            pairs.append((key, "true" if value else "false"))
        elif isinstance(value, (list, tuple)):
            for item in value:
                if item is not None:
                    pairs.append((key, str(item)))
        else:
            pairs.append((key, str(value)))
    return urllib.parse.urlencode(pairs)


def _load_json(body: bytes) -> Any:
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _decode(response: Response) -> Any:
    if not response.body:
        return None
    content_type = (_header(response.headers, "Content-Type") or "").lower()
    if "json" in content_type:
        try:
            return json.loads(response.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LaresProtocolError("response body is not valid JSON") from exc
    if response.body.lstrip()[:1] in (b"{", b"["):
        payload = _load_json(response.body)
        if payload is not None:
            return payload
    try:
        return response.body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LaresProtocolError("response body is not UTF-8") from exc


def _retry_after(headers: Mapping[str, str]) -> Optional[float]:
    value = _header(headers, "Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - time.time())


class HttpTransport:
    """The default transport: ``urllib.request``, standard library only."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        body: Any = None,
        timeout: Optional[float] = None,
    ) -> Response:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request_headers = dict(headers or {})
        if data is not None:
            request_headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=request_headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.timeout if timeout is None else timeout
            ) as response:
                return Response(
                    response.status,
                    dict(response.headers.items()),
                    response.read(),
                )
        except urllib.error.HTTPError as exc:
            return Response(exc.code, dict(exc.headers.items()), exc.read())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LaresConnectionError(f"{method} {path}: {exc}") from exc


class LaresClient:
    """A sync, stdlib-only client for the Lares HTTP API."""

    _IDEMPOTENT = frozenset({"GET", "HEAD", "PUT", "DELETE"})

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8787",
        *,
        token: Optional[str] = None,
        transport: Optional[Transport] = None,
        timeout: float = 10.0,
        max_attempts: int = 3,
        backoff_base: float = 0.5,
        backoff_cap: float = 8.0,
        sleep: Callable[[float], None] = time.sleep,
        rand: Callable[[], float] = random.random,
        headers: Optional[Mapping[str, str]] = None,
        max_pages: int = 100,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if max_pages < 1:
            raise ValueError("max_pages must be at least 1")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.transport = transport or HttpTransport(self.base_url, timeout=timeout)
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.sleep = sleep
        self.rand = rand
        self.headers = dict(headers or {})
        self.max_pages = max_pages

    def _headers(self, extra: Optional[Mapping[str, str]]) -> Dict[str, str]:
        merged = dict(self.headers)
        merged.update(extra or {})
        if self.token and _header(merged, "Authorization") is None:
            merged["Authorization"] = "Bearer " + self.token
        return merged

    def _backoff(self, attempt: int) -> float:
        base = self.backoff_base * (2 ** (attempt - 1))
        return min(self.backoff_cap, base) * (0.5 + 0.5 * self.rand())

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Mapping[str, Any]] = None,
        body: Any = None,
        headers: Optional[Mapping[str, str]] = None,
    ) -> Any:
        if query:
            encoded = _encode_query(query)
            if encoded:
                path = path + "?" + encoded
        request_headers = self._headers(headers)
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self.transport.request(
                    method,
                    path,
                    headers=request_headers,
                    body=body,
                    timeout=self.timeout,
                )
            except LaresConnectionError:
                if method in self._IDEMPOTENT and attempt < self.max_attempts:
                    self.sleep(self._backoff(attempt))
                    continue
                raise
            if response.status < 400:
                return _decode(response)
            error = self._api_error(response, request_headers)
            if (
                error.retryable
                and method in self._IDEMPOTENT
                and attempt < self.max_attempts
            ):
                delay = _retry_after(response.headers)
                self.sleep(self._backoff(attempt) if delay is None else delay)
                continue
            raise error

    def _api_error(
        self, response: Response, request_headers: Mapping[str, str]
    ) -> LaresApiError:
        payload = _load_json(response.body)
        code: Optional[str] = None
        message: Optional[str] = None
        error = payload.get("error") if isinstance(payload, Mapping) else None
        if isinstance(error, Mapping):
            code = str(error.get("code") or "") or None
            message = str(error.get("message") or "") or None
        elif isinstance(payload, Mapping):
            code = str(payload.get("code") or "") or None
            message = str(payload.get("message") or "") or None
        request_id = _header(response.headers, "X-Request-Id")
        if not request_id and isinstance(error, Mapping):
            request_id = error.get("request_id")
        if not request_id and isinstance(payload, Mapping):
            request_id = payload.get("request_id")
        retryable = response.status in (408, 425, 429) or response.status >= 500
        return LaresApiError(
            response.status,
            code or f"http_{response.status}",
            message or f"HTTP {response.status}",
            request_id=str(request_id) if request_id else None,
            retryable=retryable,
            headers=response.headers,
            request_headers=request_headers,
            payload=payload,
        )

    def paginate(
        self,
        operation: Callable[..., Mapping[str, Any]],
        *,
        limit: Optional[int] = None,
        max_pages: Optional[int] = None,
        **params: Any,
    ) -> Iterator[Any]:
        """Yield every item, following ``next_cursor`` with a hard page cap."""

        cap = self.max_pages if max_pages is None else max_pages
        if cap < 1:
            raise ValueError("max_pages must be at least 1")
        cursor: Optional[str] = None
        seen: Set[str] = set()
        pages = 0
        while True:
            if pages >= cap:
                raise LaresPaginationError(f"listing exceeded {cap} pages")
            payload = operation(limit=limit, cursor=cursor, **params)
            if not isinstance(payload, Mapping) or "items" not in payload:
                raise LaresPaginationError("listing response has no items")
            items = payload["items"]
            if not isinstance(items, list):
                raise LaresPaginationError("listing items is not a list")
            for item in items:
                yield item
            pages += 1
            next_cursor = payload.get("next_cursor")
            if not next_cursor:
                return
            if not isinstance(next_cursor, str):
                raise LaresPaginationError("next_cursor is not a string")
            if next_cursor in seen:
                raise LaresPaginationError("listing repeated a cursor")
            seen.add(next_cursor)
            cursor = next_cursor
'''


def _client_imports(spec: Mapping[str, Any]) -> str:
    names = [
        "Any",
        "Callable",
        "Dict",
        "Iterable",
        "Iterator",
        "List",
        "Mapping",
        "Optional",
        "Protocol",
        "Set",
        "Tuple",
        "Union",
    ]
    if '"enum"' in json.dumps(spec.get("paths", {})):
        names.append("Literal")
    typing_import = (
        "from typing import (\n"
        + "".join(f"    {name},\n" for name in sorted(names))
        + ")\n"
    )
    return (
        "from __future__ import annotations\n\n"
        "import email.utils\n"
        "import json\n"
        "import random\n"
        "import time\n"
        "import urllib.error\n"
        "import urllib.parse\n"
        "import urllib.request\n"
        "from dataclasses import dataclass\n"
        + typing_import
        + "\n"
        + "from .errors import (\n"
        "    LaresApiError,\n"
        "    LaresConnectionError,\n"
        "    LaresError,\n"
        "    LaresPaginationError,\n"
        "    LaresProtocolError,\n"
        ")\n\n"
    )


def _render_method(operation: Operation) -> str:
    arguments = ["self"]
    for parameter in operation.path_params:
        arguments.append(f"{parameter.name}: {parameter.annotation}")
    if operation.has_body:
        suffix = "" if operation.body_required else " = None"
        arguments.append(f"body: Any{suffix}")
    arguments.append("*")
    for parameter in operation.query_params:
        if parameter.required:
            arguments.append(f"{parameter.name}: {parameter.annotation}")
        else:
            arguments.append(
                f"{parameter.name}: {_optional_annotation(parameter.annotation)} = None"
            )
    arguments.append("headers: Optional[Mapping[str, str]] = None")
    summary = operation.summary.replace('"""', "'''")
    lines = [
        f'    def {operation.name}({", ".join(arguments)}) -> Any:',
        f'        """{operation.method} {operation.path} — {summary}',
        "",
        "        Generated from the OpenAPI operation. Returns decoded JSON, text",
        "        for non-JSON responses, or ``None`` for an empty body.",
        '        """',
    ]
    if operation.has_body and operation.body_required:
        lines.append("        if body is None:")
        lines.append(
            f'            raise ValueError("{operation.method} {operation.path} requires a request body")'
        )
    if operation.path_params:
        lines.append(f"        path = {operation.path!r}")
        for parameter in operation.path_params:
            lines.append(
                f"        path = path.replace({('{' + parameter.json_name + '}')!r}, _quote({parameter.name}))"
            )
    else:
        lines.append(f"        path = {operation.path!r}")
    if operation.query_params:
        lines.append("        query: Dict[str, Any] = {}")
        for parameter in operation.query_params:
            if parameter.required:
                lines.append(
                    f'        query[{parameter.json_name!r}] = {parameter.name}'
                )
            else:
                lines.append(f"        if {parameter.name} is not None:")
                lines.append(
                    f'            query[{parameter.json_name!r}] = {parameter.name}'
                )
        query_arg = "query or None"
    else:
        query_arg = "None"
    call = [
        f'        return self._request("{operation.method}", path, query={query_arg}'
    ]
    if operation.has_body:
        call[0] += ", body=body"
    call[0] += ", headers=headers)"
    lines.extend(call)
    lines.append("")
    return "\n".join(lines)


def _client_source(spec: Mapping[str, Any], header: str) -> str:
    operations = build_operations(spec)
    lines = [
        header,
        _client_imports(spec),
        CLIENT_STATIC,
        "",
        "    # ------------------------------------------------------------------ generated",
        "",
    ]
    for operation in operations:
        lines.append(_render_method(operation).rstrip())
        lines.append("")
    lines.extend(
        [
            "",
            "def parse_sse(lines: Iterable[str]) -> Iterator[SseEvent]:",
            '    """Yield :class:`SseEvent` objects from ``text/event-stream`` lines."""',
            "    event = \"message\"",
            "    data_lines: List[str] = []",
            "    event_id: Optional[str] = None",
            "    retry: Optional[int] = None",
            "    for line in lines:",
            "        if isinstance(line, bytes):",
            "            line = line.decode(\"utf-8\")",
            "        if line.endswith(\"\\n\"):",
            "            line = line[:-1]",
            "        if line.endswith(\"\\r\"):",
            "            line = line[:-1]",
            "        if line == \"\":",
            "            if data_lines:",
            "                yield SseEvent(",
            "                    event=event,",
            "                    data=\"\\n\".join(data_lines),",
            "                    id=event_id,",
            "                    retry=retry,",
            "                )",
            "            event = \"message\"",
            "            data_lines = []",
            "            event_id = None",
            "            retry = None",
            "            continue",
            "        if line.startswith(\":\"):",
            "            continue",
            "        field, _, value = line.partition(\":\")",
            "        if value.startswith(\" \"):",
            "            value = value[1:]",
            "        if field == \"data\":",
            "            data_lines.append(value)",
            "        elif field == \"event\":",
            "            event = value",
            "        elif field == \"id\":",
            "            event_id = value",
            "        elif field == \"retry\":",
            "            try:",
            "                retry = int(value)",
            "            except ValueError:",
            "                retry = None",
            "    if data_lines:",
            "        yield SseEvent(",
            "            event=event,",
            "            data=\"\\n\".join(data_lines),",
            "            id=event_id,",
            "            retry=retry,",
            "        )",
            "",
            "",
            "def iter_chat(",
            "    lines: Iterable[str], last_event_id: Optional[Union[str, int]] = None",
            ") -> Iterator[Dict[str, Any]]:",
            '    """Yield chat events, resuming after ``last_event_id`` without duplicates."""',
            "    last = None",
            "    if last_event_id is not None:",
            "        try:",
            "            last = int(last_event_id)",
            "        except (TypeError, ValueError):",
            "            last = None",
            "    for event in parse_sse(lines):",
            "        if last is not None and event.id is not None:",
            "            try:",
            "                if int(event.id) <= last:",
            "                    continue",
            "            except ValueError:",
            "                pass",
            "        if event.data.strip() == \"[DONE]\":",
            "            return",
            "        try:",
            "            data: Any = json.loads(event.data)",
            "        except json.JSONDecodeError:",
            "            data = event.data",
            "        yield {\"event\": event.event, \"data\": data, \"id\": event.id}",
            "",
            "",
            "@dataclass(frozen=True)",
            "class SseEvent:",
            '    """One server-sent event frame."""',
            "",
            "    event: str",
            "    data: str",
            "    id: Optional[str] = None",
            "    retry: Optional[int] = None",
            "",
            "",
            "__all__ = [",
            '    "HttpTransport",',
            '    "LaresClient",',
            '    "LaresError",',
            '    "LaresApiError",',
            '    "LaresConnectionError",',
            '    "LaresPaginationError",',
            '    "LaresProtocolError",',
            '    "Response",',
            '    "SseEvent",',
            '    "Transport",',
            '    "iter_chat",',
            '    "parse_sse",',
            "]",
            "",
        ]
    )
    return "\n".join(lines)


def _operations_doc(spec: Mapping[str, Any], header: str) -> str:
    operations = build_operations(spec)
    comments = "\n".join(
        "<!-- " + line[2:] + " -->"
        for line in header.splitlines()
        if line.startswith("# ")
    )
    lines = [
        comments,
        "",
        "# Python SDK operations",
        "",
        "Every method is generated from `lares/openapi.json`. Do not hand-edit",
        "`sdks/python`; run `python3 scripts/gen_sdk.py` instead.",
        "",
        "Request bodies are free-form dicts whose fields are defined in",
        "`lares/openapi.json` (the operation's `requestBody` schema), not",
        "rendered here; read the spec for field-level rules such as `scope`.",
        "",
        "| SDK method | HTTP | Path | Summary |",
        "| --- | --- | --- | --- |",
    ]
    for operation in operations:
        summary = operation.summary.replace("|", "\\|")
        lines.append(
            f"| `{operation.name}` | {operation.method} | `{operation.path}` | {summary} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_files(spec: Mapping[str, Any], spec_raw: bytes) -> Dict[str, str]:
    header = _header(spec, spec_raw)
    models = _models_source(spec, header)
    errors = _errors_source(header)
    client = _client_source(spec, header)
    model_names = sorted((spec.get("components", {}).get("schemas") or {}).keys())
    init_lines = [header, "from ._models import ("]
    init_lines.extend(f"    {name}," for name in model_names)
    init_lines.extend(
        [
            ")",
            "from .client import (",
            "    HttpTransport,",
            "    LaresClient,",
            "    Response,",
            "    SseEvent,",
            "    Transport,",
            "    iter_chat,",
            "    parse_sse,",
            ")",
            "from .errors import (",
            "    LaresApiError,",
            "    LaresConnectionError,",
            "    LaresError,",
            "    LaresPaginationError,",
            "    LaresProtocolError,",
            ")",
            "",
            "__all__ = [",
        ]
    )
    exported = [
        "HttpTransport",
        "LaresApiError",
        "LaresClient",
        "LaresConnectionError",
        "LaresError",
        "LaresPaginationError",
        "LaresProtocolError",
        "Response",
        "SseEvent",
        "Transport",
        "iter_chat",
        "parse_sse",
        *model_names,
    ]
    for name in sorted(exported):
        init_lines.append(f'    "{name}",')
    init_lines.extend(["]", ""])
    return {
        "lares_sdk/__init__.py": "\n".join(init_lines),
        "lares_sdk/_models.py": models,
        "lares_sdk/client.py": client,
        "lares_sdk/errors.py": errors,
        "OPERATIONS.md": _operations_doc(spec, header),
    }


def check_sdk(
    spec: Mapping[str, Any], spec_raw: bytes, out_dir: Path
) -> List[str]:
    problems: List[str] = []
    for relative, content in render_files(spec, spec_raw).items():
        target = out_dir / relative
        if not target.exists():
            problems.append(f"missing: {relative}")
            continue
        if target.read_text(encoding="utf-8") != content:
            problems.append(f"stale: {relative}")
    return problems


def route_gaps(
    spec_paths: Iterable[str],
    dispatch_paths: Iterable[str],
    *,
    server_only: Iterable[str] = (),
) -> Tuple[Set[str], Set[str]]:
    """Return ``(undocumented, unserved)`` paths, ignoring transport-only routes."""

    ignored = {_normalize_path(path) for path in server_only}
    documented = {_normalize_path(path) for path in spec_paths} - ignored
    served = {_normalize_path(path) for path in dispatch_paths} - ignored
    return served - documented, documented - served


def _normalize_path(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    try:
        spec_raw = args.spec.read_bytes()
        spec = json.loads(spec_raw)
        if not isinstance(spec, Mapping):
            raise SpecError("OpenAPI document must be an object")
        files = render_files(spec, spec_raw)
    except (OSError, json.JSONDecodeError, SpecError) as exc:
        print(f"gen_sdk: error: {exc}", file=sys.stderr)
        return 2
    if args.check:
        problems = check_sdk(spec, spec_raw, args.out)
        if problems:
            for problem in problems:
                print(problem, file=sys.stderr)
            version = spec.get("info", {}).get("version", "unknown")
            digest = hashlib.sha256(spec_raw).hexdigest()
            print(
                f"SDK is stale (OpenAPI version {version}, Spec SHA-256 {digest}); "
                "run python3 scripts/gen_sdk.py",
                file=sys.stderr,
            )
            return 1
        print(f"SDK is in sync ({len(files)} files)")
        return 0
    for relative, content in files.items():
        target = args.out / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print(f"wrote {len(files)} files to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
