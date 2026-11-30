#!/usr/bin/env python3
"""Dependency-free load smoke for the Lares HTTP API.

This is a smoke, not a benchmark: it checks that the service survives concurrent
requests and reports latency percentiles. Use a real load generator (k6, Locust,
vegeta) for capacity planning.
"""

from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
from typing import Dict, List, Optional


def percentile(values: List[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
    return ordered[index]


def worker(
    host: str,
    port: int,
    method: str,
    path: str,
    body: Optional[Dict[str, object]],
    headers: Dict[str, str],
    count: int,
    latencies: List[float],
    errors: List[str],
    rate_limited: List[int],
) -> None:
    payload = json.dumps(body) if body is not None else None
    for _ in range(count):
        started = time.perf_counter()
        connection = http.client.HTTPConnection(host, port, timeout=10)
        try:
            connection.request(method, path, body=payload, headers=headers)
            response = connection.getresponse()
            response.read()
            if response.status == 429:
                rate_limited.append(1)
            elif response.status >= 400:
                errors.append(f"HTTP {response.status}")
        except Exception as error:  # pragma: no cover - network dependent
            errors.append(str(error))
        finally:
            connection.close()
            latencies.append((time.perf_counter() - started) * 1000)


def main() -> int:
    parser = argparse.ArgumentParser(description="Lares load smoke")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--path", default="/health")
    parser.add_argument("--method", default="GET")
    parser.add_argument("--body", default=None, help="JSON body for POST/PATCH")
    parser.add_argument("--token", default=None)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()

    body = json.loads(args.body) if args.body else None
    headers = {"Content-Type": "application/json"}
    if args.token:
        headers["Authorization"] = f"Bearer {args.token}"

    per_worker = max(1, args.requests // max(1, args.concurrency))
    latencies: List[float] = []
    errors: List[str] = []
    rate_limited: List[int] = []
    threads = [
        threading.Thread(
            target=worker,
            args=(
                args.host,
                args.port,
                args.method,
                args.path,
                body,
                headers,
                per_worker,
                latencies,
                errors,
                rate_limited,
            ),
        )
        for _ in range(args.concurrency)
    ]

    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = max(0.0001, time.perf_counter() - started)

    total = len(latencies)
    print(
        f"requests: {total}  errors: {len(errors)}  "
        f"rate_limited: {len(rate_limited)}  duration: {elapsed:.2f}s"
    )
    print(f"rps: {total / elapsed:.1f}")
    print(
        "latency ms: "
        f"p50={percentile(latencies, 0.50):.1f} "
        f"p95={percentile(latencies, 0.95):.1f} "
        f"p99={percentile(latencies, 0.99):.1f} "
        f"max={max(latencies) if latencies else 0:.1f}"
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
