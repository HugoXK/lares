# Service-level objectives (P58, #61)

`lares/policies/slo.json` is the versioned spec: version 1, a 30-day window,
and the `standard` and `enterprise` tiers. An SLI names the Prometheus series
it reads, the objective per tier, and (for a histogram) the latency bound.
Changing an objective is a spec change with a version bump, not a code change.

| SLI | Standard | Enterprise | Source |
| --- | --- | --- | --- |
| `availability` | 99.9% | 99.95% | non-5xx / all responses |
| `ttft_p95` | 95% under 1.5s | 95% under 1.0s | `lares_stream_ttft_seconds` |
| `retrieval_p95` | 95% under 0.5s | 95% under 0.35s | `lares_retrieval_latency_seconds` |
| `extraction_freshness_p95` | 99% under 60s | 99% under 30s | `lares_extraction_lag_seconds` |
| `proactive_delivery` | 98% delivered | 99% delivered | `lares_proactive_delivery_total` |

## PromQL

```promql
# availability (the numerator is the bad side)
1 - sum(rate(lares_request_errors_total{status_class="5xx"}[30d]))
    / sum(rate(lares_requests_total[30d]))

# p95 latency, for the dashboard / burn view
histogram_quantile(0.95, sum by (le) (rate(lares_stream_ttft_seconds_bucket[30d])))
histogram_quantile(0.95, sum by (le) (rate(lares_retrieval_latency_seconds_bucket[30d])))
histogram_quantile(0.95, sum by (le) (rate(lares_extraction_lag_seconds_bucket[30d])))

# proactive delivery (the numerator is the good side)
sum(rate(lares_proactive_delivery_total{result="delivered"}[30d]))
    / sum(rate(lares_proactive_delivery_total[30d]))
```

The report's objective for a histogram is the *fraction of observations at or
below the bound*, which is what the cumulative `_bucket` line gives directly;
the interpolated p95 is printed beside it as the operator's familiar number.

## Commands

```
lares slo report                       # scrape http://127.0.0.1:8787/metrics
lares slo report --metrics-file m.txt  # evaluate a saved exposition
lares slo check --fail-on-burn         # release gate: 1 on burning or no_data
```

`--tier standard|enterprise` selects the objectives. `--window` accepts only
the spec's `30d`; a narrower window would divide by the wrong budget and is
refused. `no_data` means the denominator or the histogram was empty: it renders
as `no_data`, is never counted as good, and fails `check --fail-on-burn` so a
release cannot pass on a blank scrape.

## Burn alerts

The checked-in rules use the same budget arithmetic as `burn_alerts()`:

- fast: 2% of the 30-day budget in one hour (14.4x the budget rate);
- slow: 5% of the budget in six hours (6x), reported only when the one-hour
  rate is below the fast threshold, so a spike pages once.

`ops/prometheus/slo.rules.yml` holds the expressions; `tests/test_slo.py`
asserts the fast/slow split on synthetic rates.
