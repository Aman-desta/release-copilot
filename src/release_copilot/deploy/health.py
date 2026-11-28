"""Is production healthy after the swap? The baseline before it, and one check after it (A8).

The numbers come from Azure Monitor (``Requests``, ``Http5xx``, ``HttpResponseTime`` in one-minute buckets). App
Service reports the *mean* response time, not a p95: the SLO compares means (a limitation in the design doc; a
p95 needs Application Insights). A check only uses buckets that end after the swap, so the pre-swap release's
minutes don't dilute the new one's.

**Unknown is not healthy.** Too little traffic, or a metric that didn't come back, is an ``unknown`` verdict, not a
pass. But **a breach beats an unknown**: 12% errors is reason enough to roll back even if the latency is missing.
"""

from collections.abc import Mapping
from datetime import datetime

from release_copilot.deploy.model import HealthBaseline, HealthCheck, interval_of
from release_copilot.integrations.models import MetricSeries
from release_copilot.risk.policy import HealthSLO


def baseline_from(series: Mapping[str, MetricSeries], at: datetime) -> HealthBaseline:
    """Production's health over the baseline window (every bucket returned), before anything changes."""
    requests = sum(series["Requests"].values) if "Requests" in series else 0.0
    errors = series.get("Http5xx")
    latency = series["HttpResponseTime"].values if "HttpResponseTime" in series else []
    return HealthBaseline(
        measured_at=at,
        requests=requests,
        error_rate=sum(errors.values) / requests if errors is not None and requests > 0 else None,
        response_time=sum(latency) / len(latency) if latency else None,
    )


# ------------------------------------------------------------------------------------------- YOUR PART


def assess_health(
    series: Mapping[str, MetricSeries], baseline: HealthBaseline | None, since: datetime, slo: HealthSLO, at: datetime
) -> HealthCheck:
    """One health check of production after the swap . The contract is in tests/test_deploy.py.

    ``series`` is what ``azure.metrics(METRICS, slot="production", interval="PT1M")`` returned, keyed by metric
    name; ``since`` is when the swap finished; ``at`` is now (the check's timestamp).

    1. **Only what happened after the swap**: use a point only if its bucket *ends* after ``since``
       (``point.timestamp + interval_of(s.interval) > since``). A bucket that started before the swap and ends after
       it has post-swap traffic in it: it counts.
    2. **requests** = the sum of those ``Requests`` values (``0`` if the metric is missing). ``None`` values (no
       data in that minute) are skipped everywhere, never counted as 0.
    3. **Error rate** = sum of ``Http5xx`` / requests. It is *unknown* (a reason, ``error_rate=None``) when
       ``Http5xx`` or ``Requests`` is missing, or when requests < ``slo.min_requests`` (too little traffic to tell).
       Above ``slo.max_error_rate`` -> a breach reason.
    4. **Response time** = the mean of the ``HttpResponseTime`` values. Unknown (a reason, ``None``) when there are
       none. Above ``slo.max_response_time_seconds`` -> a breach reason; and, when ``baseline.response_time`` is
       known, above ``baseline.response_time * slo.max_response_time_ratio`` -> a breach reason. A missing baseline
       only drops the relative limit, never the ceiling.
    5. **Verdict**: any breach -> ``breached``; otherwise anything unknown -> ``unknown``; otherwise ``healthy``
       (and no reasons). ``reasons`` lists every breach and every unknown, breaches first; a breach reason names its
       metric (``Http5xx``, ``HttpResponseTime``), its value and its limit.
    """
    def post_swap_values(name: str) -> list[float] | None:
        metric = series.get(name)
        if metric is None:
            return None
        interval = interval_of(metric.interval)
        return [
            point.value
            for point in metric.points
            if point.timestamp + interval > since and point.value is not None
        ]

    request_values = post_swap_values("Requests")
    error_values = post_swap_values("Http5xx")
    latency_values = post_swap_values("HttpResponseTime")

    requests = sum(request_values or [])
    error_rate: float | None = None
    response_time: float | None = None
    breaches: list[str] = []
    unknowns: list[str] = []

    if request_values is None:
        unknowns.append("Http5xx error rate is unknown: Requests metric is missing")
    elif not error_values:
        unknowns.append("Http5xx error rate is unknown: Http5xx metric has no post swap data")
    elif requests < slo.min_requests:
        unknowns.append(
            f"Http5xx error rate is unknown: {requests:g} requests "
            f"is below the minimum {slo.min_requests}"
        )
    else:
        error_rate = sum(error_values) / requests
        if error_rate > slo.max_error_rate:
            breaches.append(
                f"Http5xx error rate {error_rate:.2%} is above the limit {slo.max_error_rate:.2%}"
            )

    if latency_values:
        response_time = sum(latency_values) / len(latency_values)
        if response_time > slo.max_response_time_seconds:
            breaches.append(
                f"HttpResponseTime {response_time:g}s is above the limit {slo.max_response_time_seconds:g}s"
            )
        if baseline is not None and baseline.response_time is not None and response_time > baseline.response_time * slo.max_response_time_ratio:
            limit = baseline.response_time * slo.max_response_time_ratio
            breaches.append(
                f"HttpResponseTime {response_time:.3f}s exceeds "
                f"baseline relative limit {limit:.3f}s "
                f"({slo.max_response_time_ratio:g}x baseline)"
            )
    else:
        unknowns.append("HttpResponseTime is unknown: HttpResponseTime metric has no post swap data")

    reasons = (*breaches, *unknowns)
    verdict = "breached" if breaches else "unknown" if unknowns else "healthy"

    return HealthCheck(
        at=at,
        verdict=verdict,
        requests=requests,
        response_time=response_time,
        reasons=reasons,
        error_rate=error_rate,
    )