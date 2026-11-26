"""
build_day86/module07_monitoring_reliability_slo.py
Part 7: Production Monitoring and Observability
Chapters 15 and 16:
- Chapter 15: Monitoring AI Applications
- Chapter 16: Production Reliability and Service-Level Objectives
"""

def get_cells():
    cells = []

    # Markdown Part 7 Intro & Chapter 15
    cells.append(('markdown', r"""---
# PART 7 — PRODUCTION MONITORING AND OBSERVABILITY

## Chapter 15: Monitoring AI Applications

### 15.1 Monitoring vs. Observability in AI Systems
- **Monitoring**: Tells you *whether* a system is working (e.g., CPU load $<80\%$, HTTP status is $200\text{ OK}$). Monitoring tracks known failure modes with predefined dashboards and alerts.
- **Observability**: Enables you to infer the *internal state* of a system based on its external outputs (telemetry). It answers *why* a novel, unpredicted failure occurred (e.g., *"Why did the Research Agent loop 12 times on query X before timing out?"*).

The Three Pillars of Telemetry:
1. **Structured Logs**: Timestamped JSON records enriched with contextual metadata (`request_id`, `task_id`, `agent_name`, `tool_name`).
2. **Metrics**: Numerically aggregated data points over time (counters, gauges, histograms) for throughput, latencies, and token spend.
3. **Distributed Traces**: Tree of timed causal spans capturing a request's propagation across API gateways, queues, workers, LLMs, and databases.

---

### 15.2 The 12 AI-Specific Operational Metrics
Standard APM tools (e.g., New Relic) only monitor CPU, memory, and generic HTTP status codes. Production AI systems require specialized domain metrics:

1. **Task Completion Rate**: $\frac{\text{Successfully Completed Tasks}}{\text{Total Tasks Submitted}}$ (Target: $>98\%$).
2. **Agent Failure Rate**: Percentage of agent workflows terminating in unhandled exceptions.
3. **Tool-Call Success Rate**: Ratio of tool executions returning valid structured results vs errors.
4. **Token Consumption Velocity**: Total prompt vs completion tokens per minute (TPM).
5. **Cost Per Task**: Direct financial expenditure per completed business task.
6. **Time to First Token (TTFT)** & **Total Latency**: Percentiles ($P_{50}, P_{95}, P_{99}$).
7. **Queue Depth**: Backlog of tasks awaiting worker threads.
8. **Model Fallback Rate**: Percentage of requests failing over from primary to secondary LLM tiers.
9. **Retrieval Groundedness Score**: Evaluation score indicating factual consistency of generated answers with retrieved RAG chunks.
10. **Hallucination / Refusal Indicators**: Rate at which agents produce empty answers or trigger safety filters.
11. **User Feedback Ratio**: Ratio of positive to negative end-user sentiment signals.
12. **Human Approval Gate Rate**: Volume and resolution latency of actions held for operator sign-off.
"""))

    # Chapter 15 Code: Comprehensive Observability Suite Implementation
    cells.append(('code', r'''"""
Chapter 15: AI Observability Suite Implementation
Implements: StructuredLogger, MetricsCollector, TraceManager, AlertManager, and HealthMonitor.
"""
from typing import Dict, List, Any, Optional
import time
import json
import uuid

class StructuredLogger:
    """Emits production-grade JSON logs with correlation context."""
    def __init__(self, service_name: str):
        self.service_name = service_name

    def log(self, level: str, message: str, context: Optional[Dict[str, Any]] = None):
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "service": self.service_name,
            "level": level.upper(),
            "message": message,
            "context": context or {}
        }
        # Emits pure JSON string to stdout
        print(f"[JSON_LOG] {json.dumps(entry)}")

class MetricsCollector:
    """Aggregates operational and AI-specific metrics."""
    def __init__(self):
        self.counters: Dict[str, int] = {}
        self.gauges: Dict[str, float] = {}
        self.latency_histograms: Dict[str, List[float]] = {}

    def inc_counter(self, metric: str, amount: int = 1):
        self.counters[metric] = self.counters.get(metric, 0) + amount

    def set_gauge(self, metric: str, value: float):
        self.gauges[metric] = value

    def observe_latency(self, metric: str, value_ms: float):
        if metric not in self.latency_histograms:
            self.latency_histograms[metric] = []
        self.latency_histograms[metric].append(value_ms)

    def get_summary(self) -> Dict[str, Any]:
        p95_latencies = {}
        for m, vals in self.latency_histograms.items():
            sorted_v = sorted(vals)
            idx = int(0.95 * len(sorted_v))
            p95_latencies[f"{m}_p95"] = round(sorted_v[min(idx, len(sorted_v)-1)], 2)
            
        return {
            "counters": self.counters,
            "gauges": self.gauges,
            "p95_latencies_ms": p95_latencies
        }

class TraceSpan:
    def __init__(self, trace_id: str, span_name: str, parent_id: Optional[str] = None):
        self.trace_id = trace_id
        self.span_id = str(uuid.uuid4())[:8]
        self.parent_id = parent_id
        self.span_name = span_name
        self.start_time = time.time()
        self.end_time = 0.0
        self.tags: Dict[str, Any] = {}

    def end(self, **tags):
        self.end_time = time.time()
        self.tags.update(tags)

class AlertManager:
    """Evaluates metrics against operational thresholds and triggers alerts."""
    def __init__(self, metrics: MetricsCollector):
        self.metrics = metrics
        self.triggered_alerts: List[str] = []

    def evaluate_rules(self):
        # Rule 1: High Model Fallback Rate Alert
        fallbacks = self.metrics.counters.get("model_fallbacks", 0)
        total_tasks = max(1, self.metrics.counters.get("tasks_total", 1))
        if (fallbacks / total_tasks) > 0.30:
            alert = f"CRITICAL: High model fallback rate ({(fallbacks/total_tasks)*100:.1f}%)"
            self.triggered_alerts.append(alert)
            print(f"  [ALERT TRIGGERED] {alert}")

# Observability Suite Demonstration
logger = StructuredLogger("AgentPlatform")
metrics = MetricsCollector()
alert_mgr = AlertManager(metrics)

# Simulate telemetry during a task execution
trace_id = f"trace_{uuid.uuid4().hex[:12]}"
logger.log("INFO", "Task received from API gateway", {"trace_id": trace_id, "user": "alice"})
metrics.inc_counter("tasks_total", 10)

# Simulate Latencies
for lat in [45.2, 52.1, 48.0, 61.5, 95.3, 110.2, 54.0, 49.8, 51.0, 185.0]:
    metrics.observe_latency("agent_execution_latency", lat)

metrics.inc_counter("model_fallbacks", 4)  # 40% fallback rate -> will trigger alert
alert_mgr.evaluate_rules()

print("\n[*] Telemetry Metrics Summary:")
print(json.dumps(metrics.get_summary(), indent=2))
'''))

    # Markdown Chapter 16: Reliability and SLOs
    cells.append(('markdown', r"""---
## Chapter 16: Production Reliability and Service-Level Objectives

### 16.1 SLI, SLO, and SLA Taxonomy
Reliability engineering requires formal quantifiable commitments:

1. **Service-Level Indicator (SLI)**:
   - A carefully defined quantitative measure of some aspect of the level of service provided.
   - *Example*: $\text{SLI}_{\text{availability}} = \frac{\text{Successful Agent Requests (HTTP 200/202)}}{\text{Total Valid Requests}} \times 100\%$
   - *Example*: $\text{SLI}_{\text{latency}} = \text{Percentage of tasks completing within } 5.0\text{ seconds}$.

2. **Service-Level Objective (SLO)**:
   - A target value or range of values for a service level that is measured by an SLI.
   - *Example*: Agent platform availability will be $\ge 99.9\%$ over any rolling 30-day window.

3. **Service-Level Agreement (SLA)**:
   - An explicit or implicit contract between a service provider and its customers that includes consequences (penalties, credits) if the SLO is breached.

```
+----------------------------------------------------------------------------------------------------+
|                                    THE "NINES" OF AVAILABILITY TABLE                               |
|                                                                                                    |
|  Availability Target | Permitted Downtime / Month | Permitted Downtime / Year | Target Service Class   |
|  :------------------ | :------------------------- | :------------------------ | :--------------------- |
|  99.0% ("Two Nines") | 7 hours, 18 minutes        | 3 days, 15 hours          | Internal batch tools   |
|  99.9% ("Three Nines")| 43.8 minutes              | 8.76 hours                | Standard SaaS platforms|
|  99.99% ("Four Nines")| 4.38 minutes              | 52.6 minutes              | Mission-critical infra |
+----------------------------------------------------------------------------------------------------+
```

---

### 16.2 Error Budget Economics
The **Error Budget** is the allowable unreliability:
$$\text{Error Budget} = 1.0 - \text{SLO}$$
For a $99.9\%$ SLO, the error budget is $0.1\%$ ($0.001$).
- If error budget consumption $>100\%$, new feature deployments are frozen; engineering shifts 100% focus to reliability and tech debt remediation.

---

### 16.3 Production Incident Walkthrough: High-P95 Latency Triage
When an incident strikes, SREs follow a structured lifecycle:
1. **Detection**: AlertManager triggers on $P_{95}\text{ latency} > 5000\text{ms}$.
2. **Triage & Containment**: Inspect distributed traces; identify whether the bottleneck is database lock contention, worker starvation, or upstream LLM rate-limiting.
3. **Mitigation**: Switch Model Gateway to secondary fallback provider; shed non-critical background jobs.
4. **Resolution**: Latency returns to baseline ($<250\text{ms}$); error budget burndown halts.
5. **Post-Mortem**: Document Root Cause, MTTD, MTTR, and preventative action items.
"""))

    # Chapter 16 Code: SLO & Incident Response Simulation
    cells.append(('code', r'''"""
Chapter 16: SLO Metrics Calculation and Simulated Incident Response Walkthrough
Calculates: Availability, P95/P99 latency, Error Budget consumption, and MTTR.
"""
from typing import List, Dict, Any
import numpy as np

# 1. Synthetic 30-Day Operational Dataset
rng = np.random.default_rng(42)
total_requests = 100_000
# Simulate 99.92% success rate
failed_requests = int(total_requests * 0.0008)  # 80 failures
successful_requests = total_requests - failed_requests

# Latency distribution (log-normal in milliseconds)
latencies_ms = rng.lognormal(mean=4.2, sigma=0.6, size=total_requests)

# 2. SLI & SLO Calculations
sli_availability = (successful_requests / total_requests) * 100.0
slo_target = 99.90
error_budget_total = total_requests * (1.0 - (slo_target / 100.0))  # 100 allowed failures
error_budget_consumed = (failed_requests / error_budget_total) * 100.0

p50 = np.percentile(latencies_ms, 50)
p95 = np.percentile(latencies_ms, 95)
p99 = np.percentile(latencies_ms, 99)

print(f"{'='*70}")
print(f"ENTERPRISE SERVICE-LEVEL OBJECTIVES (SLO) REPORT")
print(f"{'='*70}")
print(f"Total Invocations:         {total_requests:,}")
print(f"Measured Availability SLI: {sli_availability:.3f}% (Target SLO: {slo_target}%)")
print(f"SLO Status:                {'COMPLIANT [PASS]' if sli_availability >= slo_target else 'BREACHED [FAIL]'}")
print(f"Error Budget Allowed:      {error_budget_total:.0f} failures")
print(f"Actual Failures:           {failed_requests} failures")
print(f"Error Budget Consumed:     {error_budget_consumed:.1f}%")
print(f"Latency P50:               {p50:.1f}ms")
print(f"Latency P95:               {p95:.1f}ms")
print(f"Latency P99:               {p99:.1f}ms")

# 3. Simulated Production Outage & MTTR Calculation
outage_start = 100.0  # seconds relative
detection_time = 145.0  # MTTD = 45s
mitigation_time = 380.0 # MTTR = 280s

mttd = detection_time - outage_start
mttr = mitigation_time - outage_start

print(f"\nINCIDENT POST-MORTEM METRICS (Simulated Provider Outage):")
print(f"  - Mean Time to Detect (MTTD): {mttd:.1f} seconds")
print(f"  - Mean Time to Recover (MTTR): {mttr:.1f} seconds")
print(f"  - Action Taken: Automatic failover to secondary model tier restored SLO.")

# Generate Observability & SLO Visualizations
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Latency Distribution with Percentiles
ax1.hist(latencies_ms, bins=60, color='#17a2b8', alpha=0.75, density=True, edgecolor='black', linewidth=0.5)
ax1.axvline(p50, color='#28a745', linestyle='--', linewidth=2, label=f'P50: {p50:.1f}ms')
ax1.axvline(p95, color='#ffc107', linestyle='--', linewidth=2, label=f'P95: {p95:.1f}ms')
ax1.axvline(p99, color='#dc3545', linestyle='--', linewidth=2, label=f'P99: {p99:.1f}ms')
ax1.set_xlabel('End-to-End Latency (ms)')
ax1.set_ylabel('Probability Density')
ax1.set_title('Production Latency Profile (100k Invocations)')
ax1.set_xlim(0, 300)
ax1.legend()
ax1.grid(True, linestyle=':', alpha=0.6)

# Plot 2: 30-Day Error Budget Burndown
days = np.arange(1, 31)
# Simulated cumulative failures over 30 days
cumulative_failures = np.sort(rng.choice(failed_requests, size=30))
budget_remaining = [max(0, error_budget_total - f) for f in cumulative_failures]

ax2.plot(days, budget_remaining, marker='o', color='#007bff', linewidth=2, label='Remaining Error Budget')
ax2.axhline(0, color='#dc3545', linestyle='-', linewidth=2, label='Exhaustion Ceiling (0 Budget)')
ax2.axhline(error_budget_total * 0.20, color='#fd7e14', linestyle=':', label='Warning Boundary (20% Left)')
ax2.set_xlabel('Day of Month (Rolling 30-Day Window)')
ax2.set_ylabel('Allowed Failures Remaining')
ax2.set_title(f'Error Budget Burndown: {error_budget_consumed:.1f}% Consumed')
ax2.legend()
ax2.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()
'''))

    return cells
