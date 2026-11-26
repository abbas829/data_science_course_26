"""
build_day89/module06_process_mining_roi.py
PART 10 — Process Mining and Business Intelligence
PART 11 — Business Automation Metrics and ROI Calculator
"""

def get_cells():
    cells = []

    # PART 10 Markdown
    cells.append(('markdown', r"""---
# PART 10 — Process Mining and Business Intelligence

### 10.1 What Is Process Mining?
**Process mining** reconstructs, visualises, and analyses *actual* business processes from event logs (ERP, CRM, ticketing systems) rather than relying on documented procedures.

| Technique | Purpose |
| :--- | :--- |
| **Process Discovery** | Reconstruct the actual process model from event data |
| **Conformance Checking** | Compare actual execution against the intended model |
| **Performance Analysis** | Identify bottlenecks, waiting times, rework loops |
| **Variant Analysis** | Group cases by distinct execution paths |
| **Root-Cause Analysis** | Correlate slow/failing cases with contextual attributes |

### 10.2 Synthetic Event Log
We generate a realistic event log for an invoice processing workflow and derive key metrics.
"""))

    # PART 10 Code Cell
    cells.append(('code', r'''"""
Part 10 Implementation: Process Mining on Synthetic Event Log
Generates 200 cases across 6 steps, computes cycle times, variant distribution,
bottleneck analysis, and produces 10 Matplotlib charts.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

rng_pm = np.random.default_rng(42)

STEPS = ["Receive", "Classify", "Extract", "Validate", "Approve", "Post"]
NUM_CASES = 200

# Generate event log
events = []
for case_id in range(NUM_CASES):
    ts = rng_pm.integers(0, 100)  # start offset
    variant_type = rng_pm.choice(["normal", "rework", "fast"], p=[0.6, 0.25, 0.15])
    for i, step in enumerate(STEPS):
        # Add step-specific delays
        if variant_type == "fast":
            delay = rng_pm.integers(1, 3)
        elif variant_type == "rework" and step == "Validate":
            delay = rng_pm.integers(8, 20)  # bottleneck
        else:
            delay = rng_pm.integers(2, 8)
        ts += delay
        events.append({
            "case_id": f"CASE-{case_id:04d}",
            "step": step,
            "step_order": i,
            "timestamp": ts,
            "variant": variant_type,
            "department": rng_pm.choice(["Finance", "Operations", "AP"]),
        })

event_log = pd.DataFrame(events)
print(f"Event log: {len(event_log)} events across {NUM_CASES} cases")
print(event_log.head(12).to_string(index=False))

# --- Analysis 1: Step Duration Distribution ---
step_durations = event_log.groupby(["case_id", "step"])["timestamp"].max().unstack()
for col in STEPS[1:]:
    prev = STEPS[STEPS.index(col) - 1]
    step_durations[f"{col}_duration"] = step_durations[col] - step_durations[prev]
dur_cols = [c for c in step_durations.columns if c.endswith("_duration")]
dur_stats = step_durations[dur_cols].describe().round(2)
print("\nStep Duration Statistics:")
print(dur_stats.to_string())

# --- Analysis 2: Total Cycle Time ---
cycle = event_log.groupby("case_id")["timestamp"].agg(["min", "max"])
cycle["cycle_time"] = cycle["max"] - cycle["min"]
print(f"\nMean Cycle Time: {cycle['cycle_time'].mean():.1f} | Median: {cycle['cycle_time'].median():.1f}")

# --- Analysis 3: Variant Distribution ---
variant_counts = event_log.groupby("case_id")["variant"].first().value_counts()
print(f"\nVariant Distribution:\n{variant_counts.to_string()}")

# --- 10 Matplotlib Charts ---
fig, axes = plt.subplots(2, 5, figsize=(20, 7))
fig.suptitle("Process Mining Dashboard — Invoice Processing", fontsize=14, fontweight="bold")

# Chart 1: Cycle time histogram
axes[0, 0].hist(cycle["cycle_time"], bins=20, color="steelblue", edgecolor="white")
axes[0, 0].set_title("1. Cycle Time Distribution")
axes[0, 0].set_xlabel("Time Units")

# Chart 2: Variant pie chart
axes[0, 1].pie(variant_counts, labels=variant_counts.index, autopct="%1.0f%%", colors=["#4CAF50", "#FF9800", "#2196F3"])
axes[0, 1].set_title("2. Process Variants")

# Chart 3: Step duration boxplot
dur_data = [step_durations[c].dropna() for c in dur_cols]
axes[0, 2].boxplot(dur_data, labels=[c.replace("_duration", "") for c in dur_cols], vert=True)
axes[0, 2].set_title("3. Step Duration Boxplots")
axes[0, 2].tick_params(axis="x", rotation=45)

# Chart 4: Mean duration bar chart
mean_durs = step_durations[dur_cols].mean()
axes[0, 3].barh(mean_durs.index.str.replace("_duration", ""), mean_durs.values, color="coral")
axes[0, 3].set_title("4. Mean Step Duration")

# Chart 5: Cases per department
dept_counts = event_log.groupby("department")["case_id"].nunique()
axes[0, 4].bar(dept_counts.index, dept_counts.values, color=["#9C27B0", "#00BCD4", "#FFC107"])
axes[0, 4].set_title("5. Cases by Department")

# Chart 6: Cumulative throughput
sorted_end = cycle["max"].sort_values()
axes[1, 0].plot(range(len(sorted_end)), sorted_end.values, color="green")
axes[1, 0].set_title("6. Cumulative Throughput")
axes[1, 0].set_xlabel("Case #")
axes[1, 0].set_ylabel("End Timestamp")

# Chart 7: Bottleneck heatmap-like bar
bottleneck = step_durations[dur_cols].mean().sort_values(ascending=False)
colors_bn = ["#f44336" if v > bottleneck.median() else "#8BC34A" for v in bottleneck.values]
axes[1, 1].barh(bottleneck.index.str.replace("_duration", ""), bottleneck.values, color=colors_bn)
axes[1, 1].set_title("7. Bottleneck Analysis")

# Chart 8: Rework vs normal cycle time
for vt in ["normal", "rework", "fast"]:
    mask = event_log.groupby("case_id")["variant"].first() == vt
    subset = cycle.loc[mask, "cycle_time"]
    axes[1, 2].hist(subset, bins=15, alpha=0.6, label=vt)
axes[1, 2].set_title("8. Cycle Time by Variant")
axes[1, 2].legend(fontsize=7)

# Chart 9: Step completion funnel
funnel = event_log.groupby("step")["case_id"].nunique().reindex(STEPS)
axes[1, 3].barh(STEPS, funnel.values, color="teal")
axes[1, 3].set_title("9. Step Funnel")

# Chart 10: Time-series event density
axes[1, 4].hist(event_log["timestamp"], bins=30, color="slategray", edgecolor="white")
axes[1, 4].set_title("10. Event Density Over Time")
axes[1, 4].set_xlabel("Timestamp")

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()
print("✅ 10 process mining charts rendered.")
'''))

    # PART 11 Markdown
    cells.append(('markdown', r"""---
# PART 11 — Business Automation Metrics and ROI Calculator

### 11.1 Key Metrics for Automation Programs
| Metric | Formula | Interpretation |
| :--- | :--- | :--- |
| **ROI (%)** | (Annual Savings − Annual Cost) / Annual Cost × 100 | >100% = payback in <1 year |
| **TCO** | Software + Integration + Maintenance + Training + Ops | Total cost over lifecycle |
| **Payback Period** | Total Investment / Monthly Savings | Months to break even |
| **Error Rate Reduction** | (Manual Errors − Automated Errors) / Manual Errors × 100 | Quality improvement |
| **Throughput Gain** | Automated Volume / Manual Volume | Capacity multiplier |
| **SLA Compliance** | Cases within SLA / Total Cases × 100 | Service quality |
| **Cost per Transaction** | Total Cost / Transactions Processed | Unit economics |
"""))

    # PART 11 Code Cell
    cells.append(('code', r'''"""
Part 11 Implementation: Business Automation ROI Calculator
Implements AutomationROICalculator with detailed financial analysis and
visualisation of cost/benefit breakdown.
"""
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class AutomationScenario:
    name: str
    # Manual baseline
    manual_fte_count: float
    manual_fte_annual_cost: float
    manual_error_rate_pct: float
    manual_throughput_per_month: int
    manual_avg_cycle_hours: float
    # Automation
    software_annual_cost: float
    integration_one_time: float
    training_one_time: float
    maintenance_annual_pct: float = 15.0  # % of software cost
    automation_error_rate_pct: float = 1.0
    automation_throughput_per_month: int = 0
    automation_avg_cycle_hours: float = 0.0
    fte_reduction: float = 0.0  # FTEs freed

class AutomationROICalculator:
    """Computes ROI, TCO, payback, and generates comparison charts."""

    def __init__(self, scenario: AutomationScenario, horizon_years: int = 3):
        self.s = scenario
        self.horizon = horizon_years

    def compute(self) -> Dict[str, Any]:
        s = self.s
        # Costs
        annual_software = s.software_annual_cost
        annual_maintenance = annual_software * s.maintenance_annual_pct / 100
        annual_ops = annual_software * 0.05  # 5% ops overhead
        annual_total_cost = annual_software + annual_maintenance + annual_ops
        one_time = s.integration_one_time + s.training_one_time
        tco = one_time + annual_total_cost * self.horizon

        # Savings
        fte_savings = s.fte_reduction * s.manual_fte_annual_cost
        error_savings = (s.manual_error_rate_pct - s.automation_error_rate_pct) / 100 * s.manual_throughput_per_month * 12 * 50  # $50/error
        annual_savings = fte_savings + error_savings

        # ROI & Payback
        roi_pct = (annual_savings - annual_total_cost) / annual_total_cost * 100 if annual_total_cost > 0 else 0
        monthly_savings = annual_savings / 12
        payback_months = one_time / monthly_savings if monthly_savings > 0 else float("inf")

        # Throughput gain
        throughput_gain = s.automation_throughput_per_month / s.manual_throughput_per_month if s.manual_throughput_per_month > 0 else 0
        cycle_reduction_pct = (s.manual_avg_cycle_hours - s.automation_avg_cycle_hours) / s.manual_avg_cycle_hours * 100 if s.manual_avg_cycle_hours > 0 else 0

        return {
            "scenario": s.name,
            "annual_savings_usd": round(annual_savings, 2),
            "annual_cost_usd": round(annual_total_cost, 2),
            "roi_pct": round(roi_pct, 1),
            "tco_usd": round(tco, 2),
            "payback_months": round(payback_months, 1),
            "error_reduction_pct": round(s.manual_error_rate_pct - s.automation_error_rate_pct, 1),
            "throughput_gain_x": round(throughput_gain, 2),
            "cycle_reduction_pct": round(cycle_reduction_pct, 1),
        }

    def plot_summary(self, metrics: Dict[str, Any]):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.suptitle(f"ROI Dashboard: {metrics['scenario']}", fontweight="bold")

        # Chart 1: Cost vs Savings
        cats = ["Annual Cost", "Annual Savings"]
        vals = [metrics["annual_cost_usd"], metrics["annual_savings_usd"]]
        colors = ["#f44336", "#4CAF50"]
        axes[0].bar(cats, vals, color=colors)
        axes[0].set_title(f"Cost vs Savings | ROI={metrics['roi_pct']}%")
        axes[0].set_ylabel("USD")

        # Chart 2: Before/After comparison
        labels = ["Error Rate %", "Cycle Time (h)"]
        before = [self.s.manual_error_rate_pct, self.s.manual_avg_cycle_hours]
        after = [self.s.automation_error_rate_pct, self.s.automation_avg_cycle_hours]
        x = np.arange(len(labels))
        axes[1].bar(x - 0.15, before, 0.3, label="Manual", color="#FF9800")
        axes[1].bar(x + 0.15, after, 0.3, label="Automated", color="#2196F3")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels)
        axes[1].set_title("Before vs After")
        axes[1].legend()

        # Chart 3: Cumulative ROI over time
        months = np.arange(1, self.horizon * 12 + 1)
        cum_savings = months * (metrics["annual_savings_usd"] / 12)
        cum_cost = (self.s.integration_one_time + self.s.training_one_time) + months * (metrics["annual_cost_usd"] / 12)
        axes[2].plot(months, cum_savings, label="Cumulative Savings", color="green")
        axes[2].plot(months, cum_cost, label="Cumulative Cost", color="red", linestyle="--")
        axes[2].axvline(x=metrics["payback_months"], color="gray", linestyle=":", label=f"Payback: {metrics['payback_months']}mo")
        axes[2].set_title("Cumulative ROI Timeline")
        axes[2].set_xlabel("Months")
        axes[2].set_ylabel("USD")
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.show()

# --- Demo: Invoice Processing Automation ---
scenario = AutomationScenario(
    name="Invoice Processing Automation",
    manual_fte_count=3.0,
    manual_fte_annual_cost=65000.0,
    manual_error_rate_pct=8.5,
    manual_throughput_per_month=400,
    manual_avg_cycle_hours=4.2,
    software_annual_cost=18000.0,
    integration_one_time=12000.0,
    training_one_time=5000.0,
    automation_error_rate_pct=1.2,
    automation_throughput_per_month=1200,
    automation_avg_cycle_hours=0.3,
    fte_reduction=2.0,
)

calc = AutomationROICalculator(scenario, horizon_years=3)
metrics = calc.compute()
print("Automation ROI Analysis:")
for k, v in metrics.items():
    print(f"  {k}: {v}")

calc.plot_summary(metrics)
print("\n✅ ROI analysis complete with 3 charts.")
'''))

    return cells
