"""
build_day87/module04_ai_economics_pricing.py
Part 4: AI Resource Management and Product Economics
Chapters 11, 12, and 13:
- Chapter 11: AI Model Usage and Cost Management
- Chapter 12: SaaS Unit Economics and Financial Metrics
- Chapter 13: Pricing Strategy for AI SaaS Products
"""

def get_cells():
    cells = []

    # Chapter 11 Markdown
    cells.append(('markdown', r"""---
# PART 4 — AI RESOURCE MANAGEMENT AND PRODUCT ECONOMICS

## Chapter 11: AI Model Usage and Cost Management

### 11.1 Why AI SaaS Products Require Strict Cost Controls
Unlike deterministic CRUD software, every generative AI call incurs variable **Cost of Goods Sold (COGS)**:
- **Token-Based Billing**: Input (prompt + retrieved RAG context) and Output (generated completion) tokens are billed per million tokens; output tokens typically cost 3x–5x more than input tokens.
- **Model Routing**: Routing simple classification or formatting tasks to a fast/small model (`mini` tier) instead of a frontier reasoning model (`flagship` tier) cuts inference COGS by 80%–95%.
- **Hidden Infrastructure Costs**: Embeddings, vector storage, object storage, background worker CPU, API egress overhead, and retry loops all add to unit cost.
- **Optimization Levers**: Prompt compression, RAG top-$k$ pruning, semantic response caching, `max_tokens` caps, and per-tier model restrictions.
"""))

    # Chapter 11 Code Cell: TokenUsageTracker, ModelCostCalculator, ModelRouter, CostBudgetManager
    cells.append(('code', r'''"""
Chapter 11 Implementation: AI Model Cost Engineering & Budget Protection
Implements TokenUsageTracker, ModelCostCalculator, ModelRouter, and CostBudgetManager
using hypothetical model pricing. Prevents free-plan abuse.
"""
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
import pandas as pd

# Hypothetical educational model pricing (USD per 1M tokens)
HYPOTHETICAL_MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "edu-mini-1": {"input_per_1m": 0.15, "output_per_1m": 0.60},
    "edu-balanced-2": {"input_per_1m": 1.25, "output_per_1m": 5.00},
    "edu-flagship-3": {"input_per_1m": 5.00, "output_per_1m": 15.00},
}

class ModelCostCalculator:
    def __init__(self, pricing_table: Dict[str, Dict[str, float]] = HYPOTHETICAL_MODEL_PRICING):
        self.pricing = pricing_table

    def compute_request_cost(self, model: str, input_tokens: int, output_tokens: int, embedding_tokens: int = 0, storage_mb: float = 0.0) -> float:
        rates = self.pricing[model]
        llm_cost = (input_tokens / 1_000_000) * rates["input_per_1m"] + (output_tokens / 1_000_000) * rates["output_per_1m"]
        embed_cost = (embedding_tokens / 1_000_000) * 0.05
        infra_overhead = 0.0001 + (storage_mb * 0.00002)
        return round(llm_cost + embed_cost + infra_overhead, 6)

class ModelRouter:
    PLAN_ALLOWED_MODELS = {
        "Free": ["edu-mini-1"],
        "Starter": ["edu-mini-1", "edu-balanced-2"],
        "Professional": ["edu-mini-1", "edu-balanced-2", "edu-flagship-3"],
        "Enterprise": ["edu-mini-1", "edu-balanced-2", "edu-flagship-3"],
    }

    def route(self, plan_name: str, task_complexity: str) -> str:
        allowed = self.PLAN_ALLOWED_MODELS[plan_name]
        if task_complexity == "high" and "edu-flagship-3" in allowed:
            return "edu-flagship-3"
        if task_complexity in ("medium", "high") and "edu-balanced-2" in allowed:
            return "edu-balanced-2"
        return "edu-mini-1"

class CostBudgetManager:
    PLAN_MONTHLY_COST_CAP_USD = {
        "Free": 0.50,
        "Starter": 12.00,
        "Professional": 45.00,
        "Enterprise": 200.00,
    }

    def __init__(self):
        self.tenant_spend: Dict[str, float] = {}

    def can_spend(self, tenant_id: str, plan_name: str, estimated_cost: float) -> Tuple[bool, str]:
        cap = self.PLAN_MONTHLY_COST_CAP_USD[plan_name]
        used = self.tenant_spend.get(tenant_id, 0.0)
        if used + estimated_cost > cap:
            return False, f"BUDGET BLOCKED: Tenant {tenant_id} ({plan_name}) spend ${used:.4f} + ${estimated_cost:.4f} exceeds ${cap:.2f} safety cap."
        return True, "OK"

    def record_spend(self, tenant_id: str, actual_cost: float):
        self.tenant_spend[tenant_id] = round(self.tenant_spend.get(tenant_id, 0.0) + actual_cost, 6)

class TokenUsageTracker:
    def __init__(self, cost_calc: ModelCostCalculator, router: ModelRouter, budget_mgr: CostBudgetManager):
        self.cost_calc = cost_calc
        self.router = router
        self.budget_mgr = budget_mgr
        self.records: List[Dict[str, Any]] = []

    def process_ai_call(self, tenant_id: str, user_id: str, plan_name: str, month: str, complexity: str, in_tok: int, out_tok: int) -> Dict[str, Any]:
        model = self.router.route(plan_name, complexity)
        est_cost = self.cost_calc.compute_request_cost(model, in_tok, out_tok)
        allowed, reason = self.budget_mgr.can_spend(tenant_id, plan_name, est_cost)
        if not allowed:
            return {"status": "blocked", "reason": reason, "model": model, "cost_usd": 0.0}
        self.budget_mgr.record_spend(tenant_id, est_cost)
        rec = {
            "month": month, "tenant_id": tenant_id, "user_id": user_id, "plan": plan_name,
            "model": model, "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": est_cost
        }
        self.records.append(rec)
        return {"status": "completed", **rec}

cost_calc = ModelCostCalculator()
router = ModelRouter()
budget_mgr = CostBudgetManager()
tok_tracker = TokenUsageTracker(cost_calc, router, budget_mgr)

# Simulate requests across plans
for i in range(6):
    tok_tracker.process_ai_call("ten_free_01", "u_free", "Free", "2026-11", "high", 2000, 1000)
tok_tracker.process_ai_call("ten_starter_01", "u_start", "Starter", "2026-11", "medium", 4000, 1500)
tok_tracker.process_ai_call("ten_pro_01", "u_pro_1", "Professional", "2026-11", "high", 12000, 4000)
tok_tracker.process_ai_call("ten_pro_01", "u_pro_2", "Professional", "2026-11", "low", 800, 300)

# Attempt massive free-plan spike to trigger budget protection (exceeds $0.50 cap)
spike_res = tok_tracker.process_ai_call("ten_free_01", "u_free", "Free", "2026-11", "high", 1_500_000, 750_000)
assert spike_res["status"] == "blocked", "Expected Free-plan budget cap to block spike!"
print("Free-Plan Cost Spike Defense:", spike_res)

cost_df = pd.DataFrame(tok_tracker.records)
print("\nCost Attribution by Tenant & Plan:")
print(cost_df.groupby(["tenant_id", "plan", "model"])[["input_tokens", "output_tokens", "cost_usd"]].sum().reset_index().to_string(index=False))
'''))

    # Chapter 12 Markdown
    cells.append(('markdown', r"""---
## Chapter 12: SaaS Unit Economics and Financial Metrics

### 12.1 Core Metrics, Formulas, Meaning, and Limitations
1. **MRR (Monthly Recurring Revenue)**: Normalized monthly subscription revenue (annual plans divided by 12). *Limitation*: Excludes one-time setup fees and ignores churn velocity if viewed alone.
2. **ARR (Annual Recurring Revenue)**: $\text{MRR} \times 12$. *Limitation*: Assumes current MRR persists for 12 months without churn.
3. **ARPU (Average Revenue Per User / Tenant)**: $\text{MRR} / \text{Active Paying Customers}$. *Limitation*: Averages mask bimodal distributions (many small Starter accounts + 2 Enterprise accounts).
4. **Churn Rate**: $\frac{\text{Customers Lost in Period}}{\text{Customers at Start of Period}}$. *Limitation*: Logo churn treats a \$29 loss the same as a \$399 loss—track Revenue Churn too.
5. **Retention Rate**: $1 - \text{Churn Rate}$.
6. **Gross Margin**: $\frac{\text{Revenue} - \text{COGS (AI tokens + hosting + support)}}{\text{Revenue}}$. *Limitation*: Traditional SaaS achieves 75%–85%; AI SaaS often starts at 55%–75% due to inference COGS.
7. **Contribution Margin**: Revenue minus all variable costs (AI COGS + payment fees + variable support).
8. **CAC (Customer Acquisition Cost)**: $\frac{\text{Sales \& Marketing Spend}}{\text{New Paying Customers Acquired}}$. *Limitation*: Blended CAC hides channel decay between organic SEO and paid ads.
9. **LTV (Customer Lifetime Value)**: $\frac{\text{ARPU} \times \text{Gross Margin \%}}{\text{Monthly Logo Churn Rate}}$. *Limitation*: Extremely sensitive when churn is near zero or cohort history is short.
10. **CAC Payback Period**: $\frac{\text{CAC}}{\text{ARPU} \times \text{Gross Margin \%}}$ (in months). Healthy B2B SaaS targets < 12 months.
11. **Expansion Revenue & Net Revenue Retention (NRR)**:
    $$\text{NRR} = \frac{\text{Starting MRR} + \text{Expansion MRR} - \text{Churned \& Contracted MRR}}{\text{Starting MRR}}$$
    NRR > 100% means existing customers grow faster than churn!
"""))

    # Chapter 12 Code Cell: Metric Functions + 6 Matplotlib Charts (One per figure, no explicit colors/styles)
    cells.append(('code', r'''"""
Chapter 12 Implementation: SaaS Unit Economics Functions & 6 Diagnostic Charts
Uses synthetic 12-month SaaS cohort data. Each chart uses a separate figure with default styling.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def calc_mrr(active_subs: pd.DataFrame) -> float:
    return float(active_subs["monthly_price_usd"].sum())

def calc_arr(mrr: float) -> float:
    return mrr * 12.0

def calc_arpu(mrr: float, paying_customers: int) -> float:
    return mrr / max(1, paying_customers)

def calc_churn_rate(lost_customers: int, start_customers: int) -> float:
    return lost_customers / max(1, start_customers)

def calc_retention_rate(churn_rate: float) -> float:
    return 1.0 - churn_rate

def calc_gross_margin(revenue: float, cogs: float) -> float:
    return (revenue - cogs) / max(1e-9, revenue)

def calc_contribution_margin(revenue: float, variable_costs: float) -> float:
    return (revenue - variable_costs) / max(1e-9, revenue)

def calc_cac(marketing_sales_spend: float, new_customers: int) -> float:
    return marketing_sales_spend / max(1, new_customers)

def calc_ltv(arpu: float, gross_margin: float, monthly_churn_rate: float) -> float:
    return (arpu * gross_margin) / max(0.005, monthly_churn_rate)

def calc_payback_months(cac: float, arpu: float, gross_margin: float) -> float:
    return cac / max(1e-9, (arpu * gross_margin))

def calc_nrr(start_mrr: float, expansion_mrr: float, churned_mrr: float) -> float:
    return (start_mrr + expansion_mrr - churned_mrr) / max(1e-9, start_mrr)

# Generate deterministic 12-month synthetic SaaS growth dataset
econ_rng = np.random.default_rng(42)
months = [f"2026-{m:02d}" for m in range(1, 13)]
rows = []
cust_starter, cust_pro, cust_ent = 18, 6, 1
for idx, m in enumerate(months):
    start_cust = cust_starter + cust_pro + cust_ent
    start_mrr = cust_starter * 29 + cust_pro * 99 + cust_ent * 399

    new_s = int(6 + idx * 1.5 + econ_rng.integers(0, 3))
    new_p = int(2 + idx * 0.8 + econ_rng.integers(0, 2))
    new_e = 1 if idx % 3 == 2 else 0

    churn_s = max(1, int(cust_starter * 0.055))
    churn_p = max(0, int(cust_pro * 0.03))
    lost_cust = churn_s + churn_p

    # Upgrades from starter -> pro create expansion revenue
    upgrades = max(0, int(cust_starter * 0.04))
    expansion_mrr = upgrades * (99 - 29)
    churned_mrr = churn_s * 29 + churn_p * 99

    cust_starter = cust_starter + new_s - churn_s - upgrades
    cust_pro = cust_pro + new_p - churn_p + upgrades
    cust_ent = cust_ent + new_e

    rev_starter = cust_starter * 29.0
    rev_pro = cust_pro * 99.0
    rev_ent = cust_ent * 399.0
    mrr = rev_starter + rev_pro + rev_ent
    total_cust = cust_starter + cust_pro + cust_ent

    # AI inference + infra COGS declines slightly per unit over time due to caching/routing
    cogs_ratio = max(0.22, 0.34 - idx * 0.008)
    cogs = round(mrr * cogs_ratio, 2)
    payment_fees = round(mrr * 0.029 + total_cust * 0.30, 2)
    sm_spend = 1600.0 + idx * 180.0
    new_total = new_s + new_p + new_e

    churn_r = calc_churn_rate(lost_cust, start_cust)
    gm = calc_gross_margin(mrr, cogs)
    arpu = calc_arpu(mrr, total_cust)
    cac = calc_cac(sm_spend, new_total)

    rows.append({
        "Month": m, "Customers": total_cust, "Starter_Rev": rev_starter, "Pro_Rev": rev_pro, "Ent_Rev": rev_ent,
        "MRR": mrr, "ARR": calc_arr(mrr), "ARPU": round(arpu, 2),
        "Churn_Pct": round(churn_r * 100, 2), "Retention_Pct": round(calc_retention_rate(churn_r) * 100, 2),
        "Gross_Margin_Pct": round(gm * 100, 2), "Contrib_Margin_Pct": round(calc_contribution_margin(mrr, cogs + payment_fees) * 100, 2),
        "CAC": round(cac, 2), "LTV": round(calc_ltv(arpu, gm, churn_r), 2),
        "Payback_Months": round(calc_payback_months(cac, arpu, gm), 2),
        "NRR_Pct": round(calc_nrr(start_mrr, expansion_mrr, churned_mrr) * 100, 2),
    })

econ_df = pd.DataFrame(rows)
print("Month 12 Unit Economics Snapshot:")
print(econ_df.iloc[-1].to_string())

# Chart 1: MRR Growth
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(econ_df["Month"], econ_df["MRR"], marker="o")
ax.set_title("Monthly Recurring Revenue (MRR) Growth")
ax.set_xlabel("Month")
ax.set_ylabel("MRR (USD)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 2: Customer Growth
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(econ_df["Month"], econ_df["Customers"], marker="s")
ax.set_title("Active Paying Customers Over Time")
ax.set_xlabel("Month")
ax.set_ylabel("Paying Customers")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 3: Churn Rate
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(econ_df["Month"], econ_df["Churn_Pct"], marker="^")
ax.set_title("Monthly Customer Churn Rate (%)")
ax.set_xlabel("Month")
ax.set_ylabel("Churn Rate (%)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 4: Revenue by Plan (Latest Month)
fig, ax = plt.subplots(figsize=(7, 3.8))
latest = econ_df.iloc[-1]
ax.bar(["Starter", "Professional", "Enterprise"], [latest["Starter_Rev"], latest["Pro_Rev"], latest["Ent_Rev"]])
ax.set_title("Month 12 MRR Breakdown by Subscription Plan")
ax.set_xlabel("Plan Tier")
ax.set_ylabel("Monthly Revenue (USD)")
plt.tight_layout()

# Chart 5: Gross Margin
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(econ_df["Month"], econ_df["Gross_Margin_Pct"], marker="d")
ax.set_title("AI SaaS Gross Margin (%) Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Gross Margin (%)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 6: Customer Retention Rate
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(econ_df["Month"], econ_df["Retention_Pct"], marker="o")
ax.set_title("Monthly Customer Retention Rate (%)")
ax.set_xlabel("Month")
ax.set_ylabel("Retention Rate (%)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
'''))

    # Chapter 13 Markdown
    cells.append(('markdown', r"""---
## Chapter 13: Pricing Strategy for AI SaaS Products

### 13.1 Core AI SaaS Pricing Strategies
- **Cost-Plus Pricing**: Compute all variable AI + infra + support costs and add a target margin. Guarantees profitability floor, though it may underprice high-value workflows.
- **Value-Based Pricing**: Price proportional to economic value created (e.g., saving 10 analyst hours/week worth \$500 -> \$99/mo feels like a 5x ROI).
- **Competitor-Based Pricing**: Anchored to market benchmarks (e.g., \$20–\$30/seat/mo for copilots).
- **Per-Seat / Usage-Based / Credit-Based / Tiered / Freemium / Hybrid**: Combining predictable tiered seats with AI credit pools protects margins while preserving buyer clarity.

> [!NOTE]
> **Pricing Estimate Disclaimer**: Prices calculated from unit-cost models below are **illustrative starting estimates** to ensure healthy unit economics—never guaranteed market clearing prices. Real pricing must be validated through customer willingness-to-pay interviews and A/B price experiments.
"""))

    # Chapter 13 Code Cell: SaaSPricingCalculator
    cells.append(('code', r'''"""
Chapter 13 Implementation: Interactive / Parameterized AI SaaS Pricing Calculator
Computes unit COGS and recommended illustrative subscription prices for given assumptions.
"""
import pandas as pd

class SaaSPricingCalculator:
    def calculate(
        self,
        input_cost_per_1m_usd: float,
        output_cost_per_1m_usd: float,
        avg_requests_per_user_mo: int,
        avg_input_tokens_per_req: int,
        avg_output_tokens_per_req: int,
        storage_cost_per_user_mo: float,
        infra_cost_per_user_mo: float,
        support_cost_per_user_mo: float,
        desired_gross_margin: float = 0.75,
        payment_fee_pct: float = 0.03,
    ) -> Dict[str, float]:
        if not (0.10 <= desired_gross_margin < 0.98):
            raise ValueError("Desired gross margin must be between 0.10 and 0.98.")

        total_in_tok = avg_requests_per_user_mo * avg_input_tokens_per_req
        total_out_tok = avg_requests_per_user_mo * avg_output_tokens_per_req
        ai_model_cost = (total_in_tok / 1_000_000) * input_cost_per_1m_usd + (total_out_tok / 1_000_000) * output_cost_per_1m_usd
        total_cogs = ai_model_cost + storage_cost_per_user_mo + infra_cost_per_user_mo + support_cost_per_user_mo

        # Price = COGS / (1 - desired_gross_margin - payment_fee_pct)
        effective_divisor = max(0.05, 1.0 - desired_gross_margin - payment_fee_pct)
        illustrative_price = total_cogs / effective_divisor
        return {
            "ai_model_cost_usd": round(ai_model_cost, 2),
            "non_ai_cogs_usd": round(storage_cost_per_user_mo + infra_cost_per_user_mo + support_cost_per_user_mo, 2),
            "total_unit_cogs_usd": round(total_cogs, 2),
            "target_gross_margin_pct": round(desired_gross_margin * 100, 1),
            "recommended_illustrative_price_usd": round(illustrative_price, 2),
        }

calc = SaaSPricingCalculator()
scenarios = [
    ("Starter Persona (Light Mini Model)", dict(input_cost_per_1m_usd=0.15, output_cost_per_1m_usd=0.60, avg_requests_per_user_mo=400, avg_input_tokens_per_req=1200, avg_output_tokens_per_req=400, storage_cost_per_user_mo=0.25, infra_cost_per_user_mo=1.50, support_cost_per_user_mo=2.00, desired_gross_margin=0.75)),
    ("Professional Persona (Balanced Model)", dict(input_cost_per_1m_usd=1.25, output_cost_per_1m_usd=5.00, avg_requests_per_user_mo=1500, avg_input_tokens_per_req=2500, avg_output_tokens_per_req=700, storage_cost_per_user_mo=1.20, infra_cost_per_user_mo=4.00, support_cost_per_user_mo=6.00, desired_gross_margin=0.75)),
    ("Enterprise Persona (Flagship Model)", dict(input_cost_per_1m_usd=5.00, output_cost_per_1m_usd=15.00, avg_requests_per_user_mo=4000, avg_input_tokens_per_req=3500, avg_output_tokens_per_req=1000, storage_cost_per_user_mo=5.00, infra_cost_per_user_mo=12.00, support_cost_per_user_mo=25.00, desired_gross_margin=0.72)),
]

price_rows = []
for label, params in scenarios:
    res = calc.calculate(**params)
    res["Persona"] = label
    price_rows.append(res)

print("Illustrative AI SaaS Pricing Estimates (Starting Cost-Margin Anchors Only):")
print(pd.DataFrame(price_rows)[["Persona", "ai_model_cost_usd", "non_ai_cogs_usd", "total_unit_cogs_usd", "target_gross_margin_pct", "recommended_illustrative_price_usd"]].to_string(index=False))
'''))

    return cells
