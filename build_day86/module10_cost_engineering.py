"""
build_day86/module10_cost_engineering.py
Part 10: Cost Engineering and Optimization
Chapter 21: Production Cost Estimation & Architectural Optimization
"""

def get_cells():
    cells = []

    # Markdown Part 10 Intro & Chapter 21
    cells.append(('markdown', r"""---
# PART 10 — COST ENGINEERING AND OPTIMIZATION

## Chapter 21: Production Cost Estimation & Architectural Optimization

### 21.1 The Twelve Pillars of AI Infrastructure Expenditure
Operating production agentic AI systems involves a blend of fixed infrastructure overhead and variable, usage-driven token costs across twelve core expense categories:

1. **API Compute**: Ingress application servers and load balancers running continuously.
2. **Model Token Inferences**: Variable prompt and completion token fees from model providers.
3. **Background Worker Compute**: Dynamically auto-scaling worker nodes executing multi-step agent reasoning loops.
4. **Relational Database**: Managed Multi-AZ PostgreSQL instances (CPU, RAM, IOPS, storage).
5. **Distributed Caching & Queues**: Managed Redis clusters for task brokers, session cache, and rate limiters.
6. **Vector Search Infrastructure**: Managed vector databases (Qdrant, Pinecone) or self-hosted RAM-heavy nodes.
7. **Embedding Generation**: Computational or API costs to vectorize incoming documents and search queries.
8. **Object Storage**: S3-compatible cold and warm storage for generated reports, user uploads, and checkpoints.
9. **Network Egress & NAT Gateways**: Data transfer fees across cloud availability zones and outbound internet traffic.
10. **Observability & Log Ingestion**: Ingestion volume charges for Datadog, Grafana Cloud, or CloudWatch logs and metrics.
11. **Backups & Disaster Recovery**: Automated snapshots and cross-region replication for compliance.
12. **CI/CD & DevOps Runners**: GitHub Actions build minutes and staging environment compute.

---

### 21.2 Seven High-Impact Cost Optimization Strategies

| Optimization Technique | Mechanism | Typical Cost Reduction |
| :--- | :--- | :---: |
| **Semantic Caching** | Cache LLM answers in Redis keyed by cosine similarity ($\ge 0.96$) | 20% – 40% of token spend |
| **Model Tier Routing** | Route 75% of routine tasks to 8B/fast tier; reserve 70B+ for complex planning | 50% – 70% of LLM spend |
| **Prompt Compression** | Strip conversational boilerplate, whitespace, and irrelevant historical turns | 15% – 30% of input tokens |
| **RAG Top-k Truncation** | Dynamically filter retrieved chunks with rerankers to pass only top 2 chunks | 25% – 40% of context window |
| **Bounded Agent Steps** | Enforce hard ceiling on maximum agent loop iterations (e.g., max 6 steps) | Prevents runaway wallet drains |
| **Spot/Preemptible Workers**| Run asynchronous background queues on ephemeral cloud spot instances | 60% – 80% of worker compute |
| **Batch API Processing** | Submit non-urgent asynchronous batch jobs to 50%-discounted provider queues | 50% on batch model tokens |
"""))

    # Chapter 21 Code: Interactive Production Cost Estimator & Optimization Engine
    cells.append(('code', r'''"""
Chapter 21: Production AI Cost Estimator & Optimization Simulator
Models baseline enterprise infrastructure costs and simulates the financial impact of optimization.
"""
from typing import Dict, Any
import json

class ProductionCostEstimator:
    """Calculates enterprise monthly infrastructure and model spend (hypothetical pricing)."""
    def __init__(self, 
                 dau: int = 5_000,
                 tasks_per_user_day: float = 4.0,
                 avg_input_tokens: int = 1_800,
                 avg_output_tokens: int = 450,
                 price_per_m_input: float = 2.50,   # Hypothetical $/1M tokens
                 price_per_m_output: float = 10.00,  # Hypothetical $/1M tokens
                 api_compute_monthly: float = 450.0,
                 worker_compute_monthly: float = 1_200.0,
                 database_monthly: float = 350.0,
                 cache_and_queue_monthly: float = 200.0,
                 vector_db_monthly: float = 300.0,
                 observability_monthly: float = 250.0):
        self.dau = dau
        self.tasks_per_user_day = tasks_per_user_day
        self.avg_input_tokens = avg_input_tokens
        self.avg_output_tokens = avg_output_tokens
        self.price_per_m_input = price_per_m_input
        self.price_per_m_output = price_per_m_output
        self.api_compute = api_compute_monthly
        self.worker_compute = worker_compute_monthly
        self.database = database_monthly
        self.cache_and_queue = cache_and_queue_monthly
        self.vector_db = vector_db_monthly
        self.observability = observability_monthly

    def calculate_monthly_economics(self) -> Dict[str, Any]:
        monthly_days = 30.0
        total_monthly_tasks = self.dau * self.tasks_per_user_day * monthly_days
        
        # Token calculations
        monthly_input_tokens = total_monthly_tasks * self.avg_input_tokens
        monthly_output_tokens = total_monthly_tasks * self.avg_output_tokens
        
        input_token_cost = (monthly_input_tokens / 1_000_000) * self.price_per_m_input
        output_token_cost = (monthly_output_tokens / 1_000_000) * self.price_per_m_output
        total_token_cost = input_token_cost + output_token_cost
        
        # Fixed & dynamic infrastructure compute
        fixed_infra_cost = (self.api_compute + self.worker_compute + self.database + 
                            self.cache_and_queue + self.vector_db + self.observability)
        
        total_monthly_spend = total_token_cost + fixed_infra_cost
        cost_per_task = total_monthly_spend / total_monthly_tasks
        cost_per_user_month = total_monthly_spend / self.dau

        return {
            "monthly_tasks": int(total_monthly_tasks),
            "monthly_token_spend_usd": round(total_token_cost, 2),
            "monthly_fixed_infra_usd": round(fixed_infra_cost, 2),
            "total_monthly_spend_usd": round(total_monthly_spend, 2),
            "cost_per_task_usd": round(cost_per_task, 4),
            "cost_per_dau_month_usd": round(cost_per_user_month, 2),
            "breakdown": {
                "llm_tokens": round(total_token_cost, 2),
                "worker_compute": self.worker_compute,
                "api_compute": self.api_compute,
                "database": self.database,
                "vector_db": self.vector_db,
                "caching_and_queues": self.cache_and_queue,
                "observability": self.observability
            }
        }

# 1. Baseline Architecture Cost Estimation
baseline_estimator = ProductionCostEstimator()
baseline_metrics = baseline_estimator.calculate_monthly_economics()

# 2. Optimized Architecture Cost Estimation
# Applying: 30% cache hit rate, 60% traffic routed to fast/cheaper tier ($0.50/$1.50 per M), Spot worker compute (-50%)
optimized_estimator = ProductionCostEstimator(
    avg_input_tokens=1_200,             # Prompt compression & context trimming
    avg_output_tokens=350,              # Bounded outputs
    price_per_m_input=1.10,             # Blended model routing rate
    price_per_m_output=4.20,            # Blended model routing rate
    worker_compute_monthly=600.0,       # Cloud Spot instances for workers (-50%)
    observability_monthly=180.0         # Log sampling
)
optimized_metrics = optimized_estimator.calculate_monthly_economics()

savings_usd = baseline_metrics["total_monthly_spend_usd"] - optimized_metrics["total_monthly_spend_usd"]
savings_pct = (savings_usd / baseline_metrics["total_monthly_spend_usd"]) * 100.0

print(f"{'='*75}")
print(f"ENTERPRISE AI COST ESTIMATION & OPTIMIZATION REPORT (Hypothetical Economics)")
print(f"{'='*75}")
print(f"Monthly Workload Scale:        {baseline_metrics['monthly_tasks']:,} autonomous tasks")
print(f"\n[Baseline Architecture]")
print(f"  - Total Monthly Spend:       ${baseline_metrics['total_monthly_spend_usd']:,.2f}")
print(f"  - Token Spend (Unoptimized): ${baseline_metrics['monthly_token_spend_usd']:,.2f}")
print(f"  - Cost Per Task:             ${baseline_metrics['cost_per_task_usd']:.4f}")
print(f"  - Cost Per User / Month:     ${baseline_metrics['cost_per_dau_month_usd']:.2f}")

print(f"\n[Optimized Architecture (Routing + Caching + Spot Workers)]")
print(f"  - Total Monthly Spend:       ${optimized_metrics['total_monthly_spend_usd']:,.2f}")
print(f"  - Token Spend (Optimized):   ${optimized_metrics['monthly_token_spend_usd']:,.2f}")
print(f"  - Cost Per Task:             ${optimized_metrics['cost_per_task_usd']:.4f}")
print(f"  - Cost Per User / Month:     ${optimized_metrics['cost_per_dau_month_usd']:.2f}")

print(f"\n[Financial Impact Summary]")
print(f"  - Monthly Net Savings:       ${savings_usd:,.2f} ({savings_pct:.1f}% reduction)")
print(f"  - Annualized Net Savings:    ${savings_usd * 12:,.2f} / year")

# Generate Comparative Visualization
import matplotlib.pyplot as plt

categories = list(baseline_metrics["breakdown"].keys())
labels = [c.replace("_", " ").title() for c in categories]
base_vals = [baseline_metrics["breakdown"][c] for c in categories]
# Calculate optimized component values
opt_vals = [
    optimized_metrics["monthly_token_spend_usd"],
    optimized_estimator.worker_compute,
    optimized_estimator.api_compute,
    optimized_estimator.database,
    optimized_estimator.vector_db,
    optimized_estimator.cache_and_queue,
    optimized_estimator.observability
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Component Breakdown
x = range(len(categories))
width = 0.35
ax1.bar([i - width/2 for i in x], base_vals, width, label='Baseline Arch', color='#dc3545', alpha=0.85)
ax1.bar([i + width/2 for i in x], opt_vals, width, label='Optimized Arch', color='#28a745', alpha=0.85)
ax1.set_ylabel('Monthly Spend (USD)')
ax1.set_title('Cost Breakdown by Infrastructure Component')
ax1.set_xticks(x)
ax1.set_xticklabels(labels, rotation=35, ha='right')
ax1.legend()
ax1.grid(axis='y', linestyle='--', alpha=0.5)

# Plot 2: Total Monthly Spend Comparison
totals = [baseline_metrics["total_monthly_spend_usd"], optimized_metrics["total_monthly_spend_usd"]]
bars = ax2.bar(['Baseline Total', 'Optimized Total'], totals, color=['#dc3545', '#28a745'], width=0.5, alpha=0.85)
ax2.set_ylabel('Total Spend (USD)')
ax2.set_title(f'Total Monthly Cost Reduction: {savings_pct:.1f}% Savings')
for bar, val in zip(bars, totals):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 150, f"${val:,.2f}", ha='center', fontweight='bold')
ax2.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
'''))

    return cells
