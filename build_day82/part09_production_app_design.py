"""part09_production_app_design.py
Part 9:
- Production AI Application Design (Scalable Microservice Topologies, Deployment Patterns)
- Cost and Performance Optimization (Token Economics Calculator, Context Window Compression, Semantic Caching)
"""

def get_cells():
    cells = []

    # Part 9: Production AI Application Design
    cells.append(("markdown", r"""# PART 9 — Production AI Application Design

### 29. Enterprise Production Architecture
Deploying an LLM application at scale requires decoupling stateless inference from stateful application logic:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        ENTERPRISE PRODUCTION SYSTEM TOPOLOGY                           │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│   [Client Apps / Web Frontends]                                                        │
│                 │                                                                      │
│                 ▼                                                                      │
│   [Cloud Load Balancer & API Gateway (Envoy / Kong)]                                  │
│     ├── Rate Limiting & Quotas (Redis Token Bucket)                                    │
│     ├── Authentication & IAM (OAuth2 / JWT)                                            │
│     └── Request ID Injection & TLS Termination                                         │
│                 │                                                                      │
│                 ▼                                                                      │
│   [Application Orchestration Backend (FastAPI Pods)]                                  │
│     ├── Session State & Conversation Cache (Redis / DynamoDB)                          │
│     ├── Hybrid RAG Service (Qdrant / Milvus / Elasticsearch)                           │
│     ├── Tool & Microservice Execution Engine (Sandboxed Workers)                       │
│     └── Semantic Cache (Exact / Embedding Cache for frequent queries)                  │
│                 │                                                                      │
│                 ▼                                                                      │
│   [Model Gateway & Fallback Router]                                                    │
│     ├── Tier 1: Low-Cost / Compact Local Models (vLLM / Ollama)                         │
│     └── Tier 2: Frontier Cloud Endpoints (Failover / Complex Reasoning)                │
│                 │                                                                      │
│                 ▼                                                                      │
│   [Centralized Observability & Telemetry]                                              │
│     ├── Prometheus Metrics (p95/p99 Latency, HTTP status)                              │
│     ├── OpenTelemetry Distributed Tracing (Jaeger)                                     │
│     └── Audit Logs (S3 / CloudWatch)                                                   │
│                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

### 30. Cost & Performance Optimization: Token Economics
In production, token overhead directly dictates operational expense:
- **Prompt Caching:** Frontier providers cache repetitive system prompts; cached prompt tokens cost up to $80\\%$ less.
- **Model Routing:** Route $80\\%$ of simple queries (e.g., classification, extraction) to a compact 3B–8B model (\$0.15 / 1M tokens), reserving frontier models (\$10.00 / 1M tokens) for complex multi-hop reasoning.
- **Semantic Caching:** Store previous question-answer embeddings in Redis; if a new prompt has cosine similarity $> 0.95$ to a cached query, return the cached response instantly with $0\\,\\text{ms}$ LLM latency and \$0 token cost.

Below, we implement an enterprise Token Cost Estimator with configurable pricing tiers.
"""))

    # Code Cell 1: Token Cost Estimator
    cells.append(("code", """# Production Token Cost Estimation Calculator with Configurable Pricing Tiers
import pandas as pd

class TokenCostEstimator:
    \"\"\"Calculates token consumption and financial run-rate across model pricing tiers.\"\"\"
    
    # Illustrative pricing per 1 Million tokens (Configurable to match active cloud contracts)
    DEFAULT_RATES = {
        "Compact_8B_Model":   {"input_per_m": 0.20,  "output_per_m": 0.60},
        "MidTier_70B_Model":  {"input_per_m": 1.00,  "output_per_m": 3.00},
        "Frontier_Cloud_LLM": {"input_per_m": 3.00,  "output_per_m": 15.00}
    }

    def __init__(self, custom_rates: dict[str, dict[str, float]] | None = None):
        self.rates = custom_rates or self.DEFAULT_RATES

    def estimate_cost(self, model_tier: str, prompt_tokens: int, completion_tokens: int) -> dict[str, float]:
        if model_tier not in self.rates:
            raise KeyError(f"Unknown model tier: '{model_tier}'. Available: {list(self.rates.keys())}")
            
        rate = self.rates[model_tier]
        cost_input = (prompt_tokens / 1_000_000.0) * rate["input_per_m"]
        cost_output = (completion_tokens / 1_000_000.0) * rate["output_per_m"]
        total_cost = cost_input + cost_output
        
        return {
            "prompt_cost_usd": round(cost_input, 6),
            "completion_cost_usd": round(cost_output, 6),
            "total_cost_usd": round(total_cost, 6)
        }

    def simulate_monthly_workload(self, daily_queries: int, avg_prompt_tokens: int = 400, avg_completion_tokens: int = 150) -> pd.DataFrame:
        monthly_queries = daily_queries * 30
        rows = []
        for tier, rate in self.rates.items():
            tot_input = monthly_queries * avg_prompt_tokens
            tot_output = monthly_queries * avg_completion_tokens
            cost = ((tot_input / 1e6) * rate["input_per_m"]) + ((tot_output / 1e6) * rate["output_per_m"])
            rows.append({
                "Model Tier": tier,
                "Monthly Queries": f"{monthly_queries:,}",
                "Input Cost ($/M)": f"${rate['input_per_m']:.2f}",
                "Output Cost ($/M)": f"${rate['output_per_m']:.2f}",
                "Total Monthly Cost ($)": f"${cost:,.2f}"
            })
        return pd.DataFrame(rows)

estimator = TokenCostEstimator()
workload_table = estimator.simulate_monthly_workload(daily_queries=10000)

print("=" * 75)
print("PRODUCTION TOKEN COST ECONOMICS (10,000 QUERIES / DAY)")
print("=" * 75)
print(workload_table.to_string(index=False))
print("=" * 75)

# Visualize Monthly Cost Breakdown by Model Tier
import matplotlib.pyplot as plt
numeric_costs = [float(x.replace("$", "").replace(",", "")) for x in workload_table["Total Monthly Cost ($)"]]
fig, ax = plt.subplots(figsize=(7.5, 3.5))
bars = ax.bar(workload_table["Model Tier"], numeric_costs, color=["#2ca02c", "#ff7f0e", "#d62728"], width=0.45)
ax.set_title("Monthly LLM Operational Cost Comparison (10,000 Queries / Day)")
ax.set_ylabel("Total Monthly Cost (USD)")
ax.set_ylim(0, max(numeric_costs) * 1.18)
ax.grid(axis="y", alpha=0.3)
for bar, cost in zip(bars, numeric_costs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(numeric_costs) * 0.02,
            f"${cost:,.2f}", ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.show()
"""))

    return cells
