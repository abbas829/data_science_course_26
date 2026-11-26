"""
build_day85/module10_deployment_cost_portfolio.py
Part 5: Production Deployment and Business Considerations
Chapters 15, 16, and 17:
- Chapter 15: Deploying Agentic AI Products
- Chapter 16: Performance, Scalability, and Cost Optimization
- Chapter 17: Portfolio-Ready Agentic AI Projects
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 15 Overview
    cells.append(('markdown', r"""---
# PART 5 — PRODUCTION DEPLOYMENT AND BUSINESS CONSIDERATIONS

## Chapter 15: Deploying Agentic AI Products

### 15.1 Production Deployment Architecture
Deploying an autonomous agent application requires software engineering discipline far beyond serving a standard web endpoint. Agents are stateful, long-running, multi-step processes that perform asynchronous I/O and interact with external third-party services.

```
+----------------------------------------------------------------------------------------------------+
|                                    INTERNET & CLIENT APPLICATIONS                                  |
+----------------------------------------------------------------------------------------------------+
                                                  | TLS / HTTPS / WSS
+----------------------------------------------------------------------------------------------------+
|                                1. CLOUD LOAD BALANCER & REVERSE PROXY                               |
+----------------------------------------------------------------------------------------------------+
                                                  |
+----------------------------------------------------------------------------------------------------+
|                                2. FASTAPI API GATEWAY (Stateless Pods)                             |
|          - JWT Authentication & RBAC        - Rate Limiting (Token Bucket)                         |
|          - Input Guardrails & PII Redaction - Request Correlation IDs                              |
+----------------------------------------------------------------------------------------------------+
                         |                                                    |
             Synchronous | Enqueue Task                           Task Status | Poll / WebSocket
                         v                                                    v
+----------------------------------------------------+    +------------------------------------------+
| 3. ASYNCHRONOUS TASK QUEUE (Redis / Celery)        |    | 4. PERSISTENT STATE & CACHE              |
| - High-Priority Queue: Interactive Chat            |    | - Redis: Short-Term Memory & KV-Cache    |
| - Low-Priority Queue: Batch Research & ML Workflows|    | - PostgreSQL: Relational Ledgers & Users |
+----------------------------------------------------+    | - SQLite / S3: Checkpoint Snapshots      |
                         |                                +------------------------------------------+
                         v                                                    ^
+-----------------------------------------------------------------------------|----------------------+
| 5. AGENT WORKER POOL (Kubernetes Horizontal Pod Autoscaler)                 |                      |
|   +-------------------------------------------------------------------------+------------------+   |
|   | Containerized Worker Pod (Isolated Sandboxed Runtime)                                      |   |
|   | - Agent Orchestrator & Task Planner                                                        |   |
|   | - Tool Registry (Secure HashiCorp Vault Secrets Injection)                                 |   |
|   | - Model Routing Gateway (Failover from Primary LLM to Fallback LLM)                        |   |
|   +--------------------------------------------------------------------------------------------+   |
+----------------------------------------------------------------------------------------------------+
                                                  | Spans & Metrics
+----------------------------------------------------------------------------------------------------+
| 6. OBSERVABILITY & GOVERNANCE (OpenTelemetry Collector -> Prometheus -> Grafana & Jaeger)          |
+----------------------------------------------------------------------------------------------------+
```

---

### 15.2 Enterprise Project Directory Structure
As agent applications scale from prototypes to production systems, concerns must be strictly modularized:

```
agentic_product_studio/
|-- .github/
|   `-- workflows/
|       |-- ci.yml                      # Automated linting, typing, and unit tests
|       `-- eval_benchmark.yml          # Offline 32-case Golden Dataset release gate
|-- config/
|   |-- base.yaml                       # Default hyperparameters, token limits, timeouts
|   |-- production.yaml                 # Production database connection pools and vaults
|   `-- security_policies.yaml          # Tool allowlists and financial approval limits
|-- src/
|   |-- api/
|   |   |-- v1/
|   |   |   |-- endpoints.py            # FastAPI REST and WebSocket routes
|   |   |   `-- schemas.py              # Pydantic input/output request models
|   |   `-- middleware.py               # PII sanitization and correlation ID injection
|   |-- core/
|   |   |-- orchestrator.py             # Master AgentOrchestrator and lifecycle engine
|   |   |-- planner.py                  # Task decomposition and DAG generation
|   |   |-- state.py                    # StateManager, CheckpointManager, and SQLite backend
|   |   `-- memory.py                   # Working context, episodic, and semantic memory
|   |-- agents/
|   |   |-- base_agent.py               # Abstract base agent contract
|   |   |-- research_agents.py          # Planner, Retriever, Analyst, FactChecker, Reviewer
|   |   |-- coding_agents.py            # AST Analyst, Debugger, Patch Generator, Test Engineer
|   |   |-- data_science_agents.py      # Understanding, EDA, Pipeline, ML Trainer, Explainability
|   |   `-- business_agents.py          # Ticket Classifier, Support, Invoicing, Approvals
|   |-- tools/
|   |   |-- registry.py                 # ResilientToolRegistry with RBAC and backoff
|   |   |-- database_tools.py           # Read-replica SQL and CRM query tools
|   |   `-- code_sandbox.py             # Controlled container execution gate
|   `-- evaluation/
|       |-- harness.py                  # Offline AgentEvaluator harness
|       `-- golden_cases.json           # Curated regression and adversarial benchmarks
|-- tests/
|   |-- unit/                           # Isolated component tests
|   `-- integration/                    # End-to-end multi-agent workflow assertions
|-- Dockerfile                          # Multi-stage minimal container build
|-- docker-compose.yml                  # Local development stack (App + Redis + Postgres)
`-- README.md                           # Architecture documentation and deployment runbook
```
"""))

    # Markdown Section: Chapter 16 Overview & Cost Optimization
    cells.append(('markdown', r"""---
## Chapter 16: Performance, Scalability, and Cost Optimization

### 16.1 The Economics of Agentic AI: Token Budgeting & Routing
In single-turn conversational AI, compute costs scale linearly with user prompt count. In **Agentic Multi-Turn Swarms**, cost and latency can scale exponentially ($O(S \times T \times M)$ where $S$ is steps, $T$ is tools, and $M$ is context tokens) if left unconstrained.

To ensure economic sustainability, production architectures enforce:
1. **Intelligent Model Routing**: Routing simple classification, sentiment analysis, and schema extraction to small, fast models (e.g. lightweight local SLMs), reserving frontier reasoning models strictly for strategic planning and multi-hop synthesis.
2. **Context Window Pruning & Compaction**: Summarizing intermediate tool observations rather than accumulating raw JSON blobs across turns.
3. **Semantic Caching**: Hashing normalized queries and tool parameters to serve cached outputs on deterministic operations.
4. **Hard Step & Token Ceilings**: Aborting agent execution if a single task exceeds budget (e.g., maximum 8 turns or \$0.15 compute cost).

---

### 16.2 Simple Workflow vs Multi-Agent Swarm: Cost & Latency Trade-Offs

Let us implement a practical cost and latency estimator comparing a simple linear workflow against a collaborative multi-agent swarm.
"""))

    # Executable Code Cell: Cost and Scalability Estimator
    cells.append(('code', r'''# =====================================================================
# Chapter 16: Performance, Scalability, and Cost Estimator
# Compares Simple Workflow vs Multi-Agent Swarm Across Latency & Cost.
# =====================================================================

from typing import Dict, Any, List
import pandas as pd

# NOTE: All prices below are illustrative, hypothetical simulation constants
# designed to demonstrate cost modeling principles. They do not represent real-time provider fees.
HYPOTHETICAL_PRICING = {
    "frontier_reasoning_model": {
        "input_per_1k": 0.0030,   # $3.00 per 1M tokens
        "output_per_1k": 0.0150   # $15.00 per 1M tokens
    },
    "lightweight_utility_model": {
        "input_per_1k": 0.0002,   # $0.20 per 1M tokens
        "output_per_1k": 0.0008   # $0.80 per 1M tokens
    }
}

class SystemCostEstimator:
    """Calculates simulated compute costs and latency footprints."""
    @staticmethod
    def estimate_workflow_cost(
        model_tier: str,
        input_tokens: int,
        output_tokens: int
    ) -> float:
        rates = HYPOTHETICAL_PRICING[model_tier]
        cost_in = (input_tokens / 1000.0) * rates["input_per_1k"]
        cost_out = (output_tokens / 1000.0) * rates["output_per_1k"]
        return round(cost_in + cost_out, 5)

# ---------------------------------------------------------------------
# Simulation: Simple Single-Prompt Workflow vs 5-Agent Collaborative Swarm
# ---------------------------------------------------------------------
# Scenario: Analyze a 20-page annual corporate financial report

# 1. Simple Linear Workflow (Single Frontier Model Call)
simple_input_tokens = 6500
simple_output_tokens = 800
simple_latency_sec = 4.2
simple_cost = SystemCostEstimator.estimate_workflow_cost(
    "frontier_reasoning_model", simple_input_tokens, simple_output_tokens
)

# 2. Multi-Agent Swarm (Planner + 3 Parallel SLM Workers + 1 Frontier Synthesizer)
# - Planner (Frontier): 800 in, 250 out
# - 3 Workers (Lightweight utility models in parallel): 3 x (2,000 in, 400 out)
# - Synthesizer (Frontier): 2,500 in, 1,200 out
cost_planner = SystemCostEstimator.estimate_workflow_cost("frontier_reasoning_model", 800, 250)
cost_workers = 3 * SystemCostEstimator.estimate_workflow_cost("lightweight_utility_model", 2000, 400)
cost_synthesizer = SystemCostEstimator.estimate_workflow_cost("frontier_reasoning_model", 2500, 1200)

swarm_total_cost = round(cost_planner + cost_workers + cost_synthesizer, 5)
swarm_latency_sec = 1.1 + 0.8 + 2.4  # Planner + Max(Workers) + Synthesizer (Parallelized)

comparison_data = [
    {
        "Architecture": "Simple Monolithic LLM Workflow",
        "Total Input Tokens": simple_input_tokens,
        "Total Output Tokens": simple_output_tokens,
        "Execution Steps": 1,
        "P95 Latency (sec)": simple_latency_sec,
        "Simulated Cost ($)": simple_cost,
        "Quality / Detail Level": "General Overview (Surface Summary)"
    },
    {
        "Architecture": "Tiered Multi-Agent Swarm (SLM + Frontier)",
        "Total Input Tokens": 800 + (3 * 2000) + 2500,
        "Total Output Tokens": 250 + (3 * 400) + 1200,
        "Execution Steps": 5,
        "P95 Latency (sec)": swarm_latency_sec,
        "Simulated Cost ($)": swarm_total_cost,
        "Quality / Detail Level": "Deep Empirical Grounding + Cross-Checked"
    }
]

df_comp = pd.DataFrame(comparison_data)

print("=" * 80)
print("ARCHITECTURAL TRADE-OFF STUDY: SIMPLE WORKFLOW VS TIERED AGENT SWARM")
print("=" * 80)
for idx, row in df_comp.iterrows():
    print(f"\n[{row['Architecture']}]")
    print(f"  -> Tokens: In={row['Total Input Tokens']}, Out={row['Total Output Tokens']}")
    print(f"  -> Steps: {row['Execution Steps']} | Latency: {row['P95 Latency (sec)']}s | Cost: ${row['Simulated Cost ($)']:.5f}")
    print(f"  -> Outcome: {row['Quality / Detail Level']}")
'''))

    # Markdown Section: Chapter 17 Overview — 5 Portfolio-Ready Projects
    cells.append(('markdown', r"""---
## Chapter 17: Portfolio-Ready Agentic AI Projects

To stand out in the technical market as an Agentic AI Engineer or Architect, your portfolio must demonstrate complete software craftsmanship: clear business problem definitions, modular codebases, test suites, guardrails, and honest empirical evaluations.

Below are complete blueprints for **5 Advanced Portfolio Projects**:

---

### Project 1: Autonomous Multi-Source Research & Dossier Generation Platform (`DeepDossier AI`)
- **Business Problem:** Enterprise market analysts spend 15+ hours per week synthesizing conflicting news, earnings calls, and regulatory filings into investment memos.
- **Target Users:** Private equity analysts, corporate strategy directors, competitive intelligence teams.
- **Core Features:**
  - Automated web and PDF ingestion with sliding-window chunking.
  - Multi-hop claim verification classifying assertions into Verified Evidence vs Speculation.
  - Adversarial Reviewer Agent rejecting reports with Citation Grounding Ratio (CGR) < 95%.
  - Export to executive Markdown and PDF with hyperlinked source references.
- **Agent Architecture:** 5 specialized roles (Planner, Ingestion, Fact-Checker, Writer, Reviewer).
- **Tech Stack:** Python 3.12+, FastAPI, SQLite, scikit-learn, LangChain (optional), Weaviate/Chroma.
- **Evaluation Criteria:** Citation Grounding Ratio >= 95%, Hallucination Rate <= 2%, P90 Latency < 45s.
- **README Outline:** System Overview, Architecture Mermaid Diagram, Local Setup (`uv` / `poetry`), Golden Evaluation Results, Production Guardrails.

---

### Project 2: AI-Powered Autonomous Data Science Analyst (`AutoDataScientist`)
- **Business Problem:** Non-technical domain managers require rapid predictive modeling on tabular CSV files without risking data leakage or misinterpreting feature importances.
- **Target Users:** Operations leaders, marketing analytics teams, data science managers.
- **Core Features:**
  - Zero-leakage scikit-learn pipelines with `ColumnTransformer`.
  - Automated EDA discovering skewed distributions and IQR outliers.
  - Multi-model benchmarking (Logistic Regression, Random Forest, LightGBM/Gradient Boosting).
  - Dual interpretability: Tree impurity reduction vs Permutation Importance on holdout partitions.
- **Tech Stack:** Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, SQLite.
- **Evaluation Criteria:** Holdout ROC-AUC >= 0.80 on benchmark churn/credit datasets; zero data leakage assertions verified.

---

### Project 3: Autonomous Software Engineering & Security Triage Agent (`CodeSentinel AI`)
- **Business Problem:** Software repositories accumulate technical debt, outdated dependencies, and subtle concurrency/zero-division defects that manual code reviews miss.
- **Target Users:** DevOps teams, security engineers, senior backend developers.
- **Core Features:**
  - AST static analysis detecting CWE-369 (Divide by Zero) and dangerous `eval()`/`exec()` calls.
  - Automated patch synthesis adhering to PEP-8 and PEP-257 docstring standards.
  - Unit test generation with `unittest` and isolated sandbox verification gate.
  - Pull request review scoring thread safety and cyclomatic complexity.
- **Tech Stack:** Python `ast`, `unittest`, Docker sandbox APIs, GitPython.
- **Evaluation Criteria:** 100% test pass rate on generated patches; 0 security vulnerabilities introduced.

---

### Project 4: Enterprise Process & Operations Automation Engine (`BizOps Flow`)
- **Business Problem:** Disconnected ticketing, billing, and CRM systems force human operators to manually copy data, causing duplicate credits and audit failures.
- **Target Users:** Customer support directors, billing operations leads, IT administrators.
- **Core Features:**
  - Idempotent workflow coordinator utilizing SHA-256 state hashes.
  - Arithmetic invoice extraction and reconciliation.
  - Tiered Human-in-the-Loop (HITL) approval gates for actions > $50.
  - Append-only, tamper-evident audit logging with UTC timestamps.
- **Tech Stack:** Python, SQLite/PostgreSQL, Redis, Celery, Pydantic.
- **Evaluation Criteria:** 0 duplicate ledger mutations during simulated 429 retries; 100% audit trail compliance.

---

### Project 5: Multi-Agent Customer Intelligence & Escalation Swarm (`CustomerNexus`)
- **Business Problem:** High customer churn resulting from delayed responses to dissatisfied enterprise accounts.
- **Target Users:** VP of Customer Success, Tier-3 technical support escalations.
- **Core Features:**
  - Sentiment analysis and SLA urgency scoring (P1 to P3).
  - Dynamic supervisor-worker routing based on account ARR and contract tier.
  - Real-time pipeline stagnation alerts for delayed enterprise deals.
- **Tech Stack:** Python, Streamlit, SQLite, scikit-learn TF-IDF, WebSockets.
- **Evaluation Criteria:** P95 response draft latency < 3.5s; 98% intent classification accuracy.
"""))

    return cells
