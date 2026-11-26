"""
build_day85/module01_foundations_product_arch.py
Part 1: Foundation of Real-World Agentic AI Products
Chapters 1, 2, and 3:
- Chapter 1: From AI Agents to AI Products
- Chapter 2: Product Discovery and Requirements Engineering
- Chapter 3: Architecture of a Production-Ready Agentic AI Product
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(('markdown', r"""# Week 13 – Day 85: Advanced Agentic AI Applications
## Building Real-World Autonomous AI Products, Research Assistants, Coding Agents, Data Science Agents, and Business Automation Systems

---

### Executive Overview & Industry Context
In earlier stages of modern generative AI, systems functioned primarily as static query-response engines—transforming inputs into probabilistic completions. However, production-grade enterprise value demands **Agentic AI**: autonomous, goal-directed systems equipped with dynamic planning, environmental grounding, persistent memory, tool execution, and reflective self-correction. 

Transitioning from an experimental LLM prototype or simple script to an **Autonomous AI Product** requires disciplined product discovery, rigorous architectural decomposition, strict security boundaries, robust orchestration patterns, and verifiable observability.

This master notebook serves as a production blueprint for building, deploying, evaluating, and governing autonomous AI products across four cornerstone business domains:
1. **Autonomous Research Assistants** (evidence-backed synthesis, fact-checking, citation tracking)
2. **AI Coding & Software Engineering Agents** (AST analysis, sandboxed execution, unit test generation, security review)
3. **Autonomous Data Science Agents** (leakage-safe feature engineering, automated ML pipelines, model explainability)
4. **Intelligent Business Process Automation** (transactional safety, approval gates, audit trails, idempotent execution)

---

### Notebook Architecture & Engineering Standards
- **Zero Paid API Dependencies**: All core architectures, LLM provider abstractions, tool registries, and agent swarms execute locally and deterministically using pure Python, NumPy, Pandas, scikit-learn, and SQLite.
- **Reproducibility & Safety**: Seeded stochasticity (`np.random.default_rng(42)` and `random_state=42`), leakage-free pipelines, and strict human-in-the-loop (HITL) authorization gates.
- **Resource Optimized**: Tailored for execution on standard 16 GB RAM developer workstations under Windows, macOS, or Linux.

```
========================================================================================
PART 1: FOUNDATION OF REAL-WORLD AGENTIC AI PRODUCTS (Ch 1 - 3)
PART 2: BUILDING REAL-WORLD AI AGENT APPLICATIONS (Ch 4 - 7: Research, Code, DS, Biz)
PART 3: ADVANCED AGENTIC APPLICATION ENGINEERING (Ch 8 - 13: Patterns, Memory, Tools, UI, Security, Eval)
PART 4: COMPLETE AGENTIC AI PRODUCT CAPSTONE (Ch 14: AI Operations & Intelligence Studio)
PART 5: PRODUCTION DEPLOYMENT & BUSINESS CONSIDERATIONS (Ch 15 - 17: Infra, Cost, Portfolio)
PART 6: PRACTICE, TESTING, AND MASTERY (Ch 18 - 24: Toolkit, 40 Debug Scenarios, 50 Exercises, 10 Challenges, 60 Q&As, Exam)
========================================================================================
```
"""))

    # Chapter 1: From AI Agents to AI Products
    cells.append(('markdown', r"""---
# PART 1 — FOUNDATION OF REAL-WORLD AGENTIC AI PRODUCTS

## Chapter 1: From AI Agents to AI Products

### 1.1 What is an AI Agent?
An **AI Agent** is an autonomous computational entity that perceives its environment through sensors or structured inputs, reasons over historical state and strategic objectives, formulates dynamic execution plans, and executes discrete actions via external tools to achieve specific, non-trivial goals.

Unlike a passive model that generates text in isolation, an agent operates within a **Perception-Reasoning-Action-Reflection Loop** grounded in external reality:

$$\\text{Loop: } \\text{Perceive}(S_t) \\longrightarrow \\text{Reason}(S_t, M, G) \\longrightarrow \\text{Plan}(P) \\longrightarrow \\text{Act}(A_t) \\longrightarrow \\text{Observe}(O_{t+1}) \\longrightarrow \\text{Reflect}(R)$$

Where:
- $S_t$: Current observed environment state at step $t$.
- $M$: Memory store (short-term conversational context, episodic history, long-term semantic knowledge).
- $G$: Top-level mission or business goal.
- $P$: Dynamically decomposed plan containing ordered or DAG-structured subtasks.
- $A_t$: Selected action/tool invocation with validated schema parameters.
- $O_{t+1}$: Observation output returned from tool execution.
- $R$: Reflection step assessing progress toward $G$ and updating plan $P$.

---

### 1.2 The Evolution: Chatbots to Autonomous AI Products
To design production systems, engineers must distinguish between six distinct tiers of machine intelligence:

1. **LLM Chatbot**: A single-turn or multi-turn conversational interface. It generates completions based solely on its training weights and the prompt context window. It has no external tool access, no state beyond the message buffer, and cannot affect external systems.
2. **AI Assistant**: A chatbot augmented with retrieval-augmented generation (RAG) or fixed external lookups (e.g., searching a knowledge base). Routing is generally hard-coded, and execution is strictly linear.
3. **AI Agent**: A single autonomous entity capable of multi-step reasoning, dynamic tool selection, environment mutation, and self-directed task completion.
4. **Multi-Agent System (MAS)**: A collaborative or adversarial network of specialized agents, each possessing discrete personas, toolsets, and system prompts, coordinating via shared memory, blackboard architectures, or message buses.
5. **Deterministic Workflow**: A hard-coded Directed Acyclic Graph (DAG) or state machine (e.g., standard ETL, rule-based BPMN). Highly predictable, but completely brittle when encountering novel or ambiguous unstructured inputs.
6. **Agentic AI Product**: A productionized, software-as-a-service (SaaS) or enterprise application wrapping agentic reasoning with enterprise-grade infrastructure: role-based access control (RBAC), audit logging, human-in-the-loop approval gates, latency/cost budgets, PII redaction, telemetry, and fault-tolerant state recovery.

---

### 1.3 How an Agentic Application Solves Real Business Problems
Traditional software excels at deterministic processing (e.g., calculating payroll, updating a ledger). However, modern enterprise operations are inundated with unstructured, ambiguous tasks:
- Triaging customer inquiries across disparate channels.
- Synthesizing compliance updates against evolving state regulations.
- Auditing multi-file codebases for vulnerability regressions.
- Extracting insights from messy, undocumented CSV files.

An **Agentic AI Product** converts ambiguous human requests into verified business outcomes by:
1. **Bridging Unstructured Intent to Structured Actions**: Translating natural language requests into typed API payloads and SQL queries.
2. **Tolerating Environmental Variance**: When an API returns a 429 or unexpected JSON schema, an agent diagnoses the error, reformulates the query, and retries gracefully rather than crashing.
3. **Compressing Cycle Time**: Reducing multi-day research, analysis, and data munging workflows to minutes while maintaining human verification at critical risk boundaries.

---

### 1.4 Agentic Reasoning vs. Deterministic Workflows: Decision Framework

When should an engineering team deploy an AI Agent versus a traditional deterministic workflow?

| Dimension | Deterministic Workflow | Rule-Based Automation | Single AI Agent | Multi-Agent System | Agentic AI Product |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Logic Formulation** | Static code (Python/Java) | If-Then rules | Dynamic ReAct / CoT | Collaborative contracts | Goal-driven + Guardrails |
| **Input Flexibility** | Strictly typed schemas | Exact pattern matching | High (Unstructured text) | High (Diverse modalities) | High (Multi-modal + typed) |
| **Path Selection** | Pre-compiled DAG | Rule table evaluation | Autonomous tool selection | Distributed specialization| Adaptive with HITL gates |
| **Failure Recovery** | Hard exception / abort | Fallback rule | Self-correction / Retry | Cross-agent review | Multi-tier failover & rollback |
| **Auditability** | 100% deterministic log | Traceable rule triggers | Stochastic reasoning trace | Distributed message logs | Immutable compliance trail |
| **Human Role** | Operator / Debugger | Rule maintainer | Reviewer of final output | Coordinator | Tiered Approver & Co-Pilot |
| **Compute Cost** | Nominal (CPU) | Nominal (CPU) | Medium (Tokens) | High (Multi-token swarms) | Managed (Token budgeting) |

#### Decision Heuristic:
- **Use Deterministic Workflows** when inputs are structured, business rules are static, regulatory compliance requires 100% mathematical repeatability, and error tolerance is zero (e.g., tax calculation, double-entry bookkeeping).
- **Use Agentic AI Products** when inputs are messy or multimodal, execution paths cannot be fully mapped upfront, exploratory tool usage is required, and the cost of human manual processing significantly exceeds the compute cost of agent execution.

---

### 1.5 Autonomy Spectrum & Human-in-the-Loop (HITL)
Production agentic products are rarely binary (fully manual vs fully autonomous). Instead, they operate on a defined **Autonomy Spectrum**:

1. **Level 0 (No Autonomy)**: Traditional software with static scripts.
2. **Level 1 (Assisted)**: LLM suggests completions; human drives all tool invocations and system actions.
3. **Level 2 (Delegated Execution)**: Agent executes low-risk, read-only tools automatically (e.g., search, data extraction), but requires human click-to-proceed for summary generation.
4. **Level 3 (Conditional Autonomy)**: Agent executes multi-step plans autonomously; pauses at designated **Approval Gates** for high-risk actions (e.g., executing code, modifying databases, issuing refunds).
5. **Level 4 (Supervised High Autonomy)**: Agent acts autonomously within strict budget and policy bounds; alerts human supervisors on anomalies, high uncertainty, or boundary violations.
6. **Level 5 (Full Autonomy)**: Closed-loop autonomous execution without human intervention. (Reserved for sandboxed, non-critical simulation or game environments; rarely permissible in enterprise finance or healthcare).
"""))

    # Chapter 2: Product Discovery and Requirements Engineering
    cells.append(('markdown', r"""---
## Chapter 2: Product Discovery and Requirements Engineering for AI Products

### 2.1 Translating Business Problems into Agentic Specifications
Building an AI agent is an engineering problem; building an **AI Product** is a product discovery discipline. AI products fail in production not because LLMs cannot generate text, but because systems lack clear problem bounding, verifiable acceptance criteria, and cost-governance guardrails.

```
+-------------------------------------------------------------------------------+
|                       AI PRODUCT DISCOVERY LIFECYCLE                          |
+--------------------+---------------------+--------------------+---------------+
| 1. Discovery       | 2. Decomposition    | 3. Architecture    | 4. Governance |
| - User Personas    | - Agent Roles       | - Memory Design    | - HITL Gates  |
| - Business Pain    | - Tool Interfaces   | - State & RAG      | - Safety & PII|
| - Value Metrics    | - Success Criteria  | - Model Routing    | - Cost Budgets|
+--------------------+---------------------+--------------------+---------------+
```

---

### 2.2 Deep Dive Case Study: Automated Customer Support & Operations (`SupportFlow AI`)

To ground our product engineering methodology, let us examine an enterprise business problem:
**Enterprise Context**: A mid-sized fintech platform receives 1,200 support tickets daily. Customer queries range from simple balance checks and invoice inquiries to complex disputed transactions, technical integration errors, and churn threats.
- Current manual resolution cycle: 18.4 hours average turnaround.
- Support staff burnout is high; tier-1 agents spend 65% of their time manually querying internal CRM and billing databases.

#### Target User Personas
1. **Tier-1 Support Representative (Primary Operator)**: Wants repetitive ticket classifications, routine balance lookups, and standard invoice explanations automated so they can focus on high-touch disputes.
2. **Customer Support Director (Business Owner)**: Demands a reduction in median resolution time from 18 hours to under 30 minutes, deflection of at least 45% of tier-1 volume, and zero unauthorized transactions or hallucinations.
3. **Compliance Officer (Risk Gatekeeper)**: Requires full audit logging of every tool call, mandatory human approval on financial adjustments exceeding \$50, and absolute zero leakage of customer PII.

---

### 2.3 Comprehensive Product Requirements Document (PRD) Template
Below is the formal PRD specification for `SupportFlow AI`, structured to meet enterprise engineering standards:

```markdown
# PRODUCT REQUIREMENTS DOCUMENT (PRD)
## Project: SupportFlow AI — Autonomous Customer Operations Platform
**Version:** 1.0.0-PROD | **Status:** Approved for Engineering | **Date:** 2026-Q4

### 1. Business Objectives & KPIs
- Deflect >= 45% of Tier-1 support tickets without human intervention.
- Reduce Median Resolution Time (MRT) from 18.4 hours to < 25 minutes.
- Maintain Customer Satisfaction Score (CSAT) >= 92% on agent-resolved tickets.
- Cost Target: Median compute cost per resolved ticket <= $0.08.

### 2. Functional Requirements (FR)
- FR-01: Multi-Channel Ingestion (Email, Webhook, REST API).
- FR-02: Intent & Entity Classification (Categorize ticket, urgency score 1-5, PII detection).
- FR-03: Grounded Knowledge Retrieval (RAG over internal KB, policy manuals, FAQs).
- FR-04: Tool Invocation (CRM lookup, invoice balance check, subscription status).
- FR-05: Human Approval Gate (Escalate to human if refund > $50, sentiment is hostile, or confidence < 0.85).
- FR-06: Response Drafting & Audit Trail (Draft resolution with cited evidence and complete tool execution log).

### 3. Non-Functional Requirements (NFR)
- NFR-01 (Latency): P95 end-to-end classification and first draft latency < 4.5 seconds.
- NFR-02 (Security & Compliance): Automated PII redaction (email, SSN, credit cards) before storage; AES-256 state encryption.
- NFR-03 (Fault Tolerance): Idempotent tool calls with automatic exponential backoff on HTTP 429/503.
- NFR-04 (Cost Bounds): Hard token ceiling of 3,500 tokens per ticket turn; maximum 5 tool invocations per agent turn.

### 4. Human-in-the-Loop (HITL) Matrix
| Action Type | Financial Limit | Agent Autonomy | Approval Trigger |
| :--- | :--- | :--- | :--- |
| Read-only Query | $0.00 | Fully Autonomous | None |
| Invoice Resend | $0.00 | Fully Autonomous | None |
| Fee Reversal | <= $25.00 | Conditional Auto | Flag if customer had reversal in last 30 days |
| Refund / Credit | $25.01 - $150.00 | Requires Approval | Tier-1 Support Agent sign-off |
| Account Override| Any | Requires Approval | Team Lead / Compliance sign-off |
```
"""))

    # Chapter 3: Architecture of a Production-Ready Agentic AI Product
    cells.append(('markdown', r"""---
## Chapter 3: Architecture of a Production-Ready Agentic AI Product

### 3.1 The 18 Core Components of an Enterprise Agentic Architecture
Production-grade autonomous AI systems are distributed software applications. An industrial architecture comprises 18 interconnected subsystems:

```
+----------------------------------------------------------------------------------------------------+
|                                    1. USER INTERFACE (Web / CLI)                                   |
+----------------------------------------------------------------------------------------------------+
                                                  | REST / WebSocket
+----------------------------------------------------------------------------------------------------+
|                                    2. API GATEWAY & ROUTER                                         |
+----------------------------------------------------------------------------------------------------+
                                                  |
+----------------------------------------------------------------------------------------------------+
|                                3. AUTHENTICATION & AUTHORIZATION (RBAC)                            |
+----------------------------------------------------------------------------------------------------+
                                                  |
+----------------------------------------------------------------------------------------------------+
|                                4. AGENT ORCHESTRATOR & LIFECYCLE                                    |
|   +-----------------------+   +----------------------+   +-------------------------------------+   |
|   | 5. Task Planner       |-->| 6. Task Executor     |<->| 15. Human Approval Mechanism (HITL) |   |
|   +-----------------------+   +----------------------+   +-------------------------------------+   |
+----------------------------------------------------------------------------------------------------+
       |                     |                     |                           |
       v                     v                     v                           v
+--------------+     +---------------+     +---------------+           +---------------+
| 7. LLM       |     | 8. Tool       |     | 9. Retrieval  |           | 10/11. Memory |
| Provider     |     | Registry &    |     | & RAG Engine  |           | Short & Long  |
| Abstraction  |     | Permissions   |     | (Vector/BM25) |           | Term Storage  |
+--------------+     +---------------+     +---------------+           +---------------+
       |                     |                     |                           |
       +---------------------+---------------------+---------------------------+
                                                  |
+----------------------------------------------------------------------------------------------------+
|                               12. STATE & CHECKPOINT MANAGEMENT                                    |
+----------------------------------------------------------------------------------------------------+
                                                  |
+----------------------------------------------------------------------------------------------------+
|                               13. DATABASE & PERSISTENT STORAGE (SQLite)                           |
+----------------------------------------------------------------------------------------------------+
       |                                          |                                    |
       v                                          v                                    v
+-------------------------------+  +-------------------------------+  +------------------------------+
| 14. Workflow Engine           |  | 16. Observability & Logging   |  | 17/18. Eval & Error Recovery |
+-------------------------------+  +-------------------------------+  +------------------------------+
```

---

### 3.2 Information Flow Across Subsystems
1. **Request Intake**: A user submits a query or event via the **UI (1)** to the **API Gateway (2)**.
2. **Access Control**: The **Auth Layer (3)** verifies identity, scopes, and tenant isolation.
3. **Orchestration**: The **Agent Orchestrator (4)** initialises the workflow and accesses **Short-Term Memory (10)** for conversation context.
4. **Planning**: The **Planner (5)** decomposes the high-level intent into discrete sub-goals using the **LLM Provider Abstraction (7)**.
5. **Context Augmentation**: The **RAG Engine (9)** searches the knowledge base and injects domain context.
6. **Execution & Permissions**: The **Task Executor (6)** validates tool schemas against the **Tool Registry (8)**. If the action is destructive or high-value, it routes to the **Human Approval Mechanism (15)**.
7. **State & Persistence**: Every action, tool output, and plan revision is committed to **State Management (12)** and written to the **Database (13)** for recovery.
8. **Observability**: **Telemetry & Logging (16)** tracks latency, token burn, and errors, feeding the **Evaluation System (17)**.

---

### 3.3 Practical Implementation: Simplified Production Architecture
Let us implement a complete, executable Python prototype demonstrating the coordination of these core architectural components.
"""))

    # Executable Code Cell: Simplified Production Architecture
    cells.append(('code', r'''# =====================================================================
# Chapter 3: Practical Implementation of Production Agent Architecture
# Demonstrating: Orchestrator, LLM Abstraction, Tool Registry,
# State Management, Human Approval Gate, and Structured Logging.
# =====================================================================

import json
import time
import uuid
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

# ---------------------------------------------------------------------
# 1. Domain Models & Schemas
# ---------------------------------------------------------------------
@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: Dict[str, str]
    is_sensitive: bool = False
    handler: Optional[Callable[..., Any]] = None

@dataclass
class AgentMessage:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ExecutionPlan:
    task_id: str
    goal: str
    steps: List[str]
    current_step_idx: int = 0
    status: str = "PENDING"  # PENDING, IN_PROGRESS, AWAITING_APPROVAL, COMPLETED, FAILED

# ---------------------------------------------------------------------
# 2. Mock LLM Provider Abstraction (Pure Local, Zero Cost, Deterministic)
# ---------------------------------------------------------------------
class LLMProvider:
    """Simulates local LLM reasoning without external network or API keys."""
    def __init__(self, model_name: str = "local-deterministic-agent-v1"):
        self.model_name = model_name
        self.total_tokens_consumed = 0

    def generate_plan(self, goal: str, available_tools: List[str]) -> List[str]:
        self.total_tokens_consumed += 120
        # Deterministic goal-driven decomposition logic
        if "customer" in goal.lower() or "refund" in goal.lower() or "ticket" in goal.lower():
            return [
                "retrieve_customer_profile",
                "lookup_transaction_history",
                "evaluate_refund_eligibility",
                "issue_refund_credit",
                "compose_customer_resolution"
            ]
        elif "research" in goal.lower():
            return [
                "decompose_research_topics",
                "query_knowledge_base",
                "synthesize_evidence",
                "generate_cited_report"
            ]
        else:
            return ["analyze_input", "execute_core_tools", "summarize_results"]

    def evaluate_decision(self, step: str, context: Dict[str, Any]) -> Dict[str, Any]:
        self.total_tokens_consumed += 85
        return {
            "decision": "PROCEED",
            "confidence": 0.96,
            "reasoning": f"Step '{step}' aligns with enterprise policy constraints."
        }

# ---------------------------------------------------------------------
# 3. Tool Registry with Security Controls & Schema Validation
# ---------------------------------------------------------------------
class ToolRegistry:
    """Central registry managing executable capabilities and security boundaries."""
    def __init__(self):
        self._registry: Dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition):
        self._registry[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._registry.get(name)

    def list_tool_names(self) -> List[str]:
        return list(self._registry.keys())

    def execute(self, name: str, **kwargs) -> Dict[str, Any]:
        if name not in self._registry:
            raise ValueError(f"Tool '{name}' is not registered.")
        tool = self._registry[name]
        start_time = time.time()
        try:
            result = tool.handler(**kwargs) if tool.handler else {"status": "noop"}
            elapsed = time.time() - start_time
            return {"status": "SUCCESS", "result": result, "duration_sec": round(elapsed, 4)}
        except Exception as e:
            return {"status": "ERROR", "error": str(e), "duration_sec": round(time.time() - start_time, 4)}

# ---------------------------------------------------------------------
# 4. State & Memory Management
# ---------------------------------------------------------------------
class StateManager:
    """Maintains short-term context and persistent task checkpoints."""
    def __init__(self):
        self.conversation_history: List[AgentMessage] = []
        self.active_plans: Dict[str, ExecutionPlan] = {}
        self.audit_log: List[Dict[str, Any]] = []

    def record_message(self, role: str, content: str, **meta):
        msg = AgentMessage(role=role, content=content, metadata=meta)
        self.conversation_history.append(msg)

    def log_event(self, event_type: str, details: Dict[str, Any]):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "details": details
        }
        self.audit_log.append(entry)

# ---------------------------------------------------------------------
# 5. Production Agent Orchestrator with Human Approval Gate
# ---------------------------------------------------------------------
class ProductionAgentOrchestrator:
    """End-to-end controller coordinating planning, security, execution, and HITL."""
    def __init__(self, llm: LLMProvider, tools: ToolRegistry, state: StateManager):
        self.llm = llm
        self.tools = tools
        self.state = state

    def handle_request(self, user_goal: str, auto_approve_sensitive: bool = False) -> Dict[str, Any]:
        task_id = str(uuid.uuid4())[:8]
        self.state.record_message("user", user_goal, task_id=task_id)
        self.state.log_event("TASK_RECEIVED", {"task_id": task_id, "goal": user_goal})

        # 1. Planning Phase
        tool_names = self.tools.list_tool_names()
        steps = self.llm.generate_plan(user_goal, tool_names)
        plan = ExecutionPlan(task_id=task_id, goal=user_goal, steps=steps, status="IN_PROGRESS")
        self.state.active_plans[task_id] = plan
        self.state.log_event("PLAN_GENERATED", {"task_id": task_id, "steps": steps})

        execution_results = []
        requires_human_approval = False

        # 2. Execution Loop
        for idx, step in enumerate(steps):
            plan.current_step_idx = idx
            tool = self.tools.get(step)

            if tool and tool.is_sensitive:
                if not auto_approve_sensitive:
                    plan.status = "AWAITING_APPROVAL"
                    self.state.log_event("APPROVAL_REQUESTED", {
                        "task_id": task_id,
                        "step": step,
                        "reason": "Sensitive financial or mutating operation."
                    })
                    requires_human_approval = True
                    execution_results.append({
                        "step": step,
                        "status": "HALTED_FOR_APPROVAL",
                        "notice": "Action halted pending authorized manager signature."
                    })
                    break  # Pause execution safely

            # Execute tool if safe or approved
            if tool:
                res = self.tools.execute(step, task_id=task_id)
                execution_results.append({"step": step, "execution": res})
            else:
                # Simulated internal cognitive step
                eval_meta = self.llm.evaluate_decision(step, {"task_id": task_id})
                execution_results.append({"step": step, "status": "COGNITIVE_STEP", "meta": eval_meta})

        if not requires_human_approval:
            plan.status = "COMPLETED"
            self.state.log_event("TASK_COMPLETED", {"task_id": task_id})

        return {
            "task_id": task_id,
            "status": plan.status,
            "steps_planned": len(steps),
            "steps_executed": len(execution_results),
            "execution_log": execution_results,
            "total_tokens": self.llm.total_tokens_consumed
        }

# ---------------------------------------------------------------------
# 6. Demonstration & Verification
# ---------------------------------------------------------------------
# Instantiate components
llm = LLMProvider()
tools = ToolRegistry()
state = StateManager()

# Register sample operational tools
tools.register(ToolDefinition(
    name="retrieve_customer_profile",
    description="Fetches verified KYC customer records from read-replica DB.",
    parameters={"task_id": "str"},
    is_sensitive=False,
    handler=lambda **kw: {"customer_id": "CUST-9821", "name": "Elena Rostova", "tier": "Enterprise VIP"}
))

tools.register(ToolDefinition(
    name="lookup_transaction_history",
    description="Queries transaction ledger for disputed charges.",
    parameters={"task_id": "str"},
    is_sensitive=False,
    handler=lambda **kw: {"tx_id": "TX-44812", "amount": 129.50, "status": "Settled", "merchant": "CloudSaaS Inc"}
))

tools.register(ToolDefinition(
    name="issue_refund_credit",
    description="Mutates core ledger to execute customer refund.",
    parameters={"task_id": "str"},
    is_sensitive=True,  # SENSITIVE FINANCIAL ACTION: Requires HITL
    handler=lambda **kw: {"refund_id": "REF-7719", "amount": 129.50, "status": "EXECUTED"}
))

orchestrator = ProductionAgentOrchestrator(llm, tools, state)

print("=" * 75)
print("RUNNING DEMONSTRATION 1: UNATTENDED RUN (HITL APPROVAL GATE TRIGGERED)")
print("=" * 75)
result_unapproved = orchestrator.handle_request(
    "Customer Elena Rostova requests a $129.50 refund for duplicate charge TX-44812.",
    auto_approve_sensitive=False
)
print(json.dumps(result_unapproved, indent=2))

print("\n" + "=" * 75)
print("RUNNING DEMONSTRATION 2: AUTHORIZED RUN (MANAGER SIGN-OFF GRANTED)")
print("=" * 75)
result_approved = orchestrator.handle_request(
    "Customer Elena Rostova requests a $129.50 refund for duplicate charge TX-44812.",
    auto_approve_sensitive=True
)
print(json.dumps(result_approved, indent=2))

print("\nAUDIT LOG ENTRIES RECORDED:")
for entry in state.audit_log[-4:]:
    print(f"[{entry['timestamp']}] {entry['event_type']} -> {entry['details']}")
'''))

    return cells
