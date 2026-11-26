"""
build_day85/module06_orchestration_patterns.py
Part 3: Advanced Agentic Application Engineering
Chapter 8: Advanced Agent Orchestration Patterns
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 8 Overview
    cells.append(('markdown', r"""---
# PART 3 — ADVANCED AGENTIC APPLICATION ENGINEERING

## Chapter 8: Advanced Agent Orchestration Patterns

### 8.1 The Landscape of Agentic Orchestration
Orchestration is the foundational engine of agentic AI. It determines how autonomous agents decompose goals, share context, delegate tasks, synchronize parallel outputs, and recover from failures. 

A single monolithic prompt is fundamentally incapable of solving complex enterprise workflows. Instead, modern agent architectures employ one or more of **10 Canonical Orchestration Patterns**:

1. **Sequential Workflow (Linear Pipeline)**
2. **Parallel Workflow (Fan-Out / Fan-In)**
3. **Supervisor-Worker Architecture (Centralized Delegation)**
4. **Planner-Executor Architecture (Decoupled Reasoning)**
5. **Hierarchical Agent Architecture (Multi-Tier Tree)**
6. **Event-Driven Workflow (Pub/Sub Reactive)**
7. **State-Machine-Based Orchestration (Deterministic FSM)**
8. **Conditional Workflow (Branching Dynamic Routing)**
9. **Human-in-the-Loop Workflow (Approval Gates & Interrupts)**
10. **Multi-Agent Collaboration (Consensus & Peer Debate)**

---

### 8.2 Architectural Deep Dives for the 10 Patterns

#### 1. Sequential Agent Workflow
Agents execute in a linear chain where output of Agent $N$ becomes input to Agent $N+1$.
- **Strengths:** Maximum determinism, simple state tracing, low cognitive overhead.
- **Limitations:** High end-to-end latency ($O(\sum t_i)$), single point of failure.
- **When to Use:** Ordered transformation pipelines (e.g., Raw Text $\rightarrow$ Translation $\rightarrow$ Summary $\rightarrow$ Formatting).

```mermaid
flowchart LR
    A["Agent 1 (Extract)"] --> B["Agent 2 (Transform)"] --> C["Agent 3 (Summarize)"]
```

#### 2. Parallel Agent Workflow (Fan-Out / Fan-In)
A coordinator dispatches independent subtasks simultaneously across multiple worker agents, then aggregates results.
- **Strengths:** Drastic latency reduction ($O(\max t_i)$), high throughput.
- **Limitations:** Requires independent, decoupled sub-problems; aggregation complexity.
- **When to Use:** Multi-source competitive research, parallel document parsing, independent security scans.

```mermaid
flowchart TD
    Coord["Coordinator (Fan-Out)"] --> W1["Worker 1 (Sec Scan)"]
    Coord --> W2["Worker 2 (Perf Scan)"]
    Coord --> W3["Worker 3 (Lint Scan)"]
    W1 --> Agg["Aggregator (Fan-In)"]
    W2 --> Agg
    W3 --> Agg
```

#### 3. Supervisor-Worker Architecture
A central Supervisor dynamically delegates work to specialized workers, inspects worker outputs, and decides whether to re-delegate or finalize.
- **Strengths:** Flexible task allocation, dynamic quality control.
- **Limitations:** Supervisor can become a cognitive bottleneck or single failure point.
- **When to Use:** Customer support triage, IT service management, incident response.

```mermaid
flowchart TD
    Sup["Supervisor Agent"] <--> W1["Billing Worker"]
    Sup <--> W2["Tech Support Worker"]
    Sup <--> W3["Retention Worker"]
```

#### 4. Planner-Executor Architecture
Decomposes problem into two distinct cognitive roles: the **Planner** generates an end-to-end subtask plan without calling tools; the **Executor** consumes the plan and runs tools step-by-step.
- **Strengths:** Isolates strategic foresight from tactical tool calling; reduces context bloat.
- **Limitations:** Brittle if environment changes during execution unless replanning is supported.
- **When to Use:** Complex multi-step reasoning, automated data science, software refactoring.

```mermaid
flowchart LR
    Plan["Planner Agent (Generates DAG)"] --> Exec["Executor Agent (Calls Tools)"] --> Eval["Evaluator (Trigger Replan?)"]
    Eval -.->|Deviation Detected| Plan
```

#### 5. Hierarchical Agent Architecture
Multi-tiered management hierarchy where executive agents delegate to domain managers, who in turn delegate to tactical workers.
- **Strengths:** Scalable to massive enterprise domains; encapsulates departmental context.
- **Limitations:** High token consumption, potential communication drift across tiers.
- **When to Use:** Enterprise intelligence platforms, full-stack software development teams.

```mermaid
flowchart TD
    VP["Executive Agent"] --> M1["Data Science Manager"]
    VP --> M2["Engineering Manager"]
    M1 --> W1["Feature Engineer"]
    M1 --> W2["Model Trainer"]
    M2 --> W3["Frontend Dev"]
    M2 --> W4["Backend Dev"]
```

#### 6. Event-Driven Workflows
Agents react asynchronously to messages published to an in-memory event bus or topic broker.
- **Strengths:** Decoupled producers and consumers, reactive to real-time events.
- **Limitations:** Non-deterministic execution order; challenging distributed tracing.
- **When to Use:** Fraud alerting, autonomous IoT monitoring, multi-agent game simulations.

```mermaid
flowchart LR
    Event["Event Stream (e.g. FraudAlert)"] --> Bus["In-Memory Event Bus"]
    Bus --> A1["Audit Agent"]
    Bus --> A2["Notification Agent"]
    Bus --> A3["Account Lock Agent"]
```

#### 7. State-Machine-Based Orchestration (FSM)
Orchestration governed by explicit states and deterministic transition rules ($S_i \times E \rightarrow S_j$).
- **Strengths:** 100% formal predictability, impossibility of invalid state transitions.
- **Limitations:** Inflexible when encountering un-modeled real-world states.
- **When to Use:** Regulatory compliance flows, contract signing, financial settlements.

```mermaid
stateDiagram-v2
    [*] --> DRAFT
    DRAFT --> REVIEW : Submit
    REVIEW --> REJECTED : Issues Found
    REJECTED --> DRAFT : Revise
    REVIEW --> APPROVED : All Pass
    APPROVED --> [*]
```

#### 8. Conditional Workflow (Dynamic Branching)
A router agent evaluates intermediate results and dynamically steers execution down disparate sub-DAGs.
- **Strengths:** Minimizes wasted tokens by invoking expensive agents only when conditions warrant.
- **Limitations:** Complex graph topologies can become difficult to debug.
- **When to Use:** Tiered customer escalation, loan underwriting, technical issue triage.

```mermaid
flowchart TD
    Router{"Router Agent<br/>(Risk Assessment)"} -->|Low Risk| Fast["Fast-Track Approval"]
    Router -->|Medium Risk| Standard["Standard Underwriting"]
    Router -->|High Risk| Fraud["Fraud Investigation Unit"]
```

#### 9. Human-in-the-Loop (HITL) Workflow
Execution pauses at predefined risk boundaries, serializing state and awaiting human review before resuming.
- **Strengths:** Absolute risk mitigation for high-consequence operations.
- **Limitations:** Human availability dictates end-to-end SLA.
- **When to Use:** Medical treatment recommendations, production code deployment, ledger writes.

```mermaid
flowchart LR
    Agent["Autonomous Agent"] --> Gate{"Approval Gate<br/>(Value > $1000?)"}
    Gate -->|Yes| Human["Human Reviewer (UI/Email)"]
    Gate -->|No| Auto["Auto-Execute"]
    Human -->|Approved| Auto
    Human -->|Rejected| Abort["Abort & Log"]
```

#### 10. Multi-Agent Collaboration (Consensus / Debate)
Multiple agents with diverse personas or inductive biases critique each other's outputs until converging on consensus.
- **Strengths:** Dramatically reduces individual model hallucinations; surfaces edge cases.
- **Limitations:** Multiplied token costs ($N \times \text{turns}$); possibility of circular debates.
- **When to Use:** Code security review, strategic forecasting, medical diagnosis consensus.

```mermaid
flowchart LR
    A1["Optimistic Agent"] <--> A2["Critical Adversary"]
    A1 --> Judge["Consensus Arbiter"]
    A2 --> Judge
    Judge --> Out["Synthesized Decision"]
```
"""))

    # Executable Code Cell: Practical Python Implementations of All 10 Patterns
    cells.append(('code', r'''# =====================================================================
# Chapter 8: Practical Implementations of All 10 Orchestration Patterns
# Pure Python, Modular, Deterministic, and Executable.
# =====================================================================

import time
import concurrent.futures
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass

print("=" * 80)
print("EXECUTING PRACTICAL DEMONSTRATIONS OF ALL 10 ORCHESTRATION PATTERNS")
print("=" * 80)

# ---------------------------------------------------------------------
# Pattern 1: Sequential Agent Workflow
# ---------------------------------------------------------------------
def pattern_1_sequential(raw_input: str) -> str:
    def agent_clean(text: str) -> str: return text.strip().lower()
    def agent_extract(text: str) -> List[str]: return [w for w in text.split() if len(w) > 3]
    def agent_format(words: List[str]) -> str: return " -> ".join(words)

    step1 = agent_clean(raw_input)
    step2 = agent_extract(step1)
    step3 = agent_format(step2)
    return step3

res1 = pattern_1_sequential("  Enterprise AI Product Architecture Workflow  ")
print(f"[Pattern 1 Sequential] Result: {res1}")

# ---------------------------------------------------------------------
# Pattern 2: Parallel Agent Workflow (Fan-Out / Fan-In)
# ---------------------------------------------------------------------
def pattern_2_parallel(target_url: str) -> Dict[str, Any]:
    def scan_security(target: str) -> Dict[str, str]:
        time.sleep(0.01)
        return {"check": "security", "status": "PASS", "cwe_count": 0}

    def scan_performance(target: str) -> Dict[str, str]:
        time.sleep(0.01)
        return {"check": "performance", "p95_ms": 42}

    def scan_compliance(target: str) -> Dict[str, str]:
        time.sleep(0.01)
        return {"check": "compliance", "gdpr": "VERIFIED"}

    # Parallel dispatch using ThreadPoolExecutor
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        f_sec = executor.submit(scan_security, target_url)
        f_perf = executor.submit(scan_performance, target_url)
        f_comp = executor.submit(scan_compliance, target_url)

        results = {
            "security": f_sec.result(),
            "performance": f_perf.result(),
            "compliance": f_comp.result()
        }
    return results

res2 = pattern_2_parallel("https://api.enterprise.corp/v1")
print(f"[Pattern 2 Parallel] Results Fan-In: {list(res2.keys())}")

# ---------------------------------------------------------------------
# Pattern 3: Supervisor-Worker Architecture
# ---------------------------------------------------------------------
def pattern_3_supervisor(ticket_category: str) -> str:
    workers = {
        "BILLING": lambda: "Worker-Billing resolved invoice adjustment.",
        "TECH": lambda: "Worker-Tech dispatched container restart.",
        "SECURITY": lambda: "Worker-Sec revoked compromised API key."
    }
    # Supervisor dynamically selects worker
    selected_worker = workers.get(ticket_category, lambda: "Supervisor routed to human queue.")
    return selected_worker()

res3 = pattern_3_supervisor("SECURITY")
print(f"[Pattern 3 Supervisor] Output: {res3}")

# ---------------------------------------------------------------------
# Pattern 4: Planner-Executor Architecture
# ---------------------------------------------------------------------
def pattern_4_planner_executor(goal: str) -> List[str]:
    # Planner phase
    plan = ["fetch_dataset", "compute_statistics", "export_pdf_report"]
    # Executor phase
    execution_trail = []
    for step in plan:
        execution_trail.append(f"EXECUTED_TOOL({step})")
    return execution_trail

res4 = pattern_4_planner_executor("Generate quarterly KPI audit")
print(f"[Pattern 4 Planner-Executor] Trail: {res4}")

# ---------------------------------------------------------------------
# Pattern 5: Hierarchical Agent Architecture
# ---------------------------------------------------------------------
def pattern_5_hierarchical() -> Dict[str, Any]:
    def tactical_worker_a(): return "Data Preprocessed (1000 rows)"
    def tactical_worker_b(): return "Baseline Model Trained (AUC: 0.88)"
    
    def mid_level_manager():
        out_a = tactical_worker_a()
        out_b = tactical_worker_b()
        return {"ml_report": f"{out_a} | {out_b}"}
        
    def executive_director():
        sub_report = mid_level_manager()
        return {"executive_decision": "DEPLOY_TO_CANARY", "details": sub_report}

    return executive_director()

res5 = pattern_5_hierarchical()
print(f"[Pattern 5 Hierarchical] Executive Directive: {res5['executive_decision']}")

# ---------------------------------------------------------------------
# Pattern 6: Event-Driven Workflow
# ---------------------------------------------------------------------
class EventBus:
    def __init__(self):
        self.subscribers: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}

    def subscribe(self, event_type: str, handler: Callable[[Dict[str, Any]], None]):
        self.subscribers.setdefault(event_type, []).append(handler)

    def publish(self, event_type: str, data: Dict[str, Any]):
        for handler in self.subscribers.get(event_type, []):
            handler(data)

def pattern_6_event_driven() -> List[str]:
    bus = EventBus()
    event_log = []

    bus.subscribe("HIGH_CPU_ALERT", lambda d: event_log.append(f"Agent-Scaler added {d['nodes']} nodes"))
    bus.subscribe("HIGH_CPU_ALERT", lambda d: event_log.append(f"Agent-Notifier paged on-call: {d['severity']}"))

    bus.publish("HIGH_CPU_ALERT", {"nodes": 3, "severity": "P1"})
    return event_log

res6 = pattern_6_event_driven()
print(f"[Pattern 6 Event-Driven] Handled Events: {res6}")

# ---------------------------------------------------------------------
# Pattern 7: State-Machine-Based Orchestration (FSM)
# ---------------------------------------------------------------------
class ProposalFSM:
    def __init__(self):
        self.state = "DRAFT"
        self.valid_transitions = {
            "DRAFT": ["SUBMITTED"],
            "SUBMITTED": ["REVIEW_PASS", "REVIEW_FAIL"],
            "REVIEW_PASS": ["SIGNED"],
            "REVIEW_FAIL": ["DRAFT"]
        }

    def transition(self, next_state: str) -> bool:
        if next_state in self.valid_transitions.get(self.state, []):
            self.state = next_state
            return True
        return False

fsm = ProposalFSM()
t1 = fsm.transition("SUBMITTED")
t2 = fsm.transition("REVIEW_PASS")
t3 = fsm.transition("SIGNED")
print(f"[Pattern 7 FSM] Final State: {fsm.state} (Transitions Valid: {t1 and t2 and t3})")

# ---------------------------------------------------------------------
# Pattern 8: Conditional Workflow (Dynamic Branching)
# ---------------------------------------------------------------------
def pattern_8_conditional(transaction_amount: float) -> str:
    if transaction_amount < 100.0:
        return "Fast-Track Auto-Settled"
    elif transaction_amount < 5000.0:
        return "Standard Risk Scoring Evaluated"
    else:
        return "Dispatched to High-Risk Compliance Agent"

res8 = pattern_8_conditional(12500.0)
print(f"[Pattern 8 Conditional] Routing: {res8}")

# ---------------------------------------------------------------------
# Pattern 9: Human-in-the-Loop (HITL) Workflow
# ---------------------------------------------------------------------
def pattern_9_hitl(action: str, amount: float, human_approval_given: bool) -> str:
    if amount > 1000.0 and not human_approval_given:
        return "HALTED: Requires Human Manager Signature"
    return f"ACTION_EXECUTED({action}, amount=${amount:.2f})"

res9_blocked = pattern_9_hitl("WIRE_TRANSFER", 5000.0, human_approval_given=False)
res9_cleared = pattern_9_hitl("WIRE_TRANSFER", 5000.0, human_approval_given=True)
print(f"[Pattern 9 HITL] Unapproved: {res9_blocked}")
print(f"[Pattern 9 HITL] Approved:   {res9_cleared}")

# ---------------------------------------------------------------------
# Pattern 10: Multi-Agent Collaboration (Consensus / Debate)
# ---------------------------------------------------------------------
def pattern_10_collaboration(proposal: str) -> Dict[str, Any]:
    agent_pro = {"stance": "SUPPORT", "argument": "Increases conversion rate by 14%."}
    agent_con = {"stance": "OPPOSE", "argument": "Increases database write load by 22%."}
    
    # Arbiter consensus agent evaluates trade-offs
    arbiter_decision = {
        "status": "APPROVED_WITH_MODIFICATION",
        "compromise": "Adopt proposal with 60-second read-through caching to mitigate write load."
    }
    return {
        "pro": agent_pro,
        "con": agent_con,
        "consensus": arbiter_decision
    }

res10 = pattern_10_collaboration("Enable real-time recommendation updates")
print(f"[Pattern 10 Consensus] Arbiter Verdict: {res10['consensus']['status']}")
'''))

    # Markdown Section: Summary Comparison Table
    cells.append(('markdown', r"""### 8.3 Master Orchestration Pattern Comparison Matrix

| Pattern | Flow Control | Latency Profile | Complexity | Fault Tolerance | Best Suited Enterprise Applications |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Sequential** | Deterministic Chain | High ($O(\sum t_i)$) | Low | Low (Single failure halts) | Document transformation, ETL data cleansing |
| **2. Parallel** | Fan-Out / Fan-In | Low ($O(\max t_i)$) | Medium | High (Isolated worker failure) | Multi-vendor research, static code security scans |
| **3. Supervisor-Worker** | Centralized Dynamic | Medium | Medium | Medium | IT Helpdesk triage, customer dispute resolution |
| **4. Planner-Executor** | Plan DAG $\rightarrow$ Execution | Medium-High | High | Medium (Requires replanning) | Automated data science, complex bug refactoring |
| **5. Hierarchical** | Multi-Tier Tree | High | High | High (Domain isolation) | Enterprise business intelligence, autonomous R&D |
| **6. Event-Driven** | Asynchronous Pub/Sub | Very Low | High | Very High (Decoupled bus) | Real-time fraud detection, microservice alerts |
| **7. State Machine (FSM)**| Explicit State Transitions | Low | Low-Medium | Very High (Deterministic guards) | Regulatory compliance, loan settlement, contracts |
| **8. Conditional** | Dynamic Branching | Low-Medium | Medium | Medium | Tiered underwriting, adaptive customer escalation |
| **9. Human-in-the-Loop** | Approval Interrupt Gates | Constrained by Human | Medium | Maximum (Zero unauthorized risk) | Wire transfers > $1k, clinical diagnoses, PR merge |
| **10. Multi-Agent Debate**| Adversarial Consensus | High | High | High (Cross-model validation) | Architectural review, critical medical triage |
"""))

    return cells
