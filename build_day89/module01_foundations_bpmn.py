"""
build_day89/module01_foundations_bpmn.py
PART 1 — Foundations of Intelligent Business Automation
PART 2 — Business Process Modeling and BPMN
"""

def get_cells():
    cells = []

    # Title, Learning Objectives & Table of Contents
    cells.append(('markdown', r"""# Week 13 – Day 89: Advanced AI Business Automation and Intelligent Workflow Platforms

---

## Learning Objectives
By the end of this notebook, you will be able to:
1. Distinguish between traditional automation, RPA, workflow engines, BPM, AI automation, and governed agentic automation.
2. Model enterprise processes in **BPMN 2.0** and translate diagrams into stateful, checkpointed Python workflows.
3. Build a reusable Python `WorkflowEngine` supporting DAG scheduling, retries, checkpoints, recovery, and human-in-the-loop (HITL) approvals.
4. Implement offline **AI-powered CRM** (ML lead scoring, churn detection, email drafting) and **ERP** (inventory, procurement, finance) connectors.
5. Engineer an **Intelligent Document Processing (IDP)** pipeline with classification, extraction, PO matching, duplicate checks, and confidence-gated human review.
6. Automate five end-to-end enterprise processes (**Purchase-to-Pay**, **Order-to-Cash**, **Employee Onboarding**, **Customer Support**, **Invoice Automation**).
7. Orchestrate bounded, permission-controlled **multi-agent business workflows** and integrate via REST/webhook event simulations.
8. Perform **process mining**, calculate **automation ROI / TCO**, enforce **security & RBAC controls**, and build a full **SQLite-backed Enterprise Automation Capstone**.

---

## Table of Contents
- **Part 1**: Foundations of Intelligent Business Automation
- **Part 2**: Business Process Modeling and BPMN (5 Visualized Workflows)
- **Part 3**: Workflow Engines and Orchestration (10 Core Classes + Recovery Demo)
- **Part 4**: AI-Powered CRM Automation (`CRMConnector` + ML Lead Scoring)
- **Part 5**: ERP Systems and Enterprise Integration (`ERPConnector` + 10 Operations)
- **Part 6**: Intelligent Document Processing (`DocumentProcessor` + PO Matching)
- **Part 7**: End-to-End Business Process Automation (5 Complete Workflows)
- **Part 8**: Agentic AI for Business Automation (`SupervisorAgent` + Bounded Tools)
- **Part 9**: Business Data Integration and Automation APIs
- **Part 10**: Process Mining and Business Intelligence (Event Logs + Matplotlib)
- **Part 11**: Business Automation Metrics and ROI Calculator
- **Part 12**: Security, Governance, and Responsible Automation
- **Part 13**: Advanced Capstone — Intelligent Enterprise Operations & Business Automation Platform
- **Part 14**: Optional Practical Integrations Guide
- **Part 15**: Reusable Business Automation Engineering Toolkit (28 Classes + Tests)
- **Part 16**: Debugging and Troubleshooting (42 Scenarios + Lab)
- **Part 17**: Practical Exercises (52 Exercises + Separate Solutions)
- **Part 18**: Advanced Projects and Challenges (10 Projects)
- **Part 19**: Interview Preparation (62 Q&As)
- **Part 20**: Cheat Sheets and Reference Guide (12 Sections)
- **Part 21**: Final Mastery Examination (30 Questions + Separate Answer Key + Rubric)
- **Part 22**: Summary, Portfolio Checklist & Day 90 Preview
"""))

    # Environment Setup
    cells.append(('code', r'''"""
Environment Verification & Global Reproducibility Setup
"""
import sys
import sqlite3
import platform
import numpy as np
import pandas as pd
import matplotlib
import sklearn

GLOBAL_SEED = 42
rng = np.random.default_rng(GLOBAL_SEED)

print("Day 89 Environment Ready:")
print(f"  Python      : {sys.version.split()[0]} ({platform.system()})")
print(f"  SQLite      : {sqlite3.sqlite_version}")
print(f"  NumPy       : {np.__version__}")
print(f"  Pandas      : {pd.__version__}")
print(f"  Matplotlib  : {matplotlib.__version__}")
print(f"  Scikit-Learn: {sklearn.__version__}")
print(f"  Seed        : {GLOBAL_SEED}")
'''))

    # PART 1 Markdown
    cells.append(('markdown', r"""---
# PART 1 — Foundations of Intelligent Business Automation

### 1.1 Core Definitions
1. **Business Process Automation (BPA)**: Using software systems to execute repeatable multi-step business workflows (e.g., invoice routing, employee onboarding) with minimal manual effort, reducing cycle time and human data-entry errors.
2. **Intelligent Automation (IA)**: Combining BPA/workflows with AI capabilities (Machine Learning, NLP, OCR/IDP, and predictive scoring) so processes can handle *unstructured inputs* (PDFs, emails, support tickets) and *probabilistic decisions*.
3. **AI-Powered Business Process Automation**: Embedding AI models directly inside operational systems (CRM, ERP, Ticketing) with governance, confidence thresholds, and human oversight so workflows adapt dynamically while preserving enterprise auditability.

### 1.2 Automation Spectrum Comparison
| Paradigm | How It Works | Strengths | Limitations | Typical Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Traditional Automation** | Hardcoded scripts / cron jobs / SQL triggers | Fast, deterministic, low cost | Brittle if formats or rules change | Nightly CSV database sync |
| **Robotic Process Automation (RPA)** | UI bots clicking legacy desktop/web screens | Integrates legacy apps with no APIs | Breaks when UI layout shifts; poor with unstructured text | Copying data from old ERP screen to web form |
| **Workflow Automation** | Explicit DAG/state-machine task orchestration | Retries, branching, SLAs, human approvals | Requires structured triggers & predefined paths | Expense approval routing |
| **Business Process Management (BPM)** | Lifecycle discipline: model (BPMN), execute, monitor, optimize | End-to-end visibility across departments | Heavy governance setup if over-engineered | Cross-org compliance workflows |
| **AI Automation** | Adds ML/NLP/IDP classifiers, extractors & predictors | Handles emails, invoices, churn/lead scoring | Probabilistic errors; needs confidence gates | Auto-classifying & extracting vendor PDFs |
| **Agentic AI Automation** | Goal-directed LLM/planner agents invoking bounded tools | Flexible multi-step reasoning across tools | Higher latency/cost; **must** have strict RBAC & HITL gates | Triaging complex customer refund + ERP check |

### 1.3 Deterministic vs. AI-Driven, Rules vs. ML, HITL, and Autonomous Processes
- **Deterministic Workflows vs. AI-Driven Workflows**: Deterministic steps (`if amount > 5000: require_cfo()`) produce identical outputs for identical inputs—ideal for accounting, taxes, and compliance. AI-driven steps (`classify_ticket()`, `score_lead()`) estimate probabilities on ambiguous text/behavioral data.
- **Rule-Based Systems vs. Machine Learning Decisions**: Rules are transparent and immediate (`tenure < 30 days -> onboarding`), whereas ML captures subtle multivariate patterns (e.g., churn risk from usage drop + late tickets) once historical labeled data exists.
- **Human-in-the-Loop (HITL) Automation**: High-risk, low-confidence, or irreversible actions (large wire payouts, terminating accounts, low-confidence OCR invoices) pause automatically at an approval gate until an authorized human signs off.
- **Autonomous Business Processes**: Straight-through processing (STP) only for **low-risk, high-confidence, policy-verified** transactions (e.g., an approved vendor's \$180 recurring invoice matching its PO within \$0.01).

### 1.4 Business Process Discovery & Selecting Processes for Automation
1. **Process Discovery & Mapping**: Interview operators, inspect ERP/CRM event logs, and map every step (`Trigger -> Inputs -> Decisions -> Systems Touched -> Exceptions -> Outputs`).
2. **Automation Suitability Criteria**: Prioritize processes with **high volume**, **standardized/digital triggers**, **frequent manual rework**, **clear SLA pain**, and **measurable error cost**. Avoid automating chaotic, undocumented, or rapidly changing ad-hoc workflows before stabilizing them first.

### 1.5 Benefits, Limitations, Risks, Costs, and Cross-Department Examples
- **Benefits**: 40%–80% faster cycle times, lower error rates, 24/7 execution, full audit trails.
- **Limitations & Risks**: Garbage-in/garbage-out data, silent AI misclassifications, runaway retry loops, unauthorized financial actions if guardrails are skipped.
- **Implementation Costs**: Integration engineering, data cleaning, change management, monitoring, and ongoing maintenance.
- **Department Examples**:
  - *Finance*: 3-way invoice matching (PO + Goods Receipt + Invoice), duplicate detection.
  - *Sales (CRM)*: ML lead scoring, churn alerts, follow-up task scheduling.
  - *HR*: Employee onboarding provisioning, policy verification.
  - *Procurement*: Auto-reorder triggers when stock drops below safety threshold.
  - *Inventory & Operations*: Order-to-cash stock reservation and dispatch tracking.
  - *Customer Service*: Ticket classification, priority routing, KB-grounded draft responses.
"""))

    # PART 2 Markdown: BPMN 2.0 + 5 Visualized Business Processes
    cells.append(('markdown', r"""---
# PART 2 — Business Process Modeling and BPMN

### 2.1 BPMN 2.0 Building Blocks (Beginner to Advanced)
**Business Process Model and Notation (BPMN)** is the global standard visual language bridging business analysts and software engineers:

| Element Category | BPMN Construct | Meaning & Execution Mapping |
| :--- | :--- | :--- |
| **Events** | **Start / End Event** | Process trigger (API/webhook/timer) and terminal completion state |
| | **Intermediate Event** | Mid-process wait (e.g., wait for payment confirmation webhook) |
| | **Timer Event** | Escalate or expire if approval waits > 24 hours |
| | **Error / Escalation Event** | Catch system failures or route exceptions to manager/DLQ |
| | **Compensation Activity** | Undo committed step (e.g., `ReleaseStock`, `RefundPayment`) in Saga rollback |
| **Activities** | **User Task** | Requires human action/approval in UI queue |
| | **Service Task** | Automated API/microservice call (e.g., `ERP.reserve_stock()`) |
| | **Business Rule Task** | Evaluates decision table (`amount > 5000 -> CFO`) |
| | **Script Task** | Executes lightweight transformation logic |
| | **Subprocess** | Reusable nested workflow (e.g., `KYC_Check`) |
| **Gateways** | **Exclusive Gateway (`XOR`)** | Exactly ONE outgoing branch chosen (`approved` vs `rejected`) |
| | **Parallel Gateway (`AND`)** | Splits into concurrent branches and joins until ALL finish |
| | **Inclusive Gateway (`OR`)** | Activates 1 or more branches whose conditions evaluate true |
| | **Event-Based Gateway** | Waits for whichever external event fires first (`PaymentReceived` vs `48h Timeout`) |
| **Flow & Org** | **Sequence / Message Flow** | Control flow within a pool vs. async messages across organizations |
| | **Pools & Swimlanes** | Separates participating systems/departments (`Requester`, `Finance`, `ERP`) |

### 2.2 Translating BPMN Diagrams into Executable Workflows
Each BPMN node compiles cleanly into a Python `WorkflowTask` or `StateMachine` transition:
- **Service/Script Task** -> Python callable (`task.handler`).
- **User Task** -> Task transitioning instance to `WAITING_APPROVAL` until `ApprovalManager.decide()` arrives.
- **XOR Gateway** -> Conditional edge predicate (`lambda ctx: ctx["amount"] > 5000`).
- **AND Gateway** -> DAG fan-out (`dependencies=["task_a", "task_b"]` on join task).
- **Error + Compensation** -> `try/except` + `RetryManager` + compensating rollback stack.

### 2.3 BPMN Process Models (5 Core Enterprise Processes)

#### Process 1: Customer Onboarding (BPMN Swimlane Flow)
```mermaid
flowchart LR
    Start((Start: Signup)) --> V["Service: Validate KYC & Email"]
    V --> G1{XOR: KYC Valid?}
    G1 -- No --> Notify["Service: Request Docs / Reject"] --> EndFail((End: Rejected))
    G1 -- Yes --> AND1((AND Split))
    AND1 --> CRM["Service: Create CRM Account"]
    AND1 --> ERP["Service: Provision Tenant & Quota"]
    CRM & ERP --> AND2((AND Join))
    AND2 --> Welcome["Script: Schedule Onboarding Call"] --> EndOK((End: Active))
```

#### Process 2: Invoice Processing
```mermaid
flowchart LR
    Start((Invoice PDF)) --> IDP["Service: Extract & Classify"]
    IDP --> Dup{XOR: Duplicate?}
    Dup -- Yes --> Reject((End: Duplicate Blocked))
    Dup -- No --> Conf{XOR: Conf >= 0.85?}
    Conf -- No --> Human["User Task: Human Review"] --> Match
    Conf -- Yes --> Match["Service: Match Against PO"]
    Match --> OK{XOR: Within Tolerance?}
    OK -- No --> Esc["Escalation: AP Manager"] --> EndHold((End: Disputed))
    OK -- Yes --> Pay["Service: Schedule Payment"] --> EndPaid((End: Scheduled))
```

#### Process 3: Purchase Approval
```mermaid
flowchart LR
    Start((Purchase Request)) --> Rule["Business Rule: Check Budget & Tier"]
    Rule --> G{XOR: Amount > $5,000?}
    G -- No --> Mgr["User: Dept Manager Approval"]
    G -- Yes --> CFO["User: CFO + Manager Approval"]
    Mgr & CFO --> Timer["Timer: 48h Escalation Check"]
    Timer --> App{Approved?}
    App -- Yes --> PO["Service: Issue PO in ERP"] --> EndOK((End))
    App -- No --> EndNo((End: Denied))
```

#### Process 4: Employee Onboarding
```mermaid
flowchart LR
    Start((Offer Signed)) --> Docs["User: Verify ID & Tax Docs"]
    Docs --> HR["User: HR Final Approval"]
    HR --> Split((AND Split))
    Split --> HRIS["Service: Create HRIS Record"]
    Split --> IT["Service: Laptop & Email Setup"]
    Split --> Sec["Service: Assign RBAC Role"]
    HRIS & IT & Sec --> Join((AND Join)) --> End((End: Day-1 Ready))
```

#### Process 5: Customer Support Ticket Resolution
```mermaid
flowchart LR
    Start((Ticket Received)) --> AI["Service: Classify & Priority"]
    AI --> KB["Service: Retrieve KB Answer"]
    KB --> Gate{XOR: High Risk / VIP?}
    Gate -- Yes --> Agent["User: Support Lead Review"] --> Reply
    Gate -- No --> Reply["Service: Send Approved Reply"] --> End((End: Resolved))
```
"""))

    # Part 2 Code Cell: Python-Compatible BPMN Graph Visualizer (Matplotlib)
    cells.append(('code', r'''"""
Part 2 Practical Visualization: Rendering Executable BPMN Process Topology in Python
Uses Matplotlib (single figure, default styles) to inspect nodes, swimlanes, and control flow.
"""
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

def render_bpmn_process_map(title: str, nodes: List[Tuple[str, float, float, str]], edges: List[Tuple[str, str, str]]):
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    pos: Dict[str, Tuple[float, float]] = {}
    for nid, x, y, label in nodes:
        pos[nid] = (x, y)
        ax.scatter([x], [y], s=420, zorder=3)
        ax.text(x, y + 0.16, label, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    for src, dst, edge_lbl in edges:
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3), zorder=2)
        if edge_lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 - 0.14, edge_lbl, ha="center", va="top", fontsize=7.5)

    ax.set_title(title)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-0.6, 1.8)
    ax.axis("off")
    plt.tight_layout()

# Visualize Process 2 (Invoice Processing) as a Python-compatible graph
bpmn_nodes = [
    ("start", 0.0, 0.6, "Start\n(PDF)"),
    ("extract", 1.1, 0.6, "IDP Extract\n(Service)"),
    ("gw_conf", 2.2, 0.6, "XOR Gate\n(Conf>=0.85)"),
    ("review", 3.3, 1.15, "Human Review\n(User Task)"),
    ("match", 3.3, 0.15, "PO Match\n(Service)"),
    ("pay", 4.7, 0.6, "Schedule Pay\n(End)"),
]
bpmn_edges = [
    ("start", "extract", ""),
    ("extract", "gw_conf", ""),
    ("gw_conf", "review", "Low Conf"),
    ("gw_conf", "match", "High Conf"),
    ("review", "match", "Approved"),
    ("match", "pay", "Matched"),
]
render_bpmn_process_map("BPMN Executable Topology: Intelligent Invoice Processing", bpmn_nodes, bpmn_edges)
print("Rendered BPMN topology graph with", len(bpmn_nodes), "nodes and", len(bpmn_edges), "sequence flows.")
'''))

    return cells
