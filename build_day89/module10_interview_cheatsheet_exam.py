"""
build_day89/module10_interview_cheatsheet_exam.py
PART 19 — Interview Preparation (62 Q&As)
PART 20 — Cheat Sheets and Reference Guide (12 Sections)
PART 21 — Final Mastery Examination (30 Questions + Answer Key + Rubric)
PART 22 — Summary, Portfolio Checklist & Day 90 Preview
"""

def get_cells():
    cells = []

    # PART 19 Markdown — Interview Q&A
    cells.append(('markdown', r"""---
# PART 19 — Interview Preparation (62 Q&As)

### Foundations & Architecture (1–12)

**Q1: What is the difference between BPA and Intelligent Automation?**
**A:** BPA automates predefined, rule-based workflows (e.g., routing invoices by amount). Intelligent Automation adds AI/ML — handling unstructured data, making predictions, and adapting to new patterns — while maintaining human oversight for high-risk decisions.

**Q2: Explain the difference between RPA and AI-powered automation.**
**A:** RPA automates repetitive UI-level tasks (screen scraping, form filling) using recorded scripts. AI-powered automation processes unstructured data (documents, emails), makes predictions (lead scoring, churn), and handles exceptions that RPA can't.

**Q3: What is a workflow engine and how does it differ from a task scheduler?**
**A:** A workflow engine manages *stateful*, multi-step business processes with branching, approvals, retries, and checkpoints. A task scheduler simply runs jobs at defined times without state management or complex dependencies.

**Q4: Explain DAG-based workflow scheduling.**
**A:** Tasks form a Directed Acyclic Graph where edges represent dependencies. The scheduler identifies "ready" tasks (all dependencies completed) and executes them, ensuring correct ordering without cycles.

**Q5: What is BPMN and why is it important?**
**A:** Business Process Model and Notation is a standardised visual language for modelling business processes. It bridges business analysts and engineers, enabling direct translation from diagrams to executable workflows.

**Q6: Describe the state machine pattern for workflow instances.**
**A:** Each workflow instance transitions through states: `CREATED → RUNNING → WAITING_APPROVAL → COMPLETED/FAILED`. Invalid transitions are blocked (e.g., `COMPLETED → RUNNING`), ensuring consistent lifecycle management.

**Q7: What is checkpointing and why does it matter?**
**A:** Checkpointing persists workflow state (completed tasks, context) after each step. If the system crashes, the workflow resumes from the last checkpoint rather than re-executing completed (possibly side-effecting) steps.

**Q8: Explain the Saga pattern for distributed transactions.**
**A:** Instead of a distributed two-phase commit, each step has a *compensation* (undo) action. If step 3 fails, compensations for steps 2 and 1 are executed in reverse order, achieving eventual consistency.

**Q9: What is a Dead Letter Queue (DLQ)?**
**A:** A DLQ stores messages/tasks that repeatedly fail processing after exhausting retries. Operations teams inspect the DLQ, fix root causes, and replay the failed items.

**Q10: How do you decide which processes to automate?**
**A:** Prioritise processes with: high volume, standardised inputs, clear rules, measurable error costs, digital triggers, and significant manual rework. Avoid automating chaotic, undocumented, or rapidly changing processes.

**Q11: What is Human-in-the-Loop (HITL) automation?**
**A:** HITL pauses workflows at critical decision points for human review. It's essential for high-risk actions (large payments, terminations) or low-confidence AI outputs where automated decisions could cause significant harm.

**Q12: Explain multi-tenancy in SaaS automation.**
**A:** Multi-tenancy isolates data per customer (tenant) in a shared infrastructure. Common approaches: shared DB with `tenant_id` column (cost-effective), schema-per-tenant, or database-per-tenant (strongest isolation).

### CRM & Lead Scoring (13–22)

**Q13: How does ML lead scoring differ from rule-based scoring?**
**A:** Rule-based scoring uses transparent business thresholds (e.g., company size > 500 → +20 points). ML scoring learns multivariate patterns from historical conversion data, capturing subtle feature interactions that rules miss.

**Q14: What features would you include in a lead scoring model?**
**A:** Company size, website visits, demo requests, email engagement (opens, clicks), estimated budget, industry, previous interactions, content downloads, and time since first contact.

**Q15: How do you evaluate a lead scoring model?**
**A:** Use train/test split with stratification. Key metrics: ROC-AUC (ranking quality), precision-recall (at the operational threshold), and calibration (predicted probability ≈ actual conversion rate).

**Q16: Explain customer churn prediction.**
**A:** Identify customers likely to cancel by analysing signals: declining login frequency, increasing support tickets, low feature adoption, approaching contract renewal. Flag high-risk accounts for proactive Customer Success outreach.

**Q17: What is Customer Lifetime Value (CLV)?**
**A:** CLV estimates the total revenue a customer will generate over their entire relationship. Formula: `CLV = MRR × Expected Lifetime × Gross Margin`. Used for acquisition budgeting and retention prioritisation.

**Q18: How would you segment customers for different automation treatments?**
**A:** Segment by revenue tier (Enterprise/Mid-Market/SMB), engagement level, churn risk, and industry. Each segment gets tailored workflows: Enterprise → executive check-ins, SMB → self-service automation.

**Q19: Describe a CRM integration architecture.**
**A:** REST APIs for real-time operations, webhooks for event-driven updates (deal stage changes), batch sync for nightly reconciliation, and CDC for analytics pipelines.

**Q20: How do you handle CRM data quality issues in automation?**
**A:** Validation rules at ingestion, deduplication (fuzzy matching on company name + email domain), null/missing value imputation, and periodic data quality audits with automated alerts.

**Q21: What is pipeline forecasting?**
**A:** Estimating future revenue by multiplying deal value by stage-specific close probability: `Forecast = Σ (deal_value × stage_probability)`. Stages: Qualified (20%), Proposal (50%), Negotiation (75%), Closed-Won (100%).

**Q22: How do you automate follow-up sequences?**
**A:** Trigger time-based email sequences (Day 1: welcome, Day 3: value prop, Day 7: case study, Day 14: demo invite) based on lead score and engagement signals. Adjust cadence based on responses.

### ERP & Integration (23–32)

**Q23: What is an ERP system and what modules does it cover?**
**A:** Enterprise Resource Planning — a unified system of record covering Finance, Procurement, Inventory, Sales Orders, HR, Payroll, Manufacturing, and Supply Chain. It ensures data consistency across departments.

**Q24: Explain the Purchase-to-Pay (P2P) process.**
**A:** Requisition → Budget Approval → PO Issuance → Goods Receipt → 3-Way Match (PO + Receipt + Invoice) → Payment Scheduling. Each step has validation, approval gates, and exception handling.

**Q25: What is 3-way matching in AP?**
**A:** Comparing Purchase Order, Goods Receipt, and Vendor Invoice to ensure quantities and amounts align within tolerance. Mismatches are flagged for AP clerk review or automatic rejection.

**Q26: Describe event-driven integration architecture.**
**A:** Systems publish events (OrderConfirmed, InvoicePaid) to a message broker. Subscribing services react independently — e.g., OrderConfirmed triggers ReserveStock, CreateInvoice, and NotifyCustomer in parallel.

**Q27: How do you handle data mapping between systems?**
**A:** Create a canonical data model. Build bidirectional mappers: `CRM.account_id ↔ ERP.customer_code`, `CRM.deal_value ↔ ERP.order_total`. Handle type conversions, null defaults, and versioning.

**Q28: What is Change Data Capture (CDC)?**
**A:** CDC tracks row-level changes in a database (inserts, updates, deletes) and streams them to downstream systems. Enables near-real-time synchronisation without polling.

**Q29: How do you design for inventory reorder automation?**
**A:** Monitor stock levels against reorder points. When `qty <= reorder_point`, auto-generate a Purchase Order for the preferred supplier with the economic order quantity. Include safety stock buffers.

**Q30: Explain idempotency in integration APIs.**
**A:** An idempotent operation produces the same result regardless of how many times it's called. Critical for retries — e.g., use an `idempotency_key` to prevent duplicate order creation on network retries.

**Q31: What is a webhook retry strategy?**
**A:** Retry failed webhook deliveries with exponential backoff: 1s, 2s, 4s, 8s, up to max retries. After exhausting retries, route to DLQ. Include a unique event ID for idempotency.

**Q32: How do you monitor ERP integration health?**
**A:** Track: API response times (P50/P95/P99), error rates, queue depths, sync lag, data consistency checks (record counts, checksums), and alert on threshold breaches.

### IDP & Document Processing (33–40)

**Q33: What is Intelligent Document Processing (IDP)?**
**A:** IDP automates the lifecycle of business documents: ingestion, classification, field extraction, validation, PO matching, and human review for low-confidence cases.

**Q34: How do you handle low-confidence extractions?**
**A:** Set a confidence threshold (e.g., 0.85). Below threshold → route to human review queue. Above → auto-approve. Track human corrections to improve the extraction model over time.

**Q35: Explain document duplicate detection.**
**A:** Hash the normalised document content (lowercase, trimmed). Check against a set of seen hashes. If the hash exists, block as duplicate. For fuzzy duplicates, use similarity metrics.

**Q36: What is PO matching and why is tolerance important?**
**A:** Matching invoice amounts against Purchase Order amounts. Tolerance (e.g., 2%) accounts for legitimate differences (shipping, taxes, rounding). Exact matching would create excessive false rejections.

**Q37: How do you classify documents without OCR?**
**A:** Use keyword-based classification: count domain-specific keywords per category, weight them, and assign the highest-scoring category. Works well for structured text; OCR needed for scanned images.

**Q38: Describe an IDP pipeline architecture.**
**A:** Ingestion → Pre-processing (normalise, clean) → Classification → Template Selection → Field Extraction → Validation (business rules, dedup) → PO Matching → Confidence Gating → Human Review / Auto-Approve → Post to ERP.

**Q39: How do you measure IDP accuracy?**
**A:** Field-level accuracy (% of correctly extracted fields), document-level accuracy (all fields correct), classification accuracy, and straight-through processing rate (% auto-approved without human review).

**Q40: What are common IDP failure modes?**
**A:** Poor scan quality, non-standard layouts, handwritten text, multilingual documents, tables that break regex patterns, and merged/split pages. Each requires specialised handling or fallback to human review.

### Agentic AI & Security (41–52)

**Q41: What is an agentic AI system in business automation?**
**A:** An AI agent that receives a goal, plans a sequence of tool calls, executes them with RBAC controls, and adapts based on results — combining reasoning with action in a governed, auditable manner.

**Q42: Why is RBAC critical for AI agents?**
**A:** Without RBAC, an agent could perform any action — including destructive ones (deleting data, transferring funds). RBAC ensures agents only access tools explicitly granted to their role, following least-privilege principles.

**Q43: Explain the Supervisor-Worker agent pattern.**
**A:** A Supervisor agent routes requests to specialist Workers (CRM, ERP, IDP). Each Worker has limited tool permissions. The Supervisor handles escalation, error recovery, and cross-worker coordination.

**Q44: How do you prevent an AI agent from executing harmful actions?**
**A:** 1) Strict RBAC tool permissions, 2) Approval gates for high-risk actions, 3) Action budget limits, 4) Audit logging of every action, 5) Sandboxed execution environment, 6) Kill switch for runaway agents.

**Q45: What is PII redaction and why is it necessary?**
**A:** Removing/masking Personally Identifiable Information (SSN, email, phone, credit card) from logs, displays, and storage. Required by GDPR, CCPA, HIPAA. Prevents data breaches and regulatory fines.

**Q46: Explain hash-chain audit logging.**
**A:** Each log entry includes the hash of the previous entry. This creates a tamper-evident chain — modifying any entry breaks the chain, making unauthorized alterations detectable.

**Q47: What is rate limiting and why do automation platforms need it?**
**A:** Rate limiting caps the number of requests per time window per user/agent. Prevents: runaway automation loops, API abuse, denial-of-service, and cost overruns from misconfigured workflows.

**Q48: Describe separation of duties in business automation.**
**A:** No single person/agent should be able to complete a high-risk process alone. Example: One person creates a PO, a different person approves it. Prevents fraud through the maker-checker pattern.

**Q49: How do you handle multi-tenant data isolation?**
**A:** Add `tenant_id` to every table. Enforce `WHERE tenant_id = ?` on all queries. Use parameterised queries (not string interpolation). Test with cross-tenant queries to verify isolation.

**Q50: What is the principle of least privilege?**
**A:** Grant each user, agent, or service only the minimum permissions needed to perform their specific tasks. Regularly audit and revoke unused permissions.

**Q51: How do you audit AI agent decisions?**
**A:** Log: timestamp, agent ID, request, planned actions, actual tool calls with parameters, results, approval decisions, errors, and compensation actions. Store in immutable audit log.

**Q52: What compliance frameworks apply to business automation?**
**A:** SOC 2 (security controls), GDPR/CCPA (data privacy), SOX (financial controls), HIPAA (healthcare data), PCI-DSS (payment data), ISO 27001 (information security). Each imposes specific automation requirements.

### Process Mining & ROI (53–62)

**Q53: What is process mining and how does it differ from BPM?**
**A:** Process mining reconstructs *actual* processes from event logs (data-driven). BPM designs *intended* processes (model-driven). Process mining reveals what really happens vs. what should happen.

**Q54: Explain the three types of process mining.**
**A:** 1) Discovery — reconstruct the process model from logs. 2) Conformance checking — compare actual vs. intended model. 3) Enhancement — improve the model using performance data (bottlenecks, delays).

**Q55: What is a process variant?**
**A:** A unique sequence of steps followed by a subset of cases. Analysing variants reveals: the happy path (most common), exception paths, and rework loops.

**Q56: How do you identify bottlenecks from event logs?**
**A:** Calculate waiting time between consecutive steps per case. Steps with the highest mean/P95 waiting times are bottlenecks. Correlate with case attributes to find root causes.

**Q57: What is straight-through processing (STP) rate?**
**A:** The percentage of cases that complete without human intervention. Higher STP = more efficient automation. Typical targets: 60-80% for invoice processing, 90%+ for simple workflows.

**Q58: How do you calculate automation ROI?**
**A:** `ROI = (Annual Savings - Annual Cost) / Annual Cost × 100%`. Savings include: FTE reduction, error cost avoidance, cycle time value. Costs include: software, integration, training, maintenance.

**Q59: What is Total Cost of Ownership (TCO)?**
**A:** TCO = Initial costs (software, integration, training) + Recurring costs (licenses, maintenance, ops) over the planning horizon (typically 3-5 years).

**Q60: Explain the payback period calculation.**
**A:** `Payback = Total Initial Investment / Monthly Net Savings`. A payback period under 12 months is typically considered a strong business case.

**Q61: What non-financial benefits should you include in an automation business case?**
**A:** Improved accuracy, faster cycle times, 24/7 availability, better compliance, employee satisfaction (less tedious work), scalability, and audit trail completeness.

**Q62: How do you sustain automation ROI over time?**
**A:** Continuous monitoring (process mining), regular model retraining, expanding automation to adjacent processes, maintaining documentation, and investing in platform improvements.
"""))

    # PART 20 Markdown — Cheat Sheets
    cells.append(('markdown', r"""---
# PART 20 — Cheat Sheets and Reference Guide (12 Sections)

### Cheat Sheet 1: Workflow Engine API
```
WorkflowDefinition(workflow_id, name)
  .add_task(WorkflowTask(task_id, name, handler, dependencies, requires_approval, max_retries, condition, compensation))
WorkflowEngine(checkpoints, retries, approvals, logger)
  .register(definition)
  .start(workflow_id, initial_context) → WorkflowInstance
  .submit_approval_and_resume(instance_id, approver, approved) → WorkflowInstance
  .run(instance_id) → WorkflowInstance
```

### Cheat Sheet 2: State Machine Transitions
```
CREATED → RUNNING → WAITING_APPROVAL → RUNNING → COMPLETED
                  → PAUSED_FAILURE → RUNNING (recovery)
                  → FAILED (terminal)
WAITING_APPROVAL → REJECTED (terminal)
```

### Cheat Sheet 3: CRM Operations
```
CRMConnector(seed)
  .leads_df / .customers_df — DataFrames
  .rule_based_lead_score(row) → int (0-100)
  .train_ml_lead_scorer() → {"test_accuracy", "test_roc_auc"}
  .segment_and_score_churn() → DataFrame
  .draft_sales_email(lead_row) → str
```

### Cheat Sheet 4: ERP Operations
```
ERPConnector()
  .inventory.check_stock(sku) → int
  .inventory.adjust_stock(sku, delta) → int
  .inventory.detect_shortages() → List[Dict]
  .po.create_po(supplier, sku, qty, unit_cost) → Dict
  .orders.process_sales_order(customer, sku, qty) → Dict
  .finance.generate_invoice(order_id, customer, amount) → Dict
  .finance.record_payment(invoice_id, amount) → Dict
  .auto_procure_shortages() → List[Dict]
  .business_report() → Dict
```

### Cheat Sheet 5: IDP Pipeline
```
IDPPipeline(confidence_threshold=0.6)
  .process(Document(doc_id, raw_text)) → Document
Document.status: "ingested" → "AUTO_APPROVED" | "NEEDS_HUMAN_REVIEW" | "DUPLICATE_BLOCKED"
Document.fields: {"date", "number", "amount", "customer", "vendor", "po_match"}
```

### Cheat Sheet 6: Security Controls
```
RBACManager().assign_role(user, role) / .check_permission(user, action)
PIIRedactor().redact(text) / .detect_pii(text)
ImmutableAuditLog().append(user, action, resource) / .verify_chain()
RateLimiter(max_req, window_sec).allow(user_id) → bool
```

### Cheat Sheet 7: Agent Orchestration
```
ToolRegistry().register(Tool) / .grant(agent_id, [tools]) / .execute(agent_id, tool, params)
AgentWorker(agent_id, specialty, registry, audit).execute_plan(plan)
SupervisorAgent(registry, audit).route_request(request_text)
```

### Cheat Sheet 8: Process Mining
```
Event Log Schema: case_id, step, step_order, timestamp, variant, department
Cycle Time: max(timestamp) - min(timestamp) per case
Bottleneck: step with highest mean inter-step duration
Variant: unique ordered step sequence per case
```

### Cheat Sheet 9: ROI Calculations
```
ROI = (Savings - Cost) / Cost × 100%
TCO = One-Time Costs + (Annual Costs × Years)
Payback = Initial Investment / Monthly Savings
Error Savings = (Manual_Error% - Auto_Error%) × Volume × Cost_per_Error
```

### Cheat Sheet 10: SQLite Quick Reference
```python
conn = sqlite3.connect(":memory:")  # or "file.db"
conn.execute("CREATE TABLE IF NOT EXISTS ...")
conn.execute("INSERT INTO ... VALUES (?,?)", (val1, val2))
conn.execute("SELECT * FROM t WHERE tenant_id=?", (tid,))
conn.commit()
pd.read_sql("SELECT ...", conn)
```

### Cheat Sheet 11: Pandas One-Liners
```python
df.groupby("col").agg({"val": ["mean", "sum", "count"]})
df.query("score > 0.7 and status == 'active'")
df.pivot_table(values="amount", index="dept", columns="status", aggfunc="sum")
df.merge(other_df, on="key", how="left")
df.apply(lambda row: custom_func(row), axis=1)
```

### Cheat Sheet 12: Common Patterns
```python
# Try/except with fallback
try:
    result = risky_operation()
except SpecificError:
    result = fallback_value

# Guard optional imports
try:
    import fastapi
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

# Context manager for DB
with sqlite3.connect("db.sqlite") as conn:
    conn.execute(...)
```
"""))

    # PART 21 Markdown — Final Exam
    cells.append(('markdown', r"""---
# PART 21 — Final Mastery Examination (30 Questions)

**Instructions**: Answer all 30 questions. Each question is worth equal marks. Write your answers in a separate notebook or document.

### Section A: Conceptual Questions (1–10)
1. Compare and contrast BPA, RPA, and AI-powered automation. Give one real-world example of each.
2. Describe the BPMN elements needed to model a Purchase Approval process with amount-based routing.
3. Explain why checkpointing and compensation are essential in production workflow engines.
4. What is the role of a Dead Letter Queue in workflow orchestration? How should DLQ items be handled?
5. Describe the Supervisor-Worker agent pattern. What are its advantages over a single-agent approach?
6. Why is RBAC more important for AI agents than for traditional automation? Give two specific risks.
7. Explain how process mining can identify automation improvement opportunities.
8. Describe three different multi-tenancy strategies and their trade-offs.
9. What is PII redaction? List four types of PII and explain why each must be protected.
10. How do you calculate automation ROI? What costs and savings should be included?

### Section B: Technical Questions (11–20)
11. Write Python code for a `StateMachine` that validates transitions between CREATED, RUNNING, COMPLETED, and FAILED states.
12. Implement a `RetryManager` class that retries a function up to N times with exponential backoff.
13. Write a function that extracts invoice number and amount from a text string using regex.
14. Implement a `DuplicateDetector` class using SHA-256 hashing.
15. Write a `TaskScheduler` that resolves runnable tasks from a DAG given a set of completed tasks.
16. Implement a `RateLimiter` class with a sliding window algorithm.
17. Write a `PIIRedactor` that masks email addresses and SSNs in text.
18. Implement a simple `ToolRegistry` with RBAC permission checks.
19. Write a function that calculates ROI, TCO, and payback period from given automation scenario parameters.
20. Implement an `ImmutableAuditLog` with hash-chain integrity verification.

### Section C: Design Questions (21–25)
21. Design a multi-tenant SaaS database schema for an IDP platform (tables, relationships, tenant isolation).
22. Design an end-to-end Order-to-Cash workflow with error handling, approvals, and compensation.
23. Design an AI agent architecture for automating customer support with escalation rules.
24. Design a process mining dashboard: what metrics would you show and how would you visualise them?
25. Design a security architecture for a business automation platform (authentication, authorisation, audit, encryption).

### Section D: Case Study (26–30)
**Scenario**: Your company processes 5,000 vendor invoices per month. Currently, 8 FTEs manually extract data, match against POs, and post to the ERP. Error rate is 12%, average cycle time is 3 days, and each error costs $75 to resolve.

26. Calculate the current annual cost of manual processing (assume \$55,000 per FTE).
27. Propose an IDP-based automation solution. What components would you include?
28. Estimate the automation's impact: target error rate 2%, cycle time 2 hours, FTE reduction to 2.
29. Calculate the projected annual savings and 3-year ROI (assume \$45,000/year software + \$25,000 integration + \$10,000 training).
30. What risks could derail this project? Propose mitigation strategies for three risks.
"""))

    # PART 21 Separate Answer Key
    cells.append(('markdown', r"""---
## PART 21 — Answer Key & Rubric

<details>
<summary>Click to expand Answer Key</summary>

### Section A Answers (1–10)

**1.** BPA: Rule-based workflow (e.g., invoice routing by amount). RPA: UI bot (e.g., copying data from legacy ERP to web app). AI: ML-enhanced (e.g., auto-classifying support tickets with NLP).

**2.** Start Event → Service Task (Validate Request) → Exclusive Gateway (Amount > $5,000?) → User Task (Manager Approval) or User Task (CFO Approval) → Service Task (Issue PO) → End Event. Swimlanes: Requester, Manager, CFO, ERP System.

**3.** Checkpointing: Saves state after each step so crashed workflows resume without re-executing side effects (payments, emails). Compensation: Undoes completed steps in reverse order when a later step fails (Saga pattern).

**4.** DLQ stores persistently failed tasks after retry exhaustion. Ops team investigates root cause, fixes the issue, and replays from DLQ. Without DLQ, failed tasks are lost silently.

**5.** Supervisor routes requests to Workers with domain expertise. Advantages: separation of concerns, independent RBAC per worker, easier testing, and fault isolation.

**6.** AI agents can autonomously discover and execute action sequences. Without RBAC: (1) an agent could access financial tools and transfer funds, (2) an agent could delete customer data. Traditional automation follows fixed scripts with known scope.

**7.** Process mining reveals actual execution paths from event logs, identifying: bottlenecks (high waiting times), rework loops, deviations from intended process, and low-automation segments.

**8.** Shared DB with tenant_id (simple, cost-effective, weaker isolation). Schema-per-tenant (moderate isolation, manageable). DB-per-tenant (strongest isolation, highest cost).

**9.** PII: data identifying individuals. SSN (identity theft), email (spam/phishing), phone (harassment), credit card (financial fraud). GDPR, CCPA, HIPAA require protection.

**10.** ROI = (Savings - Cost) / Cost × 100. Savings: FTE reduction, error avoidance, cycle time value. Costs: software, integration, training, maintenance. Include 3-5 year horizon.

### Section B — Rubric
- Each code question: Full marks for working code with type hints and edge case handling. Half marks for pseudocode with correct logic.

### Section C — Rubric
- Each design question: Full marks for complete architecture with components, data flow, error handling, and security considerations. Half marks for partial design.

### Section D Answers (26–30)

**26.** Annual cost = 8 FTEs × \$55,000 = \$440,000. Error cost = 5,000 × 12 × 0.12 × \$75 = \$540,000. Total = \$980,000/year.

**27.** IDP pipeline: Document ingestion → Classification → Field extraction (regex + optional OCR) → Validation → PO matching → Confidence gating → Human review queue → ERP posting. Plus: audit logging, duplicate detection, dashboard.

**28.** New error cost = 5,000 × 12 × 0.02 × \$75 = \$90,000. FTE cost = 2 × \$55,000 = \$110,000. Cycle time: 3 days → 2 hours.

**29.** New annual cost = \$110,000 (FTEs) + \$90,000 (errors) + \$45,000 (software) + \$45,000 × 0.15 (maintenance) = \$251,750. Annual savings = \$980,000 - \$251,750 = \$728,250. 3-year ROI = (\$728,250 × 3 - \$35,000) / (\$251,750 × 3 + \$35,000) × 100 ≈ 175%.

**30.** Risks: (1) Poor document quality → mitigation: pre-processing + human review fallback. (2) Change resistance → mitigation: training + gradual rollout. (3) Integration complexity → mitigation: phased approach, start with one document type.

</details>

### Grading Rubric
| Grade | Score | Description |
|-------|-------|-------------|
| A+ | 90-100% | Exceptional understanding with practical implementation skills |
| A | 80-89% | Strong understanding with minor gaps |
| B | 70-79% | Good understanding, needs practice on implementation |
| C | 60-69% | Basic understanding, significant implementation gaps |
| F | <60% | Needs to revisit core concepts |
"""))

    # PART 22 Markdown — Summary & Day 90 Preview
    cells.append(('markdown', r"""---
# PART 22 — Summary, Portfolio Checklist & Day 90 Preview

## 📋 Summary of What You Built Today
In this notebook, you implemented a complete business automation engineering stack:

| Component | Key Classes/Functions |
|-----------|----------------------|
| **Workflow Engine** | `WorkflowEngine`, `StateMachine`, `TaskScheduler`, `CheckpointManager`, `RetryManager`, `ApprovalManager` |
| **CRM Automation** | `CRMConnector` with rule-based + ML lead scoring, churn detection, email drafting |
| **ERP Integration** | `ERPConnector`, `InventoryManager`, `OrderManager`, `FinanceManager`, `PurchaseOrderManager` |
| **Document Processing** | `IDPPipeline`, `DocumentClassifier`, `FieldExtractor`, `DuplicateDetector`, `POMatcher` |
| **Agent Orchestration** | `SupervisorAgent`, `AgentWorker`, `ToolRegistry` with RBAC |
| **Security** | `RBACManager`, `PIIRedactor`, `ImmutableAuditLog`, `RateLimiter` |
| **Integration** | `MockAPIServer`, `WebhookBus` |
| **Analytics** | Process mining (10 charts), `AutomationROICalculator` (3 charts) |
| **Capstone** | `EnterprisePlatform` — multi-tenant, SQLite-backed, RBAC-enforced |

## ✅ Portfolio Checklist
- [ ] Workflow engine with DAG scheduling, retries, checkpoints, and HITL approvals
- [ ] ML lead scoring model with train/test evaluation
- [ ] ERP connector with inventory, orders, invoicing, and procurement
- [ ] IDP pipeline with classification, extraction, dedup, and PO matching
- [ ] Multi-agent orchestration with RBAC-controlled tool registry
- [ ] Security controls: RBAC, PII redaction, audit logging, rate limiting
- [ ] Process mining dashboard with 10 Matplotlib charts
- [ ] ROI calculator with financial analysis and visualisation
- [ ] Multi-tenant capstone platform with SQLite persistence
- [ ] 22 unit tests passing for the toolkit
- [ ] 52 exercises attempted (selected solutions verified)

## 🔮 Day 90 Preview: AI-Powered Decision Intelligence & LLM Integration
Tomorrow we will explore:
1. **Decision Intelligence Platforms** — combining ML predictions with business rules for real-time decision APIs.
2. **LLM Integration Patterns** — embedding language models into workflow engines for natural-language request parsing, document summarisation, and conversational agents.
3. **Retrieval-Augmented Generation (RAG)** for enterprise knowledge bases.
4. **Evaluation & Guardrails** for production LLM-powered automation.
5. **Advanced Deployment** — containerised automation services with health checks and monitoring.

---

*This notebook is self-contained and runs with the standard scientific Python stack (NumPy, Pandas, Matplotlib, scikit-learn, SQLite). No paid APIs, cloud accounts, or GPU hardware required.*

**Congratulations on completing Day 89!** 🎉
"""))

    return cells
