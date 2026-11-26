"""
build_day89/module08_toolkit_debugging.py
PART 15 — Reusable Business Automation Engineering Toolkit
PART 16 — Debugging and Troubleshooting (42 Scenarios)
"""

def get_cells():
    cells = []

    # PART 15 Markdown
    cells.append(('markdown', r"""---
# PART 15 — Reusable Business Automation Engineering Toolkit

Below we consolidate the key reusable classes built throughout this notebook, add docstrings, type hints, and run lightweight unit tests.

### Classes Included:
1. `StateMachine` — Workflow state transitions
2. `WorkflowLogger` — Structured audit logging
3. `CheckpointManager` — Crash recovery checkpoints
4. `RetryManager` — Bounded retry with backoff
5. `ApprovalManager` — Human-in-the-loop approvals
6. `WorkflowTask` — Task dataclass
7. `WorkflowDefinition` — Blueprint for workflows
8. `TaskScheduler` — DAG dependency resolver
9. `WorkflowInstance` — Runtime workflow state
10. `WorkflowEngine` — Full orchestrator
11. `CRMConnector` — CRM with ML lead scoring
12. `ERPConnector` — ERP with inventory, orders, finance
13. `DocumentClassifier` — Document type classification
14. `FieldExtractor` — Regex field extraction
15. `DuplicateDetector` — Hash-based dedup
16. `POMatcher` — PO tolerance matching
17. `IDPPipeline` — Full IDP orchestration
18. `ToolRegistry` — RBAC-controlled tool access
19. `AgentWorker` — Specialist agent
20. `SupervisorAgent` — Multi-agent orchestrator
21. `RBACManager` — Role-based access control
22. `PIIRedactor` — PII pattern redaction
23. `ImmutableAuditLog` — Hash-chain audit log
24. `RateLimiter` — Sliding window rate limiter
25. `AutomationROICalculator` — ROI/TCO analysis
26. `MockAPIServer` — REST API simulator
27. `WebhookBus` — Event bus simulator
28. `EnterprisePlatform` — Full capstone platform
"""))

    # PART 15 Code Cell: Unit Tests
    cells.append(('code', r'''"""
Part 15 Implementation: Unit Tests for the Reusable Toolkit
Runs assertions against each major class to verify correctness.
"""
import unittest
import io, sys

class TestToolkit(unittest.TestCase):

    def test_state_machine_valid_transition(self):
        result = StateMachine.transition("CREATED", "RUNNING")
        self.assertEqual(result, "RUNNING")

    def test_state_machine_invalid_transition(self):
        with self.assertRaises(WorkflowError):
            StateMachine.transition("COMPLETED", "RUNNING")

    def test_checkpoint_save_load(self):
        cp = CheckpointManager()
        cp.save("test-1", ["step_a"], {"key": "val"}, "RUNNING")
        loaded = cp.load("test-1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["completed_tasks"], ["step_a"])

    def test_checkpoint_missing(self):
        cp = CheckpointManager()
        self.assertIsNone(cp.load("nonexistent"))

    def test_retry_manager_success(self):
        rm = RetryManager()
        result = rm.run_with_retry(lambda ctx: {"ok": True}, {}, max_retries=1)
        self.assertTrue(result["ok"])

    def test_retry_manager_exhausted(self):
        rm = RetryManager()
        def always_fail(ctx):
            raise ValueError("boom")
        with self.assertRaises(WorkflowError):
            rm.run_with_retry(always_fail, {}, max_retries=2)

    def test_approval_manager_flow(self):
        am = ApprovalManager()
        req_id = am.request_approval("inst-1", "task-1", "Approve PO")
        self.assertIn(req_id, am.requests)
        decision = am.decide(req_id, "cfo", True)
        self.assertEqual(decision["status"], "approved")

    def test_rbac_admin_wildcard(self):
        rbac = RBACManager()
        rbac.assign_role("admin_user", "admin")
        self.assertTrue(rbac.check_permission("admin_user", "anything"))

    def test_rbac_analyst_limited(self):
        rbac = RBACManager()
        rbac.assign_role("analyst_user", "analyst")
        self.assertTrue(rbac.check_permission("analyst_user", "read"))
        self.assertFalse(rbac.check_permission("analyst_user", "write"))

    def test_pii_redactor(self):
        r = PIIRedactor()
        text = "Email: test@example.com, SSN: 123-45-6789"
        redacted = r.redact(text)
        self.assertNotIn("test@example.com", redacted)
        self.assertNotIn("123-45-6789", redacted)
        self.assertIn("[EMAIL_REDACTED]", redacted)
        self.assertIn("[SSN_REDACTED]", redacted)

    def test_pii_detect(self):
        r = PIIRedactor()
        found = r.detect_pii("Call 555-123-4567")
        self.assertIn("phone", found)

    def test_audit_log_chain(self):
        log = ImmutableAuditLog()
        log.append("user1", "login", "system")
        log.append("user1", "read", "data")
        self.assertTrue(log.verify_chain())

    def test_duplicate_detector(self):
        dd = DuplicateDetector()
        self.assertFalse(dd.is_duplicate("hello world"))
        self.assertTrue(dd.is_duplicate("hello world"))
        self.assertFalse(dd.is_duplicate("different text"))

    def test_po_matcher_within_tolerance(self):
        pm = POMatcher(tolerance_pct=2.0)
        pm.register_po("PO-001", 1000.0)
        result = pm.match("PO-001", 1010.0)
        self.assertTrue(result["matched"])

    def test_po_matcher_outside_tolerance(self):
        pm = POMatcher(tolerance_pct=2.0)
        pm.register_po("PO-002", 1000.0)
        result = pm.match("PO-002", 1050.0)
        self.assertFalse(result["matched"])

    def test_document_classifier(self):
        dc = DocumentClassifier()
        doc_type, conf = dc.classify("Invoice Total: $500 Amount Due Bill To")
        self.assertEqual(doc_type, "invoice")
        self.assertGreater(conf, 0)

    def test_field_extractor(self):
        fe = FieldExtractor()
        fields, conf = fe.extract("Date: 2024-01-15\nInvoice #: INV-001\nTotal: $500.00\nBill To: Acme")
        self.assertIn("date", fields)
        self.assertIn("amount", fields)
        self.assertEqual(fields["amount"], 500.0)

    def test_rate_limiter(self):
        rl = RateLimiter(max_requests=2, window_seconds=10.0)
        self.assertTrue(rl.allow("u1"))
        self.assertTrue(rl.allow("u1"))
        self.assertFalse(rl.allow("u1"))

    def test_mock_api_server(self):
        api = MockAPIServer()
        api.register("GET", "/test", lambda b: {"result": "ok"})
        resp = api.request("GET", "/test")
        self.assertEqual(resp["status"], 200)
        resp_404 = api.request("GET", "/missing")
        self.assertEqual(resp_404["status"], 404)

    def test_webhook_bus(self):
        bus = WebhookBus()
        received = []
        bus.subscribe("test.event", lambda p: received.append(p))
        bus.publish("test.event", {"key": "value"})
        self.assertEqual(len(received), 1)

    def test_tool_registry_rbac(self):
        reg = ToolRegistry()
        reg.register(Tool("my_tool", "A test tool", lambda p: {"done": True}))
        reg.grant("agent_a", ["my_tool"])
        result = reg.execute("agent_a", "my_tool", {})
        self.assertTrue(result["done"])
        with self.assertRaises(PermissionError):
            reg.execute("agent_b", "my_tool", {})

# Run tests
suite = unittest.TestLoader().loadTestsFromTestCase(TestToolkit)
runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
test_result = runner.run(suite)
print(f"\n✅ Toolkit Tests: {test_result.testsRun} run, {len(test_result.failures)} failures, {len(test_result.errors)} errors")
'''))

    # PART 16 Markdown
    cells.append(('markdown', r"""---
# PART 16 — Debugging and Troubleshooting (42 Scenarios)

Below are 42 common debugging scenarios encountered in business automation projects, with cause, fix, and prevention strategies.

| # | Scenario | Cause | Fix | Prevention |
|---|---------|-------|-----|------------|
| 1 | `KeyError` in workflow context | Previous step didn't store expected key | Use `ctx.get("key", default)` | Define context schema; validate after each step |
| 2 | SQLite `OperationalError: table not found` | Schema not initialized | Run `CREATE TABLE IF NOT EXISTS` in `_setup()` | Always call setup in `__init__` |
| 3 | Infinite retry loop | `max_retries` set too high or no backoff | Cap retries; add exponential backoff | Use `RetryManager` with bounded attempts |
| 4 | Workflow stuck in `WAITING_APPROVAL` | No human approved the pending request | Add timeout escalation; auto-reject after SLA | Monitor pending approvals dashboard |
| 5 | Duplicate documents processed | No dedup check before IDP | Add `DuplicateDetector` with hash-based check | Hash every incoming document |
| 6 | PII leaked in logs | Raw text logged without redaction | Apply `PIIRedactor.redact()` before logging | Redact at ingestion point |
| 7 | Agent accesses unauthorized tool | RBAC not enforced | Use `ToolRegistry.can_use()` check | Grant minimum permissions |
| 8 | PO match fails on rounding | Float comparison with no tolerance | Use percentage-based tolerance (`POMatcher`) | Define tolerance policy |
| 9 | Checkpoint recovery replays completed steps | Checkpoint not checked on resume | Load checkpoint; skip completed task IDs | Always check `completed_tasks` before execution |
| 10 | ML model returns NaN scores | Missing feature values in input | Impute missing values; validate input schema | Add data validation before `model.predict()` |
| 11 | Rate limiter blocks legitimate users | Window too narrow or limit too low | Tune window and limit per user tier | Test with expected load; use per-tier limits |
| 12 | Audit log chain broken | Entry modified after creation | Use immutable append-only log with hash chain | Verify chain periodically |
| 13 | Multi-tenant data leak | Missing `tenant_id` filter in query | Add `WHERE tenant_id = ?` to all queries | Use row-level security; test isolation |
| 14 | Workflow DAG has cycles | Task A depends on B which depends on A | Validate DAG for cycles before execution | Add `validate_no_cycles()` to `WorkflowDefinition` |
| 15 | Webhook handler fails silently | No error handling in subscriber | Add try/except with logging in handler | Wrap all handlers; log exceptions |
| 16 | CRM lead scoring diverges from rules | ML model updated but rules not | Retrain model on current data; align thresholds | Version both model and rules together |
| 17 | ERP order created but no invoice | Finance step skipped due to unmet condition | Verify condition logic; add alerting | Add mandatory post-conditions |
| 18 | Email template has wrong merge fields | Mismatch between template vars and data | Validate template fields against data schema | Use typed templates with validation |
| 19 | Batch import times out | File too large for single transaction | Use chunked inserts with `PRAGMA journal_mode=WAL` | Process in batches of 1000 rows |
| 20 | Agent plan loops forever | No termination condition in planner | Add max-steps limit to agent loop | Set `MAX_PLAN_STEPS` constant |
| 21 | Approval granted by wrong role | Role check missing in `submit_approval` | Verify approver's role before accepting | Add role whitelist to approval step |
| 22 | Schema migration breaks existing data | ALTER TABLE without data migration | Write forward/backward migration scripts | Test migrations on copy of production DB |
| 23 | Concurrent workflow instances conflict | Shared mutable state between instances | Give each instance its own context dict | Use `WorkflowInstance` dataclass per run |
| 24 | Mock API returns wrong status code | Handler logic error | Add unit tests for each endpoint | Test all API paths including edge cases |
| 25 | Classification confidence always 0 | Keywords don't match input casing | Lowercase both keywords and input | Use `.lower()` consistently |
| 26 | Extraction regex misses multiline fields | Regex not compiled with `re.MULTILINE` | Add `re.MULTILINE` or `re.DOTALL` flag | Test regex against multiline samples |
| 27 | Workflow engine processes tasks out of order | Dependencies not checked | Use `TaskScheduler.next_ready_tasks()` | Always resolve DAG before execution |
| 28 | Churn model overfits small dataset | Too many features relative to samples | Reduce features; use cross-validation | Use `StratifiedKFold` with 5+ folds |
| 29 | ROI calculation shows negative payback | Costs exceed savings | Verify input assumptions; check units | Validate inputs before computation |
| 30 | SQLite lock error under load | Multiple writers in concurrent mode | Use WAL mode: `PRAGMA journal_mode=WAL` | Use connection pooling with timeout |
| 31 | Workflow compensation not triggered | Compensation handler not registered | Set `compensation` field on `WorkflowTask` | Register compensation for all side-effecting steps |
| 32 | Event bus drops events | No persistence for event log | Write events to DB before dispatching | Use write-ahead logging for events |
| 33 | Agent audit log missing entries | Audit not called in error paths | Add audit logging in all exception handlers | Wrap tool execution in try/finally with audit |
| 34 | Document extracted amount includes currency symbol | Regex captures `$` with number | Adjust regex to exclude `$` | Test extraction with various currency formats |
| 35 | Workflow instance state inconsistent after crash | State updated in memory but not persisted | Save checkpoint after every state change | Treat checkpoint as source of truth |
| 36 | ML lead scorer uses training data for evaluation | No train/test split | Use `train_test_split` with holdout set | Always evaluate on unseen data |
| 37 | Rate limiter doesn't reset | Timestamps not cleaned up | Prune timestamps older than window | Use sliding window with cleanup |
| 38 | FastAPI endpoint returns 422 Unprocessable Entity | Request body doesn't match Pydantic model | Fix request payload to match schema | Add request validation examples in docs |
| 39 | Tenant report shows wrong counts | Missing tenant_id filter | Add `WHERE tenant_id = ?` parameter | Parameterize all tenant queries |
| 40 | Workflow logger fills memory | Unbounded log list | Add log rotation or max entries | Use rotating buffer or write to file/DB |
| 41 | Agent tries to execute non-existent tool | Tool name typo in plan | Validate tool names against registry | Add `tool_exists()` check before execution |
| 42 | Hash chain verification fails on empty log | Edge case with no entries | Handle empty log as valid | Add `len(entries) == 0 → True` check |
"""))

    # PART 16 Code Cell: Debugging Lab
    cells.append(('code', r'''"""
Part 16 Lab: Demonstrate 3 debugging scenarios and fixes.
"""
# Scenario 1: KeyError in workflow context
print("=== Scenario 1: KeyError in Workflow Context ===")
ctx_buggy = {"validated": True}
# Bug: accessing missing key
try:
    amount = ctx_buggy["amount"]  # KeyError!
except KeyError as e:
    print(f"  Bug: KeyError - {e}")
# Fix: use .get() with default
amount = ctx_buggy.get("amount", 0)
print(f"  Fix: ctx.get('amount', 0) = {amount}")

# Scenario 5: Duplicate document processed
print("\n=== Scenario 5: Duplicate Document ===")
dd = DuplicateDetector()
text = "Invoice #123 Total $500"
print(f"  First check: is_duplicate={dd.is_duplicate(text)}")
print(f"  Second check (same text): is_duplicate={dd.is_duplicate(text)}")

# Scenario 10: NaN in ML predictions
print("\n=== Scenario 10: NaN in ML Predictions ===")
import numpy as np
features_with_nan = np.array([[100, np.nan, 1, 5, 50.0]])
print(f"  Input contains NaN: {np.isnan(features_with_nan).any()}")
# Fix: impute
from numpy import nanmean
features_fixed = np.where(np.isnan(features_with_nan), 0, features_with_nan)
print(f"  After imputation: {features_fixed}")
print("\n✅ Debugging lab complete.")
'''))

    return cells
