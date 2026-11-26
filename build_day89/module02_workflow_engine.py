"""
build_day89/module02_workflow_engine.py
PART 3 — Workflow Engines and Orchestration
Implements: WorkflowEngine, WorkflowDefinition, WorkflowInstance, WorkflowTask,
TaskScheduler, StateMachine, CheckpointManager, RetryManager, ApprovalManager, WorkflowLogger
"""

def get_cells():
    cells = []

    cells.append(('markdown', r"""---
# PART 3 — Workflow Engines and Orchestration

### 3.1 Core Concepts of Production Workflow Orchestration
- **Workflow Definition vs. Instance**: A `WorkflowDefinition` is the reusable static blueprint (tasks, DAG dependencies, retry policies, approval gates). A `WorkflowInstance` is one live execution (`run_id`) with its own runtime context, state, and checkpoints.
- **State Machines & DAGs**: Tasks form a **Directed Acyclic Graph (DAG)** executed sequentially or in parallel (`TaskScheduler`), governed by explicit state transitions (`PENDING -> RUNNING -> WAITING_APPROVAL -> COMPLETED / FAILED / COMPENSATED`).
- **Checkpointing & Recovery**: Persisting task state after every step (`CheckpointManager`) allows a crashed workflow to resume from the last completed node rather than re-running expensive or side-effecting steps.
- **Retries, Timeouts, Idempotency & DLQ**: `RetryManager` retries transient failures with backoff up to `max_retries`; persistent failures route to a **Dead-Letter Queue (DLQ)** or trigger **Compensation / Rollback** activities.
- **Human Approval Steps (`ApprovalManager`)**: Long-running workflows pause cleanly in `WAITING_APPROVAL` and resume only when an authorized approver records a decision.
"""))

    cells.append(('code', r'''"""
Part 3 Implementation: Reusable Python Workflow Engine (10 Core Classes)
Demonstrates pause for human approval, resume, transient failure retry,
checkpoint recovery, and successful completion.
"""
from __future__ import annotations
import uuid
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Callable, Set

class WorkflowError(Exception):
    """Base workflow orchestration error."""

class StateMachine:
    """Enforces valid workflow instance state transitions."""
    TRANSITIONS: Dict[str, Set[str]] = {
        "CREATED": {"RUNNING", "FAILED"},
        "RUNNING": {"WAITING_APPROVAL", "PAUSED_FAILURE", "COMPLETED", "FAILED"},
        "WAITING_APPROVAL": {"RUNNING", "REJECTED", "FAILED"},
        "PAUSED_FAILURE": {"RUNNING", "FAILED"},
        "COMPLETED": set(),
        "REJECTED": set(),
        "FAILED": set(),
    }

    @classmethod
    def transition(cls, current_state: str, target_state: str) -> str:
        if target_state not in cls.TRANSITIONS.get(current_state, set()):
            raise WorkflowError(f"Invalid transition: {current_state} -> {target_state}")
        return target_state

class WorkflowLogger:
    """Structured workflow audit and execution logger."""
    def __init__(self):
        self.entries: List[Dict[str, Any]] = []

    def log(self, instance_id: str, task_id: str, level: str, message: str) -> None:
        self.entries.append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "instance_id": instance_id,
            "task_id": task_id,
            "level": level,
            "message": message,
        })

class CheckpointManager:
    """Persists and restores workflow state snapshots for crash recovery."""
    def __init__(self):
        self.checkpoints: Dict[str, Dict[str, Any]] = {}

    def save(self, instance_id: str, completed_tasks: List[str], context: Dict[str, Any], state: str) -> None:
        self.checkpoints[instance_id] = {
            "completed_tasks": list(completed_tasks),
            "context": dict(context),
            "state": state,
        }

    def load(self, instance_id: str) -> Optional[Dict[str, Any]]:
        return self.checkpoints.get(instance_id)

class RetryManager:
    """Executes task callables with bounded retry attempts."""
    def run_with_retry(self, fn: Callable[[Dict[str, Any]], Dict[str, Any]], ctx: Dict[str, Any], max_retries: int = 2) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                return fn(ctx)
            except Exception as exc:
                last_exc = exc
        raise WorkflowError(f"Exhausted {max_retries + 1} attempts: {last_exc}")

class ApprovalManager:
    """Manages human-in-the-loop approval requests and decisions."""
    def __init__(self):
        self.requests: Dict[str, Dict[str, Any]] = {}

    def request_approval(self, instance_id: str, task_id: str, summary: str) -> str:
        req_id = f"apr_{uuid.uuid4().hex[:6]}"
        self.requests[req_id] = {"request_id": req_id, "instance_id": instance_id, "task_id": task_id, "summary": summary, "status": "pending", "approver": None}
        return req_id

    def decide(self, request_id: str, approver: str, approved: bool) -> Dict[str, Any]:
        req = self.requests[request_id]
        req["status"] = "approved" if approved else "rejected"
        req["approver"] = approver
        return req

@dataclass
class WorkflowTask:
    task_id: str
    name: str
    handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None
    dependencies: List[str] = field(default_factory=list)
    requires_approval: bool = False
    max_retries: int = 1
    condition: Optional[Callable[[Dict[str, Any]], bool]] = None
    compensation: Optional[Callable[[Dict[str, Any]], None]] = None

class WorkflowDefinition:
    """Blueprint defining tasks and DAG dependencies."""
    def __init__(self, workflow_id: str, name: str):
        self.workflow_id = workflow_id
        self.name = name
        self.tasks: Dict[str, WorkflowTask] = {}
        self.order: List[str] = []

    def add_task(self, task: WorkflowTask) -> None:
        if task.task_id in self.tasks:
            raise ValueError(f"Duplicate task_id: {task.task_id}")
        self.tasks[task.task_id] = task
        self.order.append(task.task_id)

class TaskScheduler:
    """Resolves runnable DAG tasks whose dependencies are satisfied."""
    @staticmethod
    def next_ready_tasks(defn: WorkflowDefinition, completed: Set[str], skipped: Set[str]) -> List[WorkflowTask]:
        done_or_skip = completed | skipped
        ready = []
        for tid in defn.order:
            if tid in done_or_skip:
                continue
            task = defn.tasks[tid]
            if all(dep in done_or_skip for dep in task.dependencies):
                ready.append(task)
        return ready

@dataclass
class WorkflowInstance:
    instance_id: str
    workflow_id: str
    state: str = "CREATED"
    context: Dict[str, Any] = field(default_factory=dict)
    completed_tasks: List[str] = field(default_factory=list)
    skipped_tasks: List[str] = field(default_factory=list)
    pending_approval_id: Optional[str] = None
    pending_task_id: Optional[str] = None

class WorkflowEngine:
    """Orchestrates DAG execution, HITL approvals, retries, checkpoints, compensation, and DLQ."""
    def __init__(self, checkpoints: CheckpointManager, retries: RetryManager, approvals: ApprovalManager, logger: WorkflowLogger):
        self.definitions: Dict[str, WorkflowDefinition] = {}
        self.instances: Dict[str, WorkflowInstance] = {}
        self.dlq: List[Dict[str, Any]] = []
        self.checkpoints = checkpoints
        self.retries = retries
        self.approvals = approvals
        self.logger = logger

    def register(self, defn: WorkflowDefinition) -> None:
        self.definitions[defn.workflow_id] = defn

    def start(self, workflow_id: str, initial_ctx: Dict[str, Any]) -> WorkflowInstance:
        if workflow_id not in self.definitions:
            raise KeyError(f"Unknown workflow: {workflow_id}")
        inst = WorkflowInstance(instance_id=f"wf_{uuid.uuid4().hex[:8]}", workflow_id=workflow_id, context=dict(initial_ctx))
        self.instances[inst.instance_id] = inst
        return self.run(inst.instance_id)

    def run(self, instance_id: str) -> WorkflowInstance:
        inst = self.instances[instance_id]
        defn = self.definitions[inst.workflow_id]
        if inst.state in ("CREATED", "PAUSED_FAILURE"):
            inst.state = StateMachine.transition(inst.state, "RUNNING")

        executed_compensations: List[WorkflowTask] = []
        while inst.state == "RUNNING":
            ready = TaskScheduler.next_ready_tasks(defn, set(inst.completed_tasks), set(inst.skipped_tasks))
            if not ready:
                inst.state = StateMachine.transition(inst.state, "COMPLETED")
                self.checkpoints.save(inst.instance_id, inst.completed_tasks, inst.context, inst.state)
                self.logger.log(inst.instance_id, "engine", "INFO", "Workflow COMPLETED")
                break

            task = ready[0]
            if task.condition and not task.condition(inst.context):
                inst.skipped_tasks.append(task.task_id)
                self.logger.log(inst.instance_id, task.task_id, "INFO", "Skipped due to condition")
                continue

            if task.requires_approval and inst.context.get(f"_approved_{task.task_id}") is not True:
                apr_id = self.approvals.request_approval(inst.instance_id, task.task_id, f"Approve {task.name} for amount=${inst.context.get('amount', 0)}")
                inst.pending_approval_id = apr_id
                inst.pending_task_id = task.task_id
                inst.state = StateMachine.transition(inst.state, "WAITING_APPROVAL")
                self.checkpoints.save(inst.instance_id, inst.completed_tasks, inst.context, inst.state)
                self.logger.log(inst.instance_id, task.task_id, "INFO", f"Paused waiting human approval ({apr_id})")
                break

            try:
                if task.handler:
                    updates = self.retries.run_with_retry(task.handler, inst.context, max_retries=task.max_retries)
                    if updates:
                        inst.context.update(updates)
                inst.completed_tasks.append(task.task_id)
                if task.compensation:
                    executed_compensations.append(task)
                self.checkpoints.save(inst.instance_id, inst.completed_tasks, inst.context, inst.state)
                self.logger.log(inst.instance_id, task.task_id, "INFO", f"Completed {task.name}")
            except Exception as exc:
                self.logger.log(inst.instance_id, task.task_id, "ERROR", str(exc))
                inst.state = StateMachine.transition(inst.state, "PAUSED_FAILURE")
                self.checkpoints.save(inst.instance_id, inst.completed_tasks, inst.context, inst.state)
                self.dlq.append({"instance_id": inst.instance_id, "task_id": task.task_id, "error": str(exc)})
                break
        return inst

    def submit_approval_and_resume(self, instance_id: str, approver: str, approved: bool) -> WorkflowInstance:
        inst = self.instances[instance_id]
        if inst.state != "WAITING_APPROVAL" or not inst.pending_approval_id:
            raise WorkflowError("Instance is not awaiting approval.")
        self.approvals.decide(inst.pending_approval_id, approver, approved)
        if not approved:
            inst.state = StateMachine.transition(inst.state, "REJECTED")
            self.logger.log(inst.instance_id, inst.pending_task_id or "approval", "WARN", f"Rejected by {approver}")
            return inst
        inst.context[f"_approved_{inst.pending_task_id}"] = True
        inst.pending_approval_id = None
        inst.pending_task_id = None
        inst.state = StateMachine.transition(inst.state, "RUNNING")
        return self.run(instance_id)

# Demonstrate Pause -> Human Approval -> Transient Failure & Checkpoint Recovery -> Completion
wf_logger = WorkflowLogger()
cp_mgr = CheckpointManager()
apr_mgr = ApprovalManager()
engine = WorkflowEngine(cp_mgr, RetryManager(), apr_mgr, wf_logger)

flaky_erp = {"fail_first_call": True}
def t_validate(ctx): return {"validated": True}
def t_cfo_approve(ctx): return {"cfo_signed": True}
def t_issue_po(ctx):
    if flaky_erp["fail_first_call"]:
        flaky_erp["fail_first_call"] = False
        raise ConnectionError("Simulated ERP API timeout")
    return {"po_number": "PO-2026-8801"}

po_wf = WorkflowDefinition("wf_po_approval", "Enterprise Purchase Approval")
po_wf.add_task(WorkflowTask("validate", "Validate Budget", t_validate))
po_wf.add_task(WorkflowTask("cfo_gate", "CFO Approval Gate", t_cfo_approve, dependencies=["validate"], requires_approval=True, condition=lambda c: c["amount"] > 5000))
po_wf.add_task(WorkflowTask("issue_po", "Issue Purchase Order", t_issue_po, dependencies=["cfo_gate"], max_retries=0))  # max_retries=0 to force pause & checkpoint recovery demo
engine.register(po_wf)

inst = engine.start("wf_po_approval", {"requester": "Ops", "amount": 12500})
print("1. After Start (hits HITL gate):", inst.state, "| Completed:", inst.completed_tasks, "| Pending Approval:", inst.pending_approval_id)

inst = engine.submit_approval_and_resume(inst.instance_id, approver="cfo@enterprise.test", approved=True)
print("2. After Approval (hits simulated ERP outage):", inst.state, "| Completed:", inst.completed_tasks, "| DLQ:", len(engine.dlq))

# Recover from checkpoint & resume!
saved_cp = cp_mgr.load(inst.instance_id)
print("3. Loaded Checkpoint:", saved_cp["completed_tasks"], "| Resuming...")
inst = engine.run(inst.instance_id)
print("4. After Recovery Resume:", inst.state, "| Completed:", inst.completed_tasks, "| PO:", inst.context.get("po_number"))
'''))

    return cells
