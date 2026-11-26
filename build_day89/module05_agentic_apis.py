"""
build_day89/module05_agentic_apis.py
PART 8 — Agentic AI for Business Automation
PART 9 — Business Data Integration and Automation APIs
"""

def get_cells():
    cells = []

    # PART 8 Markdown
    cells.append(('markdown', r"""---
# PART 8 — Agentic AI for Business Automation

### 8.1 Multi-Agent Orchestration for Business Processes
**Agentic AI** in business automation means deploying *goal-directed, bounded agents* that:
- Parse a natural-language business request (e.g., "Process last month's invoices").
- Plan a sequence of tool calls (IDP, CRM, ERP, Workflow Engine).
- Execute with **strict RBAC** — each agent has an explicit allowlist of permitted actions.
- Pause for **human approval** on high-impact steps (financial commits, terminations).
- Report structured results and audit trails.

### 8.2 Architecture: Supervisor + Specialist Workers
```
┌──────────────────────────────────────────────────┐
│                SupervisorAgent                    │
│  ┌────────┐  ┌────────┐  ┌──────────┐  ┌──────┐ │
│  │ CRM    │  │  ERP   │  │ Document │  │ WF   │ │
│  │ Worker │  │ Worker │  │ Worker   │  │Engine│ │
│  └────────┘  └────────┘  └──────────┘  └──────┘ │
│          ↑ RBAC + Audit Trail ↑                   │
└──────────────────────────────────────────────────┘
```

### 8.3 Key Principles
- **Bounded Tool Registry**: Agents cannot access tools outside their RBAC scope.
- **Permission Escalation**: High-risk tools require supervisor approval.
- **Audit Logging**: Every agent action is logged with timestamp, agent ID, tool, and result.
- **Deterministic Fallbacks**: If the agent's plan fails, fall back to rule-based handlers.
"""))

    # PART 8 Code Cell
    cells.append(('code', r'''"""
Part 8 Implementation: Agentic AI Business Orchestration
Implements ToolRegistry (RBAC-controlled), AgentWorker, SupervisorAgent,
and demonstrates multi-agent request handling with audit trail.
"""
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

@dataclass
class Tool:
    name: str
    description: str
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]
    risk_level: str = "low"  # low, medium, high

class ToolRegistry:
    """RBAC-controlled tool registry for agents."""
    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self.permissions: Dict[str, set] = {}  # agent_id -> set of tool names

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def grant(self, agent_id: str, tool_names: List[str]):
        self.permissions.setdefault(agent_id, set()).update(tool_names)

    def can_use(self, agent_id: str, tool_name: str) -> bool:
        return tool_name in self.permissions.get(agent_id, set())

    def execute(self, agent_id: str, tool_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.can_use(agent_id, tool_name):
            raise PermissionError(f"Agent '{agent_id}' lacks permission for tool '{tool_name}'")
        return self.tools[tool_name].handler(params)

class AgentAuditLog:
    """Immutable audit trail for agent actions."""
    def __init__(self):
        self.entries: List[Dict[str, Any]] = []

    def record(self, agent_id: str, action: str, tool: str, params: Dict, result: Any, status: str):
        self.entries.append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "agent_id": agent_id,
            "action": action,
            "tool": tool,
            "params": str(params)[:200],
            "result_summary": str(result)[:200],
            "status": status,
        })

class AgentWorker:
    """Specialist agent that executes a plan using permitted tools."""
    def __init__(self, agent_id: str, specialty: str, registry: ToolRegistry, audit: AgentAuditLog):
        self.agent_id = agent_id
        self.specialty = specialty
        self.registry = registry
        self.audit = audit

    def execute_plan(self, plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results = []
        for step in plan:
            tool_name = step["tool"]
            params = step.get("params", {})
            try:
                result = self.registry.execute(self.agent_id, tool_name, params)
                self.audit.record(self.agent_id, "execute", tool_name, params, result, "success")
                results.append({"tool": tool_name, "status": "success", "result": result})
            except PermissionError as e:
                self.audit.record(self.agent_id, "blocked", tool_name, params, str(e), "denied")
                results.append({"tool": tool_name, "status": "denied", "error": str(e)})
            except Exception as e:
                self.audit.record(self.agent_id, "error", tool_name, params, str(e), "failed")
                results.append({"tool": tool_name, "status": "failed", "error": str(e)})
        return results

class SupervisorAgent:
    """Routes requests to specialist workers and handles escalations."""
    def __init__(self, registry: ToolRegistry, audit: AgentAuditLog):
        self.registry = registry
        self.audit = audit
        self.workers: Dict[str, AgentWorker] = {}

    def register_worker(self, worker: AgentWorker):
        self.workers[worker.agent_id] = worker

    def route_request(self, request: str) -> Dict[str, Any]:
        """Simple keyword-based routing — production would use an LLM planner."""
        request_lower = request.lower()
        if "invoice" in request_lower or "document" in request_lower:
            agent_id = "doc_worker"
        elif "lead" in request_lower or "crm" in request_lower or "customer" in request_lower:
            agent_id = "crm_worker"
        elif "order" in request_lower or "inventory" in request_lower or "erp" in request_lower:
            agent_id = "erp_worker"
        else:
            return {"status": "no_matching_worker", "request": request}

        if agent_id not in self.workers:
            return {"status": "worker_not_found", "agent_id": agent_id}

        # Build a simple plan based on the request
        plan = self._build_plan(agent_id, request_lower)
        worker = self.workers[agent_id]
        results = worker.execute_plan(plan)
        return {"status": "completed", "agent": agent_id, "results": results}

    def _build_plan(self, agent_id: str, request: str) -> List[Dict[str, Any]]:
        if agent_id == "doc_worker":
            return [{"tool": "classify_document", "params": {"text": request}},
                    {"tool": "extract_fields", "params": {"text": request}}]
        elif agent_id == "crm_worker":
            return [{"tool": "score_lead", "params": {"lead_id": "LD-1001"}},
                    {"tool": "check_churn", "params": {"customer_id": "CUST-200"}}]
        elif agent_id == "erp_worker":
            return [{"tool": "check_stock", "params": {"sku": "SKU-LAPTOP"}},
                    {"tool": "create_order", "params": {"customer": "Demo", "sku": "SKU-LAPTOP", "qty": 1}}]
        return []

# --- Setup and Demo ---
registry = ToolRegistry()
audit_log = AgentAuditLog()

# Register tools
registry.register(Tool("classify_document", "Classify a document", lambda p: {"type": "invoice", "conf": 0.92}))
registry.register(Tool("extract_fields", "Extract fields from doc", lambda p: {"date": "2024-09-15", "amount": 2500.0}))
registry.register(Tool("score_lead", "Score a CRM lead", lambda p: {"lead_id": p.get("lead_id"), "score": 0.78}))
registry.register(Tool("check_churn", "Check churn risk", lambda p: {"risk": "LOW"}))
registry.register(Tool("check_stock", "Check ERP stock", lambda p: {"sku": p.get("sku"), "qty": 12}))
registry.register(Tool("create_order", "Create ERP order", lambda p: {"order_id": "SO-DEMO-1"}, "high"))
registry.register(Tool("delete_customer", "DELETE a customer record", lambda p: {"deleted": True}, "critical"))

# Grant permissions (RBAC)
registry.grant("doc_worker", ["classify_document", "extract_fields"])
registry.grant("crm_worker", ["score_lead", "check_churn"])
registry.grant("erp_worker", ["check_stock", "create_order"])
# Note: no one gets "delete_customer" — demonstrates RBAC blocking

# Create workers
supervisor = SupervisorAgent(registry, audit_log)
supervisor.register_worker(AgentWorker("doc_worker", "Document Processing", registry, audit_log))
supervisor.register_worker(AgentWorker("crm_worker", "CRM Operations", registry, audit_log))
supervisor.register_worker(AgentWorker("erp_worker", "ERP Operations", registry, audit_log))

# Process requests
for req in ["Process this invoice document", "Score the new lead from CRM", "Check inventory and create order"]:
    print(f"\n📨 Request: '{req}'")
    result = supervisor.route_request(req)
    for r in result.get("results", []):
        print(f"   Tool: {r['tool']} → {r['status']} | {r.get('result', r.get('error', ''))}")

# Demonstrate RBAC block: ERP worker tries doc tool
print("\n🔒 RBAC Test: ERP worker attempts to classify a document...")
erp_w = supervisor.workers["erp_worker"]
blocked = erp_w.execute_plan([{"tool": "classify_document", "params": {}}])
print(f"   Result: {blocked[0]['status']} — {blocked[0].get('error', '')}")

print(f"\n📋 Total audit log entries: {len(audit_log.entries)}")
for e in audit_log.entries[-3:]:
    print(f"   [{e['status']}] {e['agent_id']}.{e['tool']}")
'''))

    # PART 9 Markdown
    cells.append(('markdown', r"""---
# PART 9 — Business Data Integration and Automation APIs

### 9.1 Integration Patterns for Business Automation
Production automation platforms communicate via:
- **REST APIs**: Synchronous request/response (e.g., `POST /api/workflows/start`).
- **Webhooks**: Event-driven push notifications (`invoice.paid`, `order.shipped`).
- **Message Queues / Event Bus**: Decoupled async processing (Kafka, RabbitMQ).
- **Batch / ETL**: Scheduled data synchronization (nightly CSV imports).

### 9.2 Simulated REST API + Webhook Handler
Below we simulate a lightweight REST-like dispatcher and webhook handler — no actual HTTP server needed.
> **Optional**: If you have FastAPI/Flask installed, the code shows how to wrap this into a real endpoint.
"""))

    # PART 9 Code Cell
    cells.append(('code', r'''"""
Part 9 Implementation: Simulated REST API Dispatcher and Webhook Event Handler
No external HTTP server required — pure in-memory simulation.
"""
from typing import Dict, Any, List, Callable, Optional
import json

class APIEndpoint:
    """Represents a single REST-like endpoint."""
    def __init__(self, method: str, path: str, handler: Callable[[Dict], Dict]):
        self.method = method
        self.path = path
        self.handler = handler

class MockAPIServer:
    """In-memory REST API simulator."""
    def __init__(self):
        self.endpoints: List[APIEndpoint] = []
        self.request_log: List[Dict] = []

    def register(self, method: str, path: str, handler: Callable[[Dict], Dict]):
        self.endpoints.append(APIEndpoint(method, path, handler))

    def request(self, method: str, path: str, body: Optional[Dict] = None) -> Dict:
        self.request_log.append({"method": method, "path": path, "body": body})
        for ep in self.endpoints:
            if ep.method == method and ep.path == path:
                return {"status": 200, "data": ep.handler(body or {})}
        return {"status": 404, "error": f"No handler for {method} {path}"}

class WebhookBus:
    """Simulated event bus for webhook-style notifications."""
    def __init__(self):
        self.subscribers: Dict[str, List[Callable]] = {}
        self.event_log: List[Dict] = []

    def subscribe(self, event_type: str, handler: Callable[[Dict], None]):
        self.subscribers.setdefault(event_type, []).append(handler)

    def publish(self, event_type: str, payload: Dict):
        self.event_log.append({"event": event_type, "payload": payload})
        for handler in self.subscribers.get(event_type, []):
            handler(payload)

# --- Demo ---
api = MockAPIServer()

def handle_start_workflow(body):
    return {"workflow_id": body.get("workflow_id", "unknown"), "status": "started", "instance_id": "wf_demo_001"}

def handle_get_status(body):
    return {"instance_id": "wf_demo_001", "state": "COMPLETED"}

api.register("POST", "/api/workflows/start", handle_start_workflow)
api.register("GET", "/api/workflows/status", handle_get_status)

print("REST API Simulation:")
r1 = api.request("POST", "/api/workflows/start", {"workflow_id": "p2p"})
print(f"  POST /api/workflows/start -> {r1}")
r2 = api.request("GET", "/api/workflows/status")
print(f"  GET  /api/workflows/status -> {r2}")
r3 = api.request("DELETE", "/api/unknown")
print(f"  DELETE /api/unknown -> {r3}")

# Webhook Bus
bus = WebhookBus()

def on_invoice_paid(payload):
    print(f"  🔔 Webhook received: invoice.paid | invoice_id={payload.get('invoice_id')}")

def on_order_shipped(payload):
    print(f"  🔔 Webhook received: order.shipped | order_id={payload.get('order_id')}")

bus.subscribe("invoice.paid", on_invoice_paid)
bus.subscribe("order.shipped", on_order_shipped)

print("\nWebhook Event Bus:")
bus.publish("invoice.paid", {"invoice_id": "INV-2024-0055", "amount": 2500.0})
bus.publish("order.shipped", {"order_id": "SO-DEMO-1", "tracking": "TRK-998877"})
bus.publish("user.created", {"user_id": "u-123"})  # No subscriber — silent

print(f"\nTotal API requests logged: {len(api.request_log)}")
print(f"Total webhook events logged: {len(bus.event_log)}")

# Optional: FastAPI wrapper (guarded)
try:
    from fastapi import FastAPI
    _app = FastAPI(title="Day89 Automation API")

    @_app.post("/api/workflows/start")
    def start_wf(payload: dict):
        return handle_start_workflow(payload)

    print("\n✅ FastAPI app created (optional) — run with: uvicorn <module>:_app")
except ImportError:
    print("\nℹ️ FastAPI not installed — optional REST wrapper skipped")
'''))

    return cells
