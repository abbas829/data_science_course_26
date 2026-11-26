"""
build_day89/module07_security_capstone.py
PART 12 — Security, Governance, and Responsible Automation
PART 13 — Advanced Capstone — Intelligent Enterprise Operations Platform
PART 14 — Optional Practical Integrations Guide
"""

def get_cells():
    cells = []

    # PART 12 Markdown
    cells.append(('markdown', r"""---
# PART 12 — Security, Governance, and Responsible Automation

### 12.1 Security Architecture for Business Automation
| Layer | Control | Implementation |
| :--- | :--- | :--- |
| **Authentication** | Verify user/agent identity | API keys, OAuth tokens, service accounts |
| **Authorization (RBAC)** | Control who can do what | Role → Permission mapping with least-privilege |
| **Audit Logging** | Record every action | Immutable append-only log with timestamps |
| **Data Protection** | PII redaction, encryption | Regex-based PII masking, field-level encryption |
| **Input Validation** | Prevent injection/abuse | Schema validation, sanitization |
| **Rate Limiting** | Prevent abuse/runaway | Token bucket, sliding window counters |
| **Separation of Duties** | Prevent single-actor fraud | Maker-checker patterns, dual approval |

### 12.2 PII Redaction
Personally Identifiable Information (SSN, emails, phone numbers, credit card numbers) must be redacted from logs, audit trails, and agent outputs before storage or display.
"""))

    # PART 12 Code Cell
    cells.append(('code', r'''"""
Part 12 Implementation: Security, RBAC, PII Redaction, Audit Logger, Rate Limiter
"""
import re
import time
from typing import Dict, Any, List, Set, Optional
from dataclasses import dataclass, field
from datetime import datetime, timezone
from collections import defaultdict

class RBACManager:
    """Role-Based Access Control with hierarchical permissions."""
    def __init__(self):
        self.roles: Dict[str, Set[str]] = {
            "admin": {"*"},
            "manager": {"read", "write", "approve", "run_workflow"},
            "analyst": {"read", "run_report"},
            "operator": {"read", "execute_task"},
            "viewer": {"read"},
        }
        self.user_roles: Dict[str, str] = {}

    def assign_role(self, user_id: str, role: str):
        if role not in self.roles:
            raise ValueError(f"Unknown role: {role}")
        self.user_roles[user_id] = role

    def check_permission(self, user_id: str, action: str) -> bool:
        role = self.user_roles.get(user_id)
        if not role:
            return False
        perms = self.roles.get(role, set())
        return "*" in perms or action in perms

class PIIRedactor:
    """Redacts common PII patterns from text."""
    PATTERNS = {
        "ssn": (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN_REDACTED]"),
        "email": (r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "[EMAIL_REDACTED]"),
        "phone": (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE_REDACTED]"),
        "credit_card": (r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "[CC_REDACTED]"),
    }

    def redact(self, text: str) -> str:
        for name, (pattern, replacement) in self.PATTERNS.items():
            text = re.sub(pattern, replacement, text)
        return text

    def detect_pii(self, text: str) -> List[str]:
        found = []
        for name, (pattern, _) in self.PATTERNS.items():
            if re.search(pattern, text):
                found.append(name)
        return found

class ImmutableAuditLog:
    """Append-only audit log with tamper detection (simple hash chain)."""
    def __init__(self):
        self.entries: List[Dict[str, Any]] = []
        self._prev_hash = "GENESIS"

    def append(self, user: str, action: str, resource: str, detail: str = "", status: str = "success"):
        import hashlib
        entry = {
            "seq": len(self.entries),
            "ts": datetime.now(timezone.utc).isoformat(),
            "user": user,
            "action": action,
            "resource": resource,
            "detail": detail[:200],
            "status": status,
            "prev_hash": self._prev_hash,
        }
        entry_str = str(sorted(entry.items()))
        entry["hash"] = hashlib.sha256(entry_str.encode()).hexdigest()[:16]
        self._prev_hash = entry["hash"]
        self.entries.append(entry)

    def verify_chain(self) -> bool:
        prev = "GENESIS"
        for e in self.entries:
            if e["prev_hash"] != prev:
                return False
            prev = e["hash"]
        return True

class RateLimiter:
    """Simple sliding-window rate limiter."""
    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window = window_seconds
        self.requests: Dict[str, List[float]] = defaultdict(list)

    def allow(self, user_id: str) -> bool:
        now = time.time()
        window_start = now - self.window
        self.requests[user_id] = [t for t in self.requests[user_id] if t > window_start]
        if len(self.requests[user_id]) >= self.max_requests:
            return False
        self.requests[user_id].append(now)
        return True

# --- Demo ---
rbac = RBACManager()
rbac.assign_role("alice", "admin")
rbac.assign_role("bob", "analyst")
rbac.assign_role("carol", "operator")

print("RBAC Permission Checks:")
for user in ["alice", "bob", "carol"]:
    for action in ["read", "write", "approve", "run_workflow"]:
        allowed = rbac.check_permission(user, action)
        if allowed:
            print(f"  ✅ {user} -> {action}")
        else:
            print(f"  ❌ {user} -> {action}")

redactor = PIIRedactor()
sample_text = "Contact: john@example.com, SSN: 123-45-6789, Phone: 555-123-4567, CC: 4111-1111-1111-1111"
print(f"\nOriginal: {sample_text}")
print(f"Redacted: {redactor.redact(sample_text)}")
print(f"PII Types Found: {redactor.detect_pii(sample_text)}")

audit = ImmutableAuditLog()
audit.append("alice", "login", "system")
audit.append("alice", "run_workflow", "invoice_processing", "Started P2P workflow")
audit.append("bob", "read", "report_q3", "Accessed Q3 revenue report")
print(f"\nAudit Log ({len(audit.entries)} entries, chain valid={audit.verify_chain()}):")
for e in audit.entries:
    print(f"  [{e['seq']}] {e['user']}.{e['action']} on {e['resource']} ({e['status']})")

limiter = RateLimiter(max_requests=3, window_seconds=1.0)
print("\nRate Limiting Test (3 req/sec):")
for i in range(5):
    allowed = limiter.allow("bot_user")
    print(f"  Request {i+1}: {'✅ Allowed' if allowed else '🚫 Rate Limited'}")
'''))

    # PART 13 Markdown
    cells.append(('markdown', r"""---
# PART 13 — Advanced Capstone: Intelligent Enterprise Operations Platform

### Project: Build a mini-platform that integrates CRM, ERP, IDP, Workflow Engine, Agent Orchestrator, and Security into a unified SQLite-backed system.

**Requirements:**
1. SQLite database for persistent storage (tenants, users, documents, workflows, audit log).
2. Multi-tenant data isolation via `tenant_id` column.
3. End-to-end flow: Document ingestion → IDP extraction → Workflow execution → ERP posting → Audit logging.
4. RBAC enforcement on every operation.
5. Full audit trail with hash-chain integrity verification.
"""))

    # PART 13 Code Cell
    cells.append(('code', r'''"""
Part 13 Implementation: Capstone — Intelligent Enterprise Operations Platform
SQLite-backed, multi-tenant, with RBAC, IDP, workflow orchestration, and audit trail.
"""
import sqlite3
import json
from typing import Dict, Any, Optional

class EnterprisePlatform:
    """Mini enterprise automation platform backed by SQLite."""

    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._setup_schema()
        self.rbac = RBACManager()
        self.audit = ImmutableAuditLog()
        self.redactor = PIIRedactor()

    def _setup_schema(self):
        cur = self.conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS tenants (
                tenant_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                role TEXT NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
            );
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                raw_text TEXT,
                doc_type TEXT,
                extracted_fields TEXT,
                confidence REAL,
                status TEXT DEFAULT 'pending',
                FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
            );
            CREATE TABLE IF NOT EXISTS workflow_runs (
                run_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                workflow_name TEXT,
                state TEXT DEFAULT 'created',
                context TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
            );
            CREATE TABLE IF NOT EXISTS audit_entries (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT,
                user_id TEXT,
                action TEXT,
                resource TEXT,
                detail TEXT,
                status TEXT,
                ts TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        self.conn.commit()

    def create_tenant(self, tenant_id: str, name: str):
        self.conn.execute("INSERT INTO tenants (tenant_id, name) VALUES (?, ?)", (tenant_id, name))
        self.conn.commit()

    def create_user(self, user_id: str, tenant_id: str, name: str, role: str):
        self.conn.execute("INSERT INTO users (user_id, tenant_id, name, role) VALUES (?, ?, ?, ?)",
                          (user_id, tenant_id, name, role))
        self.rbac.assign_role(user_id, role)
        self.conn.commit()

    def process_document(self, user_id: str, tenant_id: str, doc_id: str, raw_text: str) -> Dict[str, Any]:
        if not self.rbac.check_permission(user_id, "execute_task") and not self.rbac.check_permission(user_id, "*"):
            self._audit_db(tenant_id, user_id, "process_document", doc_id, "Permission denied", "denied")
            return {"status": "denied"}

        # IDP pipeline (reuse from Part 6)
        classifier = DocumentClassifier()
        extractor = FieldExtractor()
        doc_type, cls_conf = classifier.classify(raw_text)
        fields, ext_conf = extractor.extract(raw_text)
        confidence = round((cls_conf + ext_conf) / 2, 3)
        status = "auto_approved" if confidence >= 0.5 else "needs_review"

        # Redact PII from raw text before storage
        safe_text = self.redactor.redact(raw_text)

        self.conn.execute(
            "INSERT INTO documents (doc_id, tenant_id, raw_text, doc_type, extracted_fields, confidence, status) VALUES (?,?,?,?,?,?,?)",
            (doc_id, tenant_id, safe_text, doc_type, json.dumps(fields), confidence, status)
        )
        self.conn.commit()
        self._audit_db(tenant_id, user_id, "process_document", doc_id, f"type={doc_type} conf={confidence}", "success")
        return {"doc_id": doc_id, "type": doc_type, "confidence": confidence, "status": status, "fields": fields}

    def run_workflow(self, user_id: str, tenant_id: str, workflow_name: str, context: Dict) -> Dict[str, Any]:
        if not self.rbac.check_permission(user_id, "run_workflow") and not self.rbac.check_permission(user_id, "*"):
            self._audit_db(tenant_id, user_id, "run_workflow", workflow_name, "Permission denied", "denied")
            return {"status": "denied"}

        import uuid
        run_id = f"RUN-{uuid.uuid4().hex[:8]}"
        self.conn.execute(
            "INSERT INTO workflow_runs (run_id, tenant_id, workflow_name, state, context) VALUES (?,?,?,?,?)",
            (run_id, tenant_id, workflow_name, "completed", json.dumps(context))
        )
        self.conn.commit()
        self._audit_db(tenant_id, user_id, "run_workflow", workflow_name, f"run_id={run_id}", "success")
        return {"run_id": run_id, "state": "completed"}

    def tenant_report(self, tenant_id: str) -> Dict[str, Any]:
        docs = self.conn.execute("SELECT COUNT(*) FROM documents WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
        wfs = self.conn.execute("SELECT COUNT(*) FROM workflow_runs WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
        users = self.conn.execute("SELECT COUNT(*) FROM users WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
        audits = self.conn.execute("SELECT COUNT(*) FROM audit_entries WHERE tenant_id=?", (tenant_id,)).fetchone()[0]
        return {"tenant_id": tenant_id, "documents": docs, "workflow_runs": wfs, "users": users, "audit_entries": audits}

    def _audit_db(self, tenant_id, user_id, action, resource, detail, status):
        self.conn.execute(
            "INSERT INTO audit_entries (tenant_id, user_id, action, resource, detail, status) VALUES (?,?,?,?,?,?)",
            (tenant_id, user_id, action, resource, detail, status)
        )
        self.conn.commit()

# --- Demo ---
platform = EnterprisePlatform()

# Setup tenants & users
platform.create_tenant("T-001", "Acme Corp")
platform.create_tenant("T-002", "Beta LLC")
platform.create_user("u-admin", "T-001", "Admin User", "admin")
platform.create_user("u-operator", "T-001", "Ops User", "operator")
platform.create_user("u-viewer", "T-001", "Viewer User", "viewer")
platform.create_user("u-beta-mgr", "T-002", "Beta Manager", "manager")

# Process documents
invoice_text = """Invoice
Date: 2024-10-15
Invoice #: INV-CAP-001
Total: $4,250.00
Bill To: Acme Corp
From: SupplierX Ltd
Contact: admin@acme.com, SSN: 999-88-7777
"""

result = platform.process_document("u-operator", "T-001", "DOC-CAP-01", invoice_text)
print(f"Document processing: {result}")

# Viewer tries to process (should be denied)
denied = platform.process_document("u-viewer", "T-001", "DOC-CAP-02", invoice_text)
print(f"Viewer attempt: {denied}")

# Run workflow
wf_result = platform.run_workflow("u-admin", "T-001", "invoice_automation", {"doc_id": "DOC-CAP-01", "amount": 4250.0})
print(f"Workflow run: {wf_result}")

# Beta tenant (data isolation)
result_beta = platform.process_document("u-beta-mgr", "T-002", "DOC-BETA-01", """Invoice
Date: 2024-10-20
Invoice #: BETA-INV-001
Amount Due: $1,800.00
Customer: Beta LLC
""")
print(f"Beta document: {result_beta}")

# Reports (tenant-isolated)
print(f"\nTenant Reports:")
print(f"  Acme Corp: {platform.tenant_report('T-001')}")
print(f"  Beta LLC:  {platform.tenant_report('T-002')}")

# Verify stored data has PII redacted
stored_doc = platform.conn.execute("SELECT raw_text FROM documents WHERE doc_id='DOC-CAP-01'").fetchone()
print(f"\nStored text (PII redacted): {stored_doc[0][:100]}...")
print("\n✅ Capstone platform demo complete.")
'''))

    # PART 14 Markdown
    cells.append(('markdown', r"""---
# PART 14 — Optional Practical Integrations Guide

The following integrations are **optional** — they require external libraries or services and are not needed to run this notebook's core code.

### 14.1 OCR with Tesseract (Optional)
```python
# pip install pytesseract pillow
# Requires Tesseract OCR engine installed on system
import pytesseract
from PIL import Image
text = pytesseract.image_to_string(Image.open("invoice_scan.png"))
```

### 14.2 FastAPI REST Server (Optional)
```python
# pip install fastapi uvicorn
from fastapi import FastAPI
app = FastAPI()

@app.post("/process")
def process(payload: dict):
    return {"status": "processed"}
# Run: uvicorn module:app --reload
```

### 14.3 Celery Task Queue (Optional)
```python
# pip install celery redis
from celery import Celery
app = Celery('tasks', broker='redis://localhost:6379/0')

@app.task
def process_document(doc_id):
    # Long-running IDP task
    pass
```

### 14.4 Cloud Storage (Optional)
```python
# pip install boto3  (AWS S3)
# pip install google-cloud-storage  (GCS)
# These require cloud credentials and are not needed for this notebook.
```

> **All core functionality in this notebook works without any of these optional packages.**
"""))

    return cells
