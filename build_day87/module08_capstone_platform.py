"""
build_day87/module08_capstone_platform.py
Part 9: Complete SaaS Capstone Project
Chapter 25: Build a Multi-Tenant AI SaaS Platform
("AI Productivity and Intelligence SaaS Platform")
"""

def get_cells():
    cells = []

    # Chapter 25 Markdown Intro
    cells.append(('markdown', r"""---
# PART 9 — COMPLETE SAAS CAPSTONE PROJECT

## Chapter 25: Build a Multi-Tenant AI SaaS Platform

### 25.1 AI Productivity and Intelligence SaaS Platform
In this capstone project, we synthesize every architectural, database, security, billing, usage-metering, and AI engineering layer into one cohesive, end-to-end multi-tenant platform offering three commercial AI tools:
1. **AI Document Assistant**: Tenant-isolated document upload, TF-IDF retrieval, and cited evidence summaries.
2. **AI Data Science Assistant**: Automated CSV validation, EDA, leak-free baseline ML modeling, and evaluation reporting.
3. **AI Research Assistant**: Multi-topic mock synthesis with structured key findings and citation grounding.

> [!CAUTION]
> **Educational Prototype Notice**: This capstone is an **educational software engineering prototype** utilizing SQLite, standard-library PBKDF2/HMAC authentication, a `MockPaymentGateway`, and deterministic mock LLM responses. It is **not** a production-audited payment processor or identity provider—real commercial deployments must integrate PCI-compliant payment providers, established auth/OIDC libraries over HTTPS, and formal security audits.
"""))

    # Chapter 25 Code Cell 1: Core Infrastructure, Security, DB, Billing & Usage Classes
    cells.append(('code', r'''"""
Chapter 25 Capstone (Part A): Core Platform Architecture (21 Required Classes - Foundation & Billing)
Implements DatabaseManager, AuditLogger, PermissionManager, RoleManager, TenantManager,
UserManager, AuthenticationManager, PlanManager, SubscriptionManager, MockPaymentGateway,
InvoiceManager, BillingManager, UsageTracker, QuotaManager, and CostManager.
"""
from __future__ import annotations
import sqlite3
import hashlib
import hmac
import secrets
import json
import uuid
import io
import re
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional, Tuple, Set
import numpy as np
import pandas as pd

class CapstoneSecurityError(PermissionError):
    pass

class CapstoneQuotaError(RuntimeError):
    pass

class DatabaseManager:
    """Manages SQLite connection, schema initialization, and ACID transactions."""
    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.init_schema()

    def init_schema(self) -> None:
        self.conn.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS cap_tenants (
            tenant_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT UNIQUE NOT NULL,
            settings_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cap_users (
            user_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            FOREIGN KEY (tenant_id) REFERENCES cap_tenants(tenant_id)
        );
        CREATE TABLE IF NOT EXISTS cap_subscriptions (
            subscription_id TEXT PRIMARY KEY,
            tenant_id TEXT UNIQUE NOT NULL,
            plan_id TEXT NOT NULL,
            status TEXT NOT NULL,
            period_start TEXT NOT NULL,
            period_end TEXT NOT NULL,
            FOREIGN KEY (tenant_id) REFERENCES cap_tenants(tenant_id)
        );
        CREATE TABLE IF NOT EXISTS cap_usage (
            tenant_id TEXT NOT NULL,
            billing_month TEXT NOT NULL,
            requests_used INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            storage_bytes INTEGER NOT NULL DEFAULT 0,
            cost_usd REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (tenant_id, billing_month)
        );
        CREATE TABLE IF NOT EXISTS cap_invoices (
            invoice_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            invoice_number TEXT UNIQUE NOT NULL,
            plan_id TEXT NOT NULL,
            amount_usd REAL NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (tenant_id) REFERENCES cap_tenants(tenant_id)
        );
        CREATE TABLE IF NOT EXISTS cap_payments (
            payment_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            invoice_id TEXT NOT NULL,
            amount_usd REAL NOT NULL,
            status TEXT NOT NULL,
            idempotency_key TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS cap_documents (
            doc_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            content TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (tenant_id) REFERENCES cap_tenants(tenant_id)
        );
        CREATE TABLE IF NOT EXISTS cap_audit_logs (
            log_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            action TEXT NOT NULL,
            detail TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)
        self.conn.commit()

class AuditLogger:
    """Append-only tenant-scoped audit trail."""
    def __init__(self, db: DatabaseManager):
        self.db = db

    def log(self, tenant_id: str, actor_id: str, action: str, detail: str) -> None:
        self.db.conn.execute(
            "INSERT INTO cap_audit_logs VALUES (?, ?, ?, ?, ?, ?)",
            (f"log_{uuid.uuid4().hex[:8]}", tenant_id, actor_id, action, detail, datetime.now(timezone.utc).isoformat())
        )
        self.db.conn.commit()

    def list_logs(self, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if tenant_id:
            rows = self.db.conn.execute("SELECT * FROM cap_audit_logs WHERE tenant_id = ? ORDER BY created_at", (tenant_id,)).fetchall()
        else:
            rows = self.db.conn.execute("SELECT * FROM cap_audit_logs ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

class PermissionManager:
    """Registry of granular platform permissions."""
    def __init__(self):
        self.perms: Set[str] = {"platform:admin", "tenant:manage", "billing:manage", "ai:use", "doc:upload", "doc:read"}

    def is_valid(self, perm: str) -> bool:
        return perm in self.perms

class RoleManager:
    """Maps roles to permission sets."""
    def __init__(self, perm_mgr: PermissionManager):
        self.perm_mgr = perm_mgr
        self.roles: Dict[str, Set[str]] = {
            "Super Admin": {"platform:admin", "tenant:manage", "billing:manage", "ai:use", "doc:upload", "doc:read"},
            "Tenant Admin": {"tenant:manage", "billing:manage", "ai:use", "doc:upload", "doc:read"},
            "Manager": {"tenant:manage", "ai:use", "doc:upload", "doc:read"},
            "Standard User": {"ai:use", "doc:upload", "doc:read"},
            "Read-Only User": {"doc:read"},
        }

    def has_permission(self, role: str, perm: str) -> bool:
        return perm in self.roles.get(role, set())

class TenantManager:
    """Creates and manages isolated multi-tenant workspaces."""
    def __init__(self, db: DatabaseManager, audit: AuditLogger):
        self.db = db
        self.audit = audit

    def register_tenant(self, name: str, slug: str, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if len(name.strip()) < 2:
            raise ValueError("Tenant name too short.")
        tid = f"ten_{uuid.uuid4().hex[:8]}"
        cfg = settings or {"preferred_model": "edu-mini-1", "max_team_members": 5}
        now = datetime.now(timezone.utc).isoformat()
        self.db.conn.execute(
            "INSERT INTO cap_tenants VALUES (?, ?, ?, ?, ?)",
            (tid, name.strip(), slug.strip().lower(), json.dumps(cfg), now)
        )
        self.db.conn.commit()
        self.audit.log(tid, "system", "tenant.registered", f"Registered tenant {name} ({slug})")
        return {"tenant_id": tid, "name": name, "slug": slug, "settings": cfg}

    def update_settings(self, tenant_id: str, actor_id: str, new_settings: Dict[str, Any]) -> Dict[str, Any]:
        row = self.db.conn.execute("SELECT settings_json FROM cap_tenants WHERE tenant_id = ?", (tenant_id,)).fetchone()
        if not row:
            raise KeyError("Tenant not found.")
        merged = {**json.loads(row["settings_json"]), **new_settings}
        self.db.conn.execute("UPDATE cap_tenants SET settings_json = ? WHERE tenant_id = ?", (json.dumps(merged), tenant_id))
        self.db.conn.commit()
        self.audit.log(tenant_id, actor_id, "tenant.settings_updated", json.dumps(new_settings))
        return merged

class UserManager:
    """Manages user profiles, salted PBKDF2 password hashing, and role assignment."""
    def __init__(self, db: DatabaseManager, audit: AuditLogger):
        self.db = db
        self.audit = audit

    @staticmethod
    def _hash_pw(pw: str) -> str:
        if len(pw) < 8:
            raise ValueError("Password must be >= 8 characters.")
        salt = secrets.token_bytes(16)
        dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 100_000)
        return f"{salt.hex()}:{dk.hex()}"

    @staticmethod
    def _verify_pw(pw: str, stored: str) -> bool:
        salt_hex, dk_hex = stored.split(":")
        computed = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt_hex), 100_000)
        return hmac.compare_digest(computed, bytes.fromhex(dk_hex))

    def register_user(self, tenant_id: str, email: str, password: str, full_name: str, role: str = "Standard User") -> Dict[str, Any]:
        uid = f"usr_{uuid.uuid4().hex[:8]}"
        self.db.conn.execute(
            "INSERT INTO cap_users VALUES (?, ?, ?, ?, ?, ?, 1)",
            (uid, tenant_id, email.strip().lower(), self._hash_pw(password), full_name, role)
        )
        self.db.conn.commit()
        self.audit.log(tenant_id, uid, "user.registered", f"Email={email}, Role={role}")
        return {"user_id": uid, "tenant_id": tenant_id, "email": email.lower(), "full_name": full_name, "role": role}

    def assign_role(self, tenant_id: str, actor_id: str, target_user_id: str, new_role: str) -> None:
        cur = self.db.conn.execute(
            "UPDATE cap_users SET role = ? WHERE user_id = ? AND tenant_id = ?",
            (new_role, target_user_id, tenant_id)
        )
        if cur.rowcount == 0:
            raise CapstoneSecurityError("Cannot assign role outside active tenant.")
        self.db.conn.commit()
        self.audit.log(tenant_id, actor_id, "user.role_assigned", f"target={target_user_id}, role={new_role}")

    def list_team_members(self, tenant_id: str) -> List[Dict[str, Any]]:
        rows = self.db.conn.execute(
            "SELECT user_id, tenant_id, email, full_name, role, is_active FROM cap_users WHERE tenant_id = ?",
            (tenant_id,)
        ).fetchall()
        return [dict(r) for r in rows]

class AuthenticationManager:
    """Handles login verification, session tokens, and RBAC permission checks."""
    def __init__(self, db: DatabaseManager, role_mgr: RoleManager, audit: AuditLogger):
        self.db = db
        self.role_mgr = role_mgr
        self.audit = audit
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def login(self, email: str, password: str) -> str:
        row = self.db.conn.execute("SELECT * FROM cap_users WHERE email = ?", (email.strip().lower(),)).fetchone()
        if not row or not row["is_active"] or not UserManager._verify_pw(password, row["password_hash"]):
            raise CapstoneSecurityError("Invalid credentials or inactive user.")
        token = f"cap_tok_{secrets.token_hex(12)}"
        self.sessions[token] = {"user_id": row["user_id"], "tenant_id": row["tenant_id"], "role": row["role"], "email": row["email"]}
        self.audit.log(row["tenant_id"], row["user_id"], "auth.login", "Login succeeded")
        return token

    def verify(self, token: str, required_perm: Optional[str] = None) -> Dict[str, Any]:
        ctx = self.sessions.get(token)
        if not ctx:
            raise CapstoneSecurityError("Invalid or expired session token.")
        if required_perm and not self.role_mgr.has_permission(ctx["role"], required_perm):
            raise CapstoneSecurityError(f"Role '{ctx['role']}' lacks permission '{required_perm}'.")
        return ctx

@dataclass(frozen=True)
class CapPlan:
    plan_id: str
    name: str
    price_usd: float
    monthly_requests: int
    monthly_tokens: int
    storage_bytes: int
    model_tier: str

class PlanManager:
    """Defines Free, Starter, Professional, and Enterprise subscription plans."""
    def __init__(self):
        self.plans: Dict[str, CapPlan] = {
            "free": CapPlan("free", "Free", 0.0, 2, 10_000, 5_000, "edu-mini-1"),
            "starter": CapPlan("starter", "Starter", 29.0, 500, 500_000, 500_000, "edu-balanced-2"),
            "pro": CapPlan("pro", "Professional", 99.0, 5_000, 5_000_000, 5_000_000, "edu-flagship-3"),
            "enterprise": CapPlan("enterprise", "Enterprise", 399.0, 50_000, 50_000_000, 50_000_000, "edu-flagship-3"),
        }

    def get(self, plan_id: str) -> CapPlan:
        if plan_id not in self.plans:
            raise ValueError(f"Unknown plan: {plan_id}")
        return self.plans[plan_id]

class SubscriptionManager:
    """Manages active tenant subscriptions, activations, upgrades, and cancellations."""
    def __init__(self, db: DatabaseManager, plan_mgr: PlanManager, audit: AuditLogger):
        self.db = db
        self.plan_mgr = plan_mgr
        self.audit = audit

    def activate(self, tenant_id: str, actor_id: str, plan_id: str) -> Dict[str, Any]:
        self.plan_mgr.get(plan_id)
        now = datetime.now(timezone.utc)
        end = now + timedelta(days=30)
        sub_id = f"sub_{uuid.uuid4().hex[:8]}"
        self.db.conn.execute(
            """INSERT INTO cap_subscriptions (subscription_id, tenant_id, plan_id, status, period_start, period_end)
               VALUES (?, ?, ?, 'active', ?, ?)
               ON CONFLICT(tenant_id) DO UPDATE SET plan_id=excluded.plan_id, status='active', period_start=excluded.period_start, period_end=excluded.period_end""",
            (sub_id, tenant_id, plan_id, now.isoformat(), end.isoformat())
        )
        self.db.conn.commit()
        self.audit.log(tenant_id, actor_id, "subscription.activated", f"plan={plan_id}")
        return self.get_subscription(tenant_id)

    def get_subscription(self, tenant_id: str) -> Dict[str, Any]:
        row = self.db.conn.execute("SELECT * FROM cap_subscriptions WHERE tenant_id = ?", (tenant_id,)).fetchone()
        if not row:
            raise RuntimeError("No subscription found for tenant.")
        return dict(row)

    def cancel(self, tenant_id: str, actor_id: str) -> None:
        self.db.conn.execute("UPDATE cap_subscriptions SET status = 'cancelled' WHERE tenant_id = ?", (tenant_id,))
        self.db.conn.commit()
        self.audit.log(tenant_id, actor_id, "subscription.cancelled", "Subscription cancelled")

class MockPaymentGateway:
    """Simulated PSP (never stores raw cards; educational simulation only)."""
    def charge(self, tenant_id: str, invoice_id: str, amount_usd: float, idempotency_key: str, succeed: bool = True) -> Dict[str, Any]:
        if amount_usd < 0:
            raise ValueError("Invalid charge amount.")
        return {
            "payment_id": f"pay_{uuid.uuid4().hex[:8]}",
            "tenant_id": tenant_id,
            "invoice_id": invoice_id,
            "amount_usd": round(amount_usd, 2),
            "status": "succeeded" if succeed else "failed",
            "idempotency_key": idempotency_key,
        }

class InvoiceManager:
    """Generates sequential tenant invoices persisted in SQLite."""
    def __init__(self, db: DatabaseManager):
        self.db = db
        self.seq = 0

    def create_invoice(self, tenant_id: str, plan_id: str, amount_usd: float, status: str = "paid") -> Dict[str, Any]:
        self.seq += 1
        inv_id = f"inv_{uuid.uuid4().hex[:8]}"
        inv_num = f"CAP-2026-{self.seq:04d}"
        now = datetime.now(timezone.utc).isoformat()
        self.db.conn.execute(
            "INSERT INTO cap_invoices VALUES (?, ?, ?, ?, ?, ?, ?)",
            (inv_id, tenant_id, inv_num, plan_id, round(amount_usd, 2), status, now)
        )
        self.db.conn.commit()
        return {"invoice_id": inv_id, "invoice_number": inv_num, "tenant_id": tenant_id, "plan_id": plan_id, "amount_usd": round(amount_usd, 2), "status": status}

    def list_invoices(self, tenant_id: str) -> List[Dict[str, Any]]:
        rows = self.db.conn.execute("SELECT * FROM cap_invoices WHERE tenant_id = ?", (tenant_id,)).fetchall()
        return [dict(r) for r in rows]

class BillingManager:
    """Coordinates MockPaymentGateway, InvoiceManager, and SubscriptionManager."""
    def __init__(self, db: DatabaseManager, sub_mgr: SubscriptionManager, plan_mgr: PlanManager, gw: MockPaymentGateway, inv_mgr: InvoiceManager, audit: AuditLogger):
        self.db = db
        self.sub_mgr = sub_mgr
        self.plan_mgr = plan_mgr
        self.gw = gw
        self.inv_mgr = inv_mgr
        self.audit = audit

    def upgrade_plan_with_payment(self, tenant_id: str, actor_id: str, target_plan_id: str, succeed: bool = True) -> Dict[str, Any]:
        plan = self.plan_mgr.get(target_plan_id)
        inv = self.inv_mgr.create_invoice(tenant_id, target_plan_id, plan.price_usd, status="pending")
        pay = self.gw.charge(tenant_id, inv["invoice_id"], plan.price_usd, idempotency_key=f"idem_{inv['invoice_id']}", succeed=succeed)
        self.db.conn.execute(
            "INSERT INTO cap_payments VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pay["payment_id"], tenant_id, inv["invoice_id"], pay["amount_usd"], pay["status"], pay["idempotency_key"], datetime.now(timezone.utc).isoformat())
        )
        if pay["status"] != "succeeded":
            self.db.conn.execute("UPDATE cap_invoices SET status = 'failed' WHERE invoice_id = ?", (inv["invoice_id"],))
            self.db.conn.commit()
            raise RuntimeError("Simulated payment failed; subscription unchanged.")
        self.db.conn.execute("UPDATE cap_invoices SET status = 'paid' WHERE invoice_id = ?", (inv["invoice_id"],))
        self.db.conn.commit()
        sub = self.sub_mgr.activate(tenant_id, actor_id, target_plan_id)
        inv["status"] = "paid"
        self.audit.log(tenant_id, actor_id, "billing.upgraded", f"Upgraded to {target_plan_id}, invoice={inv['invoice_number']}")
        return {"subscription": sub, "invoice": inv, "payment": pay}

class CostManager:
    """Computes AI COGS from hypothetical model token rates."""
    RATES = {
        "edu-mini-1": (0.15, 0.60),
        "edu-balanced-2": (1.25, 5.00),
        "edu-flagship-3": (5.00, 15.00),
    }

    def calculate(self, model_tier: str, in_tok: int, out_tok: int) -> float:
        r_in, r_out = self.RATES.get(model_tier, (0.50, 1.50))
        return round((in_tok / 1_000_000) * r_in + (out_tok / 1_000_000) * r_out + 0.0001, 6)

class UsageTracker:
    """Tracks requests, input/output tokens, storage bytes, and AI COGS per tenant/month."""
    def __init__(self, db: DatabaseManager):
        self.db = db

    def current_month(self) -> str:
        return "2026-11"

    def ensure_row(self, tenant_id: str, month: Optional[str] = None) -> str:
        m = month or self.current_month()
        self.db.conn.execute("INSERT OR IGNORE INTO cap_usage (tenant_id, billing_month) VALUES (?, ?)", (tenant_id, m))
        self.db.conn.commit()
        return m

    def record_ai_usage(self, tenant_id: str, in_tok: int, out_tok: int, cost_usd: float, month: Optional[str] = None) -> None:
        m = self.ensure_row(tenant_id, month)
        self.db.conn.execute(
            """UPDATE cap_usage
               SET requests_used = requests_used + 1, input_tokens = input_tokens + ?, output_tokens = output_tokens + ?, cost_usd = ROUND(cost_usd + ?, 6)
               WHERE tenant_id = ? AND billing_month = ?""",
            (in_tok, out_tok, cost_usd, tenant_id, m)
        )
        self.db.conn.commit()

    def add_storage(self, tenant_id: str, size_bytes: int, month: Optional[str] = None) -> None:
        m = self.ensure_row(tenant_id, month)
        self.db.conn.execute(
            "UPDATE cap_usage SET storage_bytes = storage_bytes + ? WHERE tenant_id = ? AND billing_month = ?",
            (size_bytes, tenant_id, m)
        )
        self.db.conn.commit()

    def get_usage(self, tenant_id: str, month: Optional[str] = None) -> Dict[str, Any]:
        m = self.ensure_row(tenant_id, month)
        row = self.db.conn.execute("SELECT * FROM cap_usage WHERE tenant_id = ? AND billing_month = ?", (tenant_id, m)).fetchone()
        return dict(row)

class QuotaManager:
    """Enforces subscription status, monthly requests, token limits, and storage caps."""
    def __init__(self, sub_mgr: SubscriptionManager, plan_mgr: PlanManager, usage_tracker: UsageTracker):
        self.sub_mgr = sub_mgr
        self.plan_mgr = plan_mgr
        self.usage_tracker = usage_tracker

    def assert_ai_allowed(self, tenant_id: str, est_tokens: int = 200) -> CapPlan:
        sub = self.sub_mgr.get_subscription(tenant_id)
        if sub["status"] != "active":
            raise CapstoneQuotaError(f"Subscription status is '{sub['status']}'.")
        plan = self.plan_mgr.get(sub["plan_id"])
        u = self.usage_tracker.get_usage(tenant_id)
        if u["requests_used"] + 1 > plan.monthly_requests:
            raise CapstoneQuotaError(f"Monthly request quota exceeded ({u['requests_used']}/{plan.monthly_requests}) on {plan.name} plan.")
        if (u["input_tokens"] + u["output_tokens"] + est_tokens) > plan.monthly_tokens:
            raise CapstoneQuotaError(f"Monthly token quota exceeded on {plan.name} plan.")
        return plan

    def assert_storage_allowed(self, tenant_id: str, new_bytes: int) -> None:
        sub = self.sub_mgr.get(tenant_id) if hasattr(self.sub_mgr, "get") else self.sub_mgr.get_subscription(tenant_id)
        plan = self.plan_mgr.get(sub["plan_id"])
        u = self.usage_tracker.get_usage(tenant_id)
        if u["storage_bytes"] + new_bytes > plan.storage_bytes:
            raise CapstoneQuotaError(f"Storage quota exceeded ({u['storage_bytes'] + new_bytes} > {plan.storage_bytes} bytes).")

print("Capstone Part A classes loaded successfully (15 core infrastructure & billing classes).")
'''))

    # Chapter 25 Code Cell 2: AI Tools, AdminAnalytics, SaaSApplication & 15-Step Scenario
    cells.append(('code', r'''"""
Chapter 25 Capstone (Part B): AI Services, AdminAnalytics, SaaSApplication,
and Complete 15-Step End-to-End Scenario Demonstration.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

class DocumentManager:
    """Tenant-isolated document persistence and retrieval store."""
    def __init__(self, db: DatabaseManager, quota: QuotaManager, usage: UsageTracker, audit: AuditLogger):
        self.db = db
        self.quota = quota
        self.usage = usage
        self.audit = audit

    def upload(self, tenant_id: str, actor_id: str, filename: str, content: str) -> str:
        raw_bytes = len(content.encode("utf-8"))
        self.quota.assert_storage_allowed(tenant_id, raw_bytes)
        doc_id = f"doc_{uuid.uuid4().hex[:8]}"
        self.db.conn.execute(
            "INSERT INTO cap_documents VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, tenant_id, filename, content, raw_bytes, datetime.now(timezone.utc).isoformat())
        )
        self.db.conn.commit()
        self.usage.add_storage(tenant_id, raw_bytes)
        self.audit.log(tenant_id, actor_id, "document.uploaded", f"{filename} ({raw_bytes} bytes)")
        return doc_id

    def get_tenant_documents(self, tenant_id: str) -> List[Dict[str, Any]]:
        rows = self.db.conn.execute("SELECT * FROM cap_documents WHERE tenant_id = ?", (tenant_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_document_strict(self, active_tenant_id: str, doc_id: str) -> Dict[str, Any]:
        row = self.db.conn.execute("SELECT * FROM cap_documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if not row:
            raise KeyError("Document not found.")
        if row["tenant_id"] != active_tenant_id:
            raise CapstoneSecurityError(f"ISOLATION BLOCK: Tenant {active_tenant_id} cannot access document owned by {row['tenant_id']}.")
        return dict(row)

class DocumentAssistant:
    """Tool 1: Tenant-isolated TF-IDF retrieval + Mock LLM evidence summary."""
    def __init__(self, doc_mgr: DocumentManager):
        self.doc_mgr = doc_mgr

    def query(self, tenant_id: str, question: str, model_tier: str) -> Dict[str, Any]:
        docs = self.doc_mgr.get_tenant_documents(tenant_id)
        if not docs:
            return {"answer": "No documents uploaded in your tenant workspace.", "in_tokens": 20, "out_tokens": 15}
        texts = [d["content"] for d in docs]
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform(texts + [question])
        sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
        best_idx = int(np.argmax(sims))
        best_doc = docs[best_idx]
        answer = f"[{model_tier}] Grounded in '{best_doc['filename']}' (sim={sims[best_idx]:.3f}): {best_doc['content'][:160]}"
        return {"answer": answer, "source": best_doc["filename"], "in_tokens": len(question.split()) * 2 + 120, "out_tokens": 85}

class ResearchAssistant:
    """Tool 2: Structured mock research synthesis assistant."""
    def synthesize(self, topic: str, model_tier: str) -> Dict[str, Any]:
        report = (
            f"[{model_tier}] Research Brief on '{topic}': "
            "1) Key Market Driver: workflow automation ROI. "
            "2) Technical Risk: unthrottled inference COGS. "
            "3) Recommendation: hybrid pricing + tenant-scoped RAG."
        )
        return {"report": report, "in_tokens": len(topic.split()) * 3 + 90, "out_tokens": 110}

class DataScienceAssistant:
    """Tool 3: Leak-free CSV analysis and baseline classification report."""
    def analyze_csv(self, csv_text: str, target_col: str, model_tier: str) -> Dict[str, Any]:
        df = pd.read_csv(io.StringIO(csv_text))
        X = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).fillna(0)
        y = df[target_col]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=300, random_state=42))])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        acc = round(float(accuracy_score(y_te, preds)), 4)
        f1 = round(float(f1_score(y_te, preds)), 4)
        return {
            "summary": f"[{model_tier}] Analyzed {len(df)} rows; held-out test Accuracy={acc}, F1={f1} (prototype baseline).",
            "in_tokens": 250,
            "out_tokens": 120,
        }

class AdminAnalytics:
    """Platform-wide revenue, usage, cost, and audit dashboard (Super Admin restricted)."""
    def __init__(self, db: DatabaseManager, role_mgr: RoleManager):
        self.db = db
        self.role_mgr = role_mgr

    def get_dashboard(self, actor_role: str) -> Dict[str, Any]:
        if not self.role_mgr.has_permission(actor_role, "platform:admin"):
            raise CapstoneSecurityError(f"Admin dashboard forbidden for role '{actor_role}'.")
        tenants = self.db.conn.execute("SELECT COUNT(*) AS c FROM cap_tenants").fetchone()["c"]
        users = self.db.conn.execute("SELECT COUNT(*) AS c FROM cap_users").fetchone()["c"]
        rev = self.db.conn.execute("SELECT COALESCE(SUM(amount_usd), 0) AS r FROM cap_invoices WHERE status='paid'").fetchone()["r"]
        usage_row = self.db.conn.execute("SELECT COALESCE(SUM(requests_used),0) AS reqs, COALESCE(SUM(input_tokens+output_tokens),0) AS toks, COALESCE(SUM(cost_usd),0) AS cost FROM cap_usage").fetchone()
        sub_dist = [dict(r) for r in self.db.conn.execute("SELECT plan_id, COUNT(*) AS cnt FROM cap_subscriptions GROUP BY plan_id").fetchall()]
        return {
            "total_tenants": tenants,
            "total_users": users,
            "paid_revenue_usd": round(float(rev), 2),
            "total_ai_requests": usage_row["reqs"],
            "total_tokens": usage_row["toks"],
            "total_ai_cogs_usd": round(float(usage_row["cost"]), 6),
            "subscription_distribution": sub_dist,
        }

class SaaSApplication:
    """Top-level facade wiring all 21 components of the AI Productivity & Intelligence SaaS Platform."""
    def __init__(self):
        self.db = DatabaseManager(":memory:")
        self.audit = AuditLogger(self.db)
        self.perm_mgr = PermissionManager()
        self.role_mgr = RoleManager(self.perm_mgr)
        self.tenant_mgr = TenantManager(self.db, self.audit)
        self.user_mgr = UserManager(self.db, self.audit)
        self.auth_mgr = AuthenticationManager(self.db, self.role_mgr, self.audit)
        self.plan_mgr = PlanManager()
        self.sub_mgr = SubscriptionManager(self.db, self.plan_mgr, self.audit)
        self.gw = MockPaymentGateway()
        self.inv_mgr = InvoiceManager(self.db)
        self.billing_mgr = BillingManager(self.db, self.sub_mgr, self.plan_mgr, self.gw, self.inv_mgr, self.audit)
        self.cost_mgr = CostManager()
        self.usage_tracker = UsageTracker(self.db)
        self.quota_mgr = QuotaManager(self.sub_mgr, self.plan_mgr, self.usage_tracker)
        self.doc_mgr = DocumentManager(self.db, self.quota_mgr, self.usage_tracker, self.audit)
        self.doc_ai = DocumentAssistant(self.doc_mgr)
        self.research_ai = ResearchAssistant()
        self.ds_ai = DataScienceAssistant()
        self.admin_analytics = AdminAnalytics(self.db, self.role_mgr)

    def run_ai_tool(self, token: str, tool_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        ctx = self.auth_mgr.verify(token, "ai:use")
        tid, uid = ctx["tenant_id"], ctx["user_id"]
        plan = self.quota_mgr.assert_ai_allowed(tid)

        if tool_name == "document":
            out = self.doc_ai.query(tid, payload["question"], plan.model_tier)
        elif tool_name == "research":
            out = self.research_ai.synthesize(payload["topic"], plan.model_tier)
        elif tool_name == "datascience":
            out = self.ds_ai.analyze_csv(payload["csv_text"], payload["target_col"], plan.model_tier)
        else:
            raise ValueError(f"Unknown AI tool: {tool_name}")

        cost = self.cost_mgr.calculate(plan.model_tier, out["in_tokens"], out["out_tokens"])
        self.usage_tracker.record_ai_usage(tid, out["in_tokens"], out["out_tokens"], cost)
        self.audit.log(tid, uid, f"ai.{tool_name}", f"model={plan.model_tier}, cost=${cost}")
        return {"tool": tool_name, "model_tier": plan.model_tier, "cost_usd": cost, **out}

# ==============================================================================
# EXECUTE 15-STEP CAPSTONE SCENARIO
# ==============================================================================
app = SaaSApplication()

# Seed internal platform Super Admin tenant/user for step 13
t_platform = app.tenant_mgr.register_tenant("Platform Internal Ops", "platform-ops")
u_super = app.user_mgr.register_user(t_platform["tenant_id"], "ops@platform.internal", "SuperAdmin!99", "Platform Ops", "Super Admin")
app.sub_mgr.activate(t_platform["tenant_id"], u_super["user_id"], "enterprise")

# 1. Register a new customer tenant
t1 = app.tenant_mgr.register_tenant("Indus AI Studio", "indus-ai")
print("Step 01 - Registered Tenant:", t1["tenant_id"], t1["name"])

# 2. Register a user
u1 = app.user_mgr.register_user(t1["tenant_id"], "hana@indusai.test", "HanaSecure!42", "Hana Siddiqui", "Standard User")
print("Step 02 - Registered User  :", u1["user_id"], u1["email"], "| initial role:", u1["role"])

# 3. Assign role -> Tenant Admin
app.user_mgr.assign_role(t1["tenant_id"], "system", u1["user_id"], "Tenant Admin")
tok1 = app.auth_mgr.login("hana@indusai.test", "HanaSecure!42")
print("Step 03 - Role Assigned    : Tenant Admin (login succeeded)")

# 4. Activate a Free subscription (limit = 2 requests/month for demo)
sub1 = app.sub_mgr.activate(t1["tenant_id"], u1["user_id"], "free")
print("Step 04 - Activated Sub    :", sub1["plan_id"], "| status:", sub1["status"])

# 5. Upload document & submit an AI document request
doc1 = app.doc_mgr.upload(t1["tenant_id"], u1["user_id"], "pricing_policy.txt", "Indus AI Studio offers 99.9% SLA and enterprise SOC2 compliance controls.")
r_doc = app.run_ai_tool(tok1, "document", {"question": "What SLA does Indus AI Studio offer?"})
print("Step 05 - AI Doc Request   :", r_doc["answer"])

# 6 & 7. Track consumption & submit 2nd request (hits Free limit of 2)
r_res = app.run_ai_tool(tok1, "research", {"topic": "Multi-Tenant SaaS Unit Economics"})
print("Step 06/07 - Usage Tracked :", app.usage_tracker.get_usage(t1["tenant_id"]))

# 8. Attempt 3rd AI operation exceeding Free plan limit (2 requests)
try:
    app.run_ai_tool(tok1, "research", {"topic": "Should be blocked"})
except CapstoneQuotaError as q_err:
    print("Step 08 - Free Limit Block :", q_err)

# 9 & 10. Upgrade to Professional plan via simulated payment & generate invoice
up_res = app.billing_mgr.upgrade_plan_with_payment(t1["tenant_id"], u1["user_id"], "pro", succeed=True)
print("Step 09 - Plan Upgraded    :", up_res["subscription"]["plan_id"], "| Payment:", up_res["payment"]["status"])
print("Step 10 - Invoice Created  :", up_res["invoice"]["invoice_number"], f"${up_res['invoice']['amount_usd']}")

# 11. Submit another AI request (AI Data Science Assistant on upgraded Pro tier!)
from sklearn.datasets import make_classification
X_cap, y_cap = make_classification(n_samples=120, n_features=4, random_state=42)
cap_df = pd.DataFrame(X_cap, columns=["f1", "f2", "f3", "f4"])
cap_df["target"] = y_cap
r_ds = app.run_ai_tool(tok1, "datascience", {"csv_text": cap_df.to_csv(index=False), "target_col": "target"})
print("Step 11 - AI DS Request    :", r_ds["summary"])

# 12. Generate Usage Report
usage_rep = app.usage_tracker.get_usage(t1["tenant_id"])
print("Step 12 - Usage Report     :", usage_rep)

# 13. Display Admin Dashboard (Super Admin)
admin_dash = app.admin_analytics.get_dashboard("Super Admin")
print("Step 13 - Admin Dashboard  :", admin_dash)

# 14. Demonstrate Tenant Isolation (Tenant 2 cannot read Tenant 1's document)
t2 = app.tenant_mgr.register_tenant("Rival Org", "rival-org")
try:
    app.doc_mgr.get_document_strict(t2["tenant_id"], doc1)
except CapstoneSecurityError as iso_err:
    print("Step 14 - Tenant Isolation :", iso_err)

# 15. Demonstrate Audit Logging
logs = app.audit.list_logs(t1["tenant_id"])
print(f"Step 15 - Audit Logs ({len(logs)} events recorded for {t1['tenant_id']}), latest:", logs[-1]["action"], "->", logs[-1]["detail"])
'''))

    # Chapter 25 Code Cell 3: Automated Capstone Validation Suite
    cells.append(('code', r'''"""
Chapter 25 Capstone Validation Suite (Unit, Integration, Isolation, Auth, Billing & Error Tests)
"""
import unittest

class TestCapstoneSaaSPlatform(unittest.TestCase):
    def setUp(self):
        self.app = SaaSApplication()
        self.t_a = self.app.tenant_mgr.register_tenant("Tenant A", "tenant-a")["tenant_id"]
        self.t_b = self.app.tenant_mgr.register_tenant("Tenant B", "tenant-b")["tenant_id"]
        self.u_a = self.app.user_mgr.register_user(self.t_a, "a@ta.test", "PassWord!11", "User A", "Tenant Admin")
        self.u_b = self.app.user_mgr.register_user(self.t_b, "b@tb.test", "PassWord!22", "User B", "Read-Only User")
        self.app.sub_mgr.activate(self.t_a, self.u_a["user_id"], "free")
        self.app.sub_mgr.activate(self.t_b, self.u_b["user_id"], "starter")
        self.tok_a = self.app.auth_mgr.login("a@ta.test", "PassWord!11")
        self.tok_b = self.app.auth_mgr.login("b@tb.test", "PassWord!22")

    def test_01_authentication_and_rbac(self):
        with self.assertRaises(CapstoneSecurityError):
            self.app.auth_mgr.login("a@ta.test", "WrongPassword")
        with self.assertRaises(CapstoneSecurityError):
            self.app.run_ai_tool(self.tok_b, "research", {"topic": "Blocked for Read-Only"})

    def test_02_tenant_isolation_documents(self):
        doc_a = self.app.doc_mgr.upload(self.t_a, self.u_a["user_id"], "secret_a.txt", "Confidential A")
        with self.assertRaises(CapstoneSecurityError):
            self.app.doc_mgr.get_document_strict(self.t_b, doc_a)

    def test_03_quota_enforcement_and_upgrade(self):
        self.app.run_ai_tool(self.tok_a, "research", {"topic": "Req 1"})
        self.app.run_ai_tool(self.tok_a, "research", {"topic": "Req 2"})
        with self.assertRaises(CapstoneQuotaError):
            self.app.run_ai_tool(self.tok_a, "research", {"topic": "Req 3 blocked"})
        up = self.app.billing_mgr.upgrade_plan_with_payment(self.t_a, self.u_a["user_id"], "starter", succeed=True)
        self.assertEqual(up["subscription"]["plan_id"], "starter")
        res = self.app.run_ai_tool(self.tok_a, "research", {"topic": "Req 3 after upgrade"})
        self.assertIn("Research Brief", res["report"])

    def test_04_payment_failure_preserves_old_plan(self):
        with self.assertRaises(RuntimeError):
            self.app.billing_mgr.upgrade_plan_with_payment(self.t_a, self.u_a["user_id"], "pro", succeed=False)
        self.assertEqual(self.app.sub_mgr.get_subscription(self.t_a)["plan_id"], "free")

    def test_05_cost_calculation_and_admin_rbac(self):
        cost = self.app.cost_mgr.calculate("edu-flagship-3", 1_000_000, 1_000_000)
        self.assertAlmostEqual(cost, 20.0001, places=4)
        with self.assertRaises(CapstoneSecurityError):
            self.app.admin_analytics.get_dashboard("Tenant Admin")
        dash = self.app.admin_analytics.get_dashboard("Super Admin")
        self.assertEqual(dash["total_tenants"], 2)

suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCapstoneSaaSPlatform)
runner = unittest.TextTestRunner(verbosity=2)
test_result = runner.run(suite)
assert test_result.wasSuccessful(), "Capstone test suite failed!"
print("\nFINAL CAPSTONE BUSINESS REPORT:")
print(f"  Tests Executed : {test_result.testsRun} | Failures: {len(test_result.failures)} | Errors: {len(test_result.errors)}")
print(f"  Platform MRR   : ${app.admin_analytics.get_dashboard('Super Admin')['paid_revenue_usd']:.2f}")
print(f"  AI COGS        : ${app.admin_analytics.get_dashboard('Super Admin')['total_ai_cogs_usd']:.6f}")
'''))

    return cells
