"""
build_day87/module05_backend_frontend_admin.py
Part 5: Commercial AI SaaS Product Development
Chapters 14, 15, and 16:
- Chapter 14: Building an AI SaaS Backend
- Chapter 15: Building the SaaS Frontend
- Chapter 16: Building an AI SaaS Admin Dashboard
"""

def get_cells():
    cells = []

    # Chapter 14 Markdown
    cells.append(('markdown', r"""---
# PART 5 — COMMERCIAL AI SAAS PRODUCT DEVELOPMENT

## Chapter 14: Building an AI SaaS Backend

### 14.1 Modular Backend Architecture
A maintainable AI SaaS backend avoids dumping business logic into HTTP route handlers. Instead, it organizes code into decoupled modules:
- **Configuration**: Environment variables, feature flags, model rate tables, DB URLs.
- **Authentication & User Management**: Registration, login, session/JWT verification, RBAC guards.
- **Tenant Management**: Tenant resolution, isolation, workspace settings.
- **Subscription & Payment Services**: Plan lookup, upgrade/downgrade orchestration, gateway abstraction, webhooks.
- **Usage Metering & AI Service**: Pre-flight quota enforcement, mock/live LLM routing, RAG retrieval.
- **Task Queue & Database Repositories**: Background job dispatch and tenant-scoped SQL repositories.
- **Logging & Error Handling**: Structured JSON logs and uniform error envelopes (`{"error_code": ..., "message": ...}`).

### 14.2 Core API Contract (10 Standard SaaS Endpoints)
| Method & Path | Purpose | Auth Required |
| :--- | :--- | :--- |
| `POST /api/v1/auth/register` | Register tenant + admin user | Public |
| `POST /api/v1/auth/login` | Authenticate & issue token | Public |
| `GET /api/v1/users/me` | Fetch authenticated user profile | Bearer Token |
| `GET/PATCH /api/v1/tenants/current` | View or update active tenant settings | Bearer + `tenant:manage` |
| `GET /api/v1/plans` | List available subscription tiers | Public / Bearer |
| `GET /api/v1/subscriptions/status` | Inspect current tenant subscription | Bearer Token |
| `POST /api/v1/ai/tasks` | Submit AI prompt/document task | Bearer + `ai:execute` |
| `GET /api/v1/usage/summary` | View monthly requests, tokens, quota | Bearer Token |
| `GET /api/v1/billing/invoices` | List tenant invoice history | Bearer + `billing:manage` |
| `GET /api/v1/billing/payments/{id}` | Verify payment status | Bearer + `billing:manage` |
"""))

    # Chapter 14 Code Cell: Offline-First Modular Backend + Optional FastAPI Blueprint
    cells.append(('code', r'''"""
Chapter 14 Implementation: Offline-First Modular AI SaaS Backend Service
Implements validated request/response schemas and all 10 SaaS API handlers locally.
(Optional FastAPI integration snippet is printed at the end without requiring installation.)
"""
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional
import logging
import queue
import uuid
import re

logging.basicConfig(level=logging.INFO)
backend_logger = logging.getLogger("saas_backend")

@dataclass
class RegisterRequest:
    tenant_name: str
    email: str
    password: str

    def validate(self):
        if len(self.tenant_name.strip()) < 2:
            raise ValueError("ValidationError: tenant_name must be at least 2 characters.")
        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", self.email):
            raise ValueError("ValidationError: invalid email format.")
        if len(self.password) < 8:
            raise ValueError("ValidationError: password must be >= 8 characters.")

@dataclass
class AIRequestSchema:
    prompt: str
    task_type: str = "summarize"

    def validate(self):
        if not self.prompt.strip():
            raise ValueError("ValidationError: prompt cannot be empty.")
        if self.task_type not in ("summarize", "analyze", "research"):
            raise ValueError("ValidationError: unsupported task_type.")

@dataclass
class APIResponse:
    status_code: int
    ok: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class OfflineSaaSBackend:
    """Self-contained offline backend demonstrating input validation, task queue, and endpoint handlers."""
    def __init__(self):
        self.tenants: Dict[str, Dict[str, Any]] = {}
        self.users: Dict[str, Dict[str, Any]] = {}
        self.tokens: Dict[str, Dict[str, str]] = {}
        self.plans = {
            "free": {"name": "Free", "price": 0.0, "quota": 50},
            "pro": {"name": "Professional", "price": 99.0, "quota": 10000},
        }
        self.subscriptions: Dict[str, Dict[str, Any]] = {}
        self.usage: Dict[str, int] = {}
        self.invoices: Dict[str, List[Dict[str, Any]]] = {}
        self.payments: Dict[str, Dict[str, Any]] = {}
        self.task_queue: queue.Queue = queue.Queue()

    def _auth(self, token: str) -> Dict[str, str]:
        if token not in self.tokens:
            raise PermissionError("HTTP 401: Invalid or missing token.")
        return self.tokens[token]

    # 1. Registration
    def post_register(self, req: RegisterRequest) -> APIResponse:
        try:
            req.validate()
            tid = f"ten_{uuid.uuid4().hex[:6]}"
            uid = f"usr_{uuid.uuid4().hex[:6]}"
            self.tenants[tid] = {"tenant_id": tid, "name": req.tenant_name, "region": "global"}
            self.users[req.email] = {"user_id": uid, "tenant_id": tid, "email": req.email, "password": req.password, "role": "Tenant Admin"}
            self.subscriptions[tid] = {"plan_id": "free", "status": "active"}
            self.usage[tid] = 0
            self.invoices[tid] = [{"invoice_id": f"INV-{tid[-4:]}-01", "amount_usd": 0.0, "status": "paid"}]
            self.payments[f"pay_{tid}"] = {"payment_id": f"pay_{tid}", "tenant_id": tid, "status": "succeeded", "amount_usd": 0.0}
            return APIResponse(201, True, {"tenant_id": tid, "user_id": uid})
        except ValueError as e:
            return APIResponse(422, False, error=str(e))

    # 2. Login
    def post_login(self, email: str, password: str) -> APIResponse:
        u = self.users.get(email)
        if not u or u["password"] != password:
            return APIResponse(401, False, error="Invalid credentials")
        tok = f"tok_{uuid.uuid4().hex[:12]}"
        self.tokens[tok] = {"user_id": u["user_id"], "tenant_id": u["tenant_id"], "email": email, "role": u["role"]}
        return APIResponse(200, True, {"access_token": tok, "token_type": "bearer"})

    # 3. Profile
    def get_profile(self, token: str) -> APIResponse:
        ctx = self._auth(token)
        return APIResponse(200, True, ctx)

    # 4. Tenant Management
    def get_tenant(self, token: str) -> APIResponse:
        ctx = self._auth(token)
        return APIResponse(200, True, self.tenants[ctx["tenant_id"]])

    # 5. Plan Listing
    def get_plans(self) -> APIResponse:
        return APIResponse(200, True, {"plans": list(self.plans.values())})

    # 6. Subscription Status
    def get_subscription_status(self, token: str) -> APIResponse:
        ctx = self._auth(token)
        return APIResponse(200, True, self.subscriptions[ctx["tenant_id"]])

    # 7. AI Request Submission
    def post_ai_request(self, token: str, req: AIRequestSchema) -> APIResponse:
        try:
            ctx = self._auth(token)
            req.validate()
            tid = ctx["tenant_id"]
            plan_id = self.subscriptions[tid]["plan_id"]
            limit = self.plans[plan_id]["quota"]
            if self.usage[tid] >= limit:
                return APIResponse(429, False, error="Monthly AI quota exceeded.")
            task_id = f"tsk_{uuid.uuid4().hex[:6]}"
            self.task_queue.put((task_id, tid, req.prompt))
            self.usage[tid] += 1
            return APIResponse(202, True, {"task_id": task_id, "status": "queued", "mock_result": f"Processed [{req.task_type}]: {req.prompt[:40]}"})
        except ValueError as e:
            return APIResponse(422, False, error=str(e))

    # 8. Usage Summary
    def get_usage_summary(self, token: str) -> APIResponse:
        ctx = self._auth(token)
        tid = ctx["tenant_id"]
        limit = self.plans[self.subscriptions[tid]["plan_id"]]["quota"]
        return APIResponse(200, True, {"requests_used": self.usage[tid], "quota_limit": limit, "remaining": limit - self.usage[tid]})

    # 9. Invoice History
    def get_invoices(self, token: str) -> APIResponse:
        ctx = self._auth(token)
        return APIResponse(200, True, {"invoices": self.invoices[ctx["tenant_id"]]})

    # 10. Payment Status
    def get_payment_status(self, token: str, payment_id: str) -> APIResponse:
        ctx = self._auth(token)
        p = self.payments.get(payment_id)
        if not p or p["tenant_id"] != ctx["tenant_id"]:
            return APIResponse(404, False, error="Payment not found for tenant.")
        return APIResponse(200, True, p)

api = OfflineSaaSBackend()
reg_resp = api.post_register(RegisterRequest("Nova Labs", "founder@novalabs.test", "SecurePass123"))
login_resp = api.post_login("founder@novalabs.test", "SecurePass123")
tok = login_resp.data["access_token"]
tid = reg_resp.data["tenant_id"]

print("1. Register      :", reg_resp.status_code, reg_resp.data)
print("2. Login         :", login_resp.status_code, login_resp.data["token_type"])
print("3. Profile       :", api.get_profile(tok).data)
print("4. Tenant        :", api.get_tenant(tok).data)
print("5. Plans         :", len(api.get_plans().data["plans"]), "plans available")
print("6. Subscription  :", api.get_subscription_status(tok).data)
print("7. AI Submit     :", api.post_ai_request(tok, AIRequestSchema("Analyze Q4 customer churn trends", "analyze")).data)
print("8. Usage Summary :", api.get_usage_summary(tok).data)
print("9. Invoices      :", api.get_invoices(tok).data)
print("10. Payment Stat :", api.get_payment_status(tok, f"pay_{tid}").data)

# Optional FastAPI Adapter Pattern (Reference Only - Not Executed Unless FastAPI Installed)
OPTIONAL_FASTAPI_SNIPPET = """
# [OPTIONAL INTEGRATION] Run with: uvicorn app:app --reload (requires `pip install fastapi uvicorn`)
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="AI SaaS Backend API")
backend = OfflineSaaSBackend()

class AIReqModel(BaseModel):
    prompt: str
    task_type: str = "summarize"

@app.post("/api/v1/ai/tasks")
def submit_ai_task(payload: AIReqModel, authorization: str = Header(...)):
    token = authorization.replace("Bearer ", "")
    resp = backend.post_ai_request(token, AIRequestSchema(payload.prompt, payload.task_type))
    if not resp.ok:
        raise HTTPException(status_code=resp.status_code, detail=resp.error)
    return resp.data
"""
print("\n[Optional Integration] FastAPI adapter snippet prepared (lines:", len(OPTIONAL_FASTAPI_SNIPPET.splitlines()), ")")
'''))

    # Chapter 15 Markdown
    cells.append(('markdown', r"""---
## Chapter 15: Building the SaaS Frontend

### 15.1 Complete SaaS Frontend Page Map
A commercial AI SaaS frontend organizes user journeys into 11 cohesive views:
1. **Landing Page**: Value proposition, interactive product preview, social proof, pricing CTA.
2. **Registration & Onboarding Page**: Email/OAuth signup, workspace name, plan/trial selection.
3. **Login & MFA Page**: Credential entry, SSO buttons, password reset link.
4. **Main Dashboard**: Quick-start actions, usage meter, active plan badge, recent tasks.
5. **AI Workspace**: Document uploader, chat/prompt composer, citation viewer, export button.
6. **Subscription Management Page**: Tier comparison, upgrade/downgrade buttons, cancellation flow.
7. **Billing & Payment Page**: Hosted PSP checkout embed, payment method management, downloadable PDF invoices.
8. **Usage Dashboard**: Daily request/token charts, storage meter, team member breakdown.
9. **Admin Panel** (role-gated): Tenant health, platform MRR, failed payments, audit log viewer.
10. **Profile & Settings**: Password/MFA, API key generation, tenant configuration.
11. **Support Page**: Knowledge base, ticket submission form, SLA status.

### 15.2 Frontend Technology Stack Options
- **HTML / CSS / Vanilla JS**: Zero build step, great for lightweight landing pages and portals.
- **React / Next.js + TypeScript**: Industry standard for commercial SaaS—component state, protected routes, streaming SSE tokens, responsive design systems (Tailwind/shadcn).
- **Streamlit** *(Optional Rapid Prototyping)*: Ideal for internal data science demos and MVP validation in pure Python without writing JavaScript.
- **API Communication**: Frontend sends `fetch('/api/v1/...', { headers: { Authorization: 'Bearer ...' } })`, handles HTTP `401` (refresh/redirect to login) and `429` (trigger upgrade modal!).
"""))

    # Chapter 15 Code Cell: Simulated Dashboard State + Optional Streamlit App Blueprint
    cells.append(('code', r'''"""
Chapter 15 Implementation: SaaS Frontend Dashboard View-Model & Optional Streamlit Code
Core notebook simulates the dashboard data payload in pure Python (zero Streamlit dependency).
"""
from typing import Dict, Any

def build_customer_dashboard_viewmodel(
    user_name: str,
    email: str,
    tenant_name: str,
    plan_name: str,
    requests_used: int,
    requests_limit: int,
    tokens_used: int,
    recent_tasks: List[Dict[str, str]],
    monthly_bill_usd: float,
) -> Dict[str, Any]:
    usage_pct = round((requests_used / max(1, requests_limit)) * 100, 1)
    remaining = max(0, requests_limit - requests_used)
    upgrade_rec = (
        f"You have used {usage_pct}% of your {plan_name} quota. Upgrade to Professional for 10,000 requests/mo!"
        if usage_pct >= 75.0 and plan_name in ("Free", "Starter")
        else "Your current plan capacity is healthy."
    )
    return {
        "profile": {"user": user_name, "email": email, "tenant": tenant_name},
        "subscription": {"plan": plan_name, "status": "Active"},
        "usage_this_month": {"requests_used": requests_used, "tokens_used": tokens_used, "utilization_pct": usage_pct},
        "remaining_quota": remaining,
        "recent_ai_tasks": recent_tasks,
        "billing_summary": {"current_cycle_usd": monthly_bill_usd, "next_invoice_date": "2026-12-01"},
        "upgrade_recommendation": upgrade_rec,
    }

vm = build_customer_dashboard_viewmodel(
    user_name="Zainab Tariq",
    email="zainab@crescentdata.test",
    tenant_name="Crescent Data Labs",
    plan_name="Starter",
    requests_used=840,
    requests_limit=1000,
    tokens_used=1_420_000,
    recent_tasks=[
        {"task_id": "tsk_91a", "tool": "Document Assistant", "status": "completed"},
        {"task_id": "tsk_92b", "tool": "Data Science Assistant", "status": "completed"},
    ],
    monthly_bill_usd=29.00,
)

print("Customer SaaS Dashboard State (Pure Python View-Model):")
for section, val in vm.items():
    print(f"  {section:24s}: {val}")

OPTIONAL_STREAMLIT_APP = """
# [OPTIONAL INTEGRATION] Save as `streamlit_dashboard.py` and run: `streamlit run streamlit_dashboard.py`
import streamlit as st

st.set_page_config(page_title="AI SaaS Customer Portal", layout="wide")
st.title("AI Productivity SaaS — Customer Dashboard")
col1, col2, col3 = st.columns(3)
col1.metric("Current Plan", vm["subscription"]["plan"])
col2.metric("Usage This Month", f"{vm['usage_this_month']['requests_used']} reqs", f"{vm['usage_this_month']['utilization_pct']}%")
col3.metric("Remaining Quota", vm["remaining_quota"])
st.info(vm["upgrade_recommendation"])
st.subheader("Recent AI Tasks")
st.table(vm["recent_ai_tasks"])
st.subheader("Billing Summary")
st.write(vm["billing_summary"])
"""
print("\n[Optional Integration] Streamlit app script generated (lines:", len(OPTIONAL_STREAMLIT_APP.splitlines()), ") — core execution independent of Streamlit.")
'''))

    # Chapter 16 Markdown
    cells.append(('markdown', r"""---
## Chapter 16: Building an AI SaaS Admin Dashboard

### 16.1 Platform-Wide Analytics vs. Tenant-Level Analytics
- **Tenant-Level Analytics** (visible to `Tenant Admin`): Shows *only* that tenant's team usage, document storage, remaining quota, and invoices.
- **Platform-Wide Analytics** (visible *strictly* to internal `Super Admin` staff): Aggregates MRR, active tenants, subscription tier mix, AI token COGS, gross margin, failed payments, and churn across *all* tenants—requiring strict RBAC enforcement and audit logging whenever accessed.
"""))

    # Chapter 16 Code Cell: Simulated Admin Dashboard with RBAC Check + Pandas & Matplotlib
    cells.append(('code', r'''"""
Chapter 16 Implementation: Simulated AI SaaS Admin Dashboard
Enforces strict RBAC for platform-wide admin reports and renders key metrics & charts.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class AdminDashboardService:
    def __init__(self, tenant_metrics_df: pd.DataFrame):
        self.df = tenant_metrics_df

    def _assert_super_admin(self, actor_role: str):
        if actor_role != "Super Admin":
            raise PermissionError(f"ADMIN ACCESS DENIED: Role '{actor_role}' cannot view platform-wide admin analytics.")

    def get_platform_kpis(self, actor_role: str) -> Dict[str, Any]:
        self._assert_super_admin(actor_role)
        active = self.df[self.df["status"] == "active"]
        total_rev = float(active["monthly_price_usd"].sum())
        total_cogs = float(self.df["ai_cost_usd"].sum())
        gross_margin_pct = ((total_rev - total_cogs) / max(1e-9, total_rev)) * 100.0
        churned = int((self.df["status"] == "churned").sum())
        return {
            "total_customers": len(self.df),
            "active_tenants": len(active),
            "monthly_revenue_usd": round(total_rev, 2),
            "total_ai_requests": int(self.df["ai_requests"].sum()),
            "total_tokens": int(self.df["tokens_used"].sum()),
            "failed_payments": int(self.df["payment_failed"].sum()),
            "churned_tenants": churned,
            "churn_rate_pct": round((churned / len(self.df)) * 100.0, 2),
            "total_ai_cost_usd": round(total_cogs, 2),
            "gross_margin_pct": round(gross_margin_pct, 2),
        }

    def get_plan_summary(self, actor_role: str) -> pd.DataFrame:
        self._assert_super_admin(actor_role)
        return (
            self.df.groupby("plan")
            .agg(
                tenants=("tenant_id", "count"),
                mrr_usd=("monthly_price_usd", "sum"),
                ai_requests=("ai_requests", "sum"),
                tokens=("tokens_used", "sum"),
                ai_cost_usd=("ai_cost_usd", "sum"),
            )
            .reset_index()
        )

# Create deterministic synthetic multi-tenant platform dataset (120 tenants)
adm_rng = np.random.default_rng(42)
plans_cfg = [("Free", 0.0, 55), ("Starter", 29.0, 38), ("Professional", 99.0, 21), ("Enterprise", 399.0, 6)]
records = []
tid_idx = 1
for plan_name, price, count in plans_cfg:
    for _ in range(count):
        status = "churned" if (plan_name != "Free" and adm_rng.random() < 0.06) else "active"
        reqs = int(adm_rng.integers(15, 48)) if plan_name == "Free" else int(adm_rng.integers(200, 3500) * (1 + price / 100))
        tokens = reqs * int(adm_rng.integers(450, 1100))
        cost = round((tokens / 1_000_000) * (0.40 if plan_name in ("Free", "Starter") else 2.20), 2)
        records.append({
            "tenant_id": f"ten_{tid_idx:03d}",
            "plan": plan_name,
            "monthly_price_usd": price if status == "active" else 0.0,
            "status": status,
            "ai_requests": reqs,
            "tokens_used": tokens,
            "ai_cost_usd": cost,
            "payment_failed": int(status == "active" and price > 0 and adm_rng.random() < 0.05),
        })
        tid_idx += 1

admin_svc = AdminDashboardService(pd.DataFrame(records))

# Verify RBAC blocks non-admin users
try:
    admin_svc.get_platform_kpis("Tenant Admin")
except PermissionError as err:
    print("RBAC Enforcement Check ->", err)

kpis = admin_svc.get_platform_kpis("Super Admin")
print("\nPlatform-Wide Admin KPIs (Super Admin):")
for k, v in kpis.items():
    print(f"  {k:22s}: {v}")

plan_summary = admin_svc.get_plan_summary("Super Admin")
print("\nUsage & Revenue by Plan:")
print(plan_summary.to_string(index=False))

# Chart 1: Subscription Distribution
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.bar(plan_summary["plan"], plan_summary["tenants"])
ax.set_title("Admin Dashboard: Tenants by Subscription Plan")
ax.set_xlabel("Plan")
ax.set_ylabel("Tenant Count")
plt.tight_layout()

# Chart 2: AI Requests by Plan
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.bar(plan_summary["plan"], plan_summary["ai_requests"])
ax.set_title("Admin Dashboard: Total AI Requests by Plan")
ax.set_xlabel("Plan")
ax.set_ylabel("AI Requests")
plt.tight_layout()
'''))

    return cells
