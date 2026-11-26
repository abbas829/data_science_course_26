"""
build_day87/module03_subscriptions_usage_payments_invoices.py
Part 3: Subscription and Billing Systems
Chapters 7, 8, 9, and 10:
- Chapter 7: Designing Subscription Plans
- Chapter 8: Usage Metering and Quota Management
- Chapter 9: Payment Gateway Integration
- Chapter 10: Invoice and Financial Record Management
"""

def get_cells():
    cells = []

    # Chapter 7 Markdown
    cells.append(('markdown', r"""---
# PART 3 — SUBSCRIPTION AND BILLING SYSTEMS

## Chapter 7: Designing Subscription Plans

### 7.1 Subscription Architecture and Lifecycle Concepts
A commercial AI SaaS subscription engine governs **what features a tenant unlocks**, **how much AI compute they may consume**, and **when they are billed**:

- **Billing Cycles**: Monthly (30-day or calendar-month) vs. Annual (typically 15%–20% discount to improve upfront cash flow and lower churn).
- **Trial Periods**: Time-boxed access (e.g., 14 days of Professional features) that converts to paid or auto-downgrades to Free upon expiration.
- **Grace Periods**: Short window (3–7 days) after a failed renewal payment during which service remains active while dunning emails/retries run.
- **Proration**: Fair mid-cycle billing adjustment when a customer upgrades or downgrades partway through a month:
  $$\text{Prorated Charge} = \left(\text{New Plan Price} - \text{Old Plan Price}\right) \times \frac{\text{Days Remaining in Cycle}}{\text{Total Days in Cycle}}$$
- **Renewal Dates & Expiration**: Deterministic UTC timestamps (`current_period_start`, `current_period_end`) driving quota resets and recurring invoice generation.
"""))

    # Chapter 7 Code Cell: SubscriptionPlan, PlanManager, Subscription Lifecycle & Proration
    cells.append(('code', r'''"""
Chapter 7 Implementation: SubscriptionPlan, PlanManager, and Subscription Lifecycle
Supports Free, Starter, Professional, and Enterprise tiers with 9 configurable limits,
subscribe, upgrade (with proration), downgrade, cancel, and renew workflows.
"""
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional
import uuid
import pandas as pd

@dataclass(frozen=True)
class SubscriptionPlan:
    plan_id: str
    name: str
    monthly_price_usd: float
    annual_price_usd: float
    monthly_ai_requests: int
    monthly_input_tokens: int
    monthly_output_tokens: int
    max_file_uploads: int
    storage_limit_mb: int
    api_access: bool
    max_concurrent_tasks: int
    advanced_ai_features: bool
    max_team_members: int

class PlanManager:
    def __init__(self):
        self.plans: Dict[str, SubscriptionPlan] = {}
        self._load_default_plans()

    def _load_default_plans(self):
        defaults = [
            SubscriptionPlan("free", "Free", 0.0, 0.0, 50, 50_000, 25_000, 3, 25, False, 1, False, 1),
            SubscriptionPlan("starter", "Starter", 29.0, 290.0, 1_000, 1_000_000, 500_000, 50, 500, True, 3, False, 5),
            SubscriptionPlan("pro", "Professional", 99.0, 990.0, 10_000, 10_000_000, 5_000_000, 500, 5_000, True, 10, True, 20),
            SubscriptionPlan("enterprise", "Enterprise", 399.0, 3990.0, 100_000, 100_000_000, 50_000_000, 10_000, 100_000, True, 50, True, 250),
        ]
        for p in defaults:
            self.plans[p.plan_id] = p

    def list_plans(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(p) for p in self.plans.values()])

    def get_plan(self, plan_id: str) -> SubscriptionPlan:
        if plan_id not in self.plans:
            raise ValueError(f"Unknown plan_id: {plan_id}")
        return self.plans[plan_id]

class SubscriptionLifecycleManager:
    def __init__(self, plan_manager: PlanManager):
        self.plan_manager = plan_manager
        self.subscriptions: Dict[str, Dict[str, Any]] = {}
        self.billing_events: List[Dict[str, Any]] = []

    def subscribe(self, tenant_id: str, plan_id: str, billing_cycle: str = "monthly", start_dt: Optional[datetime] = None, trial_days: int = 0) -> Dict[str, Any]:
        plan = self.plan_manager.get_plan(plan_id)
        now = start_dt or datetime(2026, 11, 1, tzinfo=timezone.utc)
        period_days = 365 if billing_cycle == "annual" else 30
        price = plan.annual_price_usd if billing_cycle == "annual" else plan.monthly_price_usd
        status = "trialing" if trial_days > 0 else "active"
        sub = {
            "subscription_id": f"sub_{uuid.uuid4().hex[:8]}",
            "tenant_id": tenant_id,
            "plan_id": plan.plan_id,
            "plan_name": plan.name,
            "billing_cycle": billing_cycle,
            "status": status,
            "period_start": now,
            "period_end": now + timedelta(days=trial_days if trial_days > 0 else period_days),
            "cancel_at_period_end": False,
        }
        self.subscriptions[tenant_id] = sub
        self.billing_events.append({
            "tenant_id": tenant_id, "event": f"subscribe:{plan.plan_id}", "amount_usd": 0.0 if trial_days > 0 else price, "date": now.date().isoformat()
        })
        return sub

    def change_plan(self, tenant_id: str, new_plan_id: str, change_dt: datetime) -> Dict[str, Any]:
        sub = self.subscriptions[tenant_id]
        old_plan = self.plan_manager.get_plan(sub["plan_id"])
        new_plan = self.plan_manager.get_plan(new_plan_id)
        total_days = max(1, (sub["period_end"] - sub["period_start"]).days)
        remaining_days = max(0, (sub["period_end"] - change_dt).days)

        old_price = old_plan.annual_price_usd if sub["billing_cycle"] == "annual" else old_plan.monthly_price_usd
        new_price = new_plan.annual_price_usd if sub["billing_cycle"] == "annual" else new_plan.monthly_price_usd
        prorated_delta = round((new_price - old_price) * (remaining_days / total_days), 2)

        action = "upgrade" if new_price >= old_price else "downgrade"
        sub["plan_id"] = new_plan.plan_id
        sub["plan_name"] = new_plan.name
        sub["status"] = "active"
        self.billing_events.append({
            "tenant_id": tenant_id, "event": f"{action}:{old_plan.plan_id}->{new_plan.plan_id}", "amount_usd": prorated_delta, "date": change_dt.date().isoformat()
        })
        return {"action": action, "prorated_adjustment_usd": prorated_delta, "remaining_days": remaining_days, "new_plan": new_plan.name}

    def cancel(self, tenant_id: str, cancel_dt: datetime, immediate: bool = False):
        sub = self.subscriptions[tenant_id]
        if immediate:
            sub["status"] = "cancelled"
        else:
            sub["cancel_at_period_end"] = True
        self.billing_events.append({"tenant_id": tenant_id, "event": "cancel", "amount_usd": 0.0, "date": cancel_dt.date().isoformat()})

    def renew(self, tenant_id: str, renew_dt: datetime):
        sub = self.subscriptions[tenant_id]
        if sub["cancel_at_period_end"]:
            sub["status"] = "expired"
            self.billing_events.append({"tenant_id": tenant_id, "event": "expired", "amount_usd": 0.0, "date": renew_dt.date().isoformat()})
            return sub
        plan = self.plan_manager.get_plan(sub["plan_id"])
        days = 365 if sub["billing_cycle"] == "annual" else 30
        price = plan.annual_price_usd if sub["billing_cycle"] == "annual" else plan.monthly_price_usd
        sub["period_start"] = renew_dt
        sub["period_end"] = renew_dt + timedelta(days=days)
        sub["status"] = "active"
        self.billing_events.append({"tenant_id": tenant_id, "event": f"renew:{plan.plan_id}", "amount_usd": price, "date": renew_dt.date().isoformat()})
        return sub

pm = PlanManager()
print("Available Subscription Plans:")
print(pm.list_plans()[["plan_id", "name", "monthly_price_usd", "annual_price_usd", "monthly_ai_requests", "storage_limit_mb", "max_team_members"]].to_string(index=False))

slm = SubscriptionLifecycleManager(pm)
slm.subscribe("ten_demo_1", "starter", "monthly", start_dt=datetime(2026, 11, 1, tzinfo=timezone.utc))
upgrade_res = slm.change_plan("ten_demo_1", "pro", change_dt=datetime(2026, 11, 16, tzinfo=timezone.utc))
print("\nMid-cycle Upgrade (Day 15 of 30):", upgrade_res)
slm.renew("ten_demo_1", renew_dt=datetime(2026, 12, 1, tzinfo=timezone.utc))
slm.cancel("ten_demo_1", cancel_dt=datetime(2026, 12, 10, tzinfo=timezone.utc), immediate=False)
print("\nSimulated Billing Events:")
print(pd.DataFrame(slm.billing_events).to_string(index=False))
'''))

    # Chapter 8 Markdown
    cells.append(('markdown', r"""---
## Chapter 8: Usage Metering and Quota Management

### 8.1 Measuring Resource Consumption in AI SaaS
To prevent runaway LLM bills and enforce fair tier boundaries, AI SaaS products meter nine primary dimensions:
1. **Number of Requests**: API/UI prompts submitted.
2. **Input Tokens & Output Tokens**: Prompt context size vs. generated completion length (output tokens typically cost 3x–5x more than input tokens).
3. **Model Usage**: Tiered attribution (`fast-mini` vs. `flagship-plus`).
4. **File Processing**: PDF pages parsed, OCR cycles, CSV rows profiled.
5. **Storage Usage**: Active GB/MB of uploaded documents and vector indexes.
6. **API Calls**: External developer API hits.
7. **Compute Consumption**: CPU/GPU worker seconds for ML training or batch pipelines.
8. **Concurrent Jobs**: Max simultaneous background tasks per tenant (prevents queue starvation).

### 8.2 Preventing Race Conditions in Concurrent Quota Checks
**The Race Condition Bug (TOCTOU — Time-of-Check to Time-of-Use):**
If two parallel requests for the same tenant (currently at 49/50 requests) both read `used = 49`, both see `49 < 50`, and both proceed to execute an AI call—resulting in `51/50` (quota bypass!).

**Production Prevention Patterns:**
1. **Atomic Conditional SQL Update**:
   ```sql
   UPDATE tenant_quotas
   SET requests_used = requests_used + 1
   WHERE tenant_id = ? AND billing_month = ? AND requests_used + 1 <= requests_limit;
   ```
   Check `cursor.rowcount == 1`. Only one concurrent writer can succeed at the boundary.
2. **Redis Atomic `INCRBY` / Lua Script**: Decrement/increment in single-threaded Redis atomically before dispatching to the LLM.
3. **Database Row-Level Locking**: `SELECT ... FOR UPDATE` inside a short transaction in PostgreSQL (or `BEGIN IMMEDIATE` / `threading.Lock` in single-node SQLite).
"""))

    # Chapter 8 Code Cell: UsageTracker, QuotaManager, Monthly Aggregation, Reset & Concurrency Guard
    cells.append(('code', r'''"""
Chapter 8 Implementation: UsageTracker & QuotaManager
Checks all 5 quota gates, aggregates monthly usage, supports quota reset,
and demonstrates race-condition-safe atomic reservation using threading.Lock + SQLite.
"""
import sqlite3
import threading
import concurrent.futures
from typing import Dict, Any, Tuple, List

class UsageTracker:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_tables()

    def _init_tables(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS ch8_monthly_quotas (
            tenant_id TEXT NOT NULL,
            billing_month TEXT NOT NULL,
            requests_used INTEGER NOT NULL DEFAULT 0,
            input_tokens_used INTEGER NOT NULL DEFAULT 0,
            output_tokens_used INTEGER NOT NULL DEFAULT 0,
            storage_mb_used REAL NOT NULL DEFAULT 0.0,
            PRIMARY KEY (tenant_id, billing_month)
        );
        CREATE TABLE IF NOT EXISTS ch8_usage_ledger (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tenant_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            billing_month TEXT NOT NULL,
            requests_delta INTEGER NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            model_name TEXT NOT NULL
        );
        """)
        self.conn.commit()

    def ensure_month_row(self, tenant_id: str, billing_month: str):
        with self._lock:
            self.conn.execute(
                "INSERT OR IGNORE INTO ch8_monthly_quotas (tenant_id, billing_month) VALUES (?, ?)",
                (tenant_id, billing_month)
            )
            self.conn.commit()

    def get_usage(self, tenant_id: str, billing_month: str) -> Dict[str, Any]:
        self.ensure_month_row(tenant_id, billing_month)
        row = self.conn.execute(
            "SELECT * FROM ch8_monthly_quotas WHERE tenant_id = ? AND billing_month = ?",
            (tenant_id, billing_month)
        ).fetchone()
        return dict(row)

    def reset_monthly_quota(self, tenant_id: str, new_month: str):
        self.ensure_month_row(tenant_id, new_month)

    def usage_history(self, tenant_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM ch8_usage_ledger WHERE tenant_id = ? ORDER BY id DESC",
            (tenant_id,)
        ).fetchall()
        return [dict(r) for r in rows]

class QuotaManager:
    def __init__(self, tracker: UsageTracker, plan_manager: PlanManager, sub_manager: SubscriptionLifecycleManager):
        self.tracker = tracker
        self.plan_manager = plan_manager
        self.sub_manager = sub_manager

    def check_and_reserve(
        self,
        tenant_id: str,
        user_id: str,
        billing_month: str,
        est_input_tokens: int,
        est_output_tokens: int,
        model_name: str = "fast-mini",
        user_monthly_cap: Optional[int] = None,
    ) -> Tuple[bool, str]:
        # 1. Check active subscription
        sub = self.sub_manager.subscriptions.get(tenant_id)
        if not sub or sub["status"] not in ("active", "trialing"):
            return False, "BLOCKED: No active subscription."

        plan = self.plan_manager.get_plan(sub["plan_id"])

        # 3. Check single-request sanity bound (e.g., max 20% of monthly token allowance per call)
        if est_input_tokens + est_output_tokens > plan.monthly_input_tokens:
            return False, "BLOCKED: Request token size exceeds plan limit."

        self.tracker.ensure_month_row(tenant_id, billing_month)

        # Atomic check + increment (prevents race conditions!)
        with self.tracker._lock:
            row = self.tracker.conn.execute(
                "SELECT requests_used, input_tokens_used, output_tokens_used FROM ch8_monthly_quotas WHERE tenant_id = ? AND billing_month = ?",
                (tenant_id, billing_month)
            ).fetchone()

            # 2. Check tenant quota
            if row["requests_used"] + 1 > plan.monthly_ai_requests:
                return False, f"BLOCKED: Tenant monthly request quota ({plan.monthly_ai_requests}) reached."
            if row["input_tokens_used"] + est_input_tokens > plan.monthly_input_tokens:
                return False, "BLOCKED: Tenant input token quota exceeded."

            # 4. Check per-user monthly limit if configured
            if user_monthly_cap is not None:
                u_cnt = self.tracker.conn.execute(
                    "SELECT COALESCE(SUM(requests_delta), 0) AS c FROM ch8_usage_ledger WHERE tenant_id = ? AND user_id = ? AND billing_month = ?",
                    (tenant_id, user_id, billing_month)
                ).fetchone()["c"]
                if u_cnt + 1 > user_monthly_cap:
                    return False, f"BLOCKED: User monthly cap ({user_monthly_cap}) reached."

            # 5. Allowed -> commit reservation atomically
            self.tracker.conn.execute(
                """UPDATE ch8_monthly_quotas
                   SET requests_used = requests_used + 1,
                       input_tokens_used = input_tokens_used + ?,
                       output_tokens_used = output_tokens_used + ?
                   WHERE tenant_id = ? AND billing_month = ?""",
                (est_input_tokens, est_output_tokens, tenant_id, billing_month)
            )
            self.tracker.conn.execute(
                """INSERT INTO ch8_usage_ledger (tenant_id, user_id, billing_month, requests_delta, input_tokens, output_tokens, model_name)
                   VALUES (?, ?, ?, 1, ?, ?, ?)""",
                (tenant_id, user_id, billing_month, est_input_tokens, est_output_tokens, model_name)
            )
            self.tracker.conn.commit()
            return True, "ALLOWED"

ch8_conn = sqlite3.connect(":memory:", check_same_thread=False)
tracker = UsageTracker(ch8_conn)
slm.subscribe("ten_free_race", "free")  # Free plan = 50 monthly requests
qm = QuotaManager(tracker, pm, slm)

# Pre-fill 47 requests so only 3 remain, then fire 10 concurrent threads!
for _ in range(47):
    ok, _ = qm.check_and_reserve("ten_free_race", "usr_1", "2026-11", 100, 100)

with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
    futures = [pool.submit(qm.check_and_reserve, "ten_free_race", "usr_1", "2026-11", 100, 100) for _ in range(10)]
    results = [f.result() for f in futures]

allowed_cnt = sum(1 for ok, _ in results if ok)
blocked_cnt = sum(1 for ok, _ in results if not ok)
final_usage = tracker.get_usage("ten_free_race", "2026-11")

print(f"Concurrency Test (10 simultaneous requests with 3 quota slots left):")
print(f"  Allowed: {allowed_cnt} | Blocked: {blocked_cnt}")
print(f"  Final Recorded Requests Used: {final_usage['requests_used']} / 50 (Zero over-allocation!)")

# Demonstrate Monthly Reset
tracker.reset_monthly_quota("ten_free_race", "2026-12")
print("After Monthly Reset (2026-12):", tracker.get_usage("ten_free_race", "2026-12"))
'''))

    # Chapter 9 Markdown
    cells.append(('markdown', r"""---
## Chapter 9: Payment Gateway Integration

### 9.1 Payment Gateway Lifecycle & Key Concepts
1. **Payment Initiation**: Backend creates a PaymentIntent / Checkout Session with amount, currency, and metadata (`tenant_id`, `invoice_id`).
2. **Payment Authorization & Capture**: Customer enters card/wallet details inside the **provider's hosted UI or iframe**; funds are authorized (held) and captured (settled).
3. **Confirmation & Webhooks**: Asynchronous HTTP `POST` callbacks notify your backend of `payment_intent.succeeded`, `invoice.payment_failed`, or `charge.refunded`.
4. **Payment Failures & Dunning**: Declined cards trigger retry schedules, grace periods, and customer notifications.
5. **Refunds & Chargebacks**: Refunds return funds voluntarily; chargebacks are bank-initiated disputes carrying penalty fees—both require immediate subscription/audit updates.
6. **Payment Reconciliation**: Matching internal invoice records against gateway payout settlement reports.
7. **Idempotency Keys**: Unique client-generated keys (`Idempotency-Key: pay_ten01_inv0042`) ensure network retries never double-charge a customer or double-process a webhook.

### 9.2 Global vs. Regional Payment Providers & Pakistan Context
- **Global Providers**: **Stripe** (developer-first APIs, Stripe Billing, webhooks, tax), **PayPal** (global consumer wallet + cards), **Paddle / Lemon Squeezy** (Merchant of Record handling global VAT/sales tax).
- **Pakistan-Specific Integration Considerations (Conceptual)**:
  - Stripe does not directly onboard Pakistan-domiciled entities without an eligible foreign entity (e.g., US LLC / UK Ltd).
  - Local merchants often evaluate regional gateways and rails such as **PayFast**, **Safepay**, **JazzCash**, **Easypaisa**, **1Link**, or **Raast** for domestic PKR transactions, or international cross-border arrangements for USD SaaS billing.
  - **Mandatory Verification**: Supported currencies (PKR vs. USD), merchant KYC eligibility, international card acceptance, recurring tokenization support, and State Bank of Pakistan (SBP) / foreign-exchange settlement rules **must always be verified directly with the chosen payment provider**.

> [!CAUTION]
> **PCI DSS & Security Requirements**:
> - **Never** collect, log, or store raw credit card numbers (PAN) or CVV codes on your SaaS servers—use tokenized hosted checkouts or Elements/SDKs provided by the PSP so card data stays in the PSP's PCI DSS Level 1 vault.
> - **Never** use real payment credentials in educational notebooks or commit API secrets to Git.
> - **Always treat incoming webhooks as untrusted** until you verify their cryptographic HMAC signature header (e.g., `Stripe-Signature`) and check event idempotency.
"""))

    # Chapter 9 Code Cell: MockPaymentGateway
    cells.append(('code', r'''"""
Chapter 9 Implementation: MockPaymentGateway (Educational Simulation Only)
Demonstrates payment creation, success/failure simulation, status verification,
simulated refunds, webhook HMAC signature verification, and duplicate webhook idempotency.
"""
import hashlib
import hmac
import json
import uuid
from typing import Dict, Any, Set, List

class MockPaymentGateway:
    def __init__(self, webhook_secret: str = "whsec_edu_mock_secret"):
        self.webhook_secret = webhook_secret.encode("utf-8")
        self.payments: Dict[str, Dict[str, Any]] = {}
        self.idempotency_cache: Dict[str, str] = {}
        self.processed_webhooks: Set[str] = set()
        self.subscription_status_map: Dict[str, str] = {}

    def create_payment(self, tenant_id: str, invoice_id: str, amount_usd: float, idempotency_key: str) -> Dict[str, Any]:
        if amount_usd <= 0:
            raise ValueError("Payment amount must be positive.")
        if idempotency_key in self.idempotency_cache:
            existing_id = self.idempotency_cache[idempotency_key]
            return self.payments[existing_id]

        payment_id = f"pay_{uuid.uuid4().hex[:8]}"
        record = {
            "payment_id": payment_id,
            "tenant_id": tenant_id,
            "invoice_id": invoice_id,
            "amount_usd": round(amount_usd, 2),
            "currency": "USD",
            "status": "requires_confirmation",
            "refunded_usd": 0.0,
            "idempotency_key": idempotency_key,
        }
        self.payments[payment_id] = record
        self.idempotency_cache[idempotency_key] = payment_id
        return record

    def simulate_outcome(self, payment_id: str, succeed: bool = True, failure_reason: str = "insufficient_funds") -> Dict[str, Any]:
        pay = self.payments[payment_id]
        pay["status"] = "succeeded" if succeed else "failed"
        if not succeed:
            pay["failure_reason"] = failure_reason
        event_payload = {
            "event_id": f"evt_{uuid.uuid4().hex[:8]}",
            "type": "payment.succeeded" if succeed else "payment.failed",
            "payment_id": payment_id,
            "tenant_id": pay["tenant_id"],
        }
        raw_body = json.dumps(event_payload, sort_keys=True)
        signature = hmac.new(self.webhook_secret, raw_body.encode(), hashlib.sha256).hexdigest()
        return {"raw_body": raw_body, "signature": signature}

    def handle_webhook(self, raw_body: str, signature: str) -> str:
        expected_sig = hmac.new(self.webhook_secret, raw_body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected_sig):
            raise PermissionError("Webhook rejected: invalid HMAC signature.")

        event = json.loads(raw_body)
        evt_id = event["event_id"]
        if evt_id in self.processed_webhooks:
            return f"IGNORED_DUPLICATE:{evt_id}"

        self.processed_webhooks.add(evt_id)
        tid = event["tenant_id"]
        if event["type"] == "payment.succeeded":
            self.subscription_status_map[tid] = "active"
        elif event["type"] == "payment.failed":
            self.subscription_status_map[tid] = "past_due"
        return f"PROCESSED:{event['type']}->{self.subscription_status_map[tid]}"

    def verify_status(self, payment_id: str) -> str:
        return self.payments[payment_id]["status"]

    def refund(self, payment_id: str, amount_usd: float) -> Dict[str, Any]:
        pay = self.payments[payment_id]
        if pay["status"] != "succeeded":
            raise ValueError("Only succeeded payments can be refunded.")
        if pay["refunded_usd"] + amount_usd > pay["amount_usd"]:
            raise ValueError("Refund exceeds original payment amount.")
        pay["refunded_usd"] = round(pay["refunded_usd"] + amount_usd, 2)
        if pay["refunded_usd"] == pay["amount_usd"]:
            pay["status"] = "refunded"
        return pay

gw = MockPaymentGateway()
p1 = gw.create_payment("ten_pro_01", "INV-2026-0001", 99.00, idempotency_key="idem_inv_0001")
p1_dup = gw.create_payment("ten_pro_01", "INV-2026-0001", 99.00, idempotency_key="idem_inv_0001")
assert p1["payment_id"] == p1_dup["payment_id"], "Idempotency failed!"

wh_ok = gw.simulate_outcome(p1["payment_id"], succeed=True)
print("Webhook 1st delivery:", gw.handle_webhook(wh_ok["raw_body"], wh_ok["signature"]))
print("Webhook 2nd delivery (duplicate):", gw.handle_webhook(wh_ok["raw_body"], wh_ok["signature"]))
print("Verified Payment Status:", gw.verify_status(p1["payment_id"]), "| Sub Status:", gw.subscription_status_map["ten_pro_01"])

# Simulated Failure & Refund
p2 = gw.create_payment("ten_starter_02", "INV-2026-0002", 29.00, idempotency_key="idem_inv_0002")
wh_fail = gw.simulate_outcome(p2["payment_id"], succeed=False)
print("Failed Payment Webhook:", gw.handle_webhook(wh_fail["raw_body"], wh_fail["signature"]))
print("Simulated Refund on p1 ($25.00 partial):", gw.refund(p1["payment_id"], 25.00))
'''))

    # Chapter 10 Markdown
    cells.append(('markdown', r"""---
## Chapter 10: Invoice and Financial Record Management

### 10.1 Billing Ledger, Invoices, Coupons, and Reconciliation
- **Invoice Numbering**: Sequential, immutable identifiers (`INV-2026-0001`) required for accounting audits; paid invoices are never silently edited—adjustments use Credit Notes or Refunds.
- **Discounts & Coupons**: Percentage or fixed-amount promotional codes (`LAUNCH20`) with expiration dates and max redemption limits.
- **Tax Concepts**: Depending on jurisdiction, B2B/B2C SaaS may be subject to VAT, GST, or US state sales tax based on customer billing address.
- **Payment Reconciliation**: Verifying every `paid` invoice matches a `succeeded` gateway settlement minus any refunds.

> [!NOTE]
> **Accounting Disclaimer**: The invoice, tax, and revenue calculations in this chapter are **educational software engineering examples** using synthetic figures. They do not constitute professional accounting, tax, or legal advice—consult a certified accountant or tax advisor for commercial compliance.
"""))

    # Chapter 10 Code Cell: InvoiceManager, CouponManager, DiscountCalculator, PaymentReconciliationManager
    cells.append(('code', r'''"""
Chapter 10 Implementation: InvoiceManager, CouponManager, DiscountCalculator,
and PaymentReconciliationManager.
"""
from typing import Dict, Any, List, Optional
import pandas as pd

class CouponManager:
    def __init__(self):
        self.coupons: Dict[str, Dict[str, Any]] = {
            "LAUNCH20": {"type": "percent", "value": 20.0, "active": True},
            "SAVE15": {"type": "fixed", "value": 15.0, "active": True},
        }

    def get_coupon(self, code: Optional[str]) -> Optional[Dict[str, Any]]:
        if not code:
            return None
        c = self.coupons.get(code.upper())
        return c if (c and c["active"]) else None

class DiscountCalculator:
    def __init__(self, coupon_mgr: CouponManager):
        self.coupon_mgr = coupon_mgr

    def compute_discount(self, subtotal: float, coupon_code: Optional[str]) -> float:
        coupon = self.coupon_mgr.get_coupon(coupon_code)
        if not coupon:
            return 0.0
        if coupon["type"] == "percent":
            return round(subtotal * (coupon["value"] / 100.0), 2)
        return round(min(subtotal, coupon["value"]), 2)

class InvoiceManager:
    def __init__(self, discount_calc: DiscountCalculator, tax_rate: float = 0.0):
        self.discount_calc = discount_calc
        self.tax_rate = tax_rate
        self.counter = 0
        self.invoices: List[Dict[str, Any]] = []

    def generate_invoice(self, tenant_id: str, plan_name: str, subtotal: float, coupon_code: Optional[str] = None, billing_cycle: str = "monthly") -> Dict[str, Any]:
        self.counter += 1
        inv_num = f"INV-2026-{self.counter:04d}"
        discount = self.discount_calc.compute_discount(subtotal, coupon_code)
        taxable = max(0.0, subtotal - discount)
        tax = round(taxable * self.tax_rate, 2)
        total = round(taxable + tax, 2)
        inv = {
            "invoice_number": inv_num,
            "tenant_id": tenant_id,
            "plan_name": plan_name,
            "billing_cycle": billing_cycle,
            "subtotal_usd": round(subtotal, 2),
            "discount_usd": discount,
            "tax_usd": tax,
            "total_usd": total,
            "refunded_usd": 0.0,
            "status": "paid",
        }
        self.invoices.append(inv)
        return inv

    def record_refund(self, invoice_number: str, amount_usd: float):
        for inv in self.invoices:
            if inv["invoice_number"] == invoice_number:
                inv["refunded_usd"] = round(inv["refunded_usd"] + amount_usd, 2)
                if inv["refunded_usd"] >= inv["total_usd"]:
                    inv["status"] = "refunded"

class PaymentReconciliationManager:
    def summarize_revenue(self, invoices: List[Dict[str, Any]]) -> Dict[str, float]:
        df = pd.DataFrame(invoices)
        gross = float(df["subtotal_usd"].sum())
        discounts = float(df["discount_usd"].sum())
        refunds = float(df["refunded_usd"].sum())
        net_rev = float((df["total_usd"] - df["refunded_usd"]).sum())
        # Normalize annual subscriptions to MRR (divide by 12)
        mrr = sum(
            ((r["total_usd"] - r["refunded_usd"]) / 12.0 if r["billing_cycle"] == "annual" else (r["total_usd"] - r["refunded_usd"]))
            for r in invoices if r["status"] != "refunded"
        )
        return {
            "gross_revenue_usd": round(gross, 2),
            "discounts_usd": round(discounts, 2),
            "refunds_usd": round(refunds, 2),
            "net_revenue_usd": round(net_rev, 2),
            "mrr_usd": round(mrr, 2),
            "arr_usd": round(mrr * 12.0, 2),
        }

cm = CouponManager()
dc = DiscountCalculator(cm)
im = InvoiceManager(dc, tax_rate=0.05)  # Illustrative 5% tax example

im.generate_invoice("ten_01", "Starter", 29.00, coupon_code="LAUNCH20")
im.generate_invoice("ten_02", "Professional", 99.00)
im.generate_invoice("ten_03", "Professional", 99.00, coupon_code="SAVE15")
im.generate_invoice("ten_04", "Enterprise", 3990.00, billing_cycle="annual")
im.record_refund("INV-2026-0002", 25.00)

print("Generated Sample Invoices:")
print(pd.DataFrame(im.invoices).to_string(index=False))

recon = PaymentReconciliationManager()
print("\nFinancial Reconciliation & Recurring Revenue Summary:")
for k, v in recon.summarize_revenue(im.invoices).items():
    print(f"  {k}: ${v:,.2f}")
'''))

    return cells
