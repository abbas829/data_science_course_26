"""
build_day88/module05_microservices_events_analytics.py
Part 6: Advanced Platform Architecture
Chapters 18, 19, and 20:
- Chapter 18: Microservices and Platform Modularity
- Chapter 19: Event-Driven AI Platform Architecture
- Chapter 20: Platform Analytics and Intelligence
"""

def get_cells():
    cells = []

    # Chapter 18 Markdown + Mermaid Diagram
    cells.append(('markdown', r"""---
# PART 6 — ADVANCED PLATFORM ARCHITECTURE

## Chapter 18: Microservices and Platform Modularity

### 18.1 Modular Monolith vs. Microservices
- **Modular Monolith**: Single deployment artifact internally divided into strict **Bounded Contexts** (Domain-Driven Design) that communicate only via public Python interfaces/events—never by reaching into another module's SQL tables.
- **Microservices**: Independent deployable services (each owning its own database/schema) communicating over REST/gRPC APIs and asynchronous message queues, using the **Saga Pattern** for distributed transactions and **Eventual Consistency** across services.

**When to Stay Monolith vs. Split to Microservices**:
- *Keep Modular Monolith* when team size < 15 engineers, rapid product iteration matters most, and traffic fits cleanly on vertically/horizontally scaled app servers + background workers.
- *Adopt Microservices* when specific bounded contexts have drastically different scaling/hardware needs (e.g., GPU model serving vs. Go API gateway), independent compliance boundaries, or large autonomous teams experiencing deployment contention.

### 18.2 Ten-Service Platform Microservices Blueprint
```mermaid
flowchart LR
    Client["Apps / Devs / Partners"] --> GW["1. API Gateway"]
    GW --> ID["2. Identity Service"]
    GW --> TEN["3. Tenant Service"]
    GW --> CAT["4. Product Catalog"]
    GW --> MKT["5. Marketplace Service"]
    GW --> INF["7. AI Inference Service"]
    GW --> DOC["8. Document Processing"]

    MKT & INF & DOC -->|Async Events| BUS(["Event Broker / Queue"])
    BUS --> BILL["6. Billing Service"]
    BUS --> ANA["9. Analytics Service"]
    BUS --> NOTIF["10. Notifications Service"]
```
"""))

    # Chapter 19 Markdown & Code: Event-Driven AI Platform Architecture
    cells.append(('markdown', r"""---
## Chapter 19: Event-Driven AI Platform Architecture

### 19.1 Events, Idempotent Consumers & Dead-Letter Queues
In an event-driven platform, **Producers** emit domain facts (`ProductPurchased`, `APIRequestCompleted`) to an **EventBus** without coupling directly to downstream **Consumers** (Billing, Analytics, Notifications).
- **Idempotent Consumers**: Deduplicate by `event_id` so redelivered events never trigger duplicate emails or double commissions.
- **Retries & Dead-Letter Queue (DLQ)**: When a consumer fails transiently, retry up to $N$ times; persistent failures move to the `DeadLetterQueue` for inspection and manual/automated **Event Replay**.
"""))

    cells.append(('code', r'''"""
Chapter 19 Implementation: Local Event-Driven AI Platform Engine
Implements EventRegistry, EventStore, DeadLetterQueue, EventHandler, and EventBus
with all 8 domain events, failure retry, DLQ routing, and replay recovery.
"""
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Any, Callable, List, Set

@dataclass
class PlatformEvent:
    event_type: str
    payload: Dict[str, Any]
    event_id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:8]}")
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

class EventRegistry:
    ALLOWED_TYPES: Set[str] = {
        "UserRegistered", "TenantCreated", "ProductPurchased", "SubscriptionActivated",
        "APIRequestCompleted", "UsageLimitReached", "PaymentConfirmed", "DocumentProcessed",
    }

    @classmethod
    def validate(cls, event_type: str):
        if event_type not in cls.ALLOWED_TYPES:
            raise ValueError(f"Unregistered event type: {event_type}")

class EventStore:
    def __init__(self):
        self.events: List[PlatformEvent] = []

    def append(self, evt: PlatformEvent):
        self.events.append(evt)

class DeadLetterQueue:
    def __init__(self):
        self.dead_letters: List[Dict[str, Any]] = []

    def push(self, evt: PlatformEvent, handler_name: str, error: str):
        self.dead_letters.append({"event": evt, "handler": handler_name, "error": error})

class EventHandler:
    def __init__(self, name: str, fn: Callable[[PlatformEvent], None]):
        self.name = name
        self.fn = fn
        self.seen_ids: Set[str] = set()

    def handle_idempotent(self, evt: PlatformEvent):
        if evt.event_id in self.seen_ids:
            return "SKIPPED_DUPLICATE"
        self.fn(evt)
        self.seen_ids.add(evt.event_id)
        return "PROCESSED"

class EventBus:
    def __init__(self, store: EventStore, dlq: DeadLetterQueue):
        self.store = store
        self.dlq = dlq
        self.subscribers: Dict[str, List[EventHandler]] = {}

    def subscribe(self, event_type: str, handler: EventHandler):
        EventRegistry.validate(event_type)
        self.subscribers.setdefault(event_type, []).append(handler)

    def publish(self, event_type: str, payload: Dict[str, Any], max_retries: int = 1) -> PlatformEvent:
        EventRegistry.validate(event_type)
        evt = PlatformEvent(event_type, payload)
        self.store.append(evt)
        self._dispatch(evt, max_retries=max_retries)
        return evt

    def _dispatch(self, evt: PlatformEvent, max_retries: int = 1):
        for h in self.subscribers.get(evt.event_type, []):
            succeeded = False
            last_err = ""
            for _ in range(max_retries + 1):
                try:
                    h.handle_idempotent(evt)
                    succeeded = True
                    break
                except Exception as exc:
                    last_err = str(exc)
            if not succeeded:
                self.dlq.push(evt, h.name, last_err)

    def replay_dlq(self):
        pending = list(self.dlq.dead_letters)
        self.dlq.dead_letters.clear()
        for item in pending:
            self._dispatch(item["event"], max_retries=0)

# Demonstrate Event Processing, Transient Failure -> DLQ -> Recovery Replay
store = EventStore()
dlq = DeadLetterQueue()
bus = EventBus(store, dlq)

processed_log: List[str] = []
flaky_state = {"fail_payment_webhook": True}

def on_payment(evt: PlatformEvent):
    if flaky_state["fail_payment_webhook"]:
        raise ConnectionError("Simulated downstream billing DB timeout")
    processed_log.append(f"Confirmed payment for {evt.payload['tenant_id']}")

bus.subscribe("UserRegistered", EventHandler("WelcomeEmailer", lambda e: processed_log.append(f"Welcomed {e.payload['email']}")))
bus.subscribe("TenantCreated", EventHandler("Provisioner", lambda e: processed_log.append(f"Provisioned {e.payload['tenant_id']}")))
bus.subscribe("ProductPurchased", EventHandler("CommissionLedger", lambda e: processed_log.append(f"Booked sale ${e.payload['amount']}")))
bus.subscribe("SubscriptionActivated", EventHandler("QuotaSetter", lambda e: processed_log.append(f"Activated {e.payload['plan']}")))
bus.subscribe("APIRequestCompleted", EventHandler("UsageRollup", lambda e: processed_log.append(f"Metered {e.payload['tokens']} tokens")))
bus.subscribe("UsageLimitReached", EventHandler("UpgradeNotifier", lambda e: processed_log.append(f"Alerted {e.payload['tenant_id']}")))
bus.subscribe("DocumentProcessed", EventHandler("SearchIndexer", lambda e: processed_log.append(f"Indexed {e.payload['doc_id']}")))
bus.subscribe("PaymentConfirmed", EventHandler("InvoiceSettler", on_payment))

bus.publish("UserRegistered", {"email": "dev@acme.test"})
bus.publish("TenantCreated", {"tenant_id": "ten_01"})
bus.publish("ProductPurchased", {"amount": 49.0})
bus.publish("SubscriptionActivated", {"plan": "pro"})
bus.publish("APIRequestCompleted", {"tokens": 650})
bus.publish("UsageLimitReached", {"tenant_id": "ten_01"})
bus.publish("DocumentProcessed", {"doc_id": "doc_99"})
bus.publish("PaymentConfirmed", {"tenant_id": "ten_01"})

print("Before DLQ Replay -> Processed:", len(processed_log), "| DLQ Size:", len(dlq.dead_letters))
flaky_state["fail_payment_webhook"] = False
bus.replay_dlq()
print("After DLQ Replay  -> Processed:", len(processed_log), "| DLQ Size:", len(dlq.dead_letters))
print("Event Store Total :", len(store.events), "| Sample Log:", processed_log[-2:])
'''))

    # Chapter 20 Markdown & Code: Platform Analytics & Intelligence (8 Charts)
    cells.append(('markdown', r"""---
## Chapter 20: Platform Analytics and Intelligence

### 20.1 Interpreting Platform Ecosystem Metrics (and Their Limitations)
- **Gross Merchandise Value (GMV) vs. Net Marketplace Commission**: GMV counts total buyer spend, including 80% owed to third-party developers; **Net Revenue** only counts the platform's commission + direct subscriptions/API fees.
- **API Requests & Revenue**: High request counts from free sandbox tiers inflate traffic metrics without contributing profit unless segmented by paid vs. free keys.
- **Blended Gross Margin**: Masks differences between high-margin marketplace commissions (~85%) and compute-heavy AI products (~65%).
"""))

    cells.append(('code', r'''"""
Chapter 20 Implementation: Synthetic Multi-Product AI Platform Intelligence & 8 Diagnostic Charts
One Matplotlib figure per chart; default Matplotlib colors and styles only.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pa_rng = np.random.default_rng(42)
months = [f"2026-{m:02d}" for m in range(1, 13)]

# Monthly platform series (deterministic synthetic)
plat_rows = []
for i, m in enumerate(months):
    reg_users = 450 + i * 165 + int(pa_rng.integers(10, 40))
    active_tenants = 110 + i * 38
    developers = 22 + i * 7
    listings = 15 + i * 6
    purchases = 38 + i * 14
    api_reqs_k = 180 + i * 95 + int(pa_rng.integers(5, 25))
    ent_cust = 3 + (i // 2)

    sub_rev = round(active_tenants * 42.0, 2)
    api_rev = round(api_reqs_k * 8.5, 2)
    mkt_gmv = round(purchases * 58.0, 2)
    mkt_comm = round(mkt_gmv * 0.20, 2)
    dev_earn = round(mkt_gmv - mkt_comm, 2)
    ent_rev = round(ent_cust * 1850.0, 2)

    net_rev = round(sub_rev + api_rev + mkt_comm + ent_rev, 2)
    ai_cost = round(sub_rev * 0.24 + api_rev * 0.30 + ent_rev * 0.18 + 350.0, 2)
    gm_pct = round(((net_rev - ai_cost) / net_rev) * 100.0, 2)

    plat_rows.append({
        "Month": m, "Registered_Users": reg_users, "Active_Tenants": active_tenants,
        "Developers": developers, "Marketplace_Listings": listings, "Purchases": purchases,
        "API_Requests_K": api_reqs_k, "Enterprise_Customers": ent_cust,
        "Subscription_Rev": sub_rev, "API_Rev": api_rev, "Marketplace_Comm": mkt_comm,
        "Developer_Earnings": dev_earn, "Enterprise_Rev": ent_rev,
        "Net_Platform_Rev": net_rev, "AI_Infra_Cost": ai_cost, "Gross_Margin_Pct": gm_pct
    })

plat_df = pd.DataFrame(plat_rows)
prod_breakdown = pd.DataFrame({
    "Product": ["Doc Analyzer", "Data Science", "Research Asst", "Coding Asst", "Content Gen"],
    "Monthly_Usage_K": [420, 185, 260, 510, 340],
    "Monthly_Rev_USD": [12400, 14800, 7600, 16200, 8100],
})

print("Month 12 Multi-Product Platform Intelligence Snapshot:")
print(plat_df.iloc[-1].to_string())

# Chart 1: Product Usage
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.bar(prod_breakdown["Product"], prod_breakdown["Monthly_Usage_K"])
ax.set_title("Monthly Usage (Thousands of Calls) by AI Product")
ax.set_ylabel("Usage (K Calls)")
ax.tick_params(axis="x", rotation=20)
plt.tight_layout()

# Chart 2: Revenue by Product
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.bar(prod_breakdown["Product"], prod_breakdown["Monthly_Rev_USD"])
ax.set_title("Monthly Revenue (USD) by AI Product")
ax.set_ylabel("Revenue (USD)")
ax.tick_params(axis="x", rotation=20)
plt.tight_layout()

# Chart 3: Revenue by Business Model (Month 12)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
m12 = plat_df.iloc[-1]
ax.bar(["Subscription", "API Usage", "Mkt Commission", "Enterprise"], [m12["Subscription_Rev"], m12["API_Rev"], m12["Marketplace_Comm"], m12["Enterprise_Rev"]])
ax.set_title("Month 12 Net Platform Revenue by Business Model")
ax.set_ylabel("Revenue (USD)")
plt.tight_layout()

# Chart 4: Developer Earnings Over Time
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(plat_df["Month"], plat_df["Developer_Earnings"], marker="o")
ax.set_title("Third-Party Developer Earnings Trend")
ax.set_ylabel("Developer Payouts (USD)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 5: API Request Trends
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(plat_df["Month"], plat_df["API_Requests_K"], marker="s")
ax.set_title("Platform API Requests (Thousands / Month)")
ax.set_ylabel("Requests (K)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 6: Enterprise Customer Growth
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(plat_df["Month"], plat_df["Enterprise_Customers"], marker="^")
ax.set_title("Enterprise AI Customer Growth")
ax.set_ylabel("Enterprise Tenants")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 7: Cost versus Revenue
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(plat_df["Month"], plat_df["Net_Platform_Rev"], marker="o", label="Net Platform Revenue")
ax.plot(plat_df["Month"], plat_df["AI_Infra_Cost"], marker="x", label="AI Infra Cost")
ax.set_title("Net Platform Revenue vs. AI Infrastructure Cost")
ax.set_ylabel("USD")
ax.legend()
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()

# Chart 8: Gross Margin (%)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
ax.plot(plat_df["Month"], plat_df["Gross_Margin_Pct"], marker="d")
ax.set_title("Platform Blended Gross Margin (%)")
ax.set_ylabel("Gross Margin (%)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
'''))

    return cells
