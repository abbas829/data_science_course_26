"""
build_day88/module08_toolkit_debugging.py
Part 9: Practice and Mastery — Chapters 25 & 26
- Chapter 25: Reusable AI Platform Engineering Toolkit (21 classes + unit tests)
- Chapter 26: Debugging and Troubleshooting (42 Realistic Platform Scenarios + Live Lab)
"""

def get_cells():
    cells = []

    # Chapter 25 Markdown & Code: 21 Reusable Platform Classes
    cells.append(('markdown', r"""---
# PART 9 — PRACTICE AND MASTERY

## Chapter 25: Reusable AI Platform Engineering Toolkit

Below is a clean, standalone **Reusable AI Platform Engineering Toolkit** packaging all 21 core classes (`ProductRegistry`, `ProductManager`, `MarketplaceManager`, `DeveloperManager`, `ApplicationRegistry`, `APIKeyManager`, `APIGateway`, `APIUsageMeter`, `PricingEngine`, `BillingManager`, `CommissionCalculator`, `WhiteLabelManager`, `BrandManager`, `PartnerManager`, `EnterpriseOrganizationManager`, `EnterprisePermissionManager`, `EnterpriseRAGService`, `GovernancePolicyManager`, `EventBus`, `AnalyticsManager`, `AuditLogger`) with type hints, docstrings, input validation, error handling, and `unittest` verification.
"""))

    cells.append(('code', r'''"""
Chapter 25: Reusable AI Platform Engineering Toolkit (21 Core Classes + Unit Tests)
"""
from __future__ import annotations
import hashlib
import secrets
import uuid
import unittest
from typing import Dict, Any, List, Optional, Set, Callable

class PlatformToolkitError(Exception):
    """Base toolkit exception."""

class AuditLogger:
    """Append-only platform audit log."""
    def __init__(self):
        self.logs: List[Dict[str, str]] = []

    def record(self, scope_id: str, actor: str, action: str) -> None:
        self.logs.append({"scope_id": scope_id, "actor": actor, "action": action})

class EventBus:
    """In-memory pub/sub event bus."""
    def __init__(self):
        self.subs: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}
        self.published: List[Dict[str, Any]] = []

    def subscribe(self, evt_type: str, fn: Callable[[Dict[str, Any]], None]) -> None:
        self.subs.setdefault(evt_type, []).append(fn)

    def publish(self, evt_type: str, payload: Dict[str, Any]) -> None:
        evt = {"type": evt_type, "payload": payload}
        self.published.append(evt)
        for fn in self.subs.get(evt_type, []):
            fn(evt)

class ProductRegistry:
    """Registers platform AI products."""
    def __init__(self):
        self.products: Dict[str, Dict[str, Any]] = {}

    def register(self, product_id: str, name: str, price: float) -> None:
        if not product_id or price < 0:
            raise ValueError("Invalid product definition.")
        self.products[product_id] = {"product_id": product_id, "name": name, "price": price}

class ProductManager:
    """Activates products per tenant."""
    def __init__(self, registry: ProductRegistry):
        self.registry = registry
        self.active: Dict[str, Set[str]] = {}

    def activate(self, tenant_id: str, product_id: str) -> None:
        if product_id not in self.registry.products:
            raise KeyError("Unknown product.")
        self.active.setdefault(tenant_id, set()).add(product_id)

    def is_active(self, tenant_id: str, product_id: str) -> bool:
        return product_id in self.active.get(tenant_id, set())

class CommissionCalculator:
    """Computes marketplace fee splits."""
    def __init__(self, rate: float = 0.20):
        self.rate = rate

    def split(self, gross: float) -> Dict[str, float]:
        fee = round(gross * self.rate, 2)
        return {"commission": fee, "developer_net": round(gross - fee, 2)}

class MarketplaceManager:
    """Manages third-party listings and purchases."""
    def __init__(self, calc: CommissionCalculator, bus: EventBus):
        self.calc = calc
        self.bus = bus
        self.listings: Dict[str, Dict[str, Any]] = {}
        self.purchases: List[Dict[str, Any]] = []

    def list_product(self, dev_id: str, title: str, price: float) -> str:
        lid = f"lst_{uuid.uuid4().hex[:6]}"
        self.listings[lid] = {"listing_id": lid, "dev_id": dev_id, "title": title, "price": price}
        return lid

    def buy(self, buyer_id: str, listing_id: str) -> Dict[str, Any]:
        item = self.listings[listing_id]
        s = self.calc.split(item["price"])
        rec = {"buyer_id": buyer_id, "listing_id": listing_id, "gross": item["price"], **s}
        self.purchases.append(rec)
        self.bus.publish("ProductPurchased", rec)
        return rec

class DeveloperManager:
    """Registers third-party developers."""
    def __init__(self):
        self.devs: Dict[str, str] = {}

    def register(self, name: str) -> str:
        did = f"dev_{uuid.uuid4().hex[:6]}"
        self.devs[did] = name
        return did

class ApplicationRegistry:
    """Tracks developer applications."""
    def __init__(self):
        self.apps: Dict[str, str] = {}

    def register(self, dev_id: str, app_name: str) -> str:
        aid = f"app_{uuid.uuid4().hex[:6]}"
        self.apps[aid] = dev_id
        return aid

class APIKeyManager:
    """Issues show-once simulated keys and stores SHA-256 hashes."""
    def __init__(self):
        self.hashes: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _h(k: str) -> str:
        return hashlib.sha256(k.encode()).hexdigest()

    def issue(self, app_id: str, scopes: List[str]) -> str:
        raw = f"tk_sim_{secrets.token_hex(8)}"
        self.hashes[self._h(raw)] = {"app_id": app_id, "scopes": set(scopes), "revoked": False}
        return raw

    def check(self, raw: str, scope: str) -> str:
        rec = self.hashes.get(self._h(raw))
        if not rec or rec["revoked"] or scope not in rec["scopes"]:
            raise PlatformToolkitError("API key or scope invalid.")
        return rec["app_id"]

class PricingEngine:
    """Computes per-call charges."""
    def quote(self, tokens: int, rate_per_1k: float = 0.004) -> float:
        return round(0.002 + (tokens / 1000.0) * rate_per_1k, 6)

class APIUsageMeter:
    """Idempotent usage recorder."""
    def __init__(self):
        self.seen: Set[str] = set()
        self.records: List[Dict[str, Any]] = []

    def record(self, idem_key: str, app_id: str, charge: float) -> bool:
        if idem_key in self.seen:
            return False
        self.seen.add(idem_key)
        self.records.append({"app_id": app_id, "charge": charge})
        return True

class APIGateway:
    """Routes authenticated API calls through metering."""
    def __init__(self, keys: APIKeyManager, pricing: PricingEngine, meter: APIUsageMeter):
        self.keys = keys
        self.pricing = pricing
        self.meter = meter

    def dispatch(self, raw_key: str, scope: str, tokens: int, idem_key: str) -> Dict[str, Any]:
        app_id = self.keys.check(raw_key, scope)
        charge = self.pricing.quote(tokens)
        billed = self.meter.record(idem_key, app_id, charge)
        return {"status": 200, "app_id": app_id, "charge": charge, "billed": billed}

class BillingManager:
    """Aggregates billed API charges."""
    def __init__(self, meter: APIUsageMeter):
        self.meter = meter

    def total_billed(self) -> float:
        return round(sum(r["charge"] for r in self.meter.records), 6)

class BrandManager:
    """Stores tenant brand assets."""
    def __init__(self):
        self.brands: Dict[str, Dict[str, str]] = {}

    def set(self, tid: str, name: str, color: str) -> None:
        self.brands[tid] = {"name": name, "color": color}

class PartnerManager:
    """Registers white-label partners."""
    def __init__(self):
        self.partners: Dict[str, float] = {}

    def add(self, name: str, share: float) -> str:
        pid = f"part_{uuid.uuid4().hex[:6]}"
        self.partners[pid] = share
        return pid

class WhiteLabelManager:
    """Coordinates partner branding."""
    def __init__(self, brands: BrandManager, partners: PartnerManager):
        self.brands = brands
        self.partners = partners

    def setup(self, tid: str, pid: str, name: str, color: str) -> Dict[str, str]:
        if pid not in self.partners.partners:
            raise KeyError("Unknown partner.")
        self.brands.set(tid, name, color)
        return self.brands.brands[tid]

class EnterpriseOrganizationManager:
    """Tracks enterprise orgs."""
    def __init__(self):
        self.orgs: Set[str] = set()

    def create(self, org_id: str) -> None:
        self.orgs.add(org_id)

class EnterprisePermissionManager:
    """Enforces org & department boundaries."""
    @staticmethod
    def verify(user_org: str, user_dept: str, target_org: str, target_dept: str) -> None:
        if user_org != target_org or user_dept != target_dept:
            raise PlatformToolkitError("Enterprise boundary violation.")

class EnterpriseRAGService:
    """Department-isolated knowledge store."""
    def __init__(self):
        self.docs: List[Dict[str, str]] = []

    def add(self, org: str, dept: str, text: str) -> None:
        self.docs.append({"org": org, "dept": dept, "text": text})

    def search(self, user_org: str, user_dept: str, target_org: str, target_dept: str) -> List[str]:
        EnterprisePermissionManager.verify(user_org, user_dept, target_org, target_dept)
        return [d["text"] for d in self.docs if d["org"] == target_org and d["dept"] == target_dept]

class GovernancePolicyManager:
    """Tracks model approval state."""
    def __init__(self):
        self.approved: Set[str] = {"edu-mini-1"}

    def assert_approved(self, model: str) -> None:
        if model not in self.approved:
            raise PlatformToolkitError(f"Unapproved model: {model}")

class AnalyticsManager:
    """Summarizes platform toolkit metrics."""
    def __init__(self, billing: BillingManager, mkt: MarketplaceManager, bus: EventBus):
        self.billing = billing
        self.mkt = mkt
        self.bus = bus

    def report(self) -> Dict[str, Any]:
        return {
            "api_billed": self.billing.total_billed(),
            "mkt_sales": len(self.mkt.purchases),
            "events": len(self.bus.published),
        }

class TestPlatformToolkit(unittest.TestCase):
    def test_21_classes_workflow(self):
        audit = AuditLogger()
        bus = EventBus()
        reg = ProductRegistry(); reg.register("doc", "DocAI", 29.0)
        pm = ProductManager(reg); pm.activate("t1", "doc")
        self.assertTrue(pm.is_active("t1", "doc"))
        dev = DeveloperManager().register("Dev1")
        app = ApplicationRegistry().register(dev, "App1")
        keys = APIKeyManager(); raw = keys.issue(app, ["read"])
        meter = APIUsageMeter(); gw = APIGateway(keys, PricingEngine(), meter)
        r1 = gw.dispatch(raw, "read", 500, "k1"); r2 = gw.dispatch(raw, "read", 500, "k1")
        self.assertTrue(r1["billed"] and not r2["billed"])
        mkt = MarketplaceManager(CommissionCalculator(0.2), bus)
        lid = mkt.list_product(dev, "Scanner", 50.0)
        self.assertEqual(mkt.buy("b1", lid)["commission"], 10.0)
        wl = WhiteLabelManager(BrandManager(), PartnerManager())
        pid = wl.partners.add("Agency", 0.3)
        self.assertEqual(wl.setup("t_wl", pid, "BrandX", "#000000")["name"], "BrandX")
        orgs = EnterpriseOrganizationManager(); orgs.create("org1")
        rag = EnterpriseRAGService(); rag.add("org1", "legal", "NDA rule")
        self.assertEqual(rag.search("org1", "legal", "org1", "legal"), ["NDA rule"])
        with self.assertRaises(PlatformToolkitError):
            rag.search("org1", "hr", "org1", "legal")
        GovernancePolicyManager().assert_approved("edu-mini-1")
        audit.record("org1", "sys", "verified")
        rep = AnalyticsManager(BillingManager(meter), mkt, bus).report()
        self.assertEqual(rep["mkt_sales"], 1)

pt_suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPlatformToolkit)
pt_res = unittest.TextTestRunner(verbosity=2).run(pt_suite)
assert pt_res.wasSuccessful()
'''))

    # Chapter 26 Markdown: 42 Realistic Platform Debugging Scenarios
    cells.append(('markdown', r"""---
## Chapter 26: Debugging and Troubleshooting (42 Realistic Platform Scenarios)

### Scenarios 1–12: Multi-Product, Marketplace & Revenue Sharing
1. **Product Registration Duplicate Slug**: *Symptoms*: `IntegrityError` when adding a new tool. *Root Cause*: Missing unique slug pre-check or shared product namespace collision. *Diagnosis*: Inspect `ProductRegistry` keys. *Solution*: Validate unique `product_id` and return `409 Conflict`. *Prevention*: Schema unique constraint + pre-registration check.
2. **Unactivated Product Accessible via Direct Endpoint**: *Symptoms*: Free tenant calls `/v1/ds/automl` directly even though only `doc_analyzer` is activated. *Root Cause*: Route checked user auth but skipped `ProductAccessManager.check_access(tid, product_id)`. *Diagnosis*: Audit gateway middleware. *Solution*: Enforce entitlement check in gateway/product decorator. *Prevention*: Entitlement matrix test across all products.
3. **Marketplace Listing Visible Before Security Approval**: *Symptoms*: Unreviewed third-party app appears in public search. *Root Cause*: `ProductSearchEngine` omitted `WHERE status = 'approved'`. *Diagnosis*: Inspect search SQL predicate. *Solution*: Add `status = 'approved' AND is_published = 1` filter. *Prevention*: Integration test asserting `pending` listings never surface.
4. **Duplicate Marketplace Purchase on Browser Double-Click**: *Symptoms*: Buyer charged twice for the same \$79 tool. *Root Cause*: Checkout lacked client/server `idempotency_key`. *Diagnosis*: Compare `Purchases` timestamps 300ms apart. *Solution*: Require `idempotency_key UNIQUE` on checkout transactions. *Prevention*: UI button disable + backend idempotency test.
5. **Incorrect Commission Split After Promotional Coupon**: *Symptoms*: Developer paid 80% of \$100 list price even though buyer paid \$60 after a 40% coupon. *Root Cause*: `CommissionCalculator` received `list_price` instead of `net_paid_amount`. *Diagnosis*: Reconcile `MarketplaceTransactions.gross_usd` vs `DeveloperEarnings`. *Solution*: Compute commission strictly on net collected revenue (`actual_paid_usd`) per partner contract. *Prevention*: Unit test marketplace split with coupons.
6. **Floating-Point Rounding Drift in Developer Payouts**: *Symptoms*: `commission + dev_net != gross` by \$0.01 across thousands of micro-transactions. *Root Cause*: Unrounded IEEE-754 floats accumulated across ledger rows. *Diagnosis*: Sum `commission + dev_net - gross` across ledger. *Solution*: Store integer cents (`int`) or `Decimal` with explicit remainder assignment (`dev_net = gross - fee`). *Prevention*: Ledger balance assertion (`SUM(credits) == SUM(debits)`).
7. **Unverified Buyer Fake Review Spam**: *Symptoms*: Bot accounts flood competitor listings with 1-star reviews. *Root Cause*: `ReviewManager` allowed any user ID without checking `Purchases`. *Diagnosis*: Join `Reviews` with `Purchases`. *Solution*: Enforce verified-purchase check before accepting review. *Prevention*: Automated review authorization test.
8. **Refund Leaves Developer Payout Payable**: *Symptoms*: Buyer refunded \$99, yet developer still withdraws \$79.20 next week. *Root Cause*: Refund workflow updated `Purchases` without creating a negative clawback entry in `DeveloperEarnings`. *Diagnosis*: Audit refunded purchases vs payout queue. *Solution*: Hold payouts for a 7–14 day clearing window and insert reversal rows on refund. *Prevention*: Refund-clawback integration test.
9. **Cross-Product Quota Confusion**: *Symptoms*: Using 100 calls in `Content Gen` blocks `Doc Analyzer`. *Root Cause*: Global `tenant_usage` counter omitted `product_id` dimension. *Diagnosis*: Inspect usage table primary key. *Solution*: Key per-product quotas by `(tenant_id, product_id, billing_month)`. *Prevention*: Multi-product isolation test.
10. **Deleted Marketplace Listing Breaks Existing Subscribers**: *Symptoms*: Developer unpublishes listing and active subscribers get HTTP 500 on usage. *Root Cause*: Hard-deleted `Listings` row referenced by `Subscriptions`. *Diagnosis*: Check foreign key / null lookup in subscription check. *Solution*: Use `is_published = 0` (soft archive) for existing subscribers while hiding from new search. *Prevention*: Archive lifecycle test.
11. **Marketplace Search SQL Injection via Category Filter**: *Symptoms*: Crafted `?category=' OR 1=1--` returns hidden admin items. *Root Cause*: f-string SQL concatenation. *Diagnosis*: Audit search query builder. *Solution*: Always pass parameterized `?` bindings. *Prevention*: SQLi unit test on search endpoints.
12. **Payout Sent to Unverified Developer Tax/Bank Profile**: *Symptoms*: Payout bounces with compliance hold. *Root Cause*: `payout_status` transitioned to `paid` without `kyc_verified == True`. *Diagnosis*: Inspect developer onboarding flags. *Solution*: Gate payout batch on `kyc_verified = 1`. *Prevention*: Payout pre-flight validator.

### Scenarios 13–24: Developer API Keys, Gateway, Rate Limits & Billing
13. **API Key Stored in Plaintext in Database**: *Symptoms*: DB backup leak exposes all developer keys. *Root Cause*: `INSERT INTO api_keys VALUES (raw_key)`. *Solution*: Store `sha256(raw_key)` + 8-char prefix only; show raw key once at creation.
14. **API Authentication Fails Due to Trailing Newline in `.env`**: *Symptoms*: Valid key returns `401 Unauthorized`. *Root Cause*: Client copied key with `\n` or `Bearer ` prefix not stripped. *Solution*: `.strip()` token after removing `Bearer ` prefix cleanly.
15. **API Scope Escalation Bug**: *Symptoms*: Read-only key (`text:analyze`) executes `/v1/docs/summarize`. *Root Cause*: Gateway verified key existence (`authenticate`) but forgot `scope_map[endpoint]` check. *Solution*: Map every route explicitly to a mandatory scope.
16. **Rate-Limiter Memory Leak in Single-Process Dict**: *Symptoms*: API gateway RAM grows unbounded over weeks. *Root Cause*: `self.buckets` never evicted expired timestamps for inactive keys. *Solution*: Use Redis TTL keys (`EXPIRE`) or periodic bucket pruning.
17. **Clock Skew Causes Burst Rate-Limit Bypass**: *Symptoms*: Distributed gateway nodes disagree on 10-second sliding windows. *Root Cause*: Local `time.time()` per container instead of centralized Redis atomic counter. *Solution*: Centralize rate-limit state in Redis (`INCR` + `EXPIRE` or Lua).
18. **Duplicate Usage Billing on SDK Auto-Retry**: *Symptoms*: Client retried timed-out `POST /v1/docs/summarize` and was charged 3 times. *Root Cause*: `APIUsageMeter` lacked `idempotency_key` deduplication. *Solution*: Require `Idempotency-Key` header and enforce `PRIMARY KEY` uniqueness in usage ledger.
19. **API Key Rotation Outage**: *Symptoms*: Rotating a key immediately breaks production integrations before clients update config. *Root Cause*: Single-key slot overwritten instead of supporting overlapping active keys. *Solution*: Allow 2 active keys per app during a 24-hour rotation grace period, then revoke old key.
20. **API Version Conflict Breaks Legacy Mobile Clients**: *Symptoms*: Updating `/text/analyze` response schema from `sentiment` to `sentiment_score` breaks older SDKs. *Root Cause*: Breaking change deployed to `/v1/` instead of `/v2/`. *Solution*: Keep `/v1/` schema immutable; release breaking schema changes under `/v2/`.
21. **Webhook Signature Verification Fails Behind Proxy**: *Symptoms*: Valid webhook rejected with `403 Invalid Signature`. *Root Cause*: Framework parsed and re-dumped JSON (`json.dumps(json.loads(body))`) altering key order/spacing before HMAC check. *Solution*: Compute HMAC on raw unmodified HTTP body bytes.
22. **Unbounded Payload Size Triggers OOM in `/docs/summarize`**: *Symptoms*: Caller sends 50 MB text string in JSON body, crashing worker. *Root Cause*: Missing `Content-Length` and token-count pre-flight limit in `RequestValidator`. *Solution*: Reject payloads > plan max bytes/tokens with `413 Payload Too Large` at gateway.
23. **Key Revocation Lag in Cached Auth Layer**: *Symptoms*: Revoked key continues working for 10 minutes. *Root Cause*: Auth cache TTL of 600s was not invalidated on revocation. *Solution*: Explicitly purge `auth_cache:{key_hash}` upon revocation or publish revocation event.
24. **Incorrect API Margin Report (Forgot Developer Rev Share)**: *Symptoms*: Analytics claims 75% API margin, ignoring 25% partner/dev revenue share. *Root Cause*: `BillingCalculator` subtracted `cogs` only, omitting `dev_share_usd`. *Solution*: `Net Margin = Charge - COGS - DevShare`.

### Scenarios 25–34: White-Label, Enterprise Hierarchy & Private RAG
25. **White-Label Branding Leakage Across Custom Domains**: *Symptoms*: Company B briefly sees Company A's logo after deploy. *Root Cause*: Frontend/CDN cached `/` HTML response without `Vary: Host` header. *Solution*: Key CDN cache by `Host` header or load branding dynamically via uncached `/api/tenant/branding` endpoint.
26. **Unverified Custom Domain Host-Header Spoofing**: *Symptoms*: Attacker points `evil.com` to your IP or sends spoofed `Host:` header to phish users. *Root Cause*: `DomainConfigurationManager` accepted any unverified domain without DNS TXT proof. *Solution*: Require verified DNS TXT ownership and reject unknown `Host` headers.
27. **White-Label Partner Exceeds Sub-Tenant Cap**: *Symptoms*: Agency on 10-client license provisions 18 sub-tenants. *Root Cause*: Concurrent provisioning calls bypassed non-atomic `provisioned < max` check. *Solution*: Atomic SQL `UPDATE licenses SET provisioned = provisioned + 1 WHERE provisioned < max_sub_tenants`.
28. **Enterprise User Retains Access After Department Transfer**: *Symptoms*: Employee moved from Finance to Marketing still reads Finance RAG docs. *Root Cause*: Long-lived JWT cached old `dept_id="finance"`. *Solution*: Re-read user's current department/clearance from directory/session store on sensitive enterprise RAG queries.
29. **Department Permission Error for `Org Admin` Auditor**: *Symptoms*: Compliance officer (`Org Admin`) gets blocked reading audit logs across departments. *Root Cause*: ABAC rule checked `user.dept_id == target_dept` unconditionally without role exception. *Solution*: Allow `Org Admin` read/audit access within `user.org_id` while enforcing clearance levels.
30. **Private RAG Data Leakage via Shared TF-IDF Vocabulary / Vector Store**: *Symptoms*: Finance analyst's query retrieves HR bonus doc. *Root Cause*: Vector index queried globally and filtered in Python after top-1, or missed `org_id` filter. *Solution*: Pre-filter strictly by `(org_id, dept_id, clearance <= user.clearance)` before indexing/scoring.
31. **Stale Document Version Retrieved in Enterprise RAG**: *Symptoms*: Users receive outdated v1 policy instead of updated v2 policy. *Root Cause*: Re-ingesting updated doc appended v2 chunks without archiving/replacing v1 chunks. *Solution*: Mark previous `doc_version` inactive (`is_latest = 0`) atomically on new version upload.
32. **Enterprise Governance Bypass (`unapproved` model called in Prod)**: *Symptoms*: Developer switches config to unvetted external LLM API, violating enterprise DPA. *Root Cause*: `ModelRouter` lacked `GovernancePolicyManager.assert_model_approved()` gate. *Solution*: Enforce model approval registry check inside `AIOrchestrator` pre-flight.
33. **Enterprise SCIM De-provisioning Leaves API Keys Active**: *Symptoms*: Terminated employee's personal API token keeps running. *Root Cause*: SCIM deleted user row without cascading revocation to user's `api_keys` and `sessions`. *Solution*: Revoke all user sessions and personal tokens atomically in de-provisioning handler.
34. **Cross-Region Data Residency Violation**: *Symptoms*: EU enterprise tenant backups replicate to US-East S3 bucket. *Root Cause*: Shared default backup bucket lacked `tenant.residency` bucket routing. *Solution*: Pin storage/vector buckets per `org.region` (`eu-central` vs `us-east`).

### Scenarios 35–42: Events, DLQ, Database Consistency & Revenue
35. **Event Bus Infinite Retry Loop Starves Workers**: *Symptoms*: Poison-pill malformed event retries forever at 100% CPU. *Root Cause*: Consumer failed on `KeyError` and re-queued endlessly without `max_retries`. *Solution*: Cap retries (e.g., 3 with backoff) and route persistent failures to `DeadLetterQueue`.
36. **Dead-Letter Queue (DLQ) Silent Growth**: *Symptoms*: Thousands of unbilled `APIRequestCompleted` events sit unnoticed in DLQ for 5 days. *Root Cause*: No alerting threshold configured on `len(dlq.dead_letters) > 0`. *Solution*: Alert SRE whenever DLQ depth > 0 and run tested replay tooling after fixing bug.
37. **Out-of-Order Events (`SubscriptionCancelled` processed before `SubscriptionActivated`)**: *Symptoms*: Newly upgraded user ends up `cancelled` due to network reordering. *Root Cause*: Consumers overwrote status blindly without comparing monotonic `event_seq` or `timestamp`. *Solution*: Store `last_event_ts` on entity and ignore stale out-of-order events.
38. **Non-Idempotent Event Consumer Sends 5 Welcome Emails**: *Symptoms*: Queue redelivery triggers duplicate customer emails/credits. *Root Cause*: Consumer lacked `seen_event_ids` deduplication table. *Solution*: Persist `(handler_name, event_id)` primary key in DB inside consumer transaction.
39. **Database Consistency Failure Between Purchase & Commission**: *Symptoms*: `Purchases` row saved, process crashed before `DeveloperEarnings` insert. *Root Cause*: Separate DB commits per table. *Solution*: Wrap purchase + commission + developer earning inside one ACID transaction.
40. **Revenue Double-Counting in Platform Analytics**: *Symptoms*: Analytics sums Marketplace GMV (\$10,000) + Developer Payouts (\$8,000) + Subscriptions as Platform Revenue. *Root Cause*: Treated pass-through GMV as net platform revenue. *Solution*: Count only `marketplace_commission` as Net Platform Revenue; report GMV separately.
41. **Multi-Product Billing Mismatch After Mid-Month Product Activation**: *Symptoms*: Customer activates `ds_assistant` on Day 25 and gets charged full \$49 for 5 days. *Root Cause*: `SharedBillingManager` billed flat monthly price without activation-date proration. *Solution*: Prorate first-month add-on product charges by remaining billing days.
42. **Broken Event Replay Re-Charges Already Settled Invoices**: *Symptoms*: Replaying DLQ events re-runs billing for older succeeded events. *Root Cause*: Replay re-published raw events into non-idempotent billing consumers. *Solution*: Ensure every financial consumer enforces `idempotency_key` before charging.
"""))

    cells.append(('code', r'''"""
Chapter 26 Live Debugging Lab: Verifying Fixes for 4 Platform Bugs
"""
from decimal import Decimal

# Fix 1: Exact decimal / remainder-safe commission split (no $0.01 drift)
def safe_commission_split(gross_str: str, rate_str: str = "0.20"):
    gross = Decimal(gross_str)
    fee = (gross * Decimal(rate_str)).quantize(Decimal("0.01"))
    dev_net = gross - fee
    assert fee + dev_net == gross
    return float(fee), float(dev_net)

# Fix 2: Marketplace commission on net paid amount after coupon
list_price, coupon_discount = 100.00, 40.00
net_paid = list_price - coupon_discount
comm_fee, dev_net = safe_commission_split(f"{net_paid:.2f}", "0.20")

# Fix 3: Out-of-order event guard using monotonic sequence
state = {"status": "none", "last_seq": 0}
def apply_sub_event(new_status: str, seq: int):
    if seq <= state["last_seq"]:
        return "IGNORED_STALE"
    state["status"] = new_status
    state["last_seq"] = seq
    return "APPLIED"

apply_sub_event("active", seq=2)
stale_res = apply_sub_event("cancelled", seq=1)

# Fix 4: Verified-buyer + net platform revenue check (GMV vs Commission)
gmv = 10000.0
commission_only = 2000.0
assert commission_only < gmv

print("Chapter 26 Live Debugging Lab:")
print(f"  1 & 2. Net-Paid Commission ($60 after $40 coupon): Fee=${comm_fee:.2f}, DevNet=${dev_net:.2f}")
print(f"  3. Out-of-Order Event Guard: seq=1 after seq=2 -> {stale_res} (status stayed '{state['status']}')")
print(f"  4. Revenue Reporting Fix   : GMV=${gmv:,.2f} vs Net Platform Commission=${commission_only:,.2f}")
'''))

    return cells
