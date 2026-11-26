"""
build_day88/module02_multiproduct_marketplace_dev.py
Part 2: Building a Multi-Product AI Platform
Chapters 4, 5, and 6:
- Chapter 4: Multi-Product Platform Architecture
- Chapter 5: Designing an AI Product Marketplace
- Chapter 6: Developer Ecosystem and Third-Party Integrations
"""

def get_cells():
    cells = []

    # Chapter 4 Markdown
    cells.append(('markdown', r"""---
# PART 2 — BUILDING A MULTI-PRODUCT AI PLATFORM

## Chapter 4: Multi-Product Platform Architecture

### 4.1 Hosting Multiple Independent AI Products on One Platform
When expanding from one AI tool to seven (`AI Document Analyzer`, `AI Resume Analyzer`, `AI Data Science Assistant`, `AI Research Assistant`, `AI Content Generator`, `AI Coding Assistant`, `AI Business Automation Tool`), a **Modular Monolith** is the ideal starting architecture:
- Each product lives in its own isolated Python package (`products/doc_analyzer/`, `products/coding_assistant/`) communicating exclusively through typed interfaces (`ProductRegistry`).
- All products share `SharedAuthenticationManager` (single sign-on across tools), `ProductAccessManager` (per-product entitlements & quotas), and `SharedBillingManager` (one unified invoice).

### 4.2 Evolving from Modular Monolith to Microservices
1. **Stage 1 (Modular Monolith)**: Single deployable process, shared relational DB with module-prefixed tables, direct in-process Python calls. Fast to debug and refactor.
2. **Stage 2 (Async Worker Split)**: Heavy compute tools (`Data Science`, `Document OCR`) move to dedicated background worker containers consuming a task queue.
3. **Stage 3 (Domain Microservices)**: Only when independent scaling, language heterogeneity (e.g., GPU Python inference vs. Go gateway), or large-team autonomy demands it, extract high-load products behind gRPC/REST contracts.
"""))

    # Chapter 4 Code Cell: Multi-Product Platform Implementation
    cells.append(('code', r'''"""
Chapter 4 Implementation: Multi-Product AI Platform
Implements ProductRegistry, ProductCatalog, ProductManager, ProductAccessManager,
ProductUsageTracker, SharedAuthenticationManager, and SharedBillingManager.
"""
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Set
import secrets
import pandas as pd

@dataclass
class PlatformProduct:
    product_id: str
    name: str
    category: str
    monthly_base_usd: float
    default_quota: int
    active: bool = True

class ProductRegistry:
    def __init__(self):
        self._products: Dict[str, PlatformProduct] = {}

    def register(self, product: PlatformProduct):
        if product.product_id in self._products:
            raise ValueError(f"Duplicate product_id: {product.product_id}")
        self._products[product.product_id] = product

    def get(self, product_id: str) -> PlatformProduct:
        if product_id not in self._products:
            raise KeyError(f"Product '{product_id}' not registered.")
        return self._products[product_id]

    def all_active(self) -> List[PlatformProduct]:
        return [p for p in self._products.values() if p.active]

class ProductCatalog:
    def __init__(self, registry: ProductRegistry):
        self.registry = registry

    def discover(self, category: Optional[str] = None) -> pd.DataFrame:
        items = self.registry.all_active()
        if category:
            items = [p for p in items if p.category.lower() == category.lower()]
        return pd.DataFrame([p.__dict__ for p in items])

class SharedAuthenticationManager:
    def __init__(self):
        self.users: Dict[str, Dict[str, Any]] = {}
        self.tokens: Dict[str, Dict[str, Any]] = {}

    def register_user(self, email: str, tenant_id: str, role: str = "Member") -> str:
        uid = f"usr_{secrets.token_hex(4)}"
        self.users[email.lower()] = {"user_id": uid, "tenant_id": tenant_id, "email": email.lower(), "role": role}
        return uid

    def issue_token(self, email: str) -> str:
        u = self.users[email.lower()]
        tok = f"plat_tok_{secrets.token_hex(8)}"
        self.tokens[tok] = u
        return tok

    def authenticate(self, token: str) -> Dict[str, Any]:
        if token not in self.tokens:
            raise PermissionError("Invalid shared platform token.")
        return self.tokens[token]

class ProductAccessManager:
    def __init__(self, registry: ProductRegistry):
        self.registry = registry
        self.entitlements: Dict[str, Dict[str, int]] = {}  # tenant_id -> {product_id: quota}

    def activate_product(self, tenant_id: str, product_id: str, custom_quota: Optional[int] = None):
        prod = self.registry.get(product_id)
        self.entitlements.setdefault(tenant_id, {})[product_id] = custom_quota or prod.default_quota

    def check_access(self, tenant_id: str, product_id: str) -> int:
        quota = self.entitlements.get(tenant_id, {}).get(product_id)
        if quota is None:
            raise PermissionError(f"AccessDenied: Tenant '{tenant_id}' has not activated '{product_id}'.")
        return quota

class ProductUsageTracker:
    def __init__(self):
        self.usage: Dict[tuple, int] = {}  # (tenant_id, product_id) -> calls

    def record(self, tenant_id: str, product_id: str, units: int = 1):
        k = (tenant_id, product_id)
        self.usage[k] = self.usage.get(k, 0) + units

    def get_used(self, tenant_id: str, product_id: str) -> int:
        return self.usage.get((tenant_id, product_id), 0)

    def cross_product_report(self, tenant_id: str) -> pd.DataFrame:
        rows = [{"tenant_id": t, "product_id": p, "units_used": u} for (t, p), u in self.usage.items() if t == tenant_id]
        return pd.DataFrame(rows)

class SharedBillingManager:
    def __init__(self, registry: ProductRegistry, access_mgr: ProductAccessManager):
        self.registry = registry
        self.access_mgr = access_mgr

    def generate_consolidated_bill(self, tenant_id: str) -> Dict[str, Any]:
        active_prods = self.access_mgr.entitlements.get(tenant_id, {})
        line_items = []
        total = 0.0
        for pid in active_prods:
            p = self.registry.get(pid)
            line_items.append({"product_id": pid, "name": p.name, "monthly_usd": p.monthly_base_usd})
            total += p.monthly_base_usd
        return {"tenant_id": tenant_id, "line_items": line_items, "total_monthly_usd": round(total, 2)}

class ProductManager:
    def __init__(self, registry: ProductRegistry, auth: SharedAuthenticationManager, access: ProductAccessManager, usage: ProductUsageTracker):
        self.registry = registry
        self.auth = auth
        self.access = access
        self.usage = usage

    def execute(self, token: str, product_id: str, action_payload: str) -> str:
        ctx = self.auth.authenticate(token)
        tid = ctx["tenant_id"]
        quota = self.access.check_access(tid, product_id)
        used = self.usage.get_used(tid, product_id)
        if used >= quota:
            raise RuntimeError(f"ProductQuotaExceeded: '{product_id}' used {used}/{quota} for tenant '{tid}'.")
        self.usage.record(tid, product_id, 1)
        return f"[{product_id}] Executed for {ctx['email']} (tenant={tid}, usage={used+1}/{quota}): {action_payload[:45]}"

# Setup 7 Platform Products
reg = ProductRegistry()
for prod in [
    PlatformProduct("doc_analyzer", "AI Document Analyzer", "Documents", 29.0, 500),
    PlatformProduct("resume_analyzer", "AI Resume Analyzer", "HR", 19.0, 300),
    PlatformProduct("ds_assistant", "AI Data Science Assistant", "Analytics", 49.0, 200),
    PlatformProduct("research_asst", "AI Research Assistant", "Research", 29.0, 400),
    PlatformProduct("content_gen", "AI Content Generator", "Marketing", 25.0, 1000),
    PlatformProduct("coding_asst", "AI Coding Assistant", "Engineering", 39.0, 2000),
    PlatformProduct("biz_auto", "AI Business Automation Tool", "Automation", 59.0, 1500),
]:
    reg.register(prod)

catalog = ProductCatalog(reg)
shared_auth = SharedAuthenticationManager()
access_mgr = ProductAccessManager(reg)
prod_usage = ProductUsageTracker()
shared_bill = SharedBillingManager(reg, access_mgr)
prod_mgr = ProductManager(reg, shared_auth, access_mgr, prod_usage)

print("Discovered Platform Catalog (7 Products):")
print(catalog.discover()[["product_id", "name", "category", "monthly_base_usd", "default_quota"]].to_string(index=False))

shared_auth.register_user("lead@horizon.test", "ten_horizon", "Tenant Admin")
tok = shared_auth.issue_token("lead@horizon.test")
access_mgr.activate_product("ten_horizon", "doc_analyzer", custom_quota=2)
access_mgr.activate_product("ten_horizon", "coding_asst")

print("\nShared Identity Cross-Product Execution:")
print(" ", prod_mgr.execute(tok, "doc_analyzer", "Extract indemnity clauses from NDA.txt"))
print(" ", prod_mgr.execute(tok, "coding_asst", "Refactor SQLite repository with type hints"))

try:
    prod_mgr.execute(tok, "ds_assistant", "Run churn AutoML")
except PermissionError as e:
    print("  Unactivated Product Check ->", e)

print("\nCross-Product Usage Aggregation:")
print(prod_usage.cross_product_report("ten_horizon").to_string(index=False))
print("Consolidated Monthly Bill:", shared_bill.generate_consolidated_bill("ten_horizon"))
'''))

    # Chapter 5 Markdown
    cells.append(('markdown', r"""---
## Chapter 5: Designing an AI Product Marketplace

### 5.1 Two-Sided Marketplace Mechanics & Governance
An **AI Product Marketplace** connects third-party AI builders (**Developers / Publishers**) with commercial **Marketplace Users**:
- **Catalog & Discovery**: Categories, keyword search, verified publisher badges, transparent pricing plans, and star ratings/reviews.
- **Commerce & Commission Ledger**: When a buyer purchases or subscribes to a listing, the platform calculates the **Marketplace Commission** (e.g., 20%) and credits **Developer Earnings** (80%) inside an auditable transaction ledger (`MarketplaceTransactions`, `CommissionRecords`, `DeveloperEarnings`).
- **Governance, QA & Refunds**: Automated malware/prompt-safety scanning before listing approval, moderated reviews (verified buyers only), and refund reversals that claw back unpaid developer balances cleanly.
"""))

    # Chapter 5 Code Cell: Full 12-Table SQLite AI Marketplace
    cells.append(('code', r'''"""
Chapter 5 Implementation: SQLite 12-Table AI Product Marketplace
Implements MarketplaceManager, ListingManager, ProductSearchEngine, ReviewManager,
PurchaseManager, and CommissionCalculator with simulated transactions only.
"""
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import pandas as pd

MARKETPLACE_SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS MarketplaceUsers (user_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS Developers (dev_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, studio_name TEXT NOT NULL, verified INTEGER NOT NULL DEFAULT 1, FOREIGN KEY (user_id) REFERENCES MarketplaceUsers(user_id));
CREATE TABLE IF NOT EXISTS Categories (category_id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS Products (product_id TEXT PRIMARY KEY, dev_id TEXT NOT NULL, category_id TEXT NOT NULL, title TEXT NOT NULL, description TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'approved', FOREIGN KEY (dev_id) REFERENCES Developers(dev_id), FOREIGN KEY (category_id) REFERENCES Categories(category_id));
CREATE TABLE IF NOT EXISTS Listings (listing_id TEXT PRIMARY KEY, product_id TEXT UNIQUE NOT NULL, tagline TEXT NOT NULL, is_published INTEGER NOT NULL DEFAULT 1, FOREIGN KEY (product_id) REFERENCES Products(product_id));
CREATE TABLE IF NOT EXISTS PricingPlans (plan_id TEXT PRIMARY KEY, listing_id TEXT NOT NULL, billing_type TEXT NOT NULL, price_usd REAL NOT NULL, FOREIGN KEY (listing_id) REFERENCES Listings(listing_id));
CREATE TABLE IF NOT EXISTS Purchases (purchase_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, listing_id TEXT NOT NULL, plan_id TEXT NOT NULL, amount_usd REAL NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS Subscriptions (sub_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, listing_id TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS Reviews (review_id TEXT PRIMARY KEY, listing_id TEXT NOT NULL, user_id TEXT NOT NULL, rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5), comment TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS MarketplaceTransactions (tx_id TEXT PRIMARY KEY, purchase_id TEXT NOT NULL, gross_usd REAL NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS CommissionRecords (comm_id TEXT PRIMARY KEY, tx_id TEXT NOT NULL, rate REAL NOT NULL, platform_fee_usd REAL NOT NULL);
CREATE TABLE IF NOT EXISTS DeveloperEarnings (earning_id TEXT PRIMARY KEY, dev_id TEXT NOT NULL, tx_id TEXT NOT NULL, net_payout_usd REAL NOT NULL, payout_status TEXT NOT NULL DEFAULT 'pending');
"""

class CommissionCalculator:
    def __init__(self, default_rate: float = 0.20):
        self.default_rate = default_rate

    def split(self, gross_usd: float, rate: Optional[float] = None) -> Dict[str, float]:
        r = self.default_rate if rate is None else rate
        fee = round(gross_usd * r, 2)
        net = round(gross_usd - fee, 2)
        return {"rate": r, "platform_fee_usd": fee, "developer_net_usd": net}

class MarketplaceManager:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(MARKETPLACE_SCHEMA)
        self.conn.commit()

    def register_user(self, name: str, email: str) -> str:
        uid = f"musr_{uuid.uuid4().hex[:6]}"
        self.conn.execute("INSERT INTO MarketplaceUsers VALUES (?, ?, ?)", (uid, name, email.lower()))
        self.conn.commit()
        return uid

    def register_developer(self, user_id: str, studio_name: str) -> str:
        did = f"dev_{uuid.uuid4().hex[:6]}"
        self.conn.execute("INSERT INTO Developers VALUES (?, ?, ?, 1)", (did, user_id, studio_name))
        self.conn.commit()
        return did

    def ensure_category(self, name: str) -> str:
        row = self.conn.execute("SELECT category_id FROM Categories WHERE name = ?", (name,)).fetchone()
        if row:
            return row["category_id"]
        cid = f"cat_{uuid.uuid4().hex[:6]}"
        self.conn.execute("INSERT INTO Categories VALUES (?, ?)", (cid, name))
        self.conn.commit()
        return cid

class ListingManager:
    def __init__(self, conn: sqlite3.Connection, mkt: MarketplaceManager):
        self.conn = conn
        self.mkt = mkt

    def publish_product(self, dev_id: str, category_name: str, title: str, description: str, tagline: str, billing_type: str, price_usd: float) -> Dict[str, str]:
        cid = self.mkt.ensure_category(category_name)
        pid = f"mprod_{uuid.uuid4().hex[:6]}"
        lid = f"list_{uuid.uuid4().hex[:6]}"
        plid = f"mplan_{uuid.uuid4().hex[:6]}"
        with self.conn:
            self.conn.execute("INSERT INTO Products VALUES (?, ?, ?, ?, ?, 'approved')", (pid, dev_id, cid, title, description))
            self.conn.execute("INSERT INTO Listings VALUES (?, ?, ?, 1)", (lid, pid, tagline))
            self.conn.execute("INSERT INTO PricingPlans VALUES (?, ?, ?, ?)", (plid, lid, billing_type, round(price_usd, 2)))
        return {"product_id": pid, "listing_id": lid, "plan_id": plid}

class ProductSearchEngine:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def search(self, query: str = "", category: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = """
        SELECT l.listing_id, p.title, c.name AS category, l.tagline, pp.plan_id, pp.billing_type, pp.price_usd, d.studio_name, d.dev_id
        FROM Listings l
        JOIN Products p ON l.product_id = p.product_id
        JOIN Categories c ON p.category_id = c.category_id
        JOIN Developers d ON p.dev_id = d.dev_id
        JOIN PricingPlans pp ON pp.listing_id = l.listing_id
        WHERE l.is_published = 1 AND p.status = 'approved'
          AND (LOWER(p.title) LIKE ? OR LOWER(p.description) LIKE ? OR LOWER(l.tagline) LIKE ?)
        """
        params: List[Any] = [f"%{query.lower()}%", f"%{query.lower()}%", f"%{query.lower()}%"]
        if category:
            sql += " AND LOWER(c.name) = ?"
            params.append(category.lower())
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

class PurchaseManager:
    def __init__(self, conn: sqlite3.Connection, calc: CommissionCalculator):
        self.conn = conn
        self.calc = calc

    def simulate_purchase(self, buyer_user_id: str, listing_id: str, plan_id: str) -> Dict[str, Any]:
        row = self.conn.execute(
            """SELECT pp.price_usd, pp.billing_type, p.dev_id
               FROM PricingPlans pp JOIN Listings l ON pp.listing_id = l.listing_id JOIN Products p ON l.product_id = p.product_id
               WHERE pp.plan_id = ? AND l.listing_id = ?""",
            (plan_id, listing_id)
        ).fetchone()
        if not row:
            raise ValueError("Invalid listing or plan.")
        gross = float(row["price_usd"])
        split = self.calc.split(gross)
        now = datetime.now(timezone.utc).isoformat()
        pur_id = f"pur_{uuid.uuid4().hex[:6]}"
        tx_id = f"mtx_{uuid.uuid4().hex[:6]}"

        with self.conn:
            self.conn.execute("INSERT INTO Purchases VALUES (?, ?, ?, ?, ?, 'completed', ?)", (pur_id, buyer_user_id, listing_id, plan_id, gross, now))
            if row["billing_type"] == "subscription":
                self.conn.execute("INSERT INTO Subscriptions VALUES (?, ?, ?, 'active', ?)", (f"msub_{uuid.uuid4().hex[:6]}", buyer_user_id, listing_id, now))
            self.conn.execute("INSERT INTO MarketplaceTransactions VALUES (?, ?, ?, 'settled', ?)", (tx_id, pur_id, gross, now))
            self.conn.execute("INSERT INTO CommissionRecords VALUES (?, ?, ?, ?)", (f"comm_{uuid.uuid4().hex[:6]}", tx_id, split["rate"], split["platform_fee_usd"]))
            self.conn.execute("INSERT INTO DeveloperEarnings VALUES (?, ?, ?, ?, 'payable')", (f"earn_{uuid.uuid4().hex[:6]}", row["dev_id"], tx_id, split["developer_net_usd"]))
        return {"purchase_id": pur_id, "tx_id": tx_id, "gross_usd": gross, **split}

    def developer_earnings_report(self, dev_id: str) -> pd.DataFrame:
        rows = self.conn.execute("SELECT * FROM DeveloperEarnings WHERE dev_id = ?", (dev_id,)).fetchall()
        return pd.DataFrame([dict(r) for r in rows])

class ReviewManager:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def submit_review(self, user_id: str, listing_id: str, rating: int, comment: str):
        bought = self.conn.execute("SELECT 1 FROM Purchases WHERE user_id = ? AND listing_id = ? AND status = 'completed'", (user_id, listing_id)).fetchone()
        if not bought:
            raise PermissionError("Only verified buyers can submit a review.")
        self.conn.execute(
            "INSERT INTO Reviews VALUES (?, ?, ?, ?, ?, ?)",
            (f"rev_{uuid.uuid4().hex[:6]}", listing_id, user_id, rating, comment, datetime.now(timezone.utc).isoformat())
        )
        self.conn.commit()

# Execute 7-Step Marketplace Demo
mkt_conn = sqlite3.connect(":memory:")
mkt_mgr = MarketplaceManager(mkt_conn)
list_mgr = ListingManager(mkt_conn, mkt_mgr)
search_eng = ProductSearchEngine(mkt_conn)
comm_calc = CommissionCalculator(default_rate=0.20)
pur_mgr = PurchaseManager(mkt_conn, comm_calc)
rev_mgr = ReviewManager(mkt_conn)

# 1. Developer Registration
u_dev = mkt_mgr.register_user("Tariq Developer", "tariq@devstudio.test")
dev1 = mkt_mgr.register_developer(u_dev, "Lahore AI Studio")

# 2. Product Listing
l1 = list_mgr.publish_product(dev1, "Legal AI", "ClauseGuard Pro", "Automated NDA & SLA risk scanner.", "Spot contract risks in 10s", "subscription", 49.00)
l2 = list_mgr.publish_product(dev1, "Data AI", "SQLCopilot Lite", "Natural language to SQLite/Postgres queries.", "Ask your DB in plain English", "one_time", 79.00)

# 3. Search & Discovery
hits = search_eng.search(query="contract")
print("Marketplace Search Hits ('contract'):", hits)

# 4. Simulated Purchase
u_buyer = mkt_mgr.register_user("Nadia Buyer", "nadia@enterprise.test")
p_res1 = pur_mgr.simulate_purchase(u_buyer, l1["listing_id"], l1["plan_id"])
p_res2 = pur_mgr.simulate_purchase(u_buyer, l2["listing_id"], l2["plan_id"])
print("\nSimulated Purchases + Commission Split (20%):")
print("  Purchase 1:", p_res1)
print("  Purchase 2:", p_res2)

# 5. Verified Review Submission
rev_mgr.submit_review(u_buyer, l1["listing_id"], 5, "Caught 3 hidden auto-renewal clauses immediately!")

# 6 & 7. Developer Earnings Report
earn_df = pur_mgr.developer_earnings_report(dev1)
print(f"\nDeveloper Earnings Report for {dev1} (Total Net Payable: ${earn_df['net_payout_usd'].sum():.2f}):")
print(earn_df.to_string(index=False))
'''))

    # Chapter 6 Markdown
    cells.append(('markdown', r"""---
## Chapter 6: Developer Ecosystem and Third-Party Integrations

### 6.1 Developer Portal Security & Lifecycle
Opening your AI platform to third-party builders requires strict credential hygiene:
- **Show-Once Secret Generation**: When a developer creates an API key, display `sk_sim_<random>` **exactly once** in the creation response, and persist **only its cryptographic SHA-256 hash + short prefix** (`sk_sim_a1b2`) in the database.
- **Least-Privilege Scopes**: Bind each key or OAuth app strictly to requested scopes (e.g., `text:analyze`, `docs:summarize`)—never grant wildcard admin access by default.
- **Key Rotation & Revocation**: Support dual active keys during zero-downtime rotation windows, and immediate single-click revocation (`is_revoked = 1`) when an app is compromised or suspended.
- **Sandbox vs. Production Environments**: Give developers a rate-limited sandbox key (`sk_test_...`) using mock/free quota before approving production access.
"""))

    # Chapter 6 Code Cell: Simulated Developer Portal
    cells.append(('code', r'''"""
Chapter 6 Implementation: Simulated Developer Portal & API Credential Security
Implements DeveloperManager, ApplicationRegistry, APIKeyManager (hashed storage + show-once),
ScopeManager, WebhookManager, and DeveloperUsageTracker.
"""
import hashlib
import hmac
import secrets
import uuid
from typing import Dict, Any, List, Set

class DeveloperManager:
    def __init__(self):
        self.developers: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, email: str) -> str:
        did = f"dev_{uuid.uuid4().hex[:6]}"
        self.developers[did] = {"dev_id": did, "name": name, "email": email.lower(), "verified": True}
        return did

class ApplicationRegistry:
    def __init__(self):
        self.apps: Dict[str, Dict[str, Any]] = {}

    def create_app(self, dev_id: str, app_name: str, env: str = "sandbox") -> str:
        app_id = f"app_{uuid.uuid4().hex[:6]}"
        self.apps[app_id] = {"app_id": app_id, "dev_id": dev_id, "app_name": app_name, "env": env, "status": "approved"}
        return app_id

    def revoke_app(self, app_id: str):
        self.apps[app_id]["status"] = "revoked"

class ScopeManager:
    VALID_SCOPES: Set[str] = {"text:analyze", "docs:summarize", "data:profile", "research:query"}

    def __init__(self):
        self.key_scopes: Dict[str, Set[str]] = {}

    def assign_scopes(self, key_id: str, scopes: List[str]):
        for s in scopes:
            if s not in self.VALID_SCOPES:
                raise ValueError(f"Unknown scope: {s}")
        self.key_scopes[key_id] = set(scopes)

    def has_scope(self, key_id: str, required_scope: str) -> bool:
        return required_scope in self.key_scopes.get(key_id, set())

class APIKeyManager:
    """Stores ONLY SHA-256 hashes in DB; displays simulated raw key once upon creation."""
    def __init__(self, app_reg: ApplicationRegistry, scope_mgr: ScopeManager):
        self.app_reg = app_reg
        self.scope_mgr = scope_mgr
        self.stored_keys: Dict[str, Dict[str, Any]] = {}  # key_hash -> metadata

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def generate_key(self, app_id: str, scopes: List[str]) -> Dict[str, str]:
        if self.app_reg.apps[app_id]["status"] != "approved":
            raise PermissionError("Cannot issue key for non-approved application.")
        raw_sim_key = f"sk_sim_{secrets.token_hex(16)}"
        key_id = f"key_{uuid.uuid4().hex[:6]}"
        key_hash = self._hash_key(raw_sim_key)
        self.stored_keys[key_hash] = {
            "key_id": key_id,
            "app_id": app_id,
            "prefix": raw_sim_key[:12],
            "key_hash": key_hash,
            "revoked": False,
        }
        self.scope_mgr.assign_scopes(key_id, scopes)
        # Raw key returned ONCE here and never stored in plaintext!
        return {"key_id": key_id, "prefix": raw_sim_key[:12], "one_time_simulated_secret": raw_sim_key}

    def authenticate_and_authorize(self, raw_key: str, required_scope: str) -> Dict[str, Any]:
        h = self._hash_key(raw_key)
        rec = self.stored_keys.get(h)
        if not rec or rec["revoked"]:
            raise PermissionError("API key invalid or revoked.")
        if self.app_reg.apps[rec["app_id"]]["status"] != "approved":
            raise PermissionError("Parent application has been revoked.")
        if not self.scope_mgr.has_scope(rec["key_id"], required_scope):
            raise PermissionError(f"Insufficient scope: '{required_scope}' required.")
        return rec

class WebhookManager:
    def __init__(self):
        self.endpoints: Dict[str, str] = {}

    def register_webhook(self, app_id: str, url: str):
        if not url.startswith("https://"):
            raise ValueError("Webhook URL must use HTTPS.")
        self.endpoints[app_id] = url

class DeveloperUsageTracker:
    def __init__(self):
        self.calls: Dict[str, int] = {}

    def record(self, app_id: str):
        self.calls[app_id] = self.calls.get(app_id, 0) + 1

# Execute Developer Portal Demo
dev_mgr = DeveloperManager()
app_reg = ApplicationRegistry()
scope_mgr = ScopeManager()
key_mgr = APIKeyManager(app_reg, scope_mgr)
wh_mgr = WebhookManager()
dev_usage = DeveloperUsageTracker()

d_id = dev_mgr.register("Sana Builder", "sana@indieai.test")
a_id = app_reg.create_app(d_id, "InvoiceSummarizerIntegration", env="sandbox")
wh_mgr.register_webhook(a_id, "https://api.indieai.test/webhooks/ai-events")
issued = key_mgr.generate_key(a_id, ["text:analyze", "docs:summarize"])

print("Developer App Registered:", a_id, "| Key Prefix:", issued["prefix"])
print("Stored DB record contains hash only (no plaintext secret):", list(key_mgr.stored_keys.values())[0]["key_hash"][:20] + "...")

# Authorized call
auth_rec = key_mgr.authenticate_and_authorize(issued["one_time_simulated_secret"], "docs:summarize")
dev_usage.record(auth_rec["app_id"])
print("Authorized Scope Check ('docs:summarize'): PASS | Recorded Calls:", dev_usage.calls[a_id])

# Unauthorized scope call
try:
    key_mgr.authenticate_and_authorize(issued["one_time_simulated_secret"], "data:profile")
except PermissionError as err:
    print("Out-of-Scope Check ('data:profile'): BLOCKED ->", err)

# Revoke application -> existing key immediately fails
app_reg.revoke_app(a_id)
try:
    key_mgr.authenticate_and_authorize(issued["one_time_simulated_secret"], "docs:summarize")
except PermissionError as err:
    print("Post-Revocation Auth Check: BLOCKED ->", err)
'''))

    return cells
