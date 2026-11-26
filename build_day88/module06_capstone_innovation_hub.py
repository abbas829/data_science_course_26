"""
build_day88/module06_capstone_innovation_hub.py
Part 7: Complete AI Platform Capstone
Chapter 21: Build a Multi-Product AI Marketplace and Enterprise Platform
("AI Innovation Hub — Multi-Product AI Marketplace and Developer Platform")
"""

def get_cells():
    cells = []

    # Chapter 21 Markdown Intro
    cells.append(('markdown', r"""---
# PART 7 — COMPLETE AI PLATFORM CAPSTONE

## Chapter 21: AI Innovation Hub — Multi-Product AI Marketplace and Enterprise Platform

### 21.1 Platform Overview
The **AI Innovation Hub** unifies six ecosystem layers onto one SQLite + Python architectural backbone:
- **A. Consumer AI Suite**: `AI Document Assistant`, `AI Research Assistant`, `AI Data Science Assistant`, and `AI Writing Assistant`.
- **B. Developer Platform**: Developer onboarding, application registration, show-once hashed API keys, least-privilege scopes, gateway rate limits, and API pricing.
- **C. Two-Sided AI Marketplace**: Third-party listings, search, verified purchases, reviews, 20% marketplace commissions, and developer earnings.
- **D. White-Label & Partner Platform**: Branded portals, custom themes, verified domains, partner licenses, and revenue sharing.
- **E. Enterprise Platform**: Organization -> Department -> Team hierarchy, RBAC+ABAC permissions, private department TF-IDF RAG, model governance, and audit logs.
- **F. Shared Infrastructure**: `DatabaseManager`, `EventBus`, `AIModelRegistry`, `GovernancePolicyManager`, `BillingManager`, `AnalyticsManager`, and `AuditLogger`.

> [!CAUTION]
> **Educational Prototype Disclosure**: **AI Innovation Hub** is an offline educational software prototype using SQLite, mock LLM execution, simulated developer keys, and simulated payment transactions. It is **not** an audited commercial payment, identity, or compliance platform.
"""))

    # Chapter 21 Code Cell 1: All 27 Required Reusable Classes
    cells.append(('code', r'''"""
Chapter 21 Capstone (Part A): AI Innovation Hub — All 27 Required Platform Classes
Includes full type hints, docstrings, input validation, SQLite persistence, and exception handling.
"""
from __future__ import annotations
import sqlite3
import hashlib
import secrets
import uuid
import io
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Set, Callable
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

class HubError(Exception):
    """Base exception for AI Innovation Hub."""

class HubSecurityError(PermissionError):
    """Raised on authentication, scope, tenant, or department boundary violations."""

class HubRateLimitError(RuntimeError):
    """Raised when API rate limits are exceeded."""

class DatabaseManager:
    """Central SQLite persistence manager for AI Innovation Hub."""
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS hub_customers (customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_tenants (tenant_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, name TEXT NOT NULL, plan TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_tenant_products (tenant_id TEXT NOT NULL, product_id TEXT NOT NULL, PRIMARY KEY (tenant_id, product_id));
        CREATE TABLE IF NOT EXISTS hub_developers (dev_id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_apps (app_id TEXT PRIMARY KEY, dev_id TEXT NOT NULL, name TEXT NOT NULL, status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_api_keys (key_hash TEXT PRIMARY KEY, key_id TEXT NOT NULL, app_id TEXT NOT NULL, scopes_csv TEXT NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS hub_api_usage (idem_key TEXT PRIMARY KEY, app_id TEXT NOT NULL, endpoint TEXT NOT NULL, tokens INTEGER NOT NULL, charge_usd REAL NOT NULL, cogs_usd REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_mkt_listings (listing_id TEXT PRIMARY KEY, dev_id TEXT NOT NULL, title TEXT NOT NULL, category TEXT NOT NULL, price_usd REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_mkt_purchases (purchase_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, listing_id TEXT NOT NULL, gross_usd REAL NOT NULL, commission_usd REAL NOT NULL, dev_net_usd REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_mkt_reviews (review_id TEXT PRIMARY KEY, listing_id TEXT NOT NULL, customer_id TEXT NOT NULL, rating INTEGER NOT NULL, comment TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS hub_audit_logs (log_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, detail TEXT NOT NULL, ts TEXT NOT NULL);
        """)
        self.conn.commit()

class AuditLogger:
    """Append-only audit trail across tenant, developer, marketplace, and enterprise actions."""
    def __init__(self, db: DatabaseManager):
        self.db = db

    def log(self, scope_id: str, actor: str, action: str, detail: str) -> None:
        self.db.conn.execute(
            "INSERT INTO hub_audit_logs VALUES (?, ?, ?, ?, ?, ?)",
            (f"alog_{uuid.uuid4().hex[:8]}", scope_id, actor, action, detail, datetime.now(timezone.utc).isoformat())
        )
        self.db.conn.commit()

    def get_logs(self, scope_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if scope_id:
            rows = self.db.conn.execute("SELECT * FROM hub_audit_logs WHERE scope_id = ?", (scope_id,)).fetchall()
        else:
            rows = self.db.conn.execute("SELECT * FROM hub_audit_logs").fetchall()
        return [dict(r) for r in rows]

class EventBus:
    """Local asynchronous-style event dispatcher with dead-letter capture."""
    def __init__(self):
        self.handlers: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}
        self.events_published: List[Dict[str, Any]] = []
        self.dead_letters: List[Dict[str, Any]] = []

    def subscribe(self, event_type: str, fn: Callable[[Dict[str, Any]], None]) -> None:
        self.handlers.setdefault(event_type, []).append(fn)

    def publish(self, event_type: str, payload: Dict[str, Any]) -> str:
        evt = {"event_id": f"evt_{uuid.uuid4().hex[:8]}", "type": event_type, "payload": payload}
        self.events_published.append(evt)
        for fn in self.handlers.get(event_type, []):
            try:
                fn(evt)
            except Exception as exc:
                self.dead_letters.append({"event": evt, "error": str(exc)})
        return evt["event_id"]

class ProductRegistry:
    """Registry of first-party AI suite products."""
    def __init__(self):
        self.products: Dict[str, Dict[str, Any]] = {}

    def register(self, product_id: str, name: str, base_price_usd: float) -> None:
        self.products[product_id] = {"product_id": product_id, "name": name, "base_price_usd": base_price_usd}

class ProductCatalog:
    """Catalog lookup for platform products."""
    def __init__(self, registry: ProductRegistry):
        self.registry = registry

    def list_products(self) -> List[Dict[str, Any]]:
        return list(self.registry.products.values())

class ProductManager:
    """Activates and runs consumer AI tools (Document, Research, DataScience, Writing) per tenant."""
    def __init__(self, db: DatabaseManager, registry: ProductRegistry, audit: AuditLogger):
        self.db = db
        self.registry = registry
        self.audit = audit

    def activate_for_tenant(self, tenant_id: str, product_id: str) -> None:
        if product_id not in self.registry.products:
            raise ValueError(f"Unknown product: {product_id}")
        self.db.conn.execute("INSERT OR IGNORE INTO hub_tenant_products VALUES (?, ?)", (tenant_id, product_id))
        self.db.conn.commit()
        self.audit.log(tenant_id, "system", "product.activated", product_id)

    def run_consumer_tool(self, tenant_id: str, product_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        ok = self.db.conn.execute("SELECT 1 FROM hub_tenant_products WHERE tenant_id=? AND product_id=?", (tenant_id, product_id)).fetchone()
        if not ok:
            raise HubSecurityError(f"Tenant '{tenant_id}' has not activated product '{product_id}'.")
        if product_id == "ai_doc_assistant":
            return {"tool": product_id, "output": f"[Mock-DocAI] Summarized: {str(payload.get('text',''))[:80]}"}
        if product_id == "ai_research_assistant":
            return {"tool": product_id, "output": f"[Mock-ResearchAI] Brief for '{payload.get('topic','')}'"}
        if product_id == "ai_writing_assistant":
            return {"tool": product_id, "output": f"[Mock-WritingAI] Drafted copy for '{payload.get('brief','')}'"}
        if product_id == "ai_ds_assistant":
            df = pd.read_csv(io.StringIO(payload["csv_text"]))
            X = df.drop(columns=[payload["target"]]).select_dtypes(include=[np.number]).fillna(0)
            y = df[payload["target"]]
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
            pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=200, random_state=42))])
            pipe.fit(X_tr, y_tr)
            acc = round(float(accuracy_score(y_te, pipe.predict(X_te))), 4)
            return {"tool": product_id, "output": f"[DS-Pipeline] Holdout Accuracy={acc}"}
        raise ValueError(f"Unsupported tool: {product_id}")

class DeveloperManager:
    """Manages third-party developer onboarding."""
    def __init__(self, db: DatabaseManager, audit: AuditLogger):
        self.db = db
        self.audit = audit

    def register_developer(self, name: str, email: str) -> str:
        did = f"dev_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute("INSERT INTO hub_developers VALUES (?, ?, ?)", (did, name.strip(), email.strip().lower()))
        self.db.conn.commit()
        self.audit.log(did, did, "developer.registered", email)
        return did

class ApplicationRegistry:
    """Registers third-party developer applications."""
    def __init__(self, db: DatabaseManager):
        self.db = db

    def register_app(self, dev_id: str, app_name: str) -> str:
        aid = f"app_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute("INSERT INTO hub_apps VALUES (?, ?, ?, 'approved')", (aid, dev_id, app_name.strip()))
        self.db.conn.commit()
        return aid

class APIKeyManager:
    """Issues show-once simulated API keys and validates SHA-256 hashes + scopes."""
    def __init__(self, db: DatabaseManager):
        self.db = db

    @staticmethod
    def _hash(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def create_key(self, app_id: str, scopes: List[str]) -> Dict[str, str]:
        raw = f"hub_sim_{secrets.token_hex(12)}"
        kid = f"key_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute("INSERT INTO hub_api_keys VALUES (?, ?, ?, ?, 0)", (self._hash(raw), kid, app_id, ",".join(scopes)))
        self.db.conn.commit()
        return {"key_id": kid, "one_time_key": raw, "scopes": scopes}

    def assign_scopes(self, key_id: str, scopes: List[str]) -> None:
        self.db.conn.execute("UPDATE hub_api_keys SET scopes_csv = ? WHERE key_id = ?", (",".join(scopes), key_id))
        self.db.conn.commit()

    def verify(self, raw_key: str, required_scope: str) -> Dict[str, Any]:
        row = self.db.conn.execute("SELECT * FROM hub_api_keys WHERE key_hash = ?", (self._hash(raw_key),)).fetchone()
        if not row or row["revoked"]:
            raise HubSecurityError("Invalid or revoked API key.")
        scopes = set(row["scopes_csv"].split(",")) if row["scopes_csv"] else set()
        if required_scope not in scopes:
            raise HubSecurityError(f"Scope '{required_scope}' not granted to key {row['key_id']}.")
        return dict(row)

class PricingEngine:
    """Calculates API call charges and platform AI COGS."""
    RATES = {
        "/v1/text/analyze": {"base": 0.005, "per_1k_tok": 0.002, "cogs_pct": 0.25},
        "/v1/docs/summarize": {"base": 0.015, "per_1k_tok": 0.004, "cogs_pct": 0.30},
    }

    def price(self, endpoint: str, tokens: int) -> Dict[str, float]:
        r = self.RATES[endpoint]
        charge = round(r["base"] + (tokens / 1000.0) * r["per_1k_tok"], 6)
        cogs = round(charge * r["cogs_pct"], 6)
        return {"charge_usd": charge, "cogs_usd": cogs}

class APIUsageMeter:
    """Idempotent transaction-safe API usage metering."""
    def __init__(self, db: DatabaseManager):
        self.db = db

    def record(self, idempotency_key: str, app_id: str, endpoint: str, tokens: int, charge_usd: float, cogs_usd: float) -> bool:
        exists = self.db.conn.execute("SELECT 1 FROM hub_api_usage WHERE idem_key = ?", (idempotency_key,)).fetchone()
        if exists:
            return False  # Duplicate prevented!
        self.db.conn.execute(
            "INSERT INTO hub_api_usage VALUES (?, ?, ?, ?, ?, ?)",
            (idempotency_key, app_id, endpoint, tokens, charge_usd, cogs_usd)
        )
        self.db.conn.commit()
        return True

class APIGateway:
    """Gateway enforcing API auth, scopes, rate limits, pricing, and idempotent metering."""
    def __init__(self, keys: APIKeyManager, pricing: PricingEngine, meter: APIUsageMeter, bus: EventBus, rate_limit: int = 5):
        self.keys = keys
        self.pricing = pricing
        self.meter = meter
        self.bus = bus
        self.rate_limit = rate_limit
        self.rate_counts: Dict[str, int] = {}

    def call(self, raw_key: str, endpoint: str, payload: Dict[str, Any], idempotency_key: str) -> Dict[str, Any]:
        scope_map = {"/v1/text/analyze": "text:analyze", "/v1/docs/summarize": "docs:summarize"}
        if endpoint not in scope_map:
            raise KeyError(f"Unknown API endpoint: {endpoint}")
        key_rec = self.keys.verify(raw_key, scope_map[endpoint])
        app_id = key_rec["app_id"]

        cnt = self.rate_counts.get(app_id, 0) + 1
        if cnt > self.rate_limit:
            raise HubRateLimitError(f"Rate limit ({self.rate_limit}) exceeded for app {app_id}.")
        self.rate_counts[app_id] = cnt

        tokens = max(50, len(str(payload.get("text", "")).split()) * 3)
        p = self.pricing.price(endpoint, tokens)
        recorded = self.meter.record(idempotency_key, app_id, endpoint, tokens, p["charge_usd"], p["cogs_usd"])
        self.bus.publish("APIRequestCompleted", {"app_id": app_id, "endpoint": endpoint, "charge_usd": p["charge_usd"], "billed": recorded})
        return {"status": 200, "endpoint": endpoint, "tokens": tokens, "charge_usd": p["charge_usd"], "new_charge_recorded": recorded}

class CommissionCalculator:
    """Splits marketplace GMV into platform commission and developer net earnings."""
    def __init__(self, rate: float = 0.20):
        self.rate = rate

    def compute(self, gross_usd: float) -> Dict[str, float]:
        comm = round(gross_usd * self.rate, 2)
        dev_net = round(gross_usd - comm, 2)
        return {"commission_usd": comm, "developer_net_usd": dev_net}

class MarketplaceManager:
    """Handles marketplace listings, search, purchases, and reviews."""
    def __init__(self, db: DatabaseManager, comm_calc: CommissionCalculator, bus: EventBus, audit: AuditLogger):
        self.db = db
        self.comm_calc = comm_calc
        self.bus = bus
        self.audit = audit

    def publish_listing(self, dev_id: str, title: str, category: str, price_usd: float) -> str:
        lid = f"lst_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute("INSERT INTO hub_mkt_listings VALUES (?, ?, ?, ?, ?)", (lid, dev_id, title, category, round(price_usd, 2)))
        self.db.conn.commit()
        self.audit.log(dev_id, dev_id, "marketplace.published", f"{title} (${price_usd})")
        return lid

    def search(self, keyword: str = "") -> List[Dict[str, Any]]:
        rows = self.db.conn.execute("SELECT * FROM hub_mkt_listings WHERE LOWER(title) LIKE ? OR LOWER(category) LIKE ?", (f"%{keyword.lower()}%", f"%{keyword.lower()}%")).fetchall()
        return [dict(r) for r in rows]

    def purchase(self, customer_id: str, listing_id: str) -> Dict[str, Any]:
        row = self.db.conn.execute("SELECT * FROM hub_mkt_listings WHERE listing_id = ?", (listing_id,)).fetchone()
        if not row:
            raise KeyError("Listing not found.")
        gross = float(row["price_usd"])
        split = self.comm_calc.compute(gross)
        pid = f"pur_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute(
            "INSERT INTO hub_mkt_purchases VALUES (?, ?, ?, ?, ?, ?)",
            (pid, customer_id, listing_id, gross, split["commission_usd"], split["developer_net_usd"])
        )
        self.db.conn.commit()
        self.bus.publish("ProductPurchased", {"purchase_id": pid, "dev_id": row["dev_id"], **split})
        return {"purchase_id": pid, "dev_id": row["dev_id"], "gross_usd": gross, **split}

    def add_review(self, customer_id: str, listing_id: str, rating: int, comment: str) -> str:
        rid = f"rev_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute("INSERT INTO hub_mkt_reviews VALUES (?, ?, ?, ?, ?)", (rid, listing_id, customer_id, rating, comment))
        self.db.conn.commit()
        return rid

class BillingManager:
    """Aggregates customer subscription, API, and marketplace billing."""
    def __init__(self, db: DatabaseManager):
        self.db = db

    def total_api_revenue(self) -> float:
        return round(float(self.db.conn.execute("SELECT COALESCE(SUM(charge_usd),0) FROM hub_api_usage").fetchone()[0]), 4)

class BrandManager:
    """Stores white-label brand metadata and theme tokens."""
    def __init__(self):
        self.brands: Dict[str, Dict[str, Any]] = {}

    def set_brand(self, tenant_id: str, brand_name: str, primary_color: str, domain: str) -> None:
        self.brands[tenant_id] = {"brand_name": brand_name, "primary_color": primary_color, "domain": domain.lower()}

class PartnerManager:
    """Tracks white-label partners and partner revenue shares."""
    def __init__(self):
        self.partners: Dict[str, Dict[str, Any]] = {}

    def register_partner(self, name: str, rev_share_pct: float) -> str:
        pid = f"part_{uuid.uuid4().hex[:6]}"
        self.partners[pid] = {"partner_id": pid, "name": name, "rev_share_pct": rev_share_pct}
        return pid

class WhiteLabelManager:
    """Configures isolated white-label branded business tenants."""
    def __init__(self, brand_mgr: BrandManager, partner_mgr: PartnerManager):
        self.brand_mgr = brand_mgr
        self.partner_mgr = partner_mgr
        self.configs: Dict[str, Dict[str, Any]] = {}

    def configure_tenant(self, tenant_id: str, partner_id: str, brand_name: str, color: str, domain: str, enabled_products: List[str]) -> Dict[str, Any]:
        if partner_id not in self.partner_mgr.partners:
            raise KeyError("Unknown partner_id.")
        self.brand_mgr.set_brand(tenant_id, brand_name, color, domain)
        self.configs[tenant_id] = {"tenant_id": tenant_id, "partner_id": partner_id, "enabled_products": set(enabled_products), **self.brand_mgr.brands[tenant_id]}
        return self.configs[tenant_id]

    def get_branding(self, tenant_id: str) -> Dict[str, Any]:
        return self.configs[tenant_id]

class EnterpriseOrganizationManager:
    """Manages top-level enterprise organizations."""
    def __init__(self):
        self.orgs: Dict[str, Dict[str, str]] = {}

    def create_org(self, name: str, residency: str = "eu-central") -> str:
        oid = f"eorg_{uuid.uuid4().hex[:6]}"
        self.orgs[oid] = {"org_id": oid, "name": name, "residency": residency}
        return oid

class DepartmentManager:
    """Manages enterprise departments scoped to an organization."""
    def __init__(self):
        self.depts: Dict[str, Dict[str, str]] = {}

    def create_department(self, org_id: str, name: str) -> str:
        did = f"edept_{uuid.uuid4().hex[:6]}"
        self.depts[did] = {"dept_id": did, "org_id": org_id, "name": name}
        return did

class TeamManager:
    """Manages teams within enterprise departments."""
    def __init__(self):
        self.teams: Dict[str, Dict[str, str]] = {}

    def create_team(self, dept_id: str, name: str) -> str:
        tid = f"eteam_{uuid.uuid4().hex[:6]}"
        self.teams[tid] = {"team_id": tid, "dept_id": dept_id, "name": name}
        return tid

class EnterprisePermissionManager:
    """Enforces org, department, role, and clearance boundaries."""
    @staticmethod
    def assert_dept_access(user: Dict[str, Any], target_org: str, target_dept: str, req_clearance: int = 1) -> None:
        if user["org_id"] != target_org:
            raise HubSecurityError("Cross-enterprise organization access blocked.")
        if user["role"] != "Org Admin" and user["dept_id"] != target_dept:
            raise HubSecurityError(f"Department boundary blocked: user in '{user['dept_id']}' cannot access '{target_dept}'.")
        if user["clearance"] < req_clearance:
            raise HubSecurityError("Insufficient security clearance.")

class EnterpriseRAGService:
    """Private department-isolated TF-IDF RAG service."""
    def __init__(self, audit: AuditLogger):
        self.audit = audit
        self.docs: List[Dict[str, Any]] = []

    def ingest(self, org_id: str, dept_id: str, title: str, content: str, clearance: int = 1) -> None:
        self.docs.append({"org_id": org_id, "dept_id": dept_id, "title": title, "content": content, "clearance": clearance})
        self.audit.log(org_id, "system", "rag.ingested", f"{dept_id}:{title}")

    def query(self, user: Dict[str, Any], target_dept: str, question: str) -> Dict[str, Any]:
        EnterprisePermissionManager.assert_dept_access(user, user["org_id"], target_dept)
        pool = [d for d in self.docs if d["org_id"] == user["org_id"] and d["dept_id"] == target_dept and d["clearance"] <= user["clearance"]]
        if not pool:
            raise HubSecurityError("No authorized documents available for query.")
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform([d["content"] for d in pool] + [question])
        sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
        best = pool[int(np.argmax(sims))]
        self.audit.log(user["org_id"], user["email"], "rag.queried", f"{target_dept}:{best['title']}")
        return {"source": best["title"], "answer": f"[Enterprise-RAG] {best['content']}"}

class AIModelRegistry:
    """Catalogs approved models and risk classifications."""
    def __init__(self):
        self.models: Dict[str, Dict[str, Any]] = {
            "hub-mini-1": {"tier": "mini", "approved": True, "risk": "low"},
            "hub-enterprise-rag": {"tier": "enterprise", "approved": True, "risk": "medium"},
        }

class GovernancePolicyManager:
    """Evaluates enterprise compliance and model usage policies."""
    def __init__(self, model_reg: AIModelRegistry):
        self.model_reg = model_reg

    def assert_model_approved(self, model_id: str) -> None:
        m = self.model_reg.models.get(model_id)
        if not m or not m["approved"]:
            raise HubSecurityError(f"Governance block: model '{model_id}' is not approved.")

class AnalyticsManager:
    """Generates platform-wide KPIs from live SQLite tables."""
    def __init__(self, db: DatabaseManager, bus: EventBus):
        self.db = db
        self.bus = bus

    def platform_report(self) -> Dict[str, Any]:
        customers = self.db.conn.execute("SELECT COUNT(*) FROM hub_customers").fetchone()[0]
        tenants = self.db.conn.execute("SELECT COUNT(*) FROM hub_tenants").fetchone()[0]
        devs = self.db.conn.execute("SELECT COUNT(*) FROM hub_developers").fetchone()[0]
        listings = self.db.conn.execute("SELECT COUNT(*) FROM hub_mkt_listings").fetchone()[0]
        api_row = self.db.conn.execute("SELECT COUNT(*), COALESCE(SUM(charge_usd),0), COALESCE(SUM(cogs_usd),0) FROM hub_api_usage").fetchone()
        mkt_row = self.db.conn.execute("SELECT COUNT(*), COALESCE(SUM(gross_usd),0), COALESCE(SUM(commission_usd),0), COALESCE(SUM(dev_net_usd),0) FROM hub_mkt_purchases").fetchone()
        return {
            "customers": customers,
            "tenants": tenants,
            "developers": devs,
            "marketplace_listings": listings,
            "api_calls": api_row[0],
            "api_revenue_usd": round(float(api_row[1]), 4),
            "api_cogs_usd": round(float(api_row[2]), 4),
            "marketplace_purchases": mkt_row[0],
            "marketplace_gmv_usd": round(float(mkt_row[1]), 2),
            "marketplace_commission_usd": round(float(mkt_row[2]), 2),
            "developer_earnings_usd": round(float(mkt_row[3]), 2),
            "events_processed": len(self.bus.events_published),
        }

class PlatformApplication:
    """Top-level facade wiring all 27 AI Innovation Hub subsystems."""
    def __init__(self):
        self.db = DatabaseManager(":memory:")
        self.audit = AuditLogger(self.db)
        self.bus = EventBus()
        self.product_registry = ProductRegistry()
        for pid, name, price in [
            ("ai_doc_assistant", "AI Document Assistant", 29.0),
            ("ai_research_assistant", "AI Research Assistant", 29.0),
            ("ai_ds_assistant", "AI Data Science Assistant", 49.0),
            ("ai_writing_assistant", "AI Writing Assistant", 19.0),
        ]:
            self.product_registry.register(pid, name, price)
        self.product_catalog = ProductCatalog(self.product_registry)
        self.product_manager = ProductManager(self.db, self.product_registry, self.audit)
        self.dev_manager = DeveloperManager(self.db, self.audit)
        self.app_registry = ApplicationRegistry(self.db)
        self.api_keys = APIKeyManager(self.db)
        self.pricing = PricingEngine()
        self.api_meter = APIUsageMeter(self.db)
        self.api_gateway = APIGateway(self.api_keys, self.pricing, self.api_meter, self.bus)
        self.comm_calc = CommissionCalculator(0.20)
        self.marketplace = MarketplaceManager(self.db, self.comm_calc, self.bus, self.audit)
        self.billing = BillingManager(self.db)
        self.brand_mgr = BrandManager()
        self.partner_mgr = PartnerManager()
        self.whitelabel = WhiteLabelManager(self.brand_mgr, self.partner_mgr)
        self.ent_orgs = EnterpriseOrganizationManager()
        self.ent_depts = DepartmentManager()
        self.ent_teams = TeamManager()
        self.ent_perms = EnterprisePermissionManager()
        self.ent_rag = EnterpriseRAGService(self.audit)
        self.model_reg = AIModelRegistry()
        self.governance = GovernancePolicyManager(self.model_reg)
        self.analytics = AnalyticsManager(self.db, self.bus)
        self.ent_users: Dict[str, Dict[str, Any]] = {}

    def register_customer(self, name: str, email: str) -> str:
        cid = f"cust_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute("INSERT INTO hub_customers VALUES (?, ?, ?)", (cid, name.strip(), email.strip().lower()))
        self.db.conn.commit()
        self.bus.publish("UserRegistered", {"customer_id": cid})
        return cid

    def create_tenant(self, customer_id: str, name: str, plan: str = "pro") -> str:
        tid = f"ten_{uuid.uuid4().hex[:6]}"
        self.db.conn.execute("INSERT INTO hub_tenants VALUES (?, ?, ?, ?)", (tid, customer_id, name.strip(), plan))
        self.db.conn.commit()
        self.audit.log(tid, customer_id, "tenant.created", name)
        return tid

    def add_enterprise_user(self, org_id: str, dept_id: str, email: str, role: str, clearance: int) -> Dict[str, Any]:
        u = {"org_id": org_id, "dept_id": dept_id, "email": email, "role": role, "clearance": clearance}
        self.ent_users[email] = u
        return u

print("AI Innovation Hub Part A loaded: all 27 platform classes defined cleanly.")
'''))

    # Chapter 21 Code Cell 2: Execute 20-Step Capstone Scenario
    cells.append(('code', r'''"""
Chapter 21 Capstone (Part B): Complete 20-Step AI Innovation Hub Execution Scenario
Includes successful workflows and intentional failure/isolation checks.
"""
hub = PlatformApplication()

# 1 & 2. Register Customer & Create Tenant
c1 = hub.register_customer("Zara Malik", "zara@brightops.test")
t1 = hub.create_tenant(c1, "BrightOps Corp", "pro")
print("Step 01-02 | Customer & Tenant:", c1, t1)

# 3. Activate AI Product & Execute Consumer Tool
hub.product_manager.activate_for_tenant(t1, "ai_doc_assistant")
doc_out = hub.product_manager.run_consumer_tool(t1, "ai_doc_assistant", {"text": "Annual SaaS growth report showing 74% margin."})
print("Step 03    | Activated & Ran Product:", doc_out["output"])

# 4, 5, 6, 7. Register Developer, App, Show-Once API Key & Scopes
dev1 = hub.dev_manager.register_developer("Imran Dev", "imran@buildai.test")
app1 = hub.app_registry.register_app(dev1, "SmartTextConnector")
key_info = hub.api_keys.create_key(app1, ["text:analyze"])
hub.api_keys.assign_scopes(key_info["key_id"], ["text:analyze", "docs:summarize"])
print("Step 04-07 | Dev, App, Key & Scopes:", dev1, app1, key_info["key_id"], "scopes=['text:analyze','docs:summarize']")

# 8 & 9. Submit API Request & Meter Usage/Charges (+ test duplicate idempotency)
api_res = hub.api_gateway.call(key_info["one_time_key"], "/v1/text/analyze", {"text": "API monetization platform check"}, "hub_idem_01")
api_dup = hub.api_gateway.call(key_info["one_time_key"], "/v1/text/analyze", {"text": "API monetization platform check"}, "hub_idem_01")
print("Step 08-09 | API Call & Idempotency:", api_res, "| Retry billed?:", api_dup["new_charge_recorded"])

# 10, 11, 12, 13. Publish Marketplace Product, Purchase, Commission & Dev Earnings
lst1 = hub.marketplace.publish_listing(dev1, "Legal Contract Copilot", "Legal", 95.00)
pur1 = hub.marketplace.purchase(c1, lst1)
hub.marketplace.add_review(c1, lst1, 5, "Fast clause extraction!")
print(f"Step 10-13 | Marketplace Purchase: Gross=${pur1['gross_usd']}, Commission=${pur1['commission_usd']}, DevNet=${pur1['developer_net_usd']}")

# 14 & 15. White-Label Partner & Branded Business Tenant
part1 = hub.partner_mgr.register_partner("Apex Resellers", 0.25)
wl_cfg = hub.whitelabel.configure_tenant("ten_wl_apex1", part1, "Apex AI Suite", "#0E6251", "ai.apexclient.test", ["ai_writing_assistant"])
print("Step 14-15 | White-Label Branding:", wl_cfg["brand_name"], "| Theme:", wl_cfg["primary_color"], "| Domain:", wl_cfg["domain"])

# 16, 17, 18, 19. Enterprise Org, Departments, Users, Private RAG & Access Control
e_org = hub.ent_orgs.create_org("EuroBank Holdings", "eu-central")
dept_legal = hub.ent_depts.create_department(e_org, "Legal")
dept_fin = hub.ent_depts.create_department(e_org, "Finance")
team_lit = hub.ent_teams.create_team(dept_legal, "Compliance")
u_legal = hub.add_enterprise_user(e_org, dept_legal, "counsel@eurobank.test", "Dept Manager", clearance=2)
u_fin = hub.add_enterprise_user(e_org, dept_fin, "auditor@eurobank.test", "Analyst", clearance=2)

hub.governance.assert_model_approved("hub-enterprise-rag")
hub.ent_rag.ingest(e_org, dept_legal, "GDPR_Retention_Memo", "Legal retention rule: purge user prompts after 90 days.", clearance=2)
rag_ok = hub.ent_rag.query(u_legal, dept_legal, "What is our prompt retention rule?")
print("Step 16-19 | Enterprise RAG (Authorized):", rag_ok["source"], "->", rag_ok["answer"])

# Failure case: Finance user attempts to query Legal private RAG
try:
    hub.ent_rag.query(u_fin, dept_legal, "GDPR retention")
except HubSecurityError as err:
    print("Step 19b   | Cross-Department RAG Blocked:", err)

# 20. Platform-Wide Analytics Report
rep = hub.analytics.platform_report()
print("Step 20    | Platform-Wide Analytics Report:")
for k, v in rep.items():
    print(f"  {k:28s}: {v}")
'''))

    # Chapter 21 Code Cell 3: Automated 13-Area Capstone Test Suite
    cells.append(('code', r'''"""
Chapter 21 Capstone (Part C): Automated 13-Area Test Suite & Final Business Report
Covers: tenant isolation, product access, API auth, API scopes, rate limiting, duplicate billing,
marketplace commissions, developer rev share, white-label isolation, enterprise dept permissions,
private RAG retrieval, event processing, and audit logging.
"""
import unittest

class TestAIInnovationHubCapstone(unittest.TestCase):
    def setUp(self):
        self.hub = PlatformApplication()
        self.c1 = self.hub.register_customer("Cust One", "c1@test.io")
        self.t1 = self.hub.create_tenant(self.c1, "Tenant One")
        self.t2 = self.hub.create_tenant(self.c1, "Tenant Two")
        self.dev = self.hub.dev_manager.register_developer("Dev", "dev@test.io")
        self.app = self.hub.app_registry.register_app(self.dev, "App1")
        self.key = self.hub.api_keys.create_key(self.app, ["text:analyze"])

    def test_01_tenant_and_product_isolation(self):
        self.hub.product_manager.activate_for_tenant(self.t1, "ai_doc_assistant")
        with self.assertRaises(HubSecurityError):
            self.hub.product_manager.run_consumer_tool(self.t2, "ai_doc_assistant", {"text": "Blocked"})

    def test_02_api_auth_scope_ratelimit_and_duplicate_billing(self):
        with self.assertRaises(HubSecurityError):
            self.hub.api_gateway.call("bad_key", "/v1/text/analyze", {"text": "x"}, "id_bad")
        with self.assertRaises(HubSecurityError):
            self.hub.api_gateway.call(self.key["one_time_key"], "/v1/docs/summarize", {"text": "x"}, "id_scope")
        r1 = self.hub.api_gateway.call(self.key["one_time_key"], "/v1/text/analyze", {"text": "ok"}, "id_dup_1")
        r2 = self.hub.api_gateway.call(self.key["one_time_key"], "/v1/text/analyze", {"text": "ok"}, "id_dup_1")
        self.assertTrue(r1["new_charge_recorded"])
        self.assertFalse(r2["new_charge_recorded"])
        # Exceed rate limit (5)
        for idx in range(3):
            self.hub.api_gateway.call(self.key["one_time_key"], "/v1/text/analyze", {"text": "burst"}, f"id_b_{idx}")
        with self.assertRaises(HubRateLimitError):
            self.hub.api_gateway.call(self.key["one_time_key"], "/v1/text/analyze", {"text": "over"}, "id_over")

    def test_03_marketplace_commission_and_dev_share(self):
        lid = self.hub.marketplace.publish_listing(self.dev, "Tool X", "AI", 100.00)
        pur = self.hub.marketplace.purchase(self.c1, lid)
        self.assertEqual(pur["commission_usd"], 20.00)
        self.assertEqual(pur["developer_net_usd"], 80.00)

    def test_04_whitelabel_isolation(self):
        p = self.hub.partner_mgr.register_partner("P1", 0.2)
        self.hub.whitelabel.configure_tenant("wl_1", p, "Brand 1", "#111111", "b1.test", ["ai_doc_assistant"])
        self.hub.whitelabel.configure_tenant("wl_2", p, "Brand 2", "#222222", "b2.test", ["ai_writing_assistant"])
        self.assertNotEqual(self.hub.whitelabel.get_branding("wl_1")["brand_name"], self.hub.whitelabel.get_branding("wl_2")["brand_name"])

    def test_05_enterprise_dept_rag_events_and_audit(self):
        org = self.hub.ent_orgs.create_org("EntOrg")
        d1 = self.hub.ent_depts.create_department(org, "D1")
        d2 = self.hub.ent_depts.create_department(org, "D2")
        u1 = self.hub.add_enterprise_user(org, d1, "u1@ent.test", "Analyst", 2)
        self.hub.ent_rag.ingest(org, d2, "SecretD2", "Confidential D2 text", clearance=1)
        with self.assertRaises(HubSecurityError):
            self.hub.ent_rag.query(u1, d2, "Secret")
        self.assertGreater(len(self.hub.bus.events_published), 0)
        self.assertGreater(len(self.hub.audit.get_logs()), 0)

hub_suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAIInnovationHubCapstone)
hub_res = unittest.TextTestRunner(verbosity=2).run(hub_suite)
assert hub_res.wasSuccessful()

final_rep = hub.analytics.platform_report()
print("\nFINAL AI INNOVATION HUB PERFORMANCE & BUSINESS REPORT:")
print(f"  Tests Passed          : {hub_res.testsRun}/{hub_res.testsRun}")
print(f"  Total Net Revenue Sim : ${final_rep['api_revenue_usd'] + final_rep['marketplace_commission_usd']:.4f} (API + Commission)")
print(f"  Developer Payouts Sim : ${final_rep['developer_earnings_usd']:.2f}")
print(f"  Events & Audit Logs   : {final_rep['events_processed']} events | {len(hub.audit.get_logs())} audit rows")
'''))

    return cells
