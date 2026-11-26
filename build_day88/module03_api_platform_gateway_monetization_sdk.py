"""
build_day88/module03_api_platform_gateway_monetization_sdk.py
Part 3: API Product Engineering and Monetization
Chapters 7, 8, 9, and 10:
- Chapter 7: Building an AI API Platform
- Chapter 8: API Gateway and Traffic Management
- Chapter 9: API Monetization and Usage-Based Billing
- Chapter 10: API Documentation and Developer SDKs
"""

def get_cells():
    cells = []

    # Chapter 7 Markdown
    cells.append(('markdown', r"""---
# PART 3 — API PRODUCT ENGINEERING AND MONETIZATION

## Chapter 7: Building an AI API Platform

### 7.1 API-First Product Design Principles
An **API product** treats developers and external applications as first-class customers:
1. **Public vs. Private APIs**: Private APIs serve your own frontend internally; Public APIs are documented, versioned, backward-compatible contracts with strict SLAs and developer billing.
2. **REST & JSON Schemas**: Predictable resource nouns (`/v1/text/analyze`), standard HTTP verbs, strict request/response schema validation, and cursor/offset **pagination** for list endpoints.
3. **API Versioning**: URL prefix (`/v1/`, `/v2/`) or header versioning (`Accept-Version: 2026-11-01`) prevents breaking existing integrations when upgrading schemas.
4. **Authentication, Authorization & Quotas**: Bearer API keys verified on every call + scope enforcement + rate limits + monthly request quotas.
5. **Standardized Error Envelopes**: Consistent JSON errors (`{"error": {"code": "rate_limit_exceeded", "message": "...", "request_id": "..."}}`).
6. **Idempotency & Webhooks**: `Idempotency-Key` headers for safe retries on POST billing/job endpoints, plus signed webhooks for asynchronous job completion.
"""))

    # Chapter 7 Code Cell: 6-Endpoint Offline AI API Abstraction + Optional FastAPI Blueprint
    cells.append(('code', r'''"""
Chapter 7 Implementation: Offline-First 6-Endpoint AI API Platform Service
Implements Text Analysis, Document Summarization, Data Analysis, Research Retrieval,
Text Classification, and AI Report Generation. (Optional FastAPI adapter shown separately.)
"""
from typing import Dict, Any, List
import numpy as np

class AIAPIPlatformService:
    """Core offline AI API handlers (zero external API or FastAPI requirement)."""
    def text_analyze(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("Field 'text' is required.")
        words = text.split()
        pos_words = sum(1 for w in words if w.lower().strip(".,!") in {"good", "great", "growth", "profit", "fast", "reliable"})
        neg_words = sum(1 for w in words if w.lower().strip(".,!") in {"bad", "slow", "loss", "risk", "error", "churn"})
        sentiment = "positive" if pos_words > neg_words else ("negative" if neg_words > pos_words else "neutral")
        return {"word_count": len(words), "sentiment": sentiment, "in_tokens": len(words) * 2, "out_tokens": 25}

    def document_summarize(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        text = str(payload.get("document_text", "")).strip()
        if len(text) < 10:
            raise ValueError("Field 'document_text' must be >= 10 characters.")
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        summary = ". ".join(sentences[:2]) + ("." if sentences else "")
        return {"summary": f"[Mock-LLM] {summary}", "in_tokens": len(text.split()) * 2, "out_tokens": 45}

    def data_analyze(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        values = payload.get("numbers", [])
        if not isinstance(values, list) or len(values) < 2:
            raise ValueError("Field 'numbers' must be a list of >= 2 numeric values.")
        arr = np.asarray(values, dtype=float)
        return {"count": int(arr.size), "mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "in_tokens": 60, "out_tokens": 40}

    def research_retrieve(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        topic = str(payload.get("query", "")).strip()
        if not topic:
            raise ValueError("Field 'query' is required.")
        return {"query": topic, "findings": [f"Key driver for {topic}: workflow ROI", f"Key risk: unit token cost"], "in_tokens": 80, "out_tokens": 75}

    def text_classify(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        text = str(payload.get("text", "")).lower()
        labels = payload.get("candidate_labels", ["billing", "technical", "general"])
        chosen = "billing" if any(k in text for k in ("invoice", "refund", "charge")) else ("technical" if any(k in text for k in ("api", "error", "timeout")) else labels[-1])
        return {"predicted_label": chosen, "confidence": 0.87, "in_tokens": 45, "out_tokens": 15}

    def generate_report(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        title = str(payload.get("title", "Executive Brief"))
        bullets = payload.get("highlights", ["Uptime 99.9%", "Gross Margin 74%"])
        md = f"## {title}\n" + "\n".join(f"- {b}" for b in bullets)
        return {"report_markdown": md, "in_tokens": 110, "out_tokens": 90}

api_svc = AIAPIPlatformService()
print("1. Text Analysis   :", api_svc.text_analyze({"text": "Strong profit growth and reliable platform"}))
print("2. Doc Summarize   :", api_svc.document_summarize({"document_text": "Multi-tenant SaaS isolates data. Centralized billing aggregates usage."}))
print("3. Data Analysis   :", api_svc.data_analyze({"numbers": [12.5, 18.0, 21.5, 16.0]}))
print("4. Research Query  :", api_svc.research_retrieve({"query": "API monetization"}))
print("5. Classification  :", api_svc.text_classify({"text": "Customer requested an invoice refund"}))
print("6. Report Gen      :", api_svc.generate_report({"title": "Q4 AI Platform Review"})["report_markdown"].replace("\n", " | "))

OPTIONAL_FASTAPI_PLATFORM = """
# [OPTIONAL INTEGRATION] Run only if `fastapi` and `uvicorn` are installed:
from fastapi import FastAPI, HTTPException
app = FastAPI(title="AI Platform Public API v1")
svc = AIAPIPlatformService()

@app.post("/v1/text/analyze")
def v1_analyze(body: dict):
    try:
        return svc.text_analyze(body)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
"""
print("[Optional Integration] FastAPI wrapper prepared cleanly; core notebook runs standalone.")
'''))

    # Chapter 8 Markdown & Code: API Gateway & Traffic Management
    cells.append(('markdown', r"""---
## Chapter 8: API Gateway and Traffic Management

### 8.1 Responsibilities of an AI API Gateway
The **API Gateway** sits as the unified reverse proxy and policy enforcement plane in front of all product microservices:
- **Authentication & Route Matching**: Validates API keys before backend services ever receive traffic; routes `/v1/...` vs `/v2/...` appropriately.
- **Rate Limiting & Traffic Shaping**: Sliding-window / token-bucket limits protect downstream LLMs from bursts and return `HTTP 429` with `Retry-After` guidance.
- **Request Validation & Caching**: Rejects malformed payloads (`HTTP 422`) early and caches idempotent/deterministic lookups.
- **Circuit Breakers & Structured Logging**: Trips open when an upstream model fails repeatedly and logs `(request_id, key_id, route, status_code, latency_ms)` for every call.
"""))

    cells.append(('code', r'''"""
Chapter 8 Implementation: API Gateway & Traffic Management Engine
Implements RouteRegistry, RequestValidator, RateLimiter (with window reset recovery),
APIKeyAuthenticator, RequestLogger, and APIGateway.
"""
import time
import uuid
from typing import Dict, Any, Callable, List, Optional

class RouteRegistry:
    def __init__(self):
        self.routes: Dict[tuple, Dict[str, Any]] = {}  # (version, path) -> config

    def register(self, version: str, path: str, required_scope: str, required_fields: List[str], handler: Callable[[Dict[str, Any]], Dict[str, Any]]):
        self.routes[(version, path)] = {
            "scope": required_scope,
            "required_fields": required_fields,
            "handler": handler,
        }

    def resolve(self, version: str, path: str) -> Optional[Dict[str, Any]]:
        return self.routes.get((version, path))

class RequestValidator:
    @staticmethod
    def validate(payload: Dict[str, Any], required_fields: List[str]) -> Optional[str]:
        if not isinstance(payload, dict):
            return "Request body must be a JSON object."
        missing = [f for f in required_fields if f not in payload or payload[f] in (None, "")]
        if missing:
            return f"Missing required fields: {missing}"
        return None

class RateLimiter:
    def __init__(self, max_requests: int = 3, window_sec: float = 10.0):
        self.max_requests = max_requests
        self.window_sec = window_sec
        self.buckets: Dict[str, List[float]] = {}

    def allow(self, key_id: str, now_ts: Optional[float] = None) -> bool:
        now = now_ts if now_ts is not None else time.time()
        history = [t for t in self.buckets.get(key_id, []) if now - t < self.window_sec]
        if len(history) >= self.max_requests:
            self.buckets[key_id] = history
            return False
        history.append(now)
        self.buckets[key_id] = history
        return True

class APIKeyAuthenticator:
    def __init__(self, valid_keys: Dict[str, Dict[str, Any]]):
        self.valid_keys = valid_keys  # raw_sim_key -> {"key_id", "scopes"}

    def authenticate(self, raw_key: Optional[str]) -> Optional[Dict[str, Any]]:
        if not raw_key:
            return None
        return self.valid_keys.get(raw_key)

class RequestLogger:
    def __init__(self):
        self.logs: List[Dict[str, Any]] = []

    def log(self, req_id: str, key_id: str, version: str, path: str, status: int, detail: str):
        self.logs.append({"req_id": req_id, "key_id": key_id, "version": version, "path": path, "status": status, "detail": detail})

class APIGateway:
    SUPPORTED_VERSIONS = {"v1", "v2"}

    def __init__(self, routes: RouteRegistry, validator: RequestValidator, limiter: RateLimiter, auth: APIKeyAuthenticator, logger: RequestLogger):
        self.routes = routes
        self.validator = validator
        self.limiter = limiter
        self.auth = auth
        self.logger = logger

    def handle(self, api_key: Optional[str], version: str, path: str, payload: Dict[str, Any], now_ts: Optional[float] = None) -> Dict[str, Any]:
        req_id = f"req_{uuid.uuid4().hex[:6]}"
        ident = self.auth.authenticate(api_key)
        if not ident:
            self.logger.log(req_id, "anon", version, path, 401, "Unauthorized")
            return {"status": 401, "error": "Unauthorized: invalid API key", "request_id": req_id}

        if version not in self.SUPPORTED_VERSIONS:
            self.logger.log(req_id, ident["key_id"], version, path, 400, "Unsupported API version")
            return {"status": 400, "error": f"Unsupported API version '{version}'. Supported: {sorted(self.SUPPORTED_VERSIONS)}", "request_id": req_id}

        route = self.routes.resolve(version, path)
        if not route:
            self.logger.log(req_id, ident["key_id"], version, path, 404, "Endpoint not found")
            return {"status": 404, "error": f"Unknown endpoint {version}{path}", "request_id": req_id}

        if route["scope"] not in ident["scopes"]:
            self.logger.log(req_id, ident["key_id"], version, path, 403, "Forbidden scope")
            return {"status": 403, "error": f"Forbidden: missing scope '{route['scope']}'", "request_id": req_id}

        if not self.limiter.allow(ident["key_id"], now_ts=now_ts):
            self.logger.log(req_id, ident["key_id"], version, path, 429, "Rate limit exceeded")
            return {"status": 429, "error": "Too Many Requests: rate limit exceeded", "request_id": req_id}

        val_err = self.validator.validate(payload, route["required_fields"])
        if val_err:
            self.logger.log(req_id, ident["key_id"], version, path, 422, val_err)
            return {"status": 422, "error": val_err, "request_id": req_id}

        res = route["handler"](payload)
        self.logger.log(req_id, ident["key_id"], version, path, 200, "OK")
        return {"status": 200, "data": res, "request_id": req_id}

# Setup and Demonstrate all 7 Gateway Scenarios
gw_routes = RouteRegistry()
gw_routes.register("v1", "/text/analyze", "text:analyze", ["text"], api_svc.text_analyze)
gw_routes.register("v2", "/text/analyze", "text:analyze", ["text"], lambda p: {**api_svc.text_analyze(p), "api_version": "v2"})
gw_routes.register("v1", "/docs/summarize", "docs:summarize", ["document_text"], api_svc.document_summarize)
gw_routes.register("v2", "/docs/summarize", "docs:summarize", ["document_text"], lambda p: {**api_svc.document_summarize(p), "api_version": "v2"})

gw_auth = APIKeyAuthenticator({"sim_key_alpha": {"key_id": "k_alpha", "scopes": {"text:analyze", "docs:summarize"}}})
gw_limiter = RateLimiter(max_requests=2, window_sec=10.0)
gw_logger = RequestLogger()
gateway = APIGateway(gw_routes, RequestValidator(), gw_limiter, gw_auth, gw_logger)

t0 = 1000.0
print("1. Valid v1 request      :", gateway.handle("sim_key_alpha", "v1", "/text/analyze", {"text": "Great reliable AI"}, now_ts=t0)["status"])
print("2. Invalid body (422)    :", gateway.handle("sim_key_alpha", "v1", "/text/analyze", {}, now_ts=t0 + 1.0)["status"])
print("3. Unauthorized (401)    :", gateway.handle("wrong_key", "v1", "/text/analyze", {"text": "Hi"}, now_ts=t0 + 1.5)["status"])
print("4. Excessive req (429)   :", gateway.handle("sim_key_alpha", "v1", "/text/analyze", {"text": "3rd in 10s"}, now_ts=t0 + 2.0)["status"])
print("5. Rate-limit recovery   :", gateway.handle("sim_key_alpha", "v1", "/text/analyze", {"text": "After window"}, now_ts=t0 + 12.0)["status"])
print("6. Unknown endpoint (404):", gateway.handle("sim_key_alpha", "v1", "/unknown/path", {"text": "Hi"}, now_ts=t0 + 12.5)["status"])
print("7. Version compat (v2/v9):", gateway.handle("sim_key_alpha", "v2", "/text/analyze", {"text": "v2 check"}, now_ts=t0 + 13.0)["status"], "| v9:", gateway.handle("sim_key_alpha", "v9", "/text/analyze", {"text": "v9"}, now_ts=t0 + 13.5)["status"])
'''))

    # Chapter 9 Markdown & Code: API Monetization & Usage-Based Billing
    cells.append(('markdown', r"""---
## Chapter 9: API Monetization and Usage-Based Billing

### 9.1 API Pricing Strategies & Duplicate Billing Prevention
API products combine **base request rates** (`$ per 1,000 calls`), **token rates** (`$ per 1M input/output tokens`), **per-job/document rates**, and **pre-paid credit packs** (`CreditManager`).

**Preventing Duplicate Billing on Retries**:
When a client network times out and retries the exact same API call, passing an `Idempotency-Key` allows `APIUsageMeter` + `CreditManager` to wrap `(idempotency_key PRIMARY KEY)` inside a single SQLite/PostgreSQL transaction—returning the cached result without charging credits or billing twice!
"""))

    cells.append(('code', r'''"""
Chapter 9 Implementation: API Monetization & Usage-Based Billing Engine
Implements APIUsageMeter, CreditManager, PricingEngine, BillingCalculator,
APIQuotaManager, and UsageInvoiceGenerator with SQLite idempotency.
"""
import sqlite3
import json
from typing import Dict, Any, List
import pandas as pd

class PricingEngine:
    """Hypothetical endpoint pricing & cost table (USD)."""
    ENDPOINT_PRICING = {
        "/text/analyze": {"per_call_usd": 0.002, "credits": 1, "in_1m_price": 0.50, "out_1m_price": 1.50, "cogs_ratio": 0.28},
        "/docs/summarize": {"per_call_usd": 0.015, "credits": 5, "in_1m_price": 1.25, "out_1m_price": 5.00, "cogs_ratio": 0.30},
        "/data/analyze": {"per_call_usd": 0.040, "credits": 12, "in_1m_price": 2.00, "out_1m_price": 6.00, "cogs_ratio": 0.35},
    }

    def price_call(self, endpoint: str, in_tokens: int, out_tokens: int) -> Dict[str, Any]:
        cfg = self.ENDPOINT_PRICING[endpoint]
        token_charge = (in_tokens / 1_000_000) * cfg["in_1m_price"] + (out_tokens / 1_000_000) * cfg["out_1m_price"]
        total_charge = round(cfg["per_call_usd"] + token_charge, 6)
        platform_cogs = round(total_charge * cfg["cogs_ratio"], 6)
        return {"charge_usd": total_charge, "credits": cfg["credits"], "platform_cogs_usd": platform_cogs}

class APIUsageMeter:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS api_meter_events (
            idempotency_key TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            endpoint TEXT NOT NULL,
            in_tokens INTEGER NOT NULL,
            out_tokens INTEGER NOT NULL,
            credits_used INTEGER NOT NULL,
            charge_usd REAL NOT NULL,
            cogs_usd REAL NOT NULL,
            dev_share_usd REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS customer_credits (
            customer_id TEXT PRIMARY KEY,
            credits_balance INTEGER NOT NULL,
            monthly_quota_calls INTEGER NOT NULL
        );
        """)
        self.conn.commit()

class CreditManager:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def set_account(self, customer_id: str, credits: int, monthly_quota: int):
        self.conn.execute("INSERT OR REPLACE INTO customer_credits VALUES (?, ?, ?)", (customer_id, credits, monthly_quota))
        self.conn.commit()

    def get_balance(self, customer_id: str) -> int:
        return int(self.conn.execute("SELECT credits_balance FROM customer_credits WHERE customer_id = ?", (customer_id,)).fetchone()[0])

class APIQuotaManager:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def check_quota(self, customer_id: str, required_credits: int):
        row = self.conn.execute("SELECT credits_balance, monthly_quota_calls FROM customer_credits WHERE customer_id = ?", (customer_id,)).fetchone()
        used_calls = self.conn.execute("SELECT COUNT(*) FROM api_meter_events WHERE customer_id = ?", (customer_id,)).fetchone()[0]
        if used_calls >= row[1]:
            raise RuntimeError("Monthly API call quota reached.")
        if row[0] < required_credits:
            raise RuntimeError("Insufficient API credits.")

class BillingCalculator:
    def __init__(self, conn: sqlite3.Connection, pricing: PricingEngine, quota: APIQuotaManager):
        self.conn = conn
        self.pricing = pricing
        self.quota = quota

    def record_billable_call(self, customer_id: str, endpoint: str, in_tok: int, out_tok: int, idempotency_key: str, dev_rev_share_pct: float = 0.25) -> Dict[str, Any]:
        # Idempotency check: return existing record if retry arrives
        existing = self.conn.execute("SELECT * FROM api_meter_events WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
        if existing:
            return {"deduplicated": True, **dict(existing)}

        priced = self.pricing.price_call(endpoint, in_tok, out_tok)
        self.quota.check_quota(customer_id, priced["credits"])
        dev_share = round(priced["charge_usd"] * dev_rev_share_pct, 6)

        with self.conn:
            cur = self.conn.execute(
                "UPDATE customer_credits SET credits_balance = credits_balance - ? WHERE customer_id = ? AND credits_balance >= ?",
                (priced["credits"], customer_id, priced["credits"])
            )
            if cur.rowcount == 0:
                raise RuntimeError("Concurrent credit depletion.")
            self.conn.execute(
                "INSERT INTO api_meter_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (idempotency_key, customer_id, endpoint, in_tok, out_tok, priced["credits"], priced["charge_usd"], priced["platform_cogs_usd"], dev_share)
            )
        return {"deduplicated": False, "customer_id": customer_id, "endpoint": endpoint, **priced, "dev_share_usd": dev_share}

class UsageInvoiceGenerator:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def summarize_customer(self, customer_id: str) -> Dict[str, Any]:
        df = pd.read_sql_query("SELECT * FROM api_meter_events WHERE customer_id = ?", self.conn, params=(customer_id,))
        total_charge = float(df["charge_usd"].sum())
        total_cogs = float(df["cogs_usd"].sum())
        total_dev = float(df["dev_share_usd"].sum())
        gross_margin = ((total_charge - total_cogs - total_dev) / max(1e-9, total_charge)) * 100.0
        return {
            "customer_id": customer_id,
            "requests_consumed": len(df),
            "credits_consumed": int(df["credits_used"].sum()),
            "input_tokens": int(df["in_tokens"].sum()),
            "output_tokens": int(df["out_tokens"].sum()),
            "total_customer_charge_usd": round(total_charge, 4),
            "platform_operating_cogs_usd": round(total_cogs, 4),
            "developer_rev_share_usd": round(total_dev, 4),
            "net_gross_margin_pct": round(gross_margin, 2),
            "by_endpoint": df.groupby("endpoint")[["charge_usd", "credits_used"]].sum().to_dict("index"),
        }

ch9_conn = sqlite3.connect(":memory:")
meter = APIUsageMeter(ch9_conn)
credits_mgr = CreditManager(ch9_conn)
credits_mgr.set_account("cust_acme", credits=100, monthly_quota=50)
b_calc = BillingCalculator(ch9_conn, PricingEngine(), APIQuotaManager(ch9_conn))
inv_gen = UsageInvoiceGenerator(ch9_conn)

b_calc.record_billable_call("cust_acme", "/text/analyze", 1200, 300, "idem_call_01")
b_calc.record_billable_call("cust_acme", "/docs/summarize", 4500, 900, "idem_call_02")
b_calc.record_billable_call("cust_acme", "/data/analyze", 2000, 600, "idem_call_03")
# Retry with identical idempotency_key -> must NOT double-bill!
retry_res = b_calc.record_billable_call("cust_acme", "/data/analyze", 2000, 600, "idem_call_03")

print("Duplicate Retry Protection:", retry_res["deduplicated"], "| Remaining Credits:", credits_mgr.get_balance("cust_acme"))
print("API Usage & Margin Invoice Summary:")
for k, v in inv_gen.summarize_customer("cust_acme").items():
    print(f"  {k}: {v}")
'''))

    # Chapter 10 Markdown & Code: API Documentation & Python SDK
    cells.append(('markdown', r"""---
## Chapter 10: API Documentation and Developer SDKs

### 10.1 Sample API Reference Quick-Start (`AI Platform Public API v1`)
- **Base URL (Simulated Local)**: `mock://api.ai-platform.local/v1`
- **Authentication**: Pass `Authorization: Bearer <YOUR_API_KEY>` on every request.
- **Endpoints**:
  - `POST /text/analyze` -> `{"text": "..."}` -> `200 {"word_count": 6, "sentiment": "positive"}`
  - `POST /docs/summarize` -> `{"document_text": "..."}` -> `200 {"summary": "..."}`
- **Error Codes**: `401` (Invalid Key), `403` (Missing Scope), `422` (Validation Error), `429` (Rate Limit — retry with exponential backoff).
- **Changelog & Migration**: `v2` adds `"api_version": "v2"` metadata while keeping `v1` active for 12 months.
"""))

    cells.append(('code', r'''"""
Chapter 10 Implementation: Offline Python Developer SDK (`APIClient`)
Includes authentication header injection, response parsing, custom SDK exceptions,
exponential backoff retry simulation on 429/503, and local usage reporting.
"""
from typing import Dict, Any

class SDKError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code

class APIClient:
    """Offline Python SDK wrapping the Chapter 8 APIGateway mock transport."""
    def __init__(self, api_key: str, gateway: APIGateway, version: str = "v1", max_retries: int = 2):
        self.api_key = api_key
        self.gateway = gateway
        self.version = version
        self.max_retries = max_retries
        self.client_calls = 0

    def _request(self, path: str, payload: Dict[str, Any], sim_clock_start: float) -> Dict[str, Any]:
        clock = sim_clock_start
        for attempt in range(self.max_retries + 1):
            resp = self.gateway.handle(self.api_key, self.version, path, payload, now_ts=clock)
            status = resp["status"]
            if status == 200:
                self.client_calls += 1
                return resp["data"]
            if status in (429, 503) and attempt < self.max_retries:
                # Advance simulated clock past rate-limit window (no real sleep needed!)
                clock += 11.0
                continue
            raise SDKError(status, resp.get("error", "Unknown API error"))
        raise SDKError(500, "Max retries exhausted")

    def analyze_text(self, text: str, sim_clock: float = 2000.0) -> Dict[str, Any]:
        return self._request("/text/analyze", {"text": text}, sim_clock)

    def summarize_document(self, document_text: str, sim_clock: float = 2005.0) -> Dict[str, Any]:
        return self._request("/docs/summarize", {"document_text": document_text}, sim_clock)

    def usage_report(self) -> Dict[str, int]:
        return {"successful_sdk_calls": self.client_calls}

# External Developer SDK Usage Demo
sdk = APIClient(api_key="sim_key_alpha", gateway=gateway, version="v2")
print("SDK analyze_text       :", sdk.analyze_text("Reliable profit growth across enterprise accounts", sim_clock=3000.0))
print("SDK summarize_document :", sdk.summarize_document("First sentence explains platform architecture. Second sentence covers SDK retries.", sim_clock=3001.0))

try:
    sdk.analyze_text("", sim_clock=3002.0)
except SDKError as err:
    print("SDK Validation Error   :", err)

print("SDK Client Usage Report:", sdk.usage_report())
'''))

    return cells
