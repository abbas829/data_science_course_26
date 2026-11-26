"""
build_day87/module10_exercises_challenges.py
Part 10: Practice and Mastery — Chapters 28 & 29
- Chapter 28: 52 Hands-On Exercises + Separate Solutions Section + Code Verification
- Chapter 29: 10 Real-World Advanced Engineering Challenges
"""

def get_cells():
    cells = []

    # Chapter 28 Markdown: 52 Exercises + Separate Solutions
    cells.append(('markdown', r"""---
## Chapter 28: Hands-On Exercises (52 Exercises + Separate Solutions)

### 28.1 Exercises (1–52)

#### SaaS Architecture & Multi-Tenancy (1–8)
1. Compare SaaS, PaaS, and IaaS in a three-row architecture responsibility matrix for an AI Document SaaS.
2. Explain why flat \$19/month unlimited pricing can yield negative gross margins in generative AI SaaS.
3. Sketch the request lifecycle from `POST /ai/tasks` to database audit logging using 6 ordered stages.
4. Explain the security danger of reading `tenant_id` from an HTTP header (`X-Tenant-ID`) instead of a verified JWT.
5. Write a Python function `require_tenant_scope(row_tenant_id, active_tenant_id)` that raises `PermissionError` on mismatch.
6. Design a composite SQL index on `ai_tasks` for fast per-tenant chronological history queries.
7. Compare Shared-Table (`tenant_id`), Separate-Schema, and Separate-Database multi-tenancy for 5,000 freemium users vs. 20 banks.
8. Implement a thread-safe `contextvars.ContextVar` pattern to hold `active_tenant_id` during a request.

#### User Authentication & Authorization (9–15)
9. Why is `SHA-256(password)` without salt or stretching unsafe for storing SaaS passwords?
10. Implement `verify_token_constant_time(expected, provided)` using `hmac.compare_digest`.
11. Explain the security roles of short-lived Access Tokens vs. revocable Refresh Tokens.
12. Add a `"Billing Viewer"` role to `RoleManager` that can read invoices (`invoice:read`) but cannot mutate plans (`billing:manage`).
13. Write a function checking whether an authenticated user's account is verified and not suspended before issuing a session.
14. Explain why standard JWT payloads should never contain plaintext API secrets or PII passwords.
15. Implement a one-time password-reset token store with a 15-minute expiration check.

#### Database Design & Transactions (16–22)
16. Write SQL `CREATE TABLE` DDL for an `api_keys` table enforcing tenant foreign keys and unique key hashes.
17. Explain why `PRAGMA foreign_keys = ON;` must be executed per SQLite connection.
18. Modify a query `SELECT * FROM uploaded_documents WHERE tenant_id = ?` to respect soft deletion (`deleted_at`).
19. Write a Python SQLite transaction block that inserts an invoice and updates subscription status atomically, rolling back if either fails.
20. Explain how PostgreSQL Row-Level Security (`CREATE POLICY`) adds defense-in-depth beyond repository `WHERE` clauses.
21. Design a data-retention policy table specifying retention days per tenant tier (Free: 30d, Pro: 365d, Enterprise: custom).
22. Explain why holding a database connection open while awaiting a 6-second LLM API response exhausts connection pools.

#### Subscriptions, Usage Metering & Quotas (23–30)
23. Compute the prorated upgrade charge when moving from Starter (\$29/mo) to Pro (\$99/mo) with 12 days left in a 30-day cycle.
24. Explain the difference between `cancel_at_period_end = True` and immediate cancellation.
25. Write an atomic SQL `UPDATE` statement that increments `requests_used` only if `requests_used + 1 <= requests_limit`.
26. Explain why keying usage tables by `(tenant_id, billing_month)` eliminates brittle monthly reset cron failures.
27. Implement a `check_storage_quota(used_bytes, new_bytes, limit_bytes)` guard raising `ValueError` when exceeded.
28. Calculate total token cost for 250,000 input tokens at \$1.25/1M and 80,000 output tokens at \$5.00/1M.
29. Design a `ModelRouter` rule that routes `Free` users to `edu-mini-1` and `Pro` users with `complexity='high'` to `edu-flagship-3`.
30. Explain how semantic prompt caching reduces both latency and AI COGS.

#### Payment Simulation & Invoices (31–37)
31. Explain why raw credit card PAN/CVV numbers must never touch your SaaS backend database or logs.
32. Write an idempotent webhook handler skeleton that ignores duplicate `event_id` deliveries.
33. Explain why `Stripe-Signature` verification must use the raw HTTP request bytes rather than re-serialized JSON.
34. Implement a `DiscountCalculator` supporting both percentage coupons (`20%`) and capped fixed coupons (`$15`).
35. Compute Gross Revenue, Discounts, Refunds, and Net Revenue from 3 invoices (\$99, \$29 with \$5 discount, \$99 with \$25 refund).
36. Explain why MRR normalizes annual \$3,990 plans by dividing by 12 instead of recording \$3,990 in Month 1 MRR.
37. List three questions a Pakistani SaaS founder must verify with a local or cross-border payment provider before launch.

#### AI Cost Control, Unit Economics & Analytics (38–44)
38. Compute ARPU, Gross Margin %, and LTV given MRR=\$9,000, Customers=100, AI COGS=\$2,250, Monthly Churn=4%.
39. Compute Net Revenue Retention (NRR) if Starting MRR=\$10,000, Expansion MRR=\$1,500, and Churned MRR=\$600.
40. Explain why a 3% logo churn rate can still coincide with 105% NRR.
41. Calculate CAC Payback Period in months if CAC=\$240, ARPU=\$80, and Gross Margin=75%.
42. Explain why `CostBudgetManager` should enforce a monthly dollar safety cap even on `Free` accounts with request limits.
43. Build a Python function returning recommended price from `unit_cogs=\$8.00`, `payment_fee=0.03`, and `target_margin=0.77`.
44. Explain two limitations of relying purely on cost-plus pricing for an AI SaaS product.

#### Security, RAG, Deployment & Commercial Design (45–52)
45. Write a function `validate_ssrf_url(url)` blocking `http://`, `localhost`, and `169.254.169.254`.
46. Demonstrate why `train_test_split` must occur *before* `SimpleImputer` and `StandardScaler` in an AI Data Science SaaS.
47. Explain why vector RAG searches must apply `tenant_id` **pre-filtering** rather than post-filtering global top-$k$ hits.
48. Write a regex sanitizer stripping `sk_live_...` tokens before writing application logs.
49. Compare `/healthz` (liveness) vs. `/readyz` (readiness) probes in a Dockerized FastAPI SaaS deployment.
50. Explain why an AI Data Science SaaS must NOT label an AutoML output "production-ready" automatically.
51. Design a 5-step onboarding funnel and identify the highest-leverage metric for "Time to First Value".
52. Propose a 1-feature MVP validation experiment for an "AI Contract Clause Reviewer" before writing any multi-tenant billing code.

---

### 28.2 Exercise Solutions (Exercises 1–52)

1. **SaaS vs PaaS vs IaaS**: IaaS = vendor manages hardware/VMs; PaaS = vendor manages OS/runtime; SaaS = vendor manages full AI Document app, DB, auth, billing, and updates while tenant configures users & uploads docs.
2. **Flat Unlimited Risk**: Heavy power users can run thousands of long-context prompts costing \$50–\$200/mo in LLM tokens against \$19 revenue, creating negative gross margin.
3. **Request Lifecycle**: (1) Authenticate Bearer token -> (2) Bind `tenant_id` & check RBAC -> (3) Pre-flight Quota Check -> (4) Tenant-scoped RAG + LLM inference -> (5) Atomic Usage & Cost recording -> (6) Immutable Audit Log & Response.
4. **Header Spoofing**: Any client can set `X-Tenant-ID: victim_id` in curl/Postman. `tenant_id` must come from a cryptographically signed/server-verified token or DB membership check.
5. **Tenant Scope Helper**: `if row_tenant_id != active_tenant_id: raise PermissionError("Cross-tenant access denied")`.
6. **Composite Index**: `CREATE INDEX idx_ai_tasks_tenant_created ON ai_tasks(tenant_id, created_at DESC);`.
7. **Multi-Tenancy Trade-off**: 5,000 freemium users -> Shared-Table (`tenant_id`) for low cost & instant signup; 20 regulated banks -> Separate Database per tenant for physical isolation & custom compliance.
8. **ContextVar**: `_tenant_ctx = contextvars.ContextVar("active_tenant_id", default=None)`; set in auth middleware and reset in `finally`.
9. **Unsalted SHA-256**: Fast hashes can be cracked at billions/sec on GPUs and share identical digests across users with the same password (rainbow tables). Use salted slow KDFs (`Argon2id`/`PBKDF2`).
10. **Constant-Time Compare**: `hmac.compare_digest(expected.encode(), provided.encode())` prevents timing side-channel attacks.
11. **Access vs Refresh Tokens**: Short-lived access tokens (5–15m) limit stolen-token exposure without DB lookups on every read; revocable refresh tokens allow long sessions and immediate logout/suspension.
12. **Billing Viewer Role**: `role_mgr.define_role("Billing Viewer", ["invoice:read", "doc:read"])` — omits `"billing:manage"`.
13. **Account Status Gate**: `if not user["is_verified"] or user["is_suspended"]: raise AuthenticationError(...)`.
14. **JWT Transparency**: Base64URL encoding is *not* encryption; anyone with the token can decode the payload JSON.
15. **Password Reset Store**: Store `hash(reset_token)` + `expires_at = now + 15m` + `used=False`; mark `used=True` atomically on consumption.
16. **API Keys DDL**: `CREATE TABLE api_keys (id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL REFERENCES tenants(tenant_id), key_hash TEXT UNIQUE NOT NULL, is_revoked INTEGER DEFAULT 0);`.
17. **SQLite Foreign Keys**: SQLite defaults `foreign_keys` to `OFF` per connection for legacy compatibility; must execute `PRAGMA foreign_keys = ON;` on every new connection.
18. **Soft Delete Query**: `SELECT * FROM uploaded_documents WHERE tenant_id = ? AND deleted_at IS NULL;`.
19. **Atomic Transaction**: Wrap both `INSERT INTO invoices` and `UPDATE subscriptions` inside `with conn:` so exceptions trigger automatic rollback.
20. **PostgreSQL RLS**: Even if an app query omits `WHERE tenant_id = ?`, PostgreSQL enforces `USING (tenant_id = current_setting('app.tenant_id'))` at the DB engine level.
21. **Retention Table**: `retention_policies(plan_id PRIMARY KEY, log_retention_days INT, doc_retention_days INT)` driving scheduled cleanup jobs.
22. **Pool Exhaustion**: A pool of 20 connections saturates with just 20 concurrent 6-second LLM calls if DB transactions stay open during HTTP waits.
23. **Proration Math**: `(99 - 29) * (12 / 30) = 70 * 0.4 = $28.00`.
24. **Cancel at Period End**: Preserves paid access until `period_end` and expires cleanly, avoiding angry support tickets and chargebacks.
25. **Atomic Quota SQL**: `UPDATE quotas SET requests_used = requests_used + 1 WHERE tenant_id = ? AND billing_month = ? AND requests_used + 1 <= requests_limit;`.
26. **Month-Keyed Usage**: Querying `(tenant_id, '2026-12')` naturally starts at 0 on Dec 1 without needing a midnight cron reset.
27. **Storage Check**: `if used_bytes + new_bytes > limit_bytes: raise ValueError("Storage limit exceeded")`.
28. **Token Cost**: `(0.25 * 1.25) + (0.08 * 5.00) = 0.3125 + 0.40 = $0.7125`.
29. **Model Routing**: `if plan == "Free": return "edu-mini-1"; elif plan == "Pro" and complexity == "high": return "edu-flagship-3"`.
30. **Semantic Caching**: Returning cached answers for identical/near-identical tenant-scoped queries avoids LLM inference cost and lowers latency to <20 ms.
31. **PCI DSS Scope**: Storing raw PAN/CVV exposes your company to massive PCI DSS Level 1 audit requirements and breach liability; let Stripe/PayPal tokenize cards client-side.
32. **Webhook Idempotency**: Check `if event_id in processed_events: return 200`; insert `event_id` in DB transaction before applying credits.
33. **Raw Webhook Bytes**: Re-serializing JSON can alter whitespace/key order, breaking the PSP's HMAC-SHA256 signature verification.
34. **Discount Calculator**: `percent -> subtotal * (val/100)`, `fixed -> min(subtotal, val)`.
35. **Revenue Math**: Gross = `99 + 29 + 99 = $227.00`; Discounts = `$5.00`; Refunds = `$25.00`; Net Revenue = `227 - 5 - 25 = $197.00`.
36. **MRR Normalization**: Annual cash collected upfront (`$3,990`) is *bookings/cash flow*; monthly recurring revenue recognizes `$3,990 / 12 = $332.50/mo`.
37. **Pakistan PSP Checks**: (1) Supported settlement currencies (PKR vs USD) & FX rules, (2) merchant registration/KYC eligibility, (3) recurring tokenization & international card support.
38. **Unit Economics**: `ARPU = 9000/100 = $90`; `GM = (9000-2250)/9000 = 75%`; `LTV = (90 * 0.75) / 0.04 = $1,687.50`.
39. **NRR**: `(10000 + 1500 - 600) / 10000 = 109.0%`.
40. **Churn vs NRR**: Small starter accounts may churn (3% logo loss) while remaining Pro/Enterprise accounts add seats/upgrades yielding >100% net dollar expansion.
41. **CAC Payback**: `240 / (80 * 0.75) = 240 / 60 = 4.0 months`.
42. **Dollar Safety Cap**: Protects against edge cases (e.g., abnormally huge context payloads or model pricing spikes) that request-count limits alone miss.
43. **Illustrative Price**: `8.00 / (1 - 0.77 - 0.03) = 8.00 / 0.20 = $40.00`.
44. **Cost-Plus Limitations**: (1) Ignores customer perceived value (underprices high-ROI workflows); (2) ignores competitor anchor prices.
45. **SSRF Guard**: Parse URL via `urlparse`, enforce `scheme == 'https'`, reject `localhost` and private/link-local IPs (`ipaddress.ip_address`).
46. **Leak-Free ML**: Fitting imputer/scaler before splitting leaks test-set mean/variance into training folds, inflating CV scores artificially.
47. **Pre-Filter RAG**: Global top-$k$ followed by Python filtering can drop all results for Tenant A when Tenant B owns the top-$k$ matches—or leak Tenant B data if filtering breaks.
48. **Log Redaction**: `re.sub(r"sk_live_[A-Za-z0-9]+", "[REDACTED]", msg)`.
49. **Liveness vs Readiness**: `/healthz` confirms process is alive (restart container if hung); `/readyz` checks DB/Redis dependencies (stop routing traffic until dependencies recover).
50. **AutoML Readiness**: Statistical baseline metrics on one CSV do not validate data drift, fairness, calibration, edge cases, or business impact.
51. **Onboarding & TTFV**: Signup -> Verify -> Sample Template -> First AI Result -> Export; key metric = *Time to First Value (TTFV)* (minutes from signup to first successful AI output).
52. **MVP Validation**: Offer a manual/concierge pilot using a simple upload form + Python script to 5 legal ops teams and verify they pay \$50–\$100/mo before building SaaS billing infrastructure.
"""))

    # Chapter 28 Code Cell: Executable Verification of Selected Coding Exercises
    cells.append(('code', r'''"""
Chapter 28 Verification: Executable Solutions for Key Coding Exercises (Ex 5, 10, 23, 28, 35, 38, 39, 41, 43)
"""
import hmac

# Ex 5: Tenant scope guard
def require_tenant_scope(row_tenant_id: str, active_tenant_id: str) -> None:
    if row_tenant_id != active_tenant_id:
        raise PermissionError("Cross-tenant access denied")

# Ex 10: Constant-time token verification
def verify_token_constant_time(expected: str, provided: str) -> bool:
    return hmac.compare_digest(expected.encode(), provided.encode())

# Ex 23: Proration
ex23_proration = round((99.0 - 29.0) * (12 / 30), 2)

# Ex 28: Token cost
ex28_cost = round((250_000 / 1_000_000) * 1.25 + (80_000 / 1_000_000) * 5.00, 4)

# Ex 35: Revenue math
ex35_net = (99.0 + 29.0 + 99.0) - 5.0 - 25.0

# Ex 38, 39, 41, 43: Unit economics & pricing
arpu = 9000.0 / 100
gm = (9000.0 - 2250.0) / 9000.0
ltv = (arpu * gm) / 0.04
nrr = (10000.0 + 1500.0 - 600.0) / 10000.0
payback = 240.0 / (80.0 * 0.75)
rec_price = 8.0 / (1.0 - 0.77 - 0.03)

assert verify_token_constant_time("abc", "abc") is True
assert verify_token_constant_time("abc", "abd") is False
assert ex23_proration == 28.00
assert ex28_cost == 0.7125
assert ex35_net == 197.00
assert round(ltv, 2) == 1687.50
assert round(nrr * 100, 1) == 109.0
assert round(payback, 1) == 4.0
assert round(rec_price, 2) == 40.00

print("All Chapter 28 Coding Exercise Assertions Passed:")
print(f"  Ex23 Proration=${ex23_proration:.2f} | Ex28 Cost=${ex28_cost:.4f} | Ex35 NetRev=${ex35_net:.2f}")
print(f"  Ex38 LTV=${ltv:.2f} | Ex39 NRR={nrr*100:.1f}% | Ex41 Payback={payback:.1f}mo | Ex43 Price=${rec_price:.2f}")
'''))

    # Chapter 29 Markdown: 10 Real-World Advanced Engineering Challenges
    cells.append(('markdown', r"""---
## Chapter 29: Advanced Challenges (10 Real-World SaaS Assignments)

### Challenge 1: Zero-Leakage PostgreSQL RLS Migration Engine
- **Business Problem**: An AI legal SaaS grew to 400 B2B tenants on shared SQLite/Postgres tables and failed an enterprise security audit because one ORM bug could expose another firm's contracts.
- **Requirements**: Enforce database-level tenant isolation via PostgreSQL Row-Level Security (RLS) across 12 tables without breaking background workers.
- **Architecture**: API middleware sets `SET LOCAL app.current_tenant = '<tid>'` per transaction; superuser migration role owns schema; non-privileged `app_user` role obeys `FORCE ROW LEVEL SECURITY`.
- **Implementation Steps**: (1) Audit all tables for `tenant_id NOT NULL`; (2) create Alembic migration enabling RLS policies; (3) update connection pool checkout hook to reset session vars (`DISCARD ALL`); (4) add worker tenant context wrapper.
- **Security Considerations**: Never connect the web app as PostgreSQL superuser (`BYPASSRLS`); prevent SQL injection on `SET LOCAL` using `set_config('app.current_tenant', $1, true)`.
- **Testing Requirements**: Automated test connecting as `app_user`, setting Tenant A, attempting `SELECT * FROM documents` with zero `WHERE` clause, asserting only Tenant A rows return.
- **Evaluation Criteria**: 100% isolation even on unscoped `SELECT`; zero cross-tenant bleed under connection pooling reuse.
- **Deliverables**: SQL migration script, connection middleware, pytest suite.
- **Reference Guidance**: Use `SELECT set_config('app.current_tenant', %s, true)` inside `BEGIN...COMMIT` so PgBouncer transaction pooling stays leak-free.

### Challenge 2: Distributed Concurrent Quota Enforcer (Zero Over-Allocation)
- **Business Problem**: Power users running scripts against your AI API bypass 1,000-request caps by firing 50 parallel threads.
- **Requirements**: Sub-5ms atomic quota reservation supporting burst concurrency and automatic refund if downstream LLM returns 5xx.
- **Architecture**: Redis atomic Lua script for hot-path reservation + async PostgreSQL usage ledger sync.
- **Implementation Steps**: (1) Write Redis Lua `RESERVE(key, limit, delta)`; (2) wrap AI executor in `try/except` calling `RELEASE` on 5xx; (3) reconcile Redis vs. Postgres hourly.
- **Security Considerations**: Key Redis buckets by `tenant_id:billing_month` from verified JWT; validate `delta > 0`.
- **Testing Requirements**: Load test firing 100 concurrent threads when 5 slots remain; assert exactly 5 succeed and 95 receive HTTP 429.
- **Evaluation Criteria**: Zero race-condition overages; <5ms p99 gate latency.
- **Deliverables**: Lua script, Python `QuotaReservationClient`, concurrency test harness.
- **Reference Guidance**: In Lua, `local cur = tonumber(redis.call('GET', KEYS[1]) or '0'); if cur + delta > limit then return 0 end; redis.call('INCRBY', KEYS[1], delta); return 1`.

### Challenge 3: Resilient Stripe-Style Webhook & Dunning State Machine
- **Business Problem**: Out-of-order and duplicate payment webhooks caused paying tenants to be downgraded or double-credited.
- **Requirements**: Signature verification, idempotent deduplication, out-of-order timestamp handling, and 7-day grace-period dunning.
- **Architecture**: Raw-body HMAC verifier -> `processed_webhooks` DB table -> finite state machine (`active -> past_due -> unpaid -> active`).
- **Implementation Steps**: (1) Verify HMAC on raw bytes; (2) deduplicate via PK `event_id`; (3) compare `event.created_at` against `sub.last_billing_event_at`; (4) schedule grace-period expiry worker.
- **Security Considerations**: Constant-time signature check (`hmac.compare_digest`), replay timestamp window (`±300s`), strict HTTPS.
- **Testing Requirements**: Replay same `payment.succeeded` 3 times; deliver `payment.failed` before `payment.succeeded` with older timestamp.
- **Evaluation Criteria**: Zero duplicate credits; accurate final subscription state under out-of-order delivery.
- **Deliverables**: Webhook handler module, state transition diagram, unit/integration tests.
- **Reference Guidance**: Persist `last_event_ts` on subscription rows and ignore stale events older than the latest processed state transition.

### Challenge 4: Dynamic AI Model Router & Cost Circuit Breaker
- **Business Problem**: Rising frontier LLM costs pushed gross margin from 72% down to 38% on your \$29 Starter plan.
- **Requirements**: Route simple prompts to mini models, cache identical tenant queries, and enforce per-tenant monthly COGS circuit breakers.
- **Architecture**: Classifier/heuristic router -> tenant-scoped semantic cache -> `CostBudgetManager` -> fallback provider.
- **Implementation Steps**: (1) Tag tasks by complexity; (2) check `(tenant_id, prompt_hash)` cache; (3) route by plan + complexity; (4) cap `max_output_tokens` as budget approaches 90%.
- **Security Considerations**: Cache keys MUST include `tenant_id` (and permission scope) so Tenant B never receives Tenant A's cached answer!
- **Testing Requirements**: Simulate 1,000 mixed-complexity queries across Free/Starter/Pro and verify >50% COGS reduction with zero cross-tenant cache hits.
- **Evaluation Criteria**: Gross margin restored >70%; zero cross-tenant cache leakage.
- **Deliverables**: `SmartModelRouter`, `TenantPromptCache`, benchmark notebook.
- **Reference Guidance**: Hash `(tenant_id, model_tier, normalized_prompt)` with SHA-256 as the Redis cache key with a 24h TTL.

### Challenge 5: Hybrid Credit + Subscription Billing Engine with Proration
- **Business Problem**: Enterprise customers want a \$99/mo seat subscription plus pre-paid overage credit packs that roll over for 90 days.
- **Requirements**: Deduct from included monthly plan quota first, then FIFO-consume unexpired credit packs, and support mid-cycle upgrades with proration.
- **Architecture**: `CreditLedger` (FIFO bucket table with `expires_at`) + `BillingEngine`.
- **Implementation Steps**: (1) Implement plan allowance check; (2) overflow into FIFO `credit_lots` sorted by `expires_at ASC`; (3) compute prorated invoice items on mid-cycle upgrade.
- **Security Considerations**: Atomic DB transactions on credit deduction to prevent double-spend.
- **Testing Requirements**: Test partial consumption across 2 credit packs (one expiring soon), expired pack exclusion, and Day-15 upgrade proration.
- **Evaluation Criteria**: Penny-exact ledger reconciliation; zero negative credit balances.
- **Deliverables**: SQL schema, `CreditBillingEngine`, pytest suite.
- **Reference Guidance**: Use integer micro-credits (`1 USD = 10,000 micro-credits`) in ledger columns to avoid floating-point rounding drift.

### Challenge 6: Tenant-Isolated Hybrid RAG Pipeline with Prompt-Injection Defense
- **Business Problem**: Legal users upload confidential contracts containing adversarial text and expect accurate page-cited answers without data leaks.
- **Requirements**: Upload validation, chunking with metadata, tenant-filtered TF-IDF/vector retrieval, XML data fencing, and injection detection.
- **Architecture**: `UploadValidator -> Chunker -> TenantVectorStore -> GuardrailPromptBuilder -> Mock/Live LLM`.
- **Implementation Steps**: (1) Strip path traversal & validate MIME/size; (2) attach `tenant_id` & `doc_id` to every chunk; (3) pre-filter search by `tenant_id`; (4) wrap chunks in `<untrusted_doc>` tags.
- **Security Considerations**: Defend against indirect prompt injection embedded inside uploaded PDFs/TXTs.
- **Testing Requirements**: Adversarial suite with 10 injection docs + cross-tenant query probes.
- **Evaluation Criteria**: 0% cross-tenant retrieval; high citation accuracy; injection attempts flagged/neutralized.
- **Deliverables**: RAG pipeline package + security evaluation report.
- **Reference Guidance**: Combine regex/classifier injection scanning on retrieved chunks with strict system-prompt instruction hierarchy.

### Challenge 7: Asynchronous AutoML Data Science SaaS Worker Queue
- **Business Problem**: Synchronous CSV model training blocked API threads and caused 504 timeouts on 15,000-row datasets.
- **Requirements**: Upload CSV to tenant-scoped storage -> enqueue background job -> enforce plan row/compute limits -> train leak-free sklearn pipeline -> serve downloadable report.
- **Architecture**: FastAPI `202 Accepted` endpoint -> Redis/Celery worker -> SQLite/Postgres `ai_tasks` status tracker.
- **Implementation Steps**: (1) Validate CSV headers & plan row limits on upload; (2) dispatch `task_id`; (3) run `train_test_split` + `Pipeline` in worker with memory/time limit; (4) save JSON/Markdown report.
- **Security Considerations**: Disable `pickle` deserialization of untrusted uploads; reject formula injection (`=CMD|...`) in CSV exports; cap worker RAM/CPU.
- **Testing Requirements**: Verify `X_test` never touches `.fit()`, verify Free plan rejects oversized CSV, and test worker failure transitions task to `failed`.
- **Evaluation Criteria**: API response <200ms; zero preprocessing leakage; clean error states.
- **Deliverables**: Worker module, pipeline script, integration tests.
- **Reference Guidance**: Wrap `ColumnTransformer` inside `sklearn.pipeline.Pipeline` and pass only `X_train, y_train` to `cross_val_score`.

### Challenge 8: GDPR Self-Serve Data Export & Cryptographic Erasure System
- **Business Problem**: EU enterprise buyers require self-serve GDPR Article 15 (Export) and Article 17 (Right to Erasure) compliance before signing contracts.
- **Requirements**: Generate streaming ZIP export of all user/tenant artifacts; execute verifiable multi-store deletion (DB rows, files, vector chunks, cache) while preserving anonymized tax invoices.
- **Architecture**: `ComplianceJobManager` orchestrating async export & multi-stage erasure cascade.
- **Implementation Steps**: (1) Stream DB tables & documents into tenant-encrypted ZIP; (2) implement erasure deleting PII (`email -> deleted_<hash>@erased.invalid`) while keeping required financial invoice totals for tax retention; (3) write tamper-evident erasure receipt in `audit_logs`.
- **Security Considerations**: Require re-authentication + MFA confirmation before destructive tenant deletion; expire export download URLs in 15 minutes.
- **Testing Requirements**: Verify zero user PII remains in `users`, `documents`, `chunks`, or `logs` post-erasure while accounting totals still reconcile.
- **Evaluation Criteria**: Complete PII removal without breaking financial ledger integrity.
- **Deliverables**: Compliance service, erasure checklist, verification tests.
- **Reference Guidance**: Anonymize `actor_id` in immutable financial/audit tables via irreversible keyed pseudonyms rather than breaking foreign keys.

### Challenge 9: Multi-Tenant SaaS Unit Economics & Cohort Forecasting Simulator
- **Business Problem**: Founders cannot tell whether raising ad spend by \$5,000/month will run out of cash or scale profitably.
- **Requirements**: Build a 24-month cohort simulation modeling CAC, trial-to-paid conversion, logo churn, upgrade expansion, AI COGS, and cash payback.
- **Architecture**: Pure Python/Pandas/NumPy cohort matrix engine + Matplotlib sensitivity charts.
- **Implementation Steps**: (1) Parameterize acquisition, conversion, churn, expansion, and token COGS; (2) simulate monthly cohorts; (3) compute MRR, NRR, LTV:CAC, and cumulative cash burn.
- **Security Considerations**: Protect internal financial models behind `Super Admin` RBAC if exposed in admin tools.
- **Testing Requirements**: Verify steady-state analytical LTV matches cohort output under constant churn; test sensitivity to +50% LLM token cost.
- **Evaluation Criteria**: Reproducible seeded simulation; clear break-even month identification.
- **Deliverables**: `CohortSimulator` class + executive summary plots.
- **Reference Guidance**: Model each monthly acquisition cohort as its own row decaying by `(1 - churn)^age` and expanding by `(1 + expansion)^age`.

### Challenge 10: End-to-End SaaS Incident Response & Automated Chaos Drill
- **Business Problem**: Production outages (Redis down, payment webhook burst, LLM provider 429s) cause prolonged downtime because runbooks were never tested.
- **Requirements**: Build a fault-injection test harness simulating 4 production incidents and verifying automated degradation/recovery.
- **Architecture**: `ChaosSimulator` injecting faults into `SaaSApplication` dependencies (`MockPaymentGateway`, `Cache`, `LLMProvider`, `DB`).
- **Implementation Steps**: (1) Simulate LLM 429 -> verify fallback model tier; (2) simulate duplicate webhooks -> verify idempotency; (3) simulate DB constraint error -> verify rollback; (4) simulate quota race -> verify lock protection.
- **Security Considerations**: Ensure degraded mode **fails closed** on auth/quota/isolation checks (never fail open by skipping auth when cache is down!).
- **Testing Requirements**: All 4 chaos scenarios automated in `unittest`, asserting zero data corruption and clean customer error codes.
- **Evaluation Criteria**: 100% fail-closed security posture and zero financial/quota corruption under faults.
- **Deliverables**: Chaos test suite + incident triage runbook.
- **Reference Guidance**: Always verify the "fail-closed" rule: if Redis quota cache is unreachable, fall back to DB or return `503 Service Unavailable` rather than allowing unlimited free AI calls.
"""))

    return cells
