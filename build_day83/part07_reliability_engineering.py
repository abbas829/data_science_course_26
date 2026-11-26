"""part07_reliability_engineering.py
Part 8: Production Reliability Engineering (Retries, Circuit Breaker, Cache, Prompt Versioning, Drift)
Sections 25 to 29
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 25 & 26: RELIABILITY CONCEPTS, RETRIES, TIMEOUTS, CIRCUIT BREAKER
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""<a id="part-8--production-reliability-engineering"></a>
# PART 8 — PRODUCTION RELIABILITY ENGINEERING

---

<a id="25-reliability-concepts-for-llm-applications"></a>
## 25. Reliability Concepts for LLM Applications

Production LLM services treat external model endpoints as unreliable, latency-volatile dependencies:
* **Availability:** Percentage of uptime the endpoint responds successfully (e.g., 99.9%).
* **Reliability:** Consistency of *correct and schema-valid* outputs over time.
* **Fault Tolerance & Resilience:** Ability to absorb partial failures (provider outage, vector DB slowdown) and self-recover rapidly.
* **Redundancy & Failover:** Routing traffic from a degraded primary LLM provider to a warm secondary provider/region.
* **Graceful Degradation:** Returning a smaller fast model response, cached FAQ fallback, or rule-based template instead of a raw `500` crash.
* **SLI / SLO / SLA:**
  * *SLI (Indicator):* Quantitative measurement (e.g., "P95 request latency", "valid JSON pass rate").
  * *SLO (Objective):* Internal reliability target (e.g., "P95 latency < 2.5s; availability >= 99.5%").
  * *SLA (Agreement):* External contractual commitment with customer remedies if breached.

---

<a id="26-retry-timeout-and-circuit-breaker-patterns"></a>
## 26. Retry, Timeout, and Circuit Breaker Patterns

### Operational Rules
1. **Retryable vs. Non-Retryable Errors:** Retry transient faults (`HTTP 429 Rate Limit`, `HTTP 503 Service Unavailable`, network `Timeout`). **Never retry** `HTTP 400 Bad Request` or `HTTP 401 Unauthorized` — retrying deterministic client mistakes wastes quota and worsens outages.
2. **Exponential Backoff with Caps & Idempotency:** Sleep $\min(T_{\max}, T_0 \cdot 2^k + \text{jitter})$ so recovering backends aren't crushed by synchronized retries. Assign an `idempotency_key` to prevent duplicate side effects (e.g., double billing).
3. **Circuit Breaker State Machine (`CLOSED` $\leftrightarrow$ `OPEN` $\leftrightarrow$ `HALF_OPEN`):**
   * **CLOSED:** Traffic flows normally; consecutive failures increment `failure_count`.
   * **OPEN:** Failure threshold exceeded; immediately fail fast to fallback provider without blocking threads until `recovery_timeout` expires.
   * **HALF_OPEN:** Allow a single probe request through; if it succeeds, reset to `CLOSED`; otherwise reopen immediately.
"""))

    cells.append(("code", r"""# Offline Implementations: RetryHandler, Timeout Sim, CircuitBreaker, RateLimiter & Fallback
import time
import random

class RetryableAPIError(Exception): pass
class NonRetryableAPIError(Exception): pass
class TimeoutSimError(Exception): pass

class RetryHandler:
    '''Retries transient failures with bounded exponential backoff; aborts non-retryable errors immediately.'''

    def __init__(self, max_retries: int = 3, base_delay: float = 0.02, max_delay: float = 0.2):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay

    def run(self, fn, *args, **kwargs) -> dict[str, Any]:
        rng_jitter = random.Random(42)
        for attempt in range(self.max_retries + 1):
            try:
                res = fn(*args, **kwargs)
                return {"ok": True, "attempts": attempt + 1, "result": res}
            except NonRetryableAPIError as e:
                return {"ok": False, "attempts": attempt + 1, "error": f"Non-retryable aborted: {e}"}
            except (RetryableAPIError, TimeoutSimError) as e:
                if attempt == self.max_retries:
                    return {"ok": False, "attempts": attempt + 1, "error": f"Exhausted retries: {e}"}
                sleep_s = min(self.max_delay, self.base_delay * (2 ** attempt) + rng_jitter.uniform(0, 0.01))
                time.sleep(sleep_s)
        return {"ok": False, "attempts": self.max_retries + 1, "error": "Unexpected failure"}

class CircuitBreaker:
    '''Three-state (CLOSED, OPEN, HALF_OPEN) circuit breaker protecting downstream calls.'''

    def __init__(self, failure_threshold: int = 2, recovery_timeout_s: float = 0.05):
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.state = "CLOSED"
        self.failures = 0
        self.opened_at = 0.0

    def allow_request(self) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN":
            if (time.perf_counter() - self.opened_at) >= self.recovery_timeout_s:
                self.state = "HALF_OPEN"
                return True
            return False
        return True  # HALF_OPEN allows probe

    def record_success(self) -> None:
        self.failures = 0
        self.state = "CLOSED"

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "HALF_OPEN" or self.failures >= self.failure_threshold:
            self.state = "OPEN"
            self.opened_at = time.perf_counter()

class RateLimiter:
    '''Simple token-bucket rate limiter enforcing max request capacity.'''

    def __init__(self, capacity: int = 5):
        self.capacity = capacity
        self.tokens = capacity

    def consume(self, count: int = 1) -> bool:
        if self.tokens >= count:
            self.tokens -= count
            return True
        return False

    def refill(self) -> None:
        self.tokens = self.capacity

# Live Deterministic Tests
attempt_counter = {"n": 0}
def flaky_provider_with_timeout() -> str:
    attempt_counter["n"] += 1
    if attempt_counter["n"] == 1:
        raise TimeoutSimError("Simulated 5s provider timeout")
    if attempt_counter["n"] == 2:
        raise RetryableAPIError("HTTP 429 Rate Limited")
    return "Primary provider succeeded cleanly on attempt 3."

def bad_auth_provider() -> str:
    raise NonRetryableAPIError("HTTP 401 Invalid Credential")

rh = RetryHandler(max_retries=3)
res_recover = rh.run(flaky_provider_with_timeout)
res_abort = rh.run(bad_auth_provider)
assert res_recover["ok"] and res_recover["attempts"] == 3
assert not res_abort["ok"] and res_abort["attempts"] == 1

cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=0.04)
cb.record_failure()
cb.record_failure()
assert cb.state == "OPEN" and cb.allow_request() is False  # Fast-fail fallback triggered
time.sleep(0.05)
assert cb.allow_request() is True and cb.state == "HALF_OPEN"
cb.record_success()
assert cb.state == "CLOSED"

rl = RateLimiter(capacity=2)
assert rl.consume() and rl.consume() and not rl.consume()

print("=" * 85)
print("RELIABILITY PATTERNS VERIFICATION (RETRY / CIRCUIT BREAKER / RATE LIMIT / FALLBACK)")
print("=" * 85)
print(f"Flaky Provider Recovery:    {res_recover}")
print(f"HTTP 401 Non-Retryable:     {res_abort}")
print(f"Circuit Breaker Cycle:      CLOSED -> OPEN -> HALF_OPEN -> CLOSED (State='{cb.state}')")
print("Rate Limiter Bucket (cap=2): 2 allowed, 3rd rejected -> PASSED.")
print("Graceful Fallback Policy:   When Circuit is OPEN, route transparently to local rule-based fallback.")
print("=" * 85)
"""))

    # -------------------------------------------------------------------------
    # SECTION 27: CACHING AND COST OPTIMIZATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

<a id="27-caching-and-cost-optimization"></a>
## 27. Caching and Cost Optimization

Caching avoids redundant LLM calls, slashing tail latency from seconds to $<1\text{ ms}$ and cutting token expenses:
* **Exact Prompt Cache:** Keys on hashed `(tenant_id, model_id, prompt_version, normalized_query)`.
* **Semantic Cache:** Embeds queries into a vector store and returns cached answers when cosine similarity $> 0.95$.
* **Embedding & Retrieval Cache:** Stores precomputed query vectors and top-$K$ document IDs.
* **TTL & Invalidation:** Policies change daily; entries must carry a Time-To-Live (`ttl_seconds`) and support versioned invalidation upon knowledge base edits.

> [!CAUTION]
> **Multi-Tenant Confidentiality Risk:** Never store personalized user records (account balances, health records) inside a globally shared cache key. Cache keys **must** include `tenant_id` / `user_id` or bypass caching completely for confidential scopes.
"""))

    cells.append(("code", r"""# Offline Response Cache with Tenant Isolation, TTL Expiration, and Manual Invalidation
import hashlib

class ResponseCache:
    '''Tenant-scoped exact response cache with TTL expiration and invalidation support.'''

    def __init__(self, default_ttl_s: float = 0.06):
        self.default_ttl_s = default_ttl_s
        self._store: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(tenant_id: str, prompt_version: str, query: str) -> str:
        norm = f"{tenant_id}::{prompt_version}::{query.strip().lower()}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def get(self, key: str) -> str | None:
        entry = self._store.get(key)
        if not entry:
            self.misses += 1
            return None
        if time.perf_counter() > entry["expires_at"]:
            del self._store[key]
            self.misses += 1
            return None
        self.hits += 1
        return entry["value"]

    def set(self, key: str, value: str, ttl_s: float | None = None) -> None:
        ttl = ttl_s if ttl_s is not None else self.default_ttl_s
        self._store[key] = {"value": value, "expires_at": time.perf_counter() + ttl}

    def invalidate(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

cache = ResponseCache(default_ttl_s=0.05)
k_t1 = cache.make_key("tenant_alpha", "v1.0", "What is P1 SLA?")
k_t2 = cache.make_key("tenant_beta", "v1.0", "What is P1 SLA?")
assert k_t1 != k_t2  # Tenant segregation enforced cleanly

miss_1 = cache.get(k_t1)
cache.set(k_t1, "P1 incident target is 15 minutes.")
hit_1 = cache.get(k_t1)
time.sleep(0.06)  # Expire TTL
miss_expired = cache.get(k_t1)

cache.set(k_t1, "Updated SLA: 10 minutes.")
invalidated = cache.invalidate(k_t1)
miss_inv = cache.get(k_t1)

assert miss_1 is None and hit_1 == "P1 incident target is 15 minutes."
assert miss_expired is None and invalidated is True and miss_inv is None

print("=" * 85)
print("RESPONSE CACHE LIFECYCLE AUDIT (TENANT KEY / HIT / TTL EXPIRATION / INVALIDATION)")
print("=" * 85)
print(f"Tenant Keys Distinct?:      {k_t1 != k_t2} (tenant_alpha='{k_t1}' vs tenant_beta='{k_t2}')")
print(f"Step 1 Initial Lookup:      {miss_1} (CACHE MISS)")
print(f"Step 2 Repeat Lookup:       '{hit_1}' (CACHE HIT)")
print(f"Step 3 After TTL Expiry:    {miss_expired} (EXPIRED -> CACHE MISS)")
print(f"Step 4 Manual Invalidate:   {invalidated} -> Next Lookup={miss_inv}")
print(f"Aggregate Cache Stats:      Hits={cache.hits}, Misses={cache.misses}")
print("=" * 85)
"""))

    # -------------------------------------------------------------------------
    # SECTION 28 & 29: PROMPT VERSIONING + DRIFT & CONTINUOUS EVALUATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

<a id="28-model-and-prompt-version-management"></a>
## 28. Model and Prompt Version Management

Prompt wording changes silently alter output format, safety refusal rates, and tool accuracy. Production teams version **all five artifacts together**: Model ID + Prompt Template + Evaluation Dataset + Tool Schemas + Guardrail Rules.
* **Canary Deployment & A/B Testing:** Route 5% of production traffic to `prompt-v2` alongside 95% on stable `prompt-v1`, comparing metrics before full rollout.
* **Instant Rollback:** Keep immutable prompt registry tags so any regression triggers zero-downtime rollback.

---

<a id="29-drift-and-continuous-evaluation"></a>
## 29. Drift and Continuous Evaluation

Even with frozen code, quality degrades over time due to:
* **Input / User Behavior Drift:** Users start sending longer multi-part codebases or new jargon.
* **Retrieval / Context Drift:** New documents ingested into RAG conflict with legacy passages.
* **Model Behavior Drift:** Hosted provider safety updates change refusal sensitivity unexpectedly.
* **Labelless Monitoring Caveat:** In live production, gold reference answers do not exist on incoming user requests; statistical shifts in query length, retrieval similarity scores, refusal spikes, and negative thumbs-down feedback signal the need to sample traces for **human evaluation and dataset refresh**.
"""))

    cells.append(("code", r"""# Prompt Version Registry A/B Regression + Drift Monitoring Simulation (Seed=42)
class PromptVersionManager:
    '''Versioned prompt registry enabling side-by-side offline regression comparisons.'''

    def __init__(self):
        self.versions: dict[str, dict[str, Any]] = {}

    def register(self, version_tag: str, template: str, model_id: str, active: bool = False) -> None:
        self.versions[version_tag] = {"template": template, "model_id": model_id, "active": active}

    def compare_versions(self, v_a: str, v_b: str, queries: list[str], eval_fn) -> pd.DataFrame:
        rows = []
        for q in queries:
            s_a = eval_fn(self.versions[v_a]["template"], q)
            s_b = eval_fn(self.versions[v_b]["template"], q)
            rows.append({"query": q[:35], f"{v_a}_score": s_a, f"{v_b}_score": s_b, "delta": round(s_b - s_a, 2)})
        return pd.DataFrame(rows)

pvm = PromptVersionManager()
pvm.register("v1.0_terse", "Answer briefly: {q}", "mock-llm-8b", active=True)
pvm.register("v2.0_strict_grounded", "Cite doc facts strictly in <=2 sentences: {q}", "mock-llm-8b", active=False)

def sim_prompt_evaluator(template: str, query: str) -> float:
    # Deterministic simulated score showing v2 grounded prompt improves citation discipline
    base = 0.72 if "terse" in template or "briefly" in template else 0.94
    return round(base - (0.04 if "SLA" in query and "briefly" in template else 0.0), 2)

ab_df = pvm.compare_versions("v1.0_terse", "v2.0_strict_grounded", [
    "What is P1 SLA target?", "Explain RAG overlap?", "Check log retention policy?"
], sim_prompt_evaluator)

# Continuous Drift Monitoring Simulation (Baseline vs Drifted Production Batch)
rng_drift = np.random.default_rng(42)
baseline_sim_scores = rng_drift.normal(loc=0.86, scale=0.05, size=200)
drifted_sim_scores = rng_drift.normal(loc=0.69, scale=0.08, size=200)  # Retrieval relevance degraded!

mean_shift = float(np.mean(drifted_sim_scores) - np.mean(baseline_sim_scores))
below_thresh_base = float((baseline_sim_scores < 0.70).mean())
below_thresh_curr = float((drifted_sim_scores < 0.70).mean())
drift_alert = abs(mean_shift) > 0.10 or below_thresh_curr > 0.25

assert drift_alert is True

print("=" * 85)
print("PROMPT VERSION REGRESSION TEST & DRIFT MONITORING AUDIT")
print("=" * 85)
print(ab_df.to_string(index=False))
print("-" * 85)
print(f"Baseline Mean Retrieval Score: {np.mean(baseline_sim_scores):.3f} | Low-Sim (<0.70) Rate: {below_thresh_base:.1%}")
print(f"Current  Mean Retrieval Score: {np.mean(drifted_sim_scores):.3f} | Low-Sim (<0.70) Rate: {below_thresh_curr:.1%}")
print(f"Mean Drift Shift:              {mean_shift:.3f} | DRIFT ALERT TRIGGERED: {drift_alert}")
print("=" * 85)

# Single-chart Matplotlib visualization (default style/colors preserved)
fig, ax = plt.subplots()
ax.hist(baseline_sim_scores, bins=20, alpha=0.6, label="Baseline Retrieval Sim")
ax.hist(drifted_sim_scores, bins=20, alpha=0.6, label="Drifted Batch Sim")
ax.set_title("Continuous Evaluation: Baseline vs Drifted Retrieval Similarity")
ax.set_xlabel("Cosine Similarity Score")
ax.set_ylabel("Query Count")
ax.legend()
plt.tight_layout()
plt.show()
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 7 ready: {len(get_cells())} cells.")
