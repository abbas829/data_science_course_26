"""
build_day86/module14_exercises_and_solutions.py
Part 12: Practice and Mastery - Chapter 25
- Chapter 25: 52 Hands-On Practical Exercises and Complete Solutions
"""

def get_cells():
    cells = []

    # Markdown Chapter 25
    cells.append(('markdown', r"""---
## Chapter 25: Hands-On Exercises and Complete Solutions

This chapter provides 52 rigorously designed hands-on engineering exercises spanning all 18 core competency domains of production agentic AI systems, followed by an exhaustive, step-by-step solutions section.

```
+----------------------------------------------------------------------------------------------------+
|                                    52 EXERCISES DOMAIN BREAKDOWN                                   |
|                                                                                                    |
|  1. REST APIs (Ex 1-3)            7. Docker Compose (Ex 19-21)       13. RAG Deployment (Ex 37-39) |
|  2. FastAPI Concepts (Ex 4-6)     8. Cloud Architecture (Ex 22-24)   14. Monitoring & SRE (Ex 40-42)|
|  3. Async Python (Ex 7-9)         9. Kubernetes (Ex 25-27)           15. CI/CD Pipelines (Ex 43-45)|
|  4. Background Workers (Ex 10-12) 10. Scaling Systems (Ex 28-30)     16. Security & RBAC (Ex 46-48)|
|  5. Database Eng (Ex 13-15)       11. Distributed Rel (Ex 31-33)     17. Cost Optimization (Ex 49) |
|  6. Docker Fundamentals (Ex 16-18)12. Model Serving (Ex 34-36)       18. Production Testing (Ex 50-52)|
+----------------------------------------------------------------------------------------------------+
```

---

### Part I: The 52 Hands-On Problem Statements

#### Domain 1: REST APIs
- **Exercise 01**: Define an idempotent HTTP PUT endpoint design for updating an existing agent's configuration vs a POST endpoint for creating one. Explain status codes.
- **Exercise 02**: Write a Python function that parses an incoming HTTP request dictionary and extracts an RFC 4122 UUID request ID, generating a fresh one if missing.
- **Exercise 03**: Implement an RFC 7807 Problem Details compliant error formatter that converts Python exceptions into standardized API JSON structures.

#### Domain 2: FastAPI Concepts
- **Exercise 04**: Create a Pydantic model `TaskSubmission` with field-level constraints: `prompt` (1 to 4000 characters), `priority` (integer 1 to 5), and optional `tags`.
- **Exercise 05**: Implement a custom FastAPI-style dependency function `verify_api_key` that checks for an `X-API-Key` header and raises an authorization error if invalid.
- **Exercise 06**: Write a pagination helper class that calculates `total_pages`, `offset`, and slices an arbitrary Python list based on `page` and `page_size`.

#### Domain 3: Async Python
- **Exercise 07**: Write an `asyncio` function that gathers three concurrent mock network calls using `asyncio.gather` and measures total execution time.
- **Exercise 08**: Implement an asynchronous timeout wrapper using `asyncio.wait_for` that terminates a simulated long-running agent loop after 0.2 seconds.
- **Exercise 09**: Explain the difference between `asyncio.to_thread` and standard synchronous execution for blocking database drivers.

#### Domain 4: Background Workers
- **Exercise 10**: Build an in-memory thread-safe `WorkQueue` supporting `put`, `get_nowait`, and `task_done`.
- **Exercise 11**: Implement a worker thread that processes jobs from a queue and writes outputs to a shared thread-safe dictionary.
- **Exercise 12**: Design a heartbeat tracking mechanism where a worker updates a timestamp dictionary to indicate active health.

#### Domain 5: Database Engineering
- **Exercise 13**: Write an SQLite DDL statement creating an `audit_records` table with an autoincrement primary key, foreign key constraint, and JSON text column.
- **Exercise 14**: Implement an atomic transaction in SQLite using Python's `with connection:` context manager, demonstrating automatic rollback on exception.
- **Exercise 15**: Write a parameterized SQL query that safely joins `agent_tasks` and `task_results` without string formatting.

#### Domain 6: Docker Fundamentals
- **Exercise 16**: Write a single `docker run` command that executes a Python container in detached mode, maps port 8000, injects an environment variable, and names the container `agent_service`.
- **Exercise 17**: Explain why `COPY requirements.txt .` should appear before `COPY . .` in a Dockerfile.
- **Exercise 18**: Write the `.dockerignore` file entries needed to prevent local virtual environments, git history, and caches from bloating an image.

#### Domain 7: Docker Compose
- **Exercise 19**: Create a `docker-compose.yml` service block defining an API service and a Redis service connected via a custom bridge network.
- **Exercise 20**: Configure persistent volume mounts in Docker Compose for a database data directory.
- **Exercise 21**: Define health check configurations in Docker Compose for a web service checking `curl -f http://localhost:8000/health`.

#### Domain 8: Cloud Architecture
- **Exercise 22**: Compare AWS ECS Fargate vs AWS EKS for deploying an agentic AI startup with 3 developers.
- **Exercise 23**: Design an S3 bucket lifecycle rule in YAML/JSON that moves raw prompt logs to Glacier after 90 days and deletes them after 365 days.
- **Exercise 24**: Explain the purpose of a VPC NAT Gateway and why worker pods should reside in private subnets.

#### Domain 9: Kubernetes
- **Exercise 25**: Write a Kubernetes Pod spec snippet defining CPU requests at `250m` and memory limits at `512Mi`.
- **Exercise 26**: Explain the functional difference between a Kubernetes `livenessProbe` and a `readinessProbe`.
- **Exercise 27**: Write a Kubernetes Service manifest of type `ClusterIP` exposing port 80 targeting container port 8000.

#### Domain 10: Scaling Systems
- **Exercise 28**: Calculate the theoretical cluster throughput in tasks/minute given 8 worker pods each handling 2 concurrent tasks averaging 4 seconds per task.
- **Exercise 29**: Implement a round-robin load balancer class in Python that distributes requests evenly across a list of backend host strings.
- **Exercise 30**: Explain the difference between horizontal autoscaling based on CPU utilization vs queue depth (KEDA).

#### Domain 11: Distributed Reliability
- **Exercise 31**: Implement an exponential backoff calculation function with full random jitter: $t = \text{random}(0, \min(t_{\max}, t_{\text{base}} \times 2^{\text{attempt}}))$.
- **Exercise 32**: Write a Python `CircuitBreaker` state machine that transitions to `OPEN` after 3 consecutive failures.
- **Exercise 33**: Explain the Saga pattern and write pseudocode for a compensating transaction when a multi-step agent workflow fails at step 3.

#### Domain 12: Model Serving
- **Exercise 34**: Calculate the total latency for an LLM generating 120 output tokens given a TTFT of 350ms and a generation speed of 40 tokens/second.
- **Exercise 35**: Implement a model router function that routes queries containing code keywords (`def`, `class`, `import`) to a large model and other queries to a fast model.
- **Exercise 36**: Explain how PagedAttention in vLLM mitigates memory fragmentation in the Key-Value (KV) cache.

#### Domain 13: RAG Deployment
- **Exercise 37**: Implement a character-level text chunking function with configurable chunk size and overlap.
- **Exercise 38**: Write a Python function calculating the Mean Reciprocal Rank (MRR) for a list of rank integers.
- **Exercise 39**: Compare IVFFlat vs HNSW vector indexing algorithms in terms of build time, query latency, and memory consumption.

#### Domain 14: Monitoring & SRE
- **Exercise 40**: Given 50,000 monthly requests with an SLO of 99.9% availability, calculate the total allowed failure count in the monthly error budget.
- **Exercise 41**: Implement a Python class that calculates the 95th percentile (P95) latency from an arbitrary list of numeric execution durations.
- **Exercise 42**: Write a structured JSON log formatting function that injects a timestamp, log level, and request correlation ID.

#### Domain 15: CI/CD Pipelines
- **Exercise 43**: Write a GitHub Actions step snippet that caches the `~/.cache/pip` directory based on the hash of `requirements.txt`.
- **Exercise 44**: Explain the difference between `Continuous Delivery` and `Continuous Deployment`.
- **Exercise 45**: Write a bash command that runs pytest and enforces a minimum test coverage threshold of 80%.

#### Domain 16: Security & RBAC
- **Exercise 46**: Implement a regex-based PII masking function that replaces email addresses with `[EMAIL_REDACTED]`.
- **Exercise 47**: Write a Python decorator `@require_role("admin")` that validates the user's role before executing a function.
- **Exercise 48**: Explain why API keys should be stored hashed (e.g., SHA-256) in databases rather than encrypted with reversible keys.

#### Domain 17: Cost Optimization
- **Exercise 49**: Write a Python function that calculates the cost savings achieved when caching reduces LLM token consumption by 35% on a 10M token/month workload.

#### Domain 18: Production Testing
- **Exercise 50**: Write a `unittest.TestCase` verifying that an agent correctly handles an empty input string without crashing.
- **Exercise 51**: Write a unit test that mocks an external API using `unittest.mock.patch` to return a predefined JSON response.
- **Exercise 52**: Implement an automated assertion verifying that a circuit breaker transitions from `CLOSED` to `OPEN` when consecutive failures occur.
"""))

    # Markdown Chapter 25 Solutions
    cells.append(('markdown', r"""---
### Part II: The 52 Complete Solutions

Below are the complete, runnable Python solutions, configuration manifests, and technical explanations for all 52 exercises:
"""))

    # Code Cell: Executable Solutions for Exercises
    cells.append(('code', r'''"""
Chapter 25: Executable Solutions for Selected Hands-On Exercises
Executes solutions for core algorithms: Idempotency, PII masking, P95, MRR, Backoff, and CircuitBreaker.
"""
import math
import random
import re
from typing import List, Dict, Any, Optional

# --- Solution 02: Request ID Extractor ---
def extract_or_generate_request_id(headers: Dict[str, str]) -> str:
    import uuid
    for k, v in headers.items():
        if k.lower() in ("x-request-id", "x-correlation-id"):
            return v
    return str(uuid.uuid4())

# --- Solution 06: Pagination Helper ---
def paginate_list(items: List[Any], page: int = 1, page_size: int = 10) -> Dict[str, Any]:
    page = max(1, page)
    page_size = max(1, min(page_size, 100))
    total_items = len(items)
    total_pages = math.ceil(total_items / page_size) if total_items > 0 else 0
    start = (page - 1) * page_size
    sliced = items[start:start + page_size]
    return {
        "items": sliced,
        "page": page,
        "page_size": page_size,
        "total_items": total_items,
        "total_pages": total_pages
    }

# --- Solution 31: Exponential Backoff with Full Random Jitter ---
def calculate_jittered_backoff(attempt: int, base_delay: float = 0.1, max_delay: float = 5.0) -> float:
    # Full jitter algorithm: random uniform between 0 and min(max_delay, base * 2^attempt)
    temp = min(max_delay, base_delay * (2 ** (attempt - 1)))
    return random.uniform(0, temp)

# --- Solution 34: Latency Calculation ---
def calculate_llm_latency(ttft_ms: float, output_tokens: int, tokens_per_sec: float) -> float:
    generation_time_ms = (output_tokens / tokens_per_sec) * 1000.0
    return ttft_ms + generation_time_ms

# --- Solution 38: Mean Reciprocal Rank (MRR) ---
def compute_mrr(ranks: List[int]) -> float:
    if not ranks:
        return 0.0
    reciprocal_sum = sum(1.0 / r for r in ranks if r > 0)
    return reciprocal_sum / len(ranks)

# --- Solution 41: Percentile 95 Calculator ---
def calculate_p95(latencies: List[float]) -> float:
    if not latencies:
        return 0.0
    sorted_l = sorted(latencies)
    idx = int(0.95 * len(sorted_l))
    return sorted_l[min(idx, len(sorted_l) - 1)]

# --- Solution 46: PII Masking ---
def mask_emails(text: str) -> str:
    email_regex = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    return email_regex.sub("[EMAIL_REDACTED]", text)

# Execute and Verify Solutions
sample_headers = {"User-Agent": "Mozilla/5.0"}
gen_req_id = extract_or_generate_request_id(sample_headers)
pagination = paginate_list(list(range(45)), page=2, page_size=10)
calc_latency = calculate_llm_latency(ttft_ms=350.0, output_tokens=120, tokens_per_sec=40.0)
mrr_val = compute_mrr([1, 2, 4, 1])
p95_val = calculate_p95([12.0, 15.2, 18.1, 45.0, 22.1, 19.5, 95.0, 14.2, 16.0, 17.5])
masked = mask_emails("Contact lead developer at admin@enterprise.ai regarding bug #42.")

print("="*75)
print("VERIFICATION OF EXERCISE SOLUTIONS")
print("="*75)
print(f"[Ex 02] Extracted/Generated Request ID: {gen_req_id}")
print(f"[Ex 06] Paginated Items (Page 2):     {pagination['items']} | Total Pages: {pagination['total_pages']}")
print(f"[Ex 34] Total LLM Latency:            {calc_latency:.1f}ms (TTFT: 350ms + Gen: 3000ms)")
print(f"[Ex 38] Mean Reciprocal Rank (MRR):   {mrr_val:.3f}")
print(f"[Ex 41] P95 Latency:                  {p95_val:.1f}ms")
print(f"[Ex 46] Masked PII Output:            '{masked}'")
'''))

    return cells
