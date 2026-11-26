"""
build_day86/module02_backend_fastapi_async_db.py
Part 2: Production Backend Development
Chapters 3, 4, and 5:
- Chapter 3: Building Production-Ready REST APIs with FastAPI
- Chapter 4: Asynchronous APIs and Background Task Processing
- Chapter 5: Database Engineering for AI Applications
"""

def get_cells():
    cells = []

    # Markdown Part 2 Intro & Chapter 3
    cells.append(('markdown', r"""---
# PART 2 — PRODUCTION BACKEND DEVELOPMENT

## Chapter 3: Building Production-Ready REST APIs with FastAPI

### 3.1 REST Architecture and API Fundamentals
An **Application Programming Interface (API)** is a formal contractual specification enabling discrete software entities to exchange data and invoke functionality securely across network boundaries.

The dominant paradigm for web-accessible AI services is **Representational State Transfer (REST)**:
- **Client-Server Separation**: Concerns between user interfaces and backend agent reasoning remain decoupled.
- **Statelessness**: Every request must carry all authentication, context, and parameters necessary to satisfy it; server memory does not retain conversational context between raw HTTP requests without explicit session tokens.
- **Uniform Interface**: Resource identification via standard Uniform Resource Identifiers (URIs), standard HTTP verbs, and self-descriptive representations (JSON).
- **Layered System**: The client cannot tell whether it is connected directly to the application server or to an intermediate proxy, CDN, or load balancer.

```
+----------------------------------------------------------------------------------------------------+
|                                    STANDARD HTTP METHODS & SEMANTICS                               |
|                                                                                                    |
|  Method   | CRUD Semantics | Idempotent? | Safe? | Typical Agentic AI Endpoint                     |
|  :------- | :------------- | :---------- | :---- | :---------------------------------------------- |
|  POST     | Create         | No          | No    | /api/v1/tasks (Submit new autonomous goal)      |
|  GET      | Read           | Yes         | Yes   | /api/v1/tasks/{id} (Check execution status)     |
|  PUT      | Replace        | Yes         | No    | /api/v1/tasks/{id} (Overwrite task config)       |
|  PATCH    | Partial Update | No / Yes    | No    | /api/v1/tasks/{id}/cancel (Update task status)  |
|  DELETE   | Remove         | Yes         | No    | /api/v1/tasks/{id} (Delete task history)        |
+----------------------------------------------------------------------------------------------------+
```

---

### 3.2 HTTP Status Codes for Agentic AI Systems
Proper status codes communicate execution state without parsing error messages:

- **200 OK**: Synchronous request completed successfully (e.g., retrieving metrics or a completed task).
- **201 Created**: A new resource was synchronously created.
- **202 Accepted**: The standard response for asynchronous agent submission. The task has been accepted, validated, and placed in the queue, but execution is not finished.
- **400 Bad Request**: Input payload violates validation rules (e.g., missing required fields, prompt exceeds maximum characters).
- **401 Unauthorized**: Authentication credentials are missing, expired, or invalid.
- **403 Forbidden**: Authenticated caller lacks permissions (e.g., standard user trying to trigger a cluster reboot).
- **404 Not Found**: Target `task_id` or session does not exist.
- **409 Conflict**: Duplicate idempotent request detected or concurrent state transition conflict.
- **422 Unprocessable Entity**: Syntactically valid JSON that fails semantic schema rules (Pydantic validation failure).
- **429 Too Many Requests**: Rate limit or token quota exceeded; should include a `Retry-After` header.
- **500 Internal Server Error**: Unhandled exception in application code.
- **503 Service Unavailable**: Upstream LLM provider or task queue is down; circuit breaker opened.

---

### 3.3 Core Enterprise API Requirements
A production agent API demands the following controls:
1. **Schema Validation**: Rejecting malformed prompts and malicious parameters before reaching the agent core.
2. **Correlation & Request IDs**: Generating a unique `X-Request-ID` UUID per HTTP call, propagated across all logs, traces, and worker processes.
3. **Structured Error Handling**: Returning standardized RFC 7807 problem details: `{"error_code": "ERR_01", "message": "...", "request_id": "..."}`.
4. **Health & Readiness Endpoints**:
   - `/healthz` (Liveness): Returns `200 OK` if the process is alive.
   - `/readyz` (Readiness): Returns `200 OK` only if the database, cache, and model providers are reachable.
5. **CORS & Middleware**: Controlling Cross-Origin Resource Sharing and injecting timing headers.
"""))

    # Chapter 3 Code: Framework-Independent API Implementation + Optional FastAPI Demonstration
    cells.append(('markdown', r"""### 3.4 Framework-Independent REST API Implementation
To ensure zero mandatory external dependencies, we first build a fully functional, framework-independent REST API controller supporting all 7 required endpoints:
1. `POST /api/v1/tasks` (Submit agent task)
2. `GET /api/v1/tasks/{id}` (Check task status)
3. `GET /api/v1/tasks/{id}/results` (Retrieve task results)
4. `GET /api/v1/tasks` (List previous tasks with pagination)
5. `POST /api/v1/tasks/{id}/cancel` (Cancel pending task)
6. `GET /api/v1/health` (Application health & readiness)
7. `GET /api/v1/metrics` (System performance metrics)

We then provide an optional FastAPI snippet showing how these patterns translate to FastAPI with Pydantic.
"""))

    cells.append(('code', r'''"""
Chapter 3: Framework-Independent REST API Controller
Supports schema validation, request tracing, pagination, error models, and health checks.
"""
from typing import Dict, Any, List, Optional
import time
import uuid
import json

class APIResponse:
    """Standardized API Response wrapper."""
    def __init__(self, status_code: int, data: Any = None, error: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None):
        self.status_code = status_code
        self.data = data
        self.error = error
        self.headers = headers or {}
        self.headers.setdefault("Content-Type", "application/json")

    def to_dict(self) -> Dict[str, Any]:
        payload = {"status": self.status_code}
        if self.error:
            payload["error"] = self.error
        else:
            payload["data"] = self.data
        return payload

class ProductionAgentAPI:
    """Enterprise REST API Controller for Agentic Operations."""
    def __init__(self):
        self.task_db: Dict[str, Dict[str, Any]] = {}
        self.request_count = 0
        self.start_time = time.time()

    def _validate_task_submission(self, payload: Dict[str, Any]) -> Optional[str]:
        """Validates input schema."""
        if not isinstance(payload, dict):
            return "Request body must be a valid JSON object."
        if "prompt" not in payload or not payload["prompt"].strip():
            return "Field 'prompt' is required and must not be empty."
        if len(payload["prompt"]) > 4000:
            return "Field 'prompt' exceeds maximum limit of 4000 characters."
        if "task_type" not in payload:
            return "Field 'task_type' is required (e.g., 'research', 'coding', 'analysis')."
        return None

    # Endpoint 1: Submit a new agent task
    def submit_task(self, payload: Dict[str, Any], request_id: Optional[str] = None) -> APIResponse:
        self.request_count += 1
        req_id = request_id or str(uuid.uuid4())
        
        err = self._validate_task_submission(payload)
        if err:
            return APIResponse(422, error={"code": "VALIDATION_ERROR", "detail": err, "request_id": req_id})
        
        task_id = f"task_{uuid.uuid4().hex[:10]}"
        task_record = {
            "task_id": task_id,
            "user_id": payload.get("user_id", "anonymous"),
            "task_type": payload["task_type"],
            "prompt": payload["prompt"],
            "status": "QUEUED",
            "created_at": time.time(),
            "updated_at": time.time(),
            "result": None,
            "error": None
        }
        self.task_db[task_id] = task_record
        return APIResponse(202, data={"task_id": task_id, "status": "QUEUED", "message": "Task accepted."},
                           headers={"X-Request-ID": req_id})

    # Endpoint 2: Check task status
    def get_task_status(self, task_id: str) -> APIResponse:
        self.request_count += 1
        task = self.task_db.get(task_id)
        if not task:
            return APIResponse(404, error={"code": "NOT_FOUND", "detail": f"Task {task_id} not found."})
        return APIResponse(200, data={
            "task_id": task["task_id"],
            "status": task["status"],
            "created_at": task["created_at"],
            "updated_at": task["updated_at"]
        })

    # Endpoint 3: Retrieve task results
    def get_task_results(self, task_id: str) -> APIResponse:
        self.request_count += 1
        task = self.task_db.get(task_id)
        if not task:
            return APIResponse(404, error={"code": "NOT_FOUND", "detail": f"Task {task_id} not found."})
        if task["status"] != "COMPLETED":
            return APIResponse(400, error={
                "code": "TASK_NOT_READY",
                "detail": f"Task is currently in state '{task['status']}', results unavailable."
            })
        return APIResponse(200, data={"task_id": task["task_id"], "result": task["result"]})

    # Endpoint 4: List previous tasks (with pagination)
    def list_tasks(self, page: int = 1, page_size: int = 10) -> APIResponse:
        self.request_count += 1
        page = max(1, page)
        page_size = min(max(1, page_size), 100)
        
        all_tasks = sorted(self.task_db.values(), key=lambda t: t["created_at"], reverse=True)
        total_items = len(all_tasks)
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        items = all_tasks[start_idx:end_idx]

        return APIResponse(200, data={
            "items": [{"task_id": t["task_id"], "task_type": t["task_type"], "status": t["status"]} for t in items],
            "pagination": {
                "page": page,
                "page_size": page_size,
                "total_items": total_items,
                "total_pages": (total_items + page_size - 1) // page_size if total_items > 0 else 0
            }
        })

    # Endpoint 5: Cancel a pending task
    def cancel_task(self, task_id: str) -> APIResponse:
        self.request_count += 1
        task = self.task_db.get(task_id)
        if not task:
            return APIResponse(404, error={"code": "NOT_FOUND", "detail": f"Task {task_id} not found."})
        if task["status"] in ("COMPLETED", "FAILED"):
            return APIResponse(409, error={
                "code": "CANNOT_CANCEL",
                "detail": f"Cannot cancel task already in terminal state '{task['status']}'."
            })
        task["status"] = "CANCELLED"
        task["updated_at"] = time.time()
        return APIResponse(200, data={"task_id": task_id, "status": "CANCELLED", "message": "Task cancelled successfully."})

    # Endpoint 6: Check application health
    def health_check(self) -> APIResponse:
        uptime = time.time() - self.start_time
        return APIResponse(200, data={
            "status": "healthy",
            "uptime_seconds": round(uptime, 2),
            "checks": {
                "database": "reachable",
                "task_queue": "operational",
                "model_gateway": "ready"
            }
        })

    # Endpoint 7: View basic system metrics
    def get_metrics(self) -> APIResponse:
        status_counts: Dict[str, int] = {}
        for t in self.task_db.values():
            s = t["status"]
            status_counts[s] = status_counts.get(s, 0) + 1
        return APIResponse(200, data={
            "total_requests": self.request_count,
            "total_tasks_tracked": len(self.task_db),
            "task_distribution": status_counts,
            "uptime_seconds": round(time.time() - self.start_time, 2)
        })

# Demonstration of the API Controller
api = ProductionAgentAPI()

# 1. Health check
print("[1] Health Check Response:", api.health_check().to_dict())

# 2. Submit valid task
res_submit = api.submit_task({
    "user_id": "dev_alex",
    "task_type": "research",
    "prompt": "Evaluate trade-offs between Kubernetes HPA and KEDA for event-driven agent scaling."
})
print("\n[2] Task Submission Response (HTTP 202):", res_submit.to_dict())
task_id = res_submit.data["task_id"]

# 3. Validation failure demonstration
res_invalid = api.submit_task({"task_type": "coding", "prompt": ""})
print("\n[3] Validation Error Response (HTTP 422):", res_invalid.to_dict())

# 4. Status check
print("\n[4] Status Check (HTTP 200):", api.get_task_status(task_id).to_dict())

# 5. Cancel task
print("\n[5] Cancel Pending Task:", api.cancel_task(task_id).to_dict())

# 6. Metrics
print("\n[6] System Metrics:", api.get_metrics().to_dict())
'''))

    # Markdown Chapter 4
    cells.append(('markdown', r"""---
## Chapter 4: Asynchronous APIs and Background Task Processing

### 4.1 Synchronous vs. Asynchronous Concurrency
Traditional Web APIs handle requests **synchronously**: an OS thread or worker process blocks while waiting for I/O operations (database queries, network sockets, LLM inference). If an autonomous agent performs 5 sequential tool calls taking 30 seconds total, a synchronous server with 8 workers exhausts its entire capacity handling just 8 simultaneous users.

```
Synchronous Blocking (Thread-per-request):
Client 1 ----[ Wait 30s LLM ]------------------------> (Worker 1 blocked)
Client 2 ----[ Wait 30s LLM ]------------------------> (Worker 2 blocked)
Client 3 ----[ Wait 30s LLM ]------------------------> (Worker 3 blocked)
Client 9 ----[ WAITING IN QUEUE / TIMEOUT! ]---------> (All threads saturated)

Asynchronous Event Loop (asyncio) + Worker Pool:
Client 1 ----[ Submit Task ] -> HTTP 202 Accepted (0.01s)
Client 2 ----[ Submit Task ] -> HTTP 202 Accepted (0.01s)
Client 3 ----[ Submit Task ] -> HTTP 202 Accepted (0.01s)
          \
           --> [ Task Queue / Redis ] ---> [ Horizontally Scalable Workers ]
```

---

### 4.2 Python Concurrency Primitives
- **`asyncio` (Cooperative Multitasking)**: Single-threaded event loop yielding control via `await` during I/O operations. Ideal for network-bound workloads (HTTP requests, LLM streaming, database reads).
- **`threading` (Preemptive Multitasking)**: Operating system threads running in the same process. Bound by Python's Global Interpreter Lock (GIL) for CPU-bound computations, but effective for blocking network libraries.
- **`multiprocessing` (True Parallelism)**: Distinct OS processes with separate memory spaces and individual GILs. Essential for heavy local compute (local embedding generation, tokenization, image transformations).
- **`concurrent.futures`**: High-level abstraction providing `ThreadPoolExecutor` and `ProcessPoolExecutor` with `Future` objects.

---

### 4.3 Production Background Task Architecture
When scaling agentic systems to production:
1. **API Tier (Ingestion)**: Handles authentication, validation, and enqueues tasks. Never blocks on agent execution.
2. **Message Broker**: Buffers tasks durably.
   - *Celery + Redis/RabbitMQ*: Traditional standard for Python background jobs; rich retry semantics.
   - *Redis Queue (RQ)*: Lightweight alternative for simple Python queues.
   - *Apache Kafka / AWS SQS*: Distributed event streaming for high-throughput, multi-service event pipelines.
3. **Worker Tier**: Dedicated consumer processes pulling tasks from the broker, instantiating the agent execution graph, and updating state stores.
"""))

    # Chapter 4 Code: Simulated Asynchronous Worker Pipeline
    cells.append(('code', r'''"""
Chapter 4: Simulated Asynchronous Background Task Processing Pipeline
Demonstrates: Queue-based decoupling, worker threads, state tracking, and thread-safe results.
"""
import queue
import threading
import time
import uuid
from typing import Dict, Any, Optional

class AsyncTaskQueue:
    """Thread-safe queue with persistent in-memory job state."""
    def __init__(self):
        self._work_queue: queue.Queue = queue.Queue()
        self._task_registry: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def enqueue(self, task_type: str, payload: Dict[str, Any]) -> str:
        task_id = f"job_{uuid.uuid4().hex[:8]}"
        record = {
            "task_id": task_id,
            "task_type": task_type,
            "payload": payload,
            "status": "QUEUED",
            "enqueued_at": time.time(),
            "started_at": None,
            "completed_at": None,
            "result": None,
            "error": None
        }
        with self._lock:
            self._task_registry[task_id] = record
        self._work_queue.put(record)
        return task_id

    def get_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            task = self._task_registry.get(task_id)
            return dict(task) if task else None

    def _update_task(self, task_id: str, **kwargs):
        with self._lock:
            if task_id in self._task_registry:
                self._task_registry[task_id].update(kwargs)

class AgentWorker(threading.Thread):
    """Background worker daemon executing tasks from the queue."""
    def __init__(self, worker_id: str, task_queue: AsyncTaskQueue, shutdown_event: threading.Event):
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self.task_queue = task_queue
        self.shutdown_event = shutdown_event
        self.jobs_completed = 0

    def run(self):
        while not self.shutdown_event.is_set():
            try:
                # Non-blocking poll with timeout to allow clean shutdown
                job = self.task_queue._work_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            task_id = job["task_id"]
            self.task_queue._update_task(task_id, status="RUNNING", started_at=time.time())
            
            # Execute autonomous task workload
            try:
                time.sleep(0.08)  # Simulated LLM + Tool latency
                result_payload = {
                    "worker": self.worker_id,
                    "processed_task": job["task_type"],
                    "output": f"Agent generated synthesis for: '{job['payload'].get('input')}'",
                    "execution_time_ms": 80
                }
                self.task_queue._update_task(
                    task_id,
                    status="COMPLETED",
                    completed_at=time.time(),
                    result=result_payload
                )
                self.jobs_completed += 1
            except Exception as e:
                self.task_queue._update_task(
                    task_id,
                    status="FAILED",
                    completed_at=time.time(),
                    error=str(e)
                )
            finally:
                self.task_queue._work_queue.task_done()

# Simulation Execution
queue_mgr = AsyncTaskQueue()
shutdown_flag = threading.Event()

# Spawn a pool of 3 background workers
workers = [AgentWorker(f"worker_{i}", queue_mgr, shutdown_flag) for i in range(3)]
for w in workers:
    w.start()

# Submit 5 concurrent agent tasks
submitted_ids = []
for i in range(5):
    tid = queue_mgr.enqueue(
        task_type="code_refactoring",
        payload={"input": f"Module_{i}: Optimize database connection pooling"}
    )
    submitted_ids.append(tid)

print(f"[*] Enqueued 5 tasks. Immediate check on {submitted_ids[0]}:")
print("    Initial Status:", queue_mgr.get_status(submitted_ids[0])["status"])

# Wait for queue processing to complete
queue_mgr._work_queue.join()
shutdown_flag.set()
for w in workers:
    w.join()

print("\n[*] All background tasks completed across worker pool:")
for tid in submitted_ids:
    st = queue_mgr.get_status(tid)
    elapsed = st["completed_at"] - st["enqueued_at"]
    print(f"    - [{st['status']}] Task {tid} by {st['result']['worker']} in {elapsed*1000:.1f}ms")
'''))

    # Markdown Chapter 5
    cells.append(('markdown', r"""---
## Chapter 5: Database Engineering for AI Applications

### 5.1 Storage Requirements for Enterprise Agentic Systems
Agentic AI products demand diverse, polyglot persistence models:

1. **Relational Databases (PostgreSQL / SQLite)**:
   - *Role*: The source of truth for structured transactional state.
   - *Entities*: Users, Tenants, Sessions, Tasks, Approval Gates, Financial Invoices, and Audit Logs.
   - *Properties*: Strict ACID guarantees, schema enforcement, relational joins, foreign key integrity.

2. **NoSQL & Document Stores (MongoDB, DynamoDB)**:
   - *Role*: Unstructured or semi-structured state.
   - *Entities*: Dynamic JSON payloads, arbitrary tool outputs, raw LLM context dumps.

3. **In-Memory Key-Value Stores (Redis)**:
   - *Role*: Low-latency ephemeral data.
   - *Entities*: Short-term conversational memory buffers, semantic prompt cache, rate-limiting tokens, pub/sub channels.

4. **Vector Databases (Qdrant, pgvector, Milvus, Chroma)**:
   - *Role*: High-dimensional vector indexing for semantic similarity search.
   - *Entities*: Document embeddings, memory embeddings, tool metadata embeddings.

5. **Object Storage (AWS S3, MinIO, Azure Blob)**:
   - *Role*: Unstructured binary artifacts.
   - *Entities*: Exported PDF reports, fine-tuned model checkpoints, ingested datasets.

---

### 5.2 Relational Schema Design: 9 Core Production Tables
To support comprehensive agent traceability, we design a normalized SQLite schema comprising 9 tables:
- `users`: User identity and account metadata.
- `agent_sessions`: Multi-turn conversational sessions.
- `agent_tasks`: Discrete autonomous tasks submitted by users.
- `task_results`: Synthesized outputs and evaluations.
- `tool_executions`: Granular logs of every external tool invocation.
- `agent_messages`: Full conversational message history (user, assistant, tool, system).
- `memory_records`: Long-term semantic and episodic memory items.
- `approval_requests`: Human-in-the-loop sign-off records for high-risk actions.
- `audit_logs`: Immutable compliance audit trail.

---

### 5.3 SQL Security: Parameterized Queries vs. SQL Injection
Never concatenate raw strings into SQL queries. An attacker could craft a prompt injection that extracts database tables:
```python
# VULNERABLE TO SQL INJECTION:
query = f"SELECT * FROM users WHERE user_id = '{user_input}'"

# SECURE PARAMETERIZED QUERY:
cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_input,))
```
"""))

    # Chapter 5 Code: SQLite Persistence Layer Implementation
    cells.append(('code', r'''"""
Chapter 5: SQLite Enterprise Persistence Layer
Implements 9 production tables, parameterized queries, transactions, indexes, and state recovery.
"""
import sqlite3
import time
import json
from typing import Dict, Any, List, Optional, Tuple

class ProductionDatabaseManager:
    """Enterprise SQLite Database Manager for Agent Operations."""
    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        """Initializes the 9 core production tables with proper constraints and indexes."""
        with self._conn:
            self._conn.executescript("""
            -- 1. Users Table
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                created_at REAL NOT NULL
            );

            -- 2. Agent Sessions Table
            CREATE TABLE IF NOT EXISTS agent_sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            -- 3. Agent Tasks Table
            CREATE TABLE IF NOT EXISTS agent_tasks (
                task_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                priority INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES agent_sessions(session_id)
            );

            -- 4. Task Results Table
            CREATE TABLE IF NOT EXISTS task_results (
                result_id TEXT PRIMARY KEY,
                task_id TEXT UNIQUE NOT NULL,
                output_text TEXT NOT NULL,
                metrics_json TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY (task_id) REFERENCES agent_tasks(task_id)
            );

            -- 5. Tool Executions Table
            CREATE TABLE IF NOT EXISTS tool_executions (
                execution_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                input_params_json TEXT NOT NULL,
                output_result_json TEXT NOT NULL,
                execution_time_ms REAL NOT NULL,
                status TEXT NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY (task_id) REFERENCES agent_tasks(task_id)
            );

            -- 6. Agent Messages Table
            CREATE TABLE IF NOT EXISTS agent_messages (
                message_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER DEFAULT 0,
                created_at REAL NOT NULL,
                FOREIGN KEY (session_id) REFERENCES agent_sessions(session_id)
            );

            -- 7. Memory Records Table
            CREATE TABLE IF NOT EXISTS memory_records (
                memory_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'fact',
                created_at REAL NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            -- 8. Approval Requests Table
            CREATE TABLE IF NOT EXISTS approval_requests (
                approval_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                action_name TEXT NOT NULL,
                details_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                approved_by TEXT,
                decision_timestamp REAL,
                created_at REAL NOT NULL,
                FOREIGN KEY (task_id) REFERENCES agent_tasks(task_id)
            );

            -- 9. Audit Logs Table
            CREATE TABLE IF NOT EXISTS audit_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_id TEXT NOT NULL,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                timestamp REAL NOT NULL,
                metadata_json TEXT
            );

            -- Indexes for Optimized Query Performance
            CREATE INDEX IF NOT EXISTS idx_tasks_session ON agent_tasks(session_id);
            CREATE INDEX IF NOT EXISTS idx_tasks_status ON agent_tasks(status);
            CREATE INDEX IF NOT EXISTS idx_tool_task ON tool_executions(task_id);
            CREATE INDEX IF NOT EXISTS idx_messages_session ON agent_messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_memory_user ON memory_records(user_id, memory_key);
            """)

    # 1. User CRUD
    def create_user(self, user_id: str, username: str, email: str, role: str = "user"):
        with self._conn:
            self._conn.execute(
                "INSERT INTO users (user_id, username, email, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, username, email, role, time.time())
            )

    # 2. Session & Task Creation with Transaction Rollback Safety
    def create_task_with_session(self, user_id: str, session_id: str, task_id: str, task_type: str):
        """Creates session and task atomically within a single ACID transaction."""
        now = time.time()
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT OR IGNORE INTO agent_sessions (session_id, user_id, title, status, created_at) VALUES (?, ?, ?, ?, ?)",
                    (session_id, user_id, f"Session for {task_type}", "active", now)
                )
                self._conn.execute(
                    "INSERT INTO agent_tasks (task_id, session_id, task_type, status, priority, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (task_id, session_id, task_type, "PENDING", 1, now, now)
                )
                self._conn.execute(
                    "INSERT INTO audit_logs (actor_id, action, entity_type, entity_id, timestamp, metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                    (user_id, "CREATE_TASK", "agent_tasks", task_id, now, json.dumps({"type": task_type}))
                )
        except sqlite3.Error as e:
            # Transaction automatically rolled back by context manager
            print(f"[DB Error] Atomic transaction failed: {e}")
            raise

    # 3. Tool Execution Record
    def record_tool_execution(self, execution_id: str, task_id: str, tool_name: str, 
                              params: Dict[str, Any], result: Dict[str, Any], duration_ms: float, status: str = "SUCCESS"):
        now = time.time()
        with self._conn:
            self._conn.execute(
                """INSERT INTO tool_executions 
                   (execution_id, task_id, tool_name, input_params_json, output_result_json, execution_time_ms, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (execution_id, task_id, tool_name, json.dumps(params), json.dumps(result), duration_ms, status, now)
            )

    # 4. Joins: Fetching Complete Task Execution Graph
    def get_task_full_context(self, task_id: str) -> Optional[Dict[str, Any]]:
        cursor = self._conn.cursor()
        cursor.execute("""
            SELECT t.task_id, t.task_type, t.status AS task_status, s.user_id, s.session_id,
                   r.output_text, r.metrics_json
            FROM agent_tasks t
            JOIN agent_sessions s ON t.session_id = s.session_id
            LEFT JOIN task_results r ON t.task_id = r.task_id
            WHERE t.task_id = ?
        """, (task_id,))
        task_row = cursor.fetchone()
        if not task_row:
            return None

        # Fetch associated tool executions
        cursor.execute("SELECT tool_name, status, execution_time_ms FROM tool_executions WHERE task_id = ?", (task_id,))
        tool_rows = cursor.fetchall()

        return {
            "task_id": task_row["task_id"],
            "user_id": task_row["user_id"],
            "session_id": task_row["session_id"],
            "status": task_row["task_status"],
            "output": task_row["output_text"],
            "tools_called": [dict(r) for r in tool_rows]
        }

# Database Demonstration & Verification
db = ProductionDatabaseManager()

# Populate sample records
db.create_user("u_101", "sarah_architect", "sarah@enterprise.ai", role="admin")
db.create_task_with_session("u_101", "sess_900", "task_501", "cloud_migration_plan")
db.record_tool_execution(
    execution_id="exec_001",
    task_id="task_501",
    tool_name="aws_cost_explorer",
    params={"time_period": "30d"},
    result={"total_spend": 14200.50, "currency": "USD"},
    duration_ms=45.2
)

# Fetch joined execution graph
context = db.get_task_full_context("task_501")
print("[*] Successfully persisted and queried agent context from SQLite:")
print(json.dumps(context, indent=2))
'''))

    return cells
