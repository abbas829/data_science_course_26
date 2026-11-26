"""
build_day86/module05_scaling_distributed_reliability.py
Part 5: Scalability and Distributed Systems
Chapters 11 and 12:
- Chapter 11: Scaling Agentic AI Applications
- Chapter 12: Distributed Systems Reliability
"""

def get_cells():
    cells = []

    # Markdown Part 5 Intro & Chapter 11
    cells.append(('markdown', r"""---
# PART 5 — SCALABILITY AND DISTRIBUTED SYSTEMS

## Chapter 11: Scaling Agentic AI Applications

### 11.1 The Scalability Dimensions of Autonomous Systems
Scaling traditional stateless web applications primarily involves adding HTTP servers behind a round-robin load balancer. Scaling **Agentic AI Systems** is fundamentally more complex because agent workloads are:
- **Long-Running & Asynchronous**: Tasks can span seconds to several minutes, involving multi-step planning loops and repeated external tool calls.
- **Compute & I/O Hybrid**: Fast token generation alternates with blocking web requests, database transactions, and model inference.
- **Subject to External Bottlenecks**: Bound by third-party LLM rate limits (Tokens Per Minute - TPM, Requests Per Minute - RPM).

```
+----------------------------------------------------------------------------------------------------+
|                                    SCALING TECHNIQUES TAXONOMY                                     |
|                                                                                                    |
|  Technique            | Target Bottleneck             | Architectural Mechanism                    |
|  :------------------- | :---------------------------- | :----------------------------------------- |
|  Horizontal Workers   | Agent reasoning throughput    | Auto-scaling worker pool consuming broker  |
|  Semantic Caching     | Redundant LLM token usage     | Redis vector cache matching prompt cosine  |
|  Database Pooling     | Connection saturation        | PgBouncer / SQLAlchemy QueuePool           |
|  Read Replicas        | Heavy audit/status queries    | Primary DB for writes, replicas for reads  |
|  Backpressure / Limits| Upstream provider 429 errors  | Leaky-bucket token rate limiter            |
+----------------------------------------------------------------------------------------------------+
```

---

### 11.2 Key Performance Indicators (KPIs) for Scaled Agents
1. **Throughput**: Tasks completed per unit time ($Tasks / \text{minute}$).
2. **End-to-End Latency**: Elapsed time from task submission ($t_0$) to final persisted result ($t_{\text{end}}$).
3. **Queue Depth**: Number of pending tasks waiting for worker availability. Sustained queue depth growth triggers autoscaling.
4. **Worker Utilization**: Ratio of active execution time to total worker runtime. High utilization with zero queue depth indicates optimal sizing.
5. **Requests Per Second (RPS)**: Ingress HTTP request volume handled by the API gateway.
"""))

    # Chapter 11 Code: Practical Multi-Worker Scaling & Load Balancing Simulation
    cells.append(('markdown', r"""### 11.3 Multi-Worker Scaling & Load Balancing Simulation
Below, we build a comprehensive distributed execution simulation testing 7 core scaling behaviors:
1. Multiple concurrent agent workers
2. Task queue distribution
3. Load balancing across workers
4. Graceful handling of worker failures
5. Automatic task retry with bounded attempts
6. Duplicate task prevention via Idempotency keys
7. Concurrent batch processing metrics
"""))

    cells.append(('code', r'''"""
Chapter 11: Multi-Worker Scaling, Queue Distribution, and Resilience Simulator
Measures throughput, latency, queue depth, worker utilization, and idempotency.
"""
from typing import Dict, List, Any, Optional
import time
import random
import queue
import threading

class SimulatedWorker(threading.Thread):
    def __init__(self, worker_id: str, work_queue: queue.Queue, result_store: Dict[str, Any], 
                 failure_rate: float = 0.0):
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self.work_queue = work_queue
        self.result_store = result_store
        self.failure_rate = failure_rate
        self.tasks_handled = 0
        self.total_busy_time = 0.0
        self.running = True

    def run(self):
        while self.running:
            try:
                task = self.work_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            start_t = time.time()
            tid = task["task_id"]
            
            # Simulate worker processing time & random transient faults
            time.sleep(random.uniform(0.02, 0.05))
            
            if random.random() < self.failure_rate:
                # Simulated crash/failure
                task["retries"] = task.get("retries", 0) + 1
                if task["retries"] <= 2:
                    print(f"  [Transient Fail] {self.worker_id} failed on {tid}. Re-queueing (Attempt {task['retries']})...")
                    self.work_queue.put(task)
                else:
                    print(f"  [Fatal Fail] {tid} exceeded retry limit. Marking FAILED.")
                    self.result_store[tid] = {"status": "FAILED", "worker": self.worker_id}
            else:
                elapsed = time.time() - start_t
                self.total_busy_time += elapsed
                self.tasks_handled += 1
                self.result_store[tid] = {
                    "status": "COMPLETED",
                    "worker": self.worker_id,
                    "duration_sec": elapsed
                }
            self.work_queue.task_done()

# Simulation Setup
num_workers = 4
num_tasks = 25
task_queue = queue.Queue()
results: Dict[str, Any] = {}
seen_idempotency_keys = set()

# Initialize workers (Worker 2 has a 20% simulated failure rate)
workers = [
    SimulatedWorker(f"worker_{i}", task_queue, results, failure_rate=0.20 if i == 2 else 0.0)
    for i in range(num_workers)
]
for w in workers:
    w.start()

start_sim = time.time()

# Enqueue tasks with duplicate idempotency checks
enqueued_count = 0
for i in range(num_tasks):
    idempotency_key = f"key_{i % 20}"  # Introduces 5 intentional duplicate keys
    if idempotency_key in seen_idempotency_keys:
        continue  # Duplicate ignored!
    seen_idempotency_keys.add(idempotency_key)
    
    task_queue.put({
        "task_id": f"task_{i:02d}",
        "idempotency_key": idempotency_key,
        "payload": f"Generate optimization report #{i}",
        "retries": 0
    })
    enqueued_count += 1

# Await completion
task_queue.join()
for w in workers:
    w.running = False
for w in workers:
    w.join()

total_duration = time.time() - start_sim
successful_tasks = [r for r in results.values() if r["status"] == "COMPLETED"]
throughput = len(successful_tasks) / total_duration

print(f"\n{'='*70}")
print(f"DISTRIBUTED SCALING & QUEUE PERFORMANCE METRICS")
print(f"{'='*70}")
print(f"Tasks Submitted:       {num_tasks}")
print(f"Unique Tasks Accepted: {enqueued_count} (5 duplicates rejected via Idempotency)")
print(f"Successfully Done:     {len(successful_tasks)}")
print(f"Total Elapsed Time:    {total_duration:.2f}s")
print(f"Measured Throughput:   {throughput:.1f} tasks/sec")
print(f"\nWorker Load Distribution:")
for w in workers:
    utilization = (w.total_busy_time / total_duration) * 100
    print(f"  - {w.worker_id}: Handled {w.tasks_handled:02d} tasks | Busy Time: {w.total_busy_time:.2f}s ({utilization:.1f}% util)")
'''))

    # Markdown Chapter 12: Distributed Systems Reliability
    cells.append(('markdown', r"""---
## Chapter 12: Distributed Systems Reliability

### 12.1 Preventing Cascading Failures in Agent Swarms
In distributed agentic architectures, components fail continuously: upstream model APIs time out, tool execution scripts crash, databases hit lock contentions, and network sockets reset. Without defensive reliability patterns, a single failing dependency causes **cascading collapse** across the entire service mesh.

Critical distributed reliability patterns:
1. **Exponential Backoff with Jitter**:
   - Rather than retrying failed requests immediately (which DDoS's recovering services), delays increase exponentially:
   $$t_{\text{wait}} = \min(t_{\text{max}}, t_{\text{base}} \times 2^{\text{attempt}}) + \text{jitter}$$
   - Adding full random jitter spreads out thundering herds across time.
2. **Circuit Breaker Pattern**:
   - Monitors failures to an external service. Operates across three states:
     - **CLOSED**: Traffic flows normally; failure counter increments on errors.
     - **OPEN**: Failure threshold exceeded; calls immediately fail-fast without hitting upstream dependency.
     - **HALF-OPEN**: Probe timeout expires; limited test requests pass through. If successful, resets to CLOSED; if failed, returns to OPEN.
3. **Bulkhead Pattern**:
   - Isolates resource pools (thread pools, memory allocations) so a failure in one tool or tenant cannot starve the rest of the application.
4. **Idempotency**:
   - Guarantees that invoking an operation multiple times with the same idempotency key produces the exact same outcome without duplicate side effects (e.g., preventing duplicate billing or multiple model inferences).
5. **Dead-Letter Queue (DLQ)**:
   - Quarantine storage for tasks that fail repeatedly despite retries, allowing engineers to inspect payloads without blocking live pipelines.
6. **Saga Pattern**:
   - Manages distributed transactions across multiple microservices or agent steps via a sequence of local transactions and compensating actions (undo operations).
"""))

    # Chapter 12 Code: Complete Reliability Toolkit Implementation
    cells.append(('code', r'''"""
Chapter 12: Distributed Systems Reliability Toolkit
Implements: Exponential Backoff decorator, CircuitBreaker, IdempotencyManager, and DLQ.
"""
from typing import Callable, Any, Dict, Optional
import time
import functools
import random
from enum import Enum

# 1. Exponential Backoff with Random Jitter Decorator
def retry_with_backoff(max_retries: int = 3, base_delay: float = 0.05, max_delay: float = 1.0):
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempts = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempts += 1
                    if attempts > max_retries:
                        raise e
                    # Calculate exponential delay with randomized jitter
                    delay = min(max_delay, base_delay * (2 ** (attempts - 1)))
                    jitter = random.uniform(0, delay * 0.5)
                    total_sleep = delay + jitter
                    time.sleep(total_sleep)
        return wrapper
    return decorator

# 2. Circuit Breaker Implementation
class CircuitState(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, recovery_time_sec: float = 0.5):
        self.failure_threshold = failure_threshold
        self.recovery_time_sec = recovery_time_sec
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time = 0.0

    def call(self, func: Callable, *args, **kwargs) -> Any:
        now = time.time()
        
        # State transition: OPEN -> HALF_OPEN after recovery timeout
        if self.state == CircuitState.OPEN:
            if now - self.last_failure_time > self.recovery_time_sec:
                self.state = CircuitState.HALF_OPEN
            else:
                raise RuntimeError("CircuitBreaker is OPEN: Upstream service unavailable.")

        try:
            result = func(*args, **kwargs)
            # Success in HALF_OPEN resets circuit
            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.CLOSED
                self.failure_count = 0
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = now
            if self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN
            raise e

# 3. Idempotency Manager
class IdempotencyManager:
    """Ensures exactly-once logical processing by caching results per idempotent key."""
    def __init__(self):
        self._cache: Dict[str, Any] = {}

    def execute(self, key: str, operation: Callable[[], Any]) -> Tuple[Any, bool]:
        if key in self._cache:
            return self._cache[key], True  # (Result, is_cached=True)
        result = operation()
        self._cache[key] = result
        return result, False  # (Result, is_cached=False)

# 4. Dead-Letter Queue (DLQ) Simulator
class DeadLetterQueue:
    def __init__(self):
        self._dead_letters: List[Dict[str, Any]] = []

    def route_to_dlq(self, task_id: str, payload: Any, reason: str):
        self._dead_letters.append({
            "task_id": task_id,
            "payload": payload,
            "reason": reason,
            "timestamp": time.time()
        })

    def get_dead_letters(self) -> List[Dict[str, Any]]:
        return list(self._dead_letters)

# Demonstration of Reliability Components
cb = CircuitBreaker(failure_threshold=2, recovery_time_sec=0.2)
dlq = DeadLetterQueue()
idemp = IdempotencyManager()

def unreliable_upstream_api(should_fail: bool):
    if should_fail:
        raise ConnectionResetError("Connection refused by upstream model API.")
    return {"status": "ok", "tokens": 128}

print("[1] Circuit Breaker & Fail-Fast Protection:")
for i in range(4):
    try:
        cb.call(unreliable_upstream_api, should_fail=True)
    except Exception as e:
        print(f"  Attempt {i+1} Result: State={cb.state.value} | Error: {type(e).__name__} - {e}")

print("\n[2] Idempotency Verification:")
def compute_expensive_agent_plan():
    return {"plan": "Analyze logs -> Synthesize -> Persist", "generated_at": time.time()}

res1, cached1 = idemp.execute("idem_key_42", compute_expensive_agent_plan)
res2, cached2 = idemp.execute("idem_key_42", compute_expensive_agent_plan)
print(f"  Execution 1: Cached={cached1} | Timestamp={res1['generated_at']}")
print(f"  Execution 2: Cached={cached2} | Timestamp={res2['generated_at']} (Identical output preserved)")

print("\n[3] Routing Failed Task to DLQ:")
dlq.route_to_dlq("task_999", {"query": "Analyze payload"}, "Max retries exceeded due to upstream 503")
print("  DLQ Entries:", dlq.get_dead_letters())
'''))

    return cells
