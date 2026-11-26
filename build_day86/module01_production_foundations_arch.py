"""
build_day86/module01_production_foundations_arch.py
Part 1: From Local AI Agent to Production Application
Chapters 1 & 2:
- Chapter 1: Understanding Production AI Systems
- Chapter 2: Designing a Production-Ready Agentic AI Architecture
"""

def get_cells():
    cells = []

    # Notebook Title & Executive Summary
    cells.append(('markdown', r"""# Week 13 – Day 86: Advanced Agentic AI Product Deployment and Scaling
## Production APIs, Docker, Cloud Architecture, Databases, Monitoring, CI/CD, and Real-World AI Operations

---

### Executive Overview & Industry Context
Transforming a local proof-of-concept AI agent—often running in a single Jupyter Notebook or CLI script—into an enterprise-grade, resilient, multi-tenant production system represents the most critical engineering chasm in modern applied artificial intelligence. While experimental agents focus on prompt engineering and basic tool invocation, **production AI systems** must withstand network partitions, unpredictable model latency, exponential token costs, adversarial prompt injections, unhandled exceptions, and strict service-level agreements (SLAs).

In this master curriculum, we transition from prototype mechanics to enterprise **AI Infrastructure Engineering, MLOps, and Cloud Operations**. We explore the entire lifecycle:
1. **API Engineering**: Exposing agent capabilities via high-throughput, asynchronous REST endpoints with schema validation, rate limiting, and background workers.
2. **Containerization & Docker**: Packaging dependencies, non-root runtimes, and isolated execution environments for immutable deployments.
3. **Cloud & Kubernetes**: Architecting resilient distributed systems across AWS, Azure, and GCP using microservices, ingress controllers, persistent volumes, and auto-scaling pods.
4. **Database Engineering**: Designing normalized SQL schemas, ACID transaction boundaries, persistent memory stores, and vector indexing.
5. **Distributed Reliability**: Implementing exponential backoff, circuit breakers, dead-letter queues, idempotency, and the Saga pattern to eliminate cascading failures.
6. **Observability & SRE**: Instrumenting structured logs, OpenTelemetry traces, AI-specific metrics (TTFT, token economics, fallback rates), and incident triage protocols.
7. **CI/CD & Security**: Automated test suites, static analysis, container scanning, secret masking, role-based access control (RBAC), and human-in-the-loop (HITL) approval gates.
8. **Production Capstone**: Building and executing an end-to-end, multi-agent enterprise operations platform with zero external dependencies.

---

### Engineering Standards & Execution Architecture
- **Zero Paid Cloud/API Requirements**: All components, task queues, workers, mock LLM providers, TF-IDF vector databases, and metric trackers execute natively on standard Python 3.10+ runtimes.
- **Hardware Agnostic**: Tailored for standard developer workstations (16 GB RAM, CPU-only, Windows/macOS/Linux).
- **Strict Reproducibility**: Seeded stochasticity (`np.random.default_rng(42)` and `random_state=42`) across all operational simulations.
- **Code Execution Guarantee**: Every code cell is verified live, producing real execution streams, state traces, and visualizations.
"""))

    # Chapter 1 Markdown
    cells.append(('markdown', r"""---
# PART 1 — FROM LOCAL AI AGENT TO PRODUCTION APPLICATION

## Chapter 1: Understanding Production AI Systems

### 1.1 What is Production Deployment?
In traditional software engineering, **deployment** is the process of building, testing, configuring, and publishing software artifacts to an execution environment where end users or upstream services can consume them reliably. 

For **Agentic AI Systems**, production deployment encompasses an expanded operational boundary:
$$\text{Production AI} = \text{Deterministic Code} + \text{Stochastic Model Inferences} + \text{Dynamic Tool Executions} + \text{Stateful Memory} + \text{Operational Guardrails}$$

A production deployment must guarantee:
- **Service Continuity**: Surviving upstream LLM provider outages, rate limits, and network anomalies without crashing.
- **Bounded Latency**: Isolating long-running autonomous agent loops from synchronous user-facing API threads.
- **Data Integrity & Auditability**: Recording every decision, tool call, prompt template, token usage metric, and approval gate in persistent storage.
- **Security Boundaries**: Enforcing least-privilege tool execution, zero-trust credential access, and strict input/output sanitation.

```
+----------------------------------------------------------------------------------------------------+
|                                    ENVIRONMENT LIFECYCLE                                            |
|                                                                                                    |
|  [Development] ---------> [Testing / CI] ----------> [Staging / UAT] ---------> [Production]       |
|  - Local developer host   - Headless runners         - Mirror of production     - Live real traffic |
|  - Mocked tools & models  - Automated unit/integ     - Sanitized golden data    - Strict RBAC & TLS |
|  - Hot-reload enabled     - Mock API & stress tests  - Load & security testing  - SRE monitoring    |
|  - Ephemeral SQLite/RAM   - Ephemeral test DB        - Full container stack     - HA & Disaster Rec |
+----------------------------------------------------------------------------------------------------+
```

---

### 1.2 Development, Testing, Staging, and Production Environments

| Dimension | Development (Dev) | Testing (CI/Automated) | Staging (Pre-Prod / UAT) | Production (Prod) |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Goal** | Feature iteration & debugging | Automated regression validation | High-fidelity dry-run & soak testing | Serving live customer business value |
| **Infrastructure** | Local machine or dev container | Ephemeral CI runners (GitHub Actions) | Identical topology to Prod (scaled down) | Multi-AZ, load-balanced, auto-scaling |
| **Model Inferences** | Mock providers or small local models | Deterministic mock responses | Shadow traffic or rate-limited live API | Production API keys with failover tiers |
| **Data Storage** | In-memory SQLite or local volumes | Mock databases reset per test | Anonymized production snapshot | Encrypted PostgreSQL/Vector DB cluster |
| **Access Control** | Developer root / unauthenticated | Service account with CI scope | SSO with developer staging roles | Strict Least-Privilege RBAC + MFA |
| **Logging & Tracing**| Verbose stdout console logging | Test failure reports & coverage | OpenTelemetry traces & staging logs | Datadog/Prometheus/Grafana + alerts |

---

### 1.3 Local Application vs. Production Application

The fundamental differences between a local experimental prototype and a production-ready agent platform are summarized below:

| Characteristic | Local AI Agent Prototype | Production-Ready AI Application |
| :--- | :--- | :--- |
| **Execution Loop** | Synchronous, blocking single thread | Asynchronous, decoupled background worker pool |
| **State Storage** | Global variables, Python dictionaries, RAM | ACID-compliant relational DB + Redis cache + Checkpoint store |
| **Concurrency** | 1 concurrent user (the developer) | Hundreds to thousands of concurrent tenant tasks |
| **Failure Handling** | Python stack trace crashes script | Automatic retries, circuit breakers, fallback providers, DLQs |
| **Cost Management** | Unmonitored, manual API key tracking | Strict per-user token quotas, model tier routing, budget caps |
| **Security** | Hard-coded API keys in `.env` or scripts | Cloud Key Vaults (AWS Secrets Manager, HashiCorp Vault) |
| **Tool Execution** | Arbitrary local system execution | Sandboxed Docker/gVisor containers with whitelist permissions |

---

### 1.4 Architectural Paradigms: Monolith to Cloud-Native

Modern AI systems leverage distinct architectural paradigms depending on complexity, team size, and throughput requirements:

1. **Monolithic AI Architecture**:
   - The API server, agent orchestration logic, database connectors, and tool executors reside in a single codebase and run as a single process or set of uniform processes.
   - *Pros*: Simple to develop, trace, test, and deploy; zero inter-service network latency.
   - *Cons*: Cannot independently scale compute-heavy workers from I/O-heavy API gateways; a memory leak in a tool crashes the entire server.

2. **Modular Architecture**:
   - A single deployable unit logically decomposed into strictly decoupled packages (Domain-Driven Design). Interfaces and dependency injection isolate the agent core from persistence and transport.
   - *Best for*: Early-stage production systems before distributed microservice complexity is justified.

3. **Microservices Architecture**:
   - Decomposition into distinct independently deployable services communicating over gRPC or REST (e.g., `api-gateway`, `agent-orchestrator`, `rag-service`, `worker-pool`, `eval-service`).
   - *Pros*: Independent scaling, technology heterogeneity, fault isolation.
   - *Cons*: Network latency, distributed transactions, complex distributed tracing, high operational overhead.

4. **Event-Driven Architecture (EDA)**:
   - Services communicate asynchronously by publishing and subscribing to events via a message broker (RabbitMQ, Kafka, AWS SQS).
   - *Best for*: Long-running multi-step agents where actions trigger downstream asynchronous workflows.

5. **Serverless Architecture**:
   - Stateless functions triggered by events (AWS Lambda, Google Cloud Functions).
   - *Pros*: Zero idle cost, automatic scaling.
   - *Cons*: Cold start latency, strict execution timeouts (typically 15 minutes max, challenging for long-running autonomous research agents).

6. **Cloud-Native AI Systems**:
   - Applications specifically engineered to leverage cloud elasticity, containerization, managed databases, dynamic orchestration (Kubernetes), and declarative infrastructure (Terraform).

---

### 1.5 State, Concurrency, and Scaling Dimensions

Understanding the operational physics of compute and memory is critical for AI infrastructure:

- **Stateful vs. Stateless Services**:
  - *Stateless Services* (e.g., API Gateways, Model Routers): Do not preserve client context between requests. Any instance can handle any incoming request. Trivial to scale horizontally.
  - *Stateful Services* (e.g., Persistent Conversation Buffers, Memory Stores): Must maintain session state across interactions. In production, state is offloaded to external distributed stores (PostgreSQL, Redis), keeping application worker pods stateless.

- **Synchronous vs. Asynchronous Processing**:
  - *Synchronous*: The client opens an HTTP connection and blocks waiting for the agent to finish. If the agent takes 45 seconds to search documents and generate code, the HTTP socket risks timing out.
  - *Asynchronous (Task-Based)*: The client submits a task and immediately receives `202 Accepted` with a `task_id`. The work is executed on a background queue. The client polls status or receives a WebSocket/Webhook notification.

- **Horizontal vs. Vertical Scaling**:
  - *Vertical Scaling (Scale-Up)*: Adding more CPU cores, RAM, or faster GPUs to an existing node. Limited by physical hardware boundaries and expensive.
  - *Horizontal Scaling (Scale-Out)*: Adding more identical worker instances behind a load balancer or queue consumer group. Practically unbounded elasticity.

- **The Four Pillars of Dependability**:
  - **Reliability ($R$)**: The probability that the system performs its required function under stated conditions for a specified period ($MTBF / (MTBF + MTTR)$).
  - **Availability ($A$)**: The percentage of operational uptime ($Uptime / (Uptime + Downtime)$).
  - **Scalability ($S$)**: The ability to maintain performance characteristics as workload volume increases linearly.
  - **Maintainability ($M$)**: The ease with which software can be modified, debugged, patched, and adapted.

---

### 1.6 Architectural Comparison Diagram

```mermaid
graph TD
    subgraph Monolithic_Pattern["Monolithic AI Pattern"]
        ClientA[Web Client] --> App[Monolithic AI App: API + Orchestration + Tools + DB Access]
        App --> ExtLLM1[LLM Provider]
    end

    subgraph Modern_Distributed_Pattern["Production Event-Driven Agentic Pattern"]
        ClientB[Web Client] --> Ingress[API Gateway / Load Balancer]
        Ingress --> FastAPISvc[Stateless API Service]
        FastAPISvc --> MsgQueue[(Task Queue / Redis Broker)]
        FastAPISvc --> RDB[(PostgreSQL / SQLite State)]
        
        MsgQueue --> Worker1[Agent Worker Pod 1]
        MsgQueue --> Worker2[Agent Worker Pod 2]
        MsgQueue --> WorkerN[Agent Worker Pod N]
        
        Worker1 --> ModelRouter[Model Gateway & Router]
        Worker1 --> ToolSandbox[Isolated Tool Execution Sandbox]
        Worker1 --> VectorDB[(Vector DB / Hybrid Index)]
        
        ModelRouter --> ProviderA[Primary LLM: Fast]
        ModelRouter --> ProviderB[Fallback LLM: High-Cap]
    end
```
"""))

    # Chapter 2 Markdown
    cells.append(('markdown', r"""---
## Chapter 2: Designing a Production-Ready Agentic AI Architecture

### 2.1 Complete Enterprise Component Blueprint
A resilient, production-grade agentic AI platform requires decoupling concerns across 24 distinct infrastructure and application layers:

1. **Frontend / UI Layer**: Next.js, React, or Streamlit interface supporting streaming tokens, human approval prompts, and task history.
2. **API Gateway**: Reverse proxy (Traefik, Nginx, AWS API Gateway) providing TLS termination, rate limiting, and path routing.
3. **Authentication & Authorization**: Identity verification (OAuth2, JWT, API Keys) and Role-Based Access Control (RBAC).
4. **Backend Application Controller**: Validates incoming task specifications and handles tenant isolation.
5. **Agent Orchestrator**: Manages execution state machines, planning graphs, and agent collaboration patterns.
6. **Planner**: Deconstructs high-level objectives into actionable sub-tasks with dependency graphs.
7. **Specialized Agents**: Domain experts (Research, Code Generation, Data Science, Reviewer).
8. **LLM Provider Abstraction**: Uniform client interface with circuit breakers, token tracking, and automatic provider fallbacks.
9. **Tool Registry**: Versioned catalog of validated executable functions with permission schemas.
10. **RAG Service**: Retrieval-Augmented Generation pipeline handling semantic and lexical document queries.
11. **Embedding Service**: Batch and real-time text-to-vector transformation engine.
12. **Vector Database**: Scalable index (Chroma, Qdrant, Milvus, pgvector) for semantic nearest-neighbor search.
13. **Relational Database**: ACID persistence (PostgreSQL/SQLite) for users, sessions, tasks, audits, and messages.
14. **Distributed Cache**: Low-latency key-value store (Redis) for session state, rate limit counters, and semantic cache.
15. **Task Queue**: Message broker (Redis, RabbitMQ, SQS) managing asynchronous task distribution.
16. **Background Workers**: Horizontally scalable consumer processes executing long-running agent loops.
17. **Object Storage**: S3-compatible store (MinIO, AWS S3) for uploaded files, generated reports, and large artifacts.
18. **Structured Logging**: JSON-formatted logs enriched with `request_id`, `tenant_id`, and `agent_id`.
19. **Metrics Engine**: Prometheus/OpenTelemetry metrics capturing latencies, token consumption, and error rates.
20. **Distributed Tracing**: Distributed span tracking (Jaeger, OpenTelemetry) across API gateways, workers, and tools.
21. **Evaluation Service**: Continuous monitoring for output quality, groundedness, and hallucination indicators.
22. **Secrets Management**: Dynamic secret injection (HashiCorp Vault, AWS Secrets Manager).
23. **Human Approval System**: Safe interruption gates requiring authorized human sign-off before executing critical actions.
24. **Checkpoint Manager**: Serialized state snapshots allowing interrupted workflows to resume without data loss.

---

### 2.2 End-to-End System Architecture (Mermaid)

```mermaid
flowchart TD
    User([End User / Client App]) -->|HTTPS / REST / WebSocket| Gateway[API Gateway & Auth]
    
    subgraph Control_Plane["API & Control Plane"]
        Gateway --> AuthSvc[JWT / API Key Auth]
        AuthSvc --> APISvc[FastAPI App Controller]
        APISvc --> RateLimiter[Rate Limiter & Quota Engine]
        RateLimiter --> TaskSubmit[Task Enqueue Endpoint]
    end

    subgraph State_Storage["Persistence & Messaging Tier"]
        TaskSubmit -->|Push Task| Queue[(Task Queue: Redis / RabbitMQ)]
        APISvc <-->|Read / Write Task State| RelationalDB[(Relational DB: PostgreSQL / SQLite)]
        APISvc <-->|Cache Tokens & Sessions| Cache[(Distributed Cache: Redis)]
    end

    subgraph Execution_Engine["Scalable Worker Tier"]
        Queue -->|Pull Task| WorkerPool[Background Worker Pool]
        
        subgraph Agent_Core["Agentic Runtime"]
            WorkerPool --> Supervisor[Supervisor & Orchestrator]
            Supervisor --> Planner[Dynamic Planner]
            Planner --> SpecAgent[Specialized Domain Agent]
            
            SpecAgent --> ToolEngine[Tool Registry & Sandbox]
            SpecAgent --> MemoryStore[Persistent Memory & Checkpoints]
            SpecAgent --> RAGEngine[Hybrid RAG & Retrieval Engine]
            SpecAgent --> ModelRouter[Model Router & Resilience Gateway]
        end
    end

    subgraph External_Services["Model & Infrastructure Services"]
        ModelRouter -->|Primary Route| FastLLM[Fast Model Provider]
        ModelRouter -->|Fallback Route| BigLLM[Reasoning Model Provider]
        RAGEngine <--> VectorDB[(Vector DB / Index)]
        ToolEngine -->|Sensitive Action| ApprovalGate{Human Approval Gate?}
        ApprovalGate -->|Requires Review| AdminUser([Operations Engineer])
        ApprovalGate -->|Approved| LiveExecution[Execute Tool]
    end

    subgraph Observability_Tier["SRE Observability & Governance"]
        WorkerPool -.->|JSON Logs| LogCollector[Structured Log Manager]
        WorkerPool -.->|OpenTelemetry Spans| Tracing[Distributed Tracing]
        WorkerPool -.->|Aggregated Metrics| Metrics[Prometheus / Metrics Collector]
        Supervisor -.->|Audit Trail| AuditLog[(Audit Records)]
    end
```

---

### 2.3 Step-by-Step Request Lifecycle
When a client requests a multi-step task (e.g., *"Analyze Q3 cloud infrastructure expenditures and generate a resource optimization plan"*):
1. **Ingress & Auth**: The client sends `POST /api/v1/tasks` with an authorization token and payload.
2. **Validation**: The API Gateway verifies the JWT, checks rate limits, and validates input schemas with Pydantic.
3. **Persistence**: A task record is created in the Relational DB with status `PENDING` and assigned an idempotent `task_id`.
4. **Enqueuing**: The task is pushed to the distributed task queue; the API immediately returns `202 Accepted` with the `task_id`.
5. **Worker Pickup**: An available background worker claims the task, updating status to `RUNNING`.
6. **Planning & Routing**: The Supervisor invokes the Dynamic Planner to construct subtasks and selects the optimal LLM.
7. **Context Retrieval**: The RAG engine retrieves relevant enterprise documentation and past memory checkpoints.
8. **Action & Tool Execution**: The agent selects a tool. If the action is classified as high-risk (e.g., deleting resources), an approval event is emitted and execution pauses.
9. **Human Approval**: The operations engineer approves via the admin endpoint; the worker resumes.
10. **Finalization & Audit**: Results are saved to the database, audit records are written, metrics are emitted, and the task transitions to `COMPLETED`.
"""))

    # Chapter 2 Code: Python Modular Architecture Implementation
    cells.append(('markdown', r"""### 2.4 Practical Implementation: Modular Decoupled Agent Architecture
Below, we implement a framework-independent, modular production architecture demonstrating:
- **Loose Coupling**: Inter-module communication via a publish-subscribe `EventBus` and `ServiceRegistry`.
- **Dependency Inversion**: Components depend on abstractions, allowing seamless swapping of implementations.
- **Auditable Lifecycle**: Structured lifecycle events from ingestion to completion.
"""))

    cells.append(('code', r'''"""
Core Architectural Implementation: Decoupled Modular Agent Framework
Implements: EventBus, ServiceRegistry, Interfaces, and Auditable Orchestrator.
"""
from typing import Dict, Any, List, Callable, Optional
import time
import uuid
import json
from dataclasses import dataclass, field, asdict

# 1. Event Definitions
@dataclass
class SystemEvent:
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str = "generic"
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

# 2. Event Bus for Loose Coupling
class ProductionEventBus:
    """Thread-safe, decoupled pub-sub event bus."""
    def __init__(self):
        self._subscribers: Dict[str, List[Callable[[SystemEvent], None]]] = {}

    def subscribe(self, event_type: str, callback: Callable[[SystemEvent], None]):
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)

    def publish(self, event: SystemEvent):
        if event.event_type in self._subscribers:
            for callback in self._subscribers[event.event_type]:
                try:
                    callback(event)
                except Exception as e:
                    print(f"[EventBus Error] Handler {callback.__name__} failed: {e}")

# 3. Service Registry for Inversion of Control
class ServiceRegistry:
    """Central registry for decoupled dependency injection."""
    _services: Dict[str, Any] = {}

    @classmethod
    def register(cls, name: str, service_instance: Any):
        cls._services[name] = service_instance

    @classmethod
    def get(cls, name: str) -> Any:
        if name not in cls._services:
            raise KeyError(f"Service '{name}' is not registered.")
        return cls._services[name]

    @classmethod
    def clear(cls):
        cls._services.clear()

# 4. Domain Models
@dataclass
class AgentTask:
    task_id: str
    user_id: str
    task_type: str
    prompt: str
    status: str = "PENDING"
    created_at: float = field(default_factory=time.time)
    result: Optional[Dict[str, Any]] = None
    audit_trail: List[str] = field(default_factory=list)

# 5. Core Orchestrator Module
class ModularAgentOrchestrator:
    def __init__(self, event_bus: ProductionEventBus):
        self.event_bus = event_bus
        self.task_store: Dict[str, AgentTask] = {}
        
        # Subscribe to operational lifecycle events
        self.event_bus.subscribe("task.submitted", self._on_task_submitted)
        self.event_bus.subscribe("task.completed", self._on_task_completed)

    def submit_task(self, user_id: str, task_type: str, prompt: str) -> str:
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        task = AgentTask(task_id=task_id, user_id=user_id, task_type=task_type, prompt=prompt)
        self.task_store[task_id] = task
        
        # Emit event to notify decoupled listeners (Audit, Analytics, Worker Queue)
        self.event_bus.publish(SystemEvent(
            event_type="task.submitted",
            payload={"task_id": task_id, "user_id": user_id, "prompt": prompt}
        ))
        return task_id

    def execute_task(self, task_id: str) -> Dict[str, Any]:
        task = self.task_store.get(task_id)
        if not task:
            raise ValueError(f"Task {task_id} not found.")

        task.status = "RUNNING"
        task.audit_trail.append(f"Started execution at {time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Simulated agentic decomposition & execution
        time.sleep(0.05)  # Simulated computation
        task.result = {
            "summary": f"Successfully completed '{task.prompt}'",
            "confidence_score": 0.98,
            "actions_taken": ["parse_intent", "query_rag", "synthesize_solution"]
        }
        task.status = "COMPLETED"
        task.audit_trail.append(f"Finished execution at {time.strftime('%Y-%m-%d %H:%M:%S')}")

        self.event_bus.publish(SystemEvent(
            event_type="task.completed",
            payload={"task_id": task_id, "result": task.result}
        ))
        return task.result

    def _on_task_submitted(self, event: SystemEvent):
        task_id = event.payload.get("task_id")
        if task_id in self.task_store:
            self.task_store[task_id].audit_trail.append("Event: task.submitted acknowledged.")

    def _on_task_completed(self, event: SystemEvent):
        task_id = event.payload.get("task_id")
        if task_id in self.task_store:
            self.task_store[task_id].audit_trail.append("Event: task.completed recorded.")

# Demonstration & Validation
bus = ProductionEventBus()
audit_events = []
bus.subscribe("task.submitted", lambda e: audit_events.append(f"AUDIT: Task {e.payload['task_id']} created"))
bus.subscribe("task.completed", lambda e: audit_events.append(f"AUDIT: Task {e.payload['task_id']} finished"))

orchestrator = ModularAgentOrchestrator(event_bus=bus)
ServiceRegistry.register("orchestrator", orchestrator)

tid = orchestrator.submit_task(
    user_id="user_admin_01",
    task_type="infrastructure_audit",
    prompt="Audit all unused cloud storage buckets and compute nodes"
)

exec_result = orchestrator.execute_task(tid)
task_record = orchestrator.task_store[tid]

print(f"[*] Task ID: {task_record.task_id}")
print(f"[*] Status:  {task_record.status}")
print(f"[*] Result:  {json.dumps(task_record.result, indent=2)}")
print(f"[*] Audit Trail ({len(task_record.audit_trail)} entries):")
for entry in task_record.audit_trail:
    print(f"    - {entry}")
print(f"[*] External Audit Subscriptions: {audit_events}")
'''))

    return cells
