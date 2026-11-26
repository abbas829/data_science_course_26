"""
build_day85/module15_interviews_cheatsheets_exam.py
Part 6: Practice, Testing, and Mastery
Chapters 22, 23, and 24:
- Chapter 22: Interview Preparation (60+ Advanced Questions & Detailed Answers)
- Chapter 23: Quick Revision Cheat Sheets (10 Comprehensive Reference Tables)
- Chapter 24: Final Mastery Examination (30 Questions, Answer Key, Rubric & Day 86 Preview)
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 22 Interview Preparation (60 Questions & Answers)
    cells.append(('markdown', r"""---
## Chapter 22: Interview Preparation Guide (60 Advanced Technical Questions & Answers)

To excel in technical interviews for Senior AI Engineer, Agentic AI Architect, or Autonomous Systems Lead roles, candidates must master theoretical principles, real-world failure patterns, and architectural trade-offs.

---

### Category 1: Agentic Foundations & Architecture (Q1 - Q10)

**Q1: What is the fundamental difference between an LLM Chain (DAG) and an Autonomous AI Agent?**  
*Answer:* An LLM Chain (e.g. standard LangChain pipeline or hardcoded DAG) executes a predetermined, static sequence of steps where control flow is compiled in code. An Autonomous Agent dynamically decides its own control flow at runtime: it perceives environment state, decomposes objectives, selects tools, inspects tool observations, and loops or replans until a goal or termination condition is met.

**Q2: What are the primary failure modes of the ReAct (Reason + Act) prompting loop?**  
*Answer:* 1) Infinite loops caused by non-informative tool outputs; 2) Premature termination where the agent assumes task completion after a single partial observation; 3) Tool call parameter hallucination; 4) Context window saturation where intermediate tool outputs crowd out the original goal.

**Q3: Explain the difference between Plan-and-Solve and ReAct agent paradigms.**  
*Answer:* ReAct plans greedily one step at a time (Reason $\rightarrow$ Act $\rightarrow$ Observe), making it adaptive but vulnerable to short-sightedness and local optima. Plan-and-Solve first decomposes the prompt into an entire multi-step DAG upfront without executing tools, then systematically dispatches an executor agent across each step, replanning only upon exceptions.

**Q4: How do you prevent an agent from getting trapped in an infinite execution loop?**  
*Answer:* 1) Enforce hard limits on maximum execution steps (`max_steps <= 8`); 2) Calculate rolling hash values of tool names and arguments to detect duplicate consecutive calls; 3) Implement a token burn budget; 4) Use an independent supervisor agent that terminates stuck worker loops.

**Q5: What is the Autonomy Spectrum, and why is Level 5 autonomy rarely suitable for enterprise software?**  
*Answer:* The Autonomy Spectrum ranges from Level 0 (no AI) to Level 5 (fully unattended closed-loop autonomy). Enterprise software rarely permits Level 5 because irreversible actions (funds transfer, database mutations, customer emails) carry financial, legal, and regulatory consequences. Enterprise systems utilize Level 3 or 4: conditional autonomy bounded by Human-in-the-Loop (HITL) approval gates.

**Q6: What is the purpose of an LLM Provider Abstraction layer?**  
*Answer:* Decouples agent cognitive logic from specific model vendor APIs. Enables standardized completion schemas, automatic failover (e.g. failing over from primary model to fallback model upon HTTP 429/503), dynamic model routing (tiering between small local models and frontier models), and offline testing via mock providers.

**Q7: How do you achieve deterministic behavior in an inherently stochastic agent system?**  
*Answer:* Set `temperature=0.0`, enforce fixed random seeds (`seed=42`, `np.random.default_rng(42)`), use Pydantic schemas for strictly typed tool inputs/outputs, and enforce deterministic task templates for safety-critical planning.

**Q8: What is a Blackboard Architecture in multi-agent systems?**  
*Answer:* A shared concurrent memory space (the "blackboard") where multiple specialized agents can inspect shared state, write partial solutions, and read peer updates asynchronously, coordinated by atomic locks.

**Q9: When should an enterprise choose a single agent with multiple tools versus a multi-agent system?**  
*Answer:* A single agent is preferred when tools are tightly coupled, context is compact, and tasks are linear. Multi-agent systems are necessary when task domains require distinct system personas, conflicting prompt constraints (e.g., Creator vs Reviewer), strict security isolation between tools, or parallelization across independent sub-problems.

**Q10: What are the three primary components of an agent's runtime context?**  
*Answer:* 1) System Instructions (immutable persona, behavioral boundaries, tool schemas); 2) Short-Term Context Buffer (conversation history, user prompt); 3) Environmental State (retrieved RAG chunks, previous tool outputs, active plan progress).

---

### Category 2: Planning, Memory & State Management (Q11 - Q20)

**Q11: Differentiate between Episodic, Semantic, and Working Memory in an autonomous agent.**  
*Answer:* Working Memory is active in-RAM context (current prompt and turn). Episodic Memory is a chronological ledger of past interactions and tool calls (persisted in SQLite/relational databases). Semantic Memory represents persistent general knowledge and company policies (indexed via vector embeddings or TF-IDF).

**Q12: How does a Checkpoint Manager enable fault-tolerant agent execution?**  
*Answer:* After every successful tool invocation or plan transition, the state manager serializes a complete snapshot of the task state, step index, and intermediate variables to durable storage (e.g. SQLite with WAL mode). If a worker pod crashes, the task resumes from the exact checkpoint rather than restarting from step 1.

**Q13: Explain context window compression and when it should be applied.**  
*Answer:* When conversational history approaches context limits, older turns are summarized into a concise narrative by an auxiliary model, discarding verbose raw tool returns while preserving extracted entity values and constraints.

**Q14: What is the difference between remembering information and retrieving relevant information?**  
*Answer:* Remembering refers to maintaining exact state continuity and audit history across turns. Retrieving is the selective, similarity-based fetching of only the top-$k$ relevant knowledge chunks from a large external corpus, keeping the active context window lean and focused.

**Q15: How do you handle SQLite database locks (`OperationalError: database is locked`) in multi-agent environments?**  
*Answer:* 1) Enable Write-Ahead Logging (`PRAGMA journal_mode=WAL;`); 2) Set a busy timeout (`PRAGMA busy_timeout=5000;`); 3) Use connection pooling or migrate to client-server relational databases (PostgreSQL) when write concurrency exceeds single-instance thresholds.

**Q16: How do you model circular dependency detection in dynamic DAG planners?**  
*Answer:* Represent subtasks as a directed graph. Prior to execution, apply Kahn's algorithm or Depth-First Search (DFS) with a recursion stack. If a cycle is detected, halt and prompt the planner agent to decouple dependencies.

**Q17: What is procedural memory in agent engineering?**  
*Answer:* Procedural memory consists of encoded operational playbooks, tool usage schemas, and predefined execution heuristics that instruct the agent *how* to perform actions rather than *what* factual data to know.

**Q18: What is the risk of naive sliding-window context eviction?**  
*Answer:* FIFO (first-in, first-out) eviction discards the earliest messages, which typically contain the user's core mission objective and foundational constraints, causing prompt drift and goal amnesia.

**Q19: How can an agent maintain state across asynchronous webhook callbacks?**  
*Answer:* Persist task state to a database keyed by a unique `task_id` or `correlation_id`. The webhook payload includes this correlation ID, allowing the orchestrator to load the checkpoint and resume execution.

**Q20: What is semantic caching, and what are its risks in agent systems?**  
*Answer:* Caching tool or model outputs based on semantic query similarity rather than exact string matching. The risk is serving stale or incorrect data when external database states change or when subtle query nuances alter business intent.

---

### Category 3: Tool Execution, APIs & Integration (Q21 - Q30)

**Q21: Why is idempotency critical when designing tools for autonomous agents?**  
*Answer:* Agents may retry actions upon network timeouts or ambiguous model outputs. If a mutating tool (e.g., payment, database insert) is not idempotent, retries result in duplicate charges or corrupted records. Idempotency keys ensure repeated calls produce identical state changes.

**Q22: How should a Tool Registry handle schema validation failures?**  
*Answer:* Rather than terminating the process with an unhandled exception, catch the validation error (e.g. Pydantic ValidationError) and format it as an informative observation message back to the agent: `"Error: Parameter 'amount' must be a positive float, got 'invalid'. Please correct."` This allows the agent to self-correct.

**Q23: How do you manage API rate limits (HTTP 429) across concurrent agent swarms?**  
*Answer:* 1) Implement client-side token bucket or leaky bucket rate limiters; 2) Wrap tool execution in exponential backoff with randomized jitter; 3) Maintain centralized queues (Redis/Celery) that govern dispatch rates across workers.

**Q24: What is the security risk of allowing an agent to dynamically construct SQL queries?**  
*Answer:* Direct SQL generation introduces SQL Injection (CWE-89) if untrusted user inputs are concatenated into the query string. Agents must instead call parameterized tools or operate over read-only database replicas with strict ORM schemas.

**Q25: What is the difference between synchronous and asynchronous tool execution in agent workflows?**  
*Answer:* Synchronous tools block the agent thread until completion (suitable for fast, in-memory computations < 50ms). Asynchronous tools dispatch tasks to background queues and return a promise/task ID, allowing the agent to perform parallel work or await notifications.

**Q26: How do you prevent secret leakage when agents interact with authenticated APIs?**  
*Answer:* Inject API credentials at the infrastructure level (e.g. HashiCorp Vault, Kubernetes secrets) directly into tool handler functions. Never pass raw API keys through prompt context, model messages, or logging outputs.

**Q27: What is a Saga Pattern, and why is it applied to multi-step agent actions?**  
*Answer:* A saga manages distributed transactions across independent services through a sequence of local transactions. For every action that mutates state, a corresponding compensating transaction is defined (e.g. action: Reserve Seat $\rightarrow$ compensation: Release Seat). If step 3 fails, the saga executes compensating actions in reverse order to ensure consistency.

**Q28: How should an agent differentiate between a tool error and "no data found"?**  
*Answer:* Return structured payloads with explicit status codes: `{"status": "SUCCESS", "records": [], "count": 0}` indicates a successful query that yielded zero results, whereas `{"status": "ERROR", "code": 500, "message": "Connection refused"}` indicates an infrastructure failure.

**Q29: What is tool privilege creep, and how do you mitigate it?**  
*Answer:* Giving an agent access to broad, overpowered tools (e.g. raw shell execution or generic `db_query`) when specialized, scoped tools (e.g. `get_user_tier`) suffice. Mitigate using least-privilege tool allowlists and RBAC.

**Q30: How do you implement circuit breakers for external agent tools?**  
*Answer:* Track consecutive tool failures. If failures exceed a threshold (e.g. 5 errors in 30s), trip the circuit to `OPEN`, immediately returning a failure response without calling the downstream service, preventing cascading outages.

---

### Category 4: Specialized Domains (Research, Code, DS, Business) (Q31 - Q45)

**Q31: In an autonomous research agent, how do you prevent citation hallucination?**  
*Answer:* Decouple retrieval from writing. Force the retrieval agent to store source text in a vector/TF-IDF index with unique chunk IDs. The report writer agent must cite only existing chunk IDs. A post-processing fact-checking agent programmatically validates that every citation exists in the index before release.

**Q32: What is the Citation Grounding Ratio (CGR)?**  
*Answer:* The ratio of factual assertions supported by verified source citations to the total number of factual assertions made in a document: $\text{CGR} = \frac{N_{\text{verified}}}{N_{\text{total}}}$. Production research systems require $\text{CGR} \ge 0.90$.

**Q33: Why must an autonomous coding agent never execute un-sandboxed code on host systems?**  
*Answer:* Generated code may contain accidental destructive operations (e.g. `rm -rf /`, infinite fork bombs) or malicious payload injections (e.g. exfiltrating environment variables). Code must execute only in ephemeral, resource-constrained sandboxes (Docker, gVisor, or restricted Python dictionary scopes).

**Q34: How does an AST static analysis agent identify vulnerabilities without running code?**  
*Answer:* It parses source code into an Abstract Syntax Tree (`ast.parse`) and traverses nodes (`ast.walk`), inspecting syntax structures for prohibited function calls (`eval`, `exec`), unparameterized queries, or missing division-by-zero checks.

**Q35: What is the single most common data leakage error made by naive data science agents?**  
*Answer:* Fitting transformers (e.g. `StandardScaler`, `SimpleImputer`, `OneHotEncoder`) across the entire dataset *before* performing train/test splitting, allowing test set distribution statistics to leak into the training model.

**Q36: How do you guarantee zero data leakage in an autonomous data science pipeline?**  
*Answer:* Split raw data into train and test partitions first. Encapsulate all transformations and estimators inside a `sklearn.pipeline.Pipeline` or `ColumnTransformer`. Call `.fit()` solely on `X_train`, calling only `.predict()` on `X_test`.

**Q37: Why should an agent's model recommendation never be trusted blindly?**  
*Answer:* LLMs may recommend algorithms based on internet popularity (e.g. deep neural networks) rather than empirical suitability for tabular data, or optimize for accuracy on heavily imbalanced datasets while ignoring precision-recall trade-offs.

**Q38: Differentiate between Tree Feature Importance and Permutation Importance.**  
*Answer:* Tree importance (MDI) measures impurity reduction on training data and can artificially inflate high-cardinality features. Permutation importance shuffles feature values on the holdout test set to measure actual performance drops, providing an unbiased estimate of feature utility.

**Q39: In an automated customer operations agent, what triggers a Human-in-the-Loop approval gate?**  
*Answer:* 1) Financial transactions exceeding policy thresholds (e.g. refund > \$50); 2) Severe customer churn or legal dispute threats; 3) Low model classification confidence (< 0.80); 4) Mutating destructive account operations.

**Q40: How does a ticket classification agent assign urgency scores?**  
*Answer:* Combines heuristic pattern matching (detecting keywords like "outage", "production down") with contractual metadata (customer ARR, enterprise VIP tier) to assign deterministic priority levels (`P1` to `P3`).

**Q41: How can an invoice processing agent verify arithmetic integrity?**  
*Answer:* Extract numerical line item subtotals and tax via regex/named-entity recognition, sum them programmatically, and assert that $|\text{subtotal} + \text{tax} - \text{total}| < 0.01$.

**Q42: What is the purpose of an independent Code Reviewer agent in a software engineering swarm?**  
*Answer:* Separates creation from verification. The generator agent has confirmation bias toward its own code; the reviewer agent adversarially audits for style (PEP-8), security vulnerabilities (CWE), type completeness, and test coverage before merging.

**Q43: How do you handle class imbalance in automated ML classification?**  
*Answer:* Use stratified train/test splitting (`stratify=y`), evaluate using ROC-AUC and F1-score rather than raw accuracy, and apply balanced class weights in candidate classifiers (`class_weight='balanced'`).

**Q44: What is speculative guardrailing in agent serving?**  
*Answer:* To eliminate the latency overhead of serial guardrail checks, the agent begins streaming completions immediately while an asynchronous evaluator inspects content in parallel, issuing an immediate abort/cancellation signal if a policy violation is flagged.

**Q45: How do you prevent multi-agent consensus debates from degenerating into endless circular loops?**  
*Answer:* Set a hard cap on debate turns (e.g. 2 turns maximum), and designate an independent Arbiter Agent empowered with binding tie-breaking authority to enforce a decision.

---

### Category 5: Security, Governance & Responsible AI (Q46 - Q53)

**Q46: What is Indirect Prompt Injection, and how does it occur in RAG systems?**  
*Answer:* An attacker embeds malicious instructions inside external data sources (e.g. web pages, uploaded PDFs, ticket bodies) rather than the direct prompt. When the RAG retriever fetches this text and injects it into context, the model executes the embedded instructions.

**Q47: How do you defend against indirect prompt injection in ingested enterprise documents?**  
*Answer:* 1) Sanitize retrieved text by stripping command-like prefixes (`system:`, `instructions:`); 2) Use structural demarcation (e.g. XML tags `<context>...</context>`); 3) Instruct the model to treat retrieved text strictly as untrusted data, never as instructions.

**Q48: How do you implement automated PII redaction in agent logging pipelines?**  
*Answer:* Intercept all outbound strings via logging middleware. Apply high-precision regular expressions to replace emails, credit card numbers, and SSNs with tokens (`[REDACTED_EMAIL]`, `[REDACTED_CARD]`) before writing to disk or cloud sinks.

**Q49: What is the Principle of Least Privilege in agentic systems?**  
*Answer:* An agent should only be provisioned with the minimal set of tools and data scopes required to perform its specific role. A customer support agent should never possess database deletion or infrastructure reboot privileges.

**Q50: How do you prevent Denial-of-Wallet attacks in public-facing agent applications?**  
*Answer:* 1) Enforce strict per-user and per-organization rate limits; 2) Cap maximum tokens per session; 3) Enforce strict turn timeouts; 4) Require CAPTCHA or authenticated API keys prior to invoking agent swarms.

**Q51: What constitutes a tamper-evident audit trail in enterprise AI?**  
*Answer:* An append-only log where every entry contains a UTC ISO-8601 timestamp, correlation ID, user identity, exact prompt, tool arguments, tool outputs, and an MD5/SHA-256 state hash.

**Q52: How do you measure and mitigate demographic bias in autonomous decision agents?**  
*Answer:* Track disparate impact ratio and equal opportunity difference across protected groups on model outputs; ensure sensitive demographic attributes are stripped from feature pipelines.

**Q53: What are the three core pillars of LLM Observability?**  
*Answer:* 1) Traces (distributed spans showing execution timing through orchestrators, LLMs, and tools); 2) Metrics (P95 latency, token burn, error rates); 3) Logs (structured event payloads capturing inputs, outputs, and system errors).

---

### Category 6: Production Engineering, Evaluation & Cost (Q54 - Q60)

**Q54: What is the Task Completion Rate (TCR), and how is it measured?**  
*Answer:* The percentage of agent runs that successfully achieve the user's objective without unhandled errors or policy aborts: $\text{TCR} = \frac{N_{\text{successful}}}{N_{\text{total}}}$. Measured against a curated golden benchmark dataset.

**Q55: Why is passing a 30-case evaluation dataset insufficient to prove production readiness?**  
*Answer:* Small test sets cannot capture the long tail of real-world user variance, adversarial jailbreaks, tool downtime, and subtle distribution shifts in production data. Production readiness requires statistical power (hundreds of diverse cases) and continuous online canary evaluation.

**Q56: How do you calculate the simulated compute cost of a multi-agent workflow?**  
*Answer:* Track cumulative input and output tokens across all models. Multiply input tokens by the input rate card, output tokens by the output rate card, and sum: $\text{Cost} = \sum_{m} \left( \frac{T_{\text{in}, m}}{1000} \cdot R_{\text{in}, m} + \frac{T_{\text{out}, m}}{1000} \cdot R_{\text{out}, m} \right)$.

**Q57: What is model routing, and how does it optimize cost?**  
*Answer:* Directing simple, low-risk requests (e.g. sentiment classification, date extraction) to fast, inexpensive small language models ($0.20/1M tokens), while reserving expensive frontier models ($3.00/1M tokens) strictly for complex multi-hop reasoning, cutting total compute spend by 60-80%.

**Q58: How do you achieve graceful degradation when a primary LLM API experiences an outage?**  
*Answer:* Implement circuit-breaker failover: catch timeout or 503 errors and instantly route requests to a secondary model provider or local offline fallback heuristic, maintaining service availability at reduced fidelity.

**Q59: What is the difference between P50, P90, and P95 latency in agent serving?**  
*Answer:* P50 is median latency (50% of requests complete faster). P90 and P95 represent the tail latencies (90% and 95% complete faster). In agent systems, tail latency is heavily inflated by multi-turn tool loops, making P95 the primary metric for SLA compliance.

**Q60: What are the key stages of an automated CI/CD release gate for agent products?**  
*Answer:* 1) Static linting & AST security scan; 2) Unit tests on deterministic tools; 3) Headless run of the 32-case Golden Evaluation Dataset asserting $\text{TCR} \ge 90\%$; 4) Cost & token budget verification; 5) Canary deployment with automated rollback on error spikes.
"""))

    # Markdown Section: Chapter 23 Quick Revision Cheat Sheets (10 Tables)
    cells.append(('markdown', r"""---
## Chapter 23: Quick Revision Cheat Sheets

Below are **10 Concise Reference Tables** summarizing core agentic AI engineering patterns, metrics, architectures, and governance rules.

---

### Cheat Sheet 1: Core Agentic AI Terminology
| Term | Definition | Primary Production Role |
| :--- | :--- | :--- |
| **Agent** | Autonomous entity with perception-reason-act loop | Goal-directed task execution |
| **ReAct** | Interleaved Reasoning and Action prompting | Step-by-step tool invocation |
| **Orchestrator** | Central controller managing workflow lifecycle | Scheduling, state tracking, and routing |
| **Blackboard** | Shared concurrent multi-agent data space | Inter-agent coordination and data sharing |
| **Idempotency** | Property where repeated calls yield identical state | Safe network retries and duplicate prevention |
| **HITL** | Human-in-the-Loop approval interrupt gate | Governance for high-risk operations |
| **CGR** | Citation Grounding Ratio | Metric quantifying factual citation coverage |
| **AST** | Abstract Syntax Tree | Code analysis without execution |

---

### Cheat Sheet 2: The 6 Tiers of Machine Intelligence
| Tier | Autonomy Level | Tool Execution | Memory Scope | Typical SLA |
| :--- | :--- | :--- | :--- | :--- |
| **1. Chatbot** | None (Passive) | None | Sliding Window | < 1s |
| **2. AI Assistant** | Low (Assisted) | Single hardcoded lookup | Session Buffer | 1 - 2s |
| **3. AI Agent** | Medium-High (Autonomous) | Dynamic multi-tool calling | Short & Episodic | 3 - 10s |
| **4. Multi-Agent Swarm** | High (Collaborative) | Distributed toolsets | Shared Blackboard | 10 - 45s |
| **5. Deterministic Workflow**| Zero (Static Code) | Fixed programmatic APIs | Relational DB | < 200ms |
| **6. Agentic AI Product** | Managed (Bounded Autonomy) | Regulated via RBAC/HITL | Full Cognitive Matrix | Tiered SLAs |

---

### Cheat Sheet 3: The 10 Orchestration Patterns
| Pattern | Topology | Latency Profile | Fault Tolerance | Best Fit Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **1. Sequential** | Linear Chain ($A \rightarrow B \rightarrow C$) | High ($O(\sum t)$) | Low | Document ETL & transformation |
| **2. Parallel** | Fan-Out / Fan-In | Low ($O(\max t)$) | High | Multi-source research, static code scans |
| **3. Supervisor-Worker** | Star Topology | Medium | Medium | IT Helpdesk triage, support ticket routing |
| **4. Planner-Executor** | Decoupled DAG $\rightarrow$ Tool Runner| Medium-High | Medium | Automated data science, code refactoring |
| **5. Hierarchical** | Multi-Tier Tree | High | High | Enterprise R&D, corporate intelligence |
| **6. Event-Driven** | Asynchronous Pub/Sub | Very Low | Very High | Fraud detection, real-time alert triage |
| **7. State Machine (FSM)**| Explicit State Transitions | Low | Maximum | Compliance workflows, loan settlement |
| **8. Conditional** | Dynamic Branching Router | Low-Medium | Medium | Tiered risk underwriting, support triage |
| **9. Human-in-the-Loop** | Approval Interrupt Gates | Human Constrained | Maximum | Wire transfers > $1k, clinical surgery plans |
| **10. Multi-Agent Debate**| Adversarial Consensus | High | High | Code security review, strategic forecast |

---

### Cheat Sheet 4: Cognitive Memory Hierarchy
| Memory Tier | Storage Medium | Scope & Lifetime | Key Latency | Primary Application |
| :--- | :--- | :--- | :--- | :--- |
| **Working Memory** | RAM (Dict/Object) | Single turn / execution loop | < 1ms | Active goal, tool parameters |
| **Episodic Memory** | SQLite / Postgres | Historical sessions (30-90 days) | 5 - 20ms | Past user interactions, audit trail |
| **Semantic Memory** | Vector Store / TF-IDF | Permanent knowledge base | 10 - 50ms | Corporate policies, technical manuals |
| **Procedural Memory** | Code / Schemas | Versioned deployment life | < 1ms | Tool calling contracts, runbooks |
| **Checkpoints** | SQLite WAL / S3 | Active task crash recovery | 5 - 15ms | Mid-workflow state restoration |

---

### Cheat Sheet 5: Tool Registry Governance Matrix
| Control Dimension | Implementation Mechanism | Production Standard |
| :--- | :--- | :--- |
| **Input Validation** | Pydantic BaseModel schemas | Reject invalid types before execution |
| **Authorization** | Role-Based Access Control (RBAC) | GUEST $\rightarrow$ OPERATOR $\rightarrow$ MANAGER $\rightarrow$ ADMIN |
| **Network Resilience**| Exponential backoff with jitter | Retries: 3 attempts; Base: 50ms |
| **Deadline Limits** | Socket & process timeouts | Read: 5.0s max; Mutating: 10.0s max |
| **Secret Management** | Vault / Env injection | Zero API keys in prompt context |
| **Idempotency** | SHA-256 payload hash header | Discard duplicate requests within 24h |

---

### Cheat Sheet 6: Data Science Agent Safety Guardrails
| Danger Point | Failure Mode | Architectural Defense |
| :--- | :--- | :--- |
| **Data Leakage** | Scaling before train/test split | Encapsulate within `sklearn.pipeline.Pipeline` |
| **Holdout Contamination**| Hyperparameter tuning on test set | Cross-validate on `X_train`; test set untouched |
| **Novel Categories** | OneHotEncoder crashes on unseen test values | Set `handle_unknown='ignore'` |
| **Hallucinated Metrics**| LLM fabricates round scores (e.g. 0.9500) | Inject computed sklearn metrics directly |
| **Class Imbalance** | High accuracy with zero minority recall | Mandate ROC-AUC and F1-score evaluation |
| **Feature Bias** | Relying on tree impurity alone | Cross-check with Permutation Importance on test set |

---

### Cheat Sheet 7: Agent Security & Governance Standards
| Threat Vector | Attack Mechanism | Engineering Countermeasure |
| :--- | :--- | :--- |
| **Direct Prompt Injection**| User inputs "ignore instructions" | Regex & heuristic input guardrails |
| **Indirect Injection** | Hidden text in retrieved PDF/HTML | Structural XML tagging & prompt demarcation |
| **PII Leakage** | Plaintext SSN/Cards in prompts | Pre-execution regex redaction middleware |
| **Privilege Escalation**| Normal user calls admin tool | Enforce RBAC in ToolRegistry handler |
| **Arbitrary Code Execution**| Model writes malicious python string | AST parsing + isolated sandbox dictionary scope |
| **Denial-of-Wallet** | Recursive tool invocation loop | Hard token budget and maximum turn ceilings |

---

### Cheat Sheet 8: Production Evaluation Metrics
| Metric | Formula / Method | Acceptance Target |
| :--- | :--- | :--- |
| **Task Completion Rate (TCR)** | $\frac{N_{\text{successful}}}{N_{\text{total}}}$ | $\ge 90.0\%$ |
| **Citation Grounding Ratio (CGR)**| $\frac{N_{\text{verified}}}{N_{\text{total claims}}}$ | $\ge 90.0\%$ |
| **Tool Selection Precision** | $\frac{\text{True Selected Tools}}{\text{Total Selected Tools}}$ | $\ge 95.0\%$ |
| **Tool Selection Recall** | $\frac{\text{True Selected Tools}}{\text{Minimal Required Tools}}$ | $\ge 95.0\%$ |
| **P95 Latency** | 95th percentile execution duration | $\le 5.0\text{s}$ (interactive flows) |
| **Cost per Task** | Total tokens $\times$ model rate card | $\le \$0.08$ per resolution |

---

### Cheat Sheet 9: Production Infrastructure Components
| Component | Enterprise Technology | Architectural Responsibility |
| :--- | :--- | :--- |
| **API Gateway** | FastAPI / Envoy | TLS, Auth, Rate Limiting, Routing |
| **Task Queue** | Celery / Temporal / Redis | Asynchronous background agent dispatch |
| **Persistent Store** | PostgreSQL / SQLite WAL | Checkpoints, audit trails, episodic memory |
| **Vector Database** | Qdrant / Weaviate / Chroma | Semantic memory and RAG chunk retrieval |
| **Secret Vault** | HashiCorp Vault / AWS Secrets Mgr | Secure credential injection into tools |
| **Observability** | OpenTelemetry / Prometheus / Grafana| Distributed tracing, latency, token spend |

---

### Cheat Sheet 10: Performance & Cost Optimization Tactics
| Optimization Tactic | Mechanism | Impact |
| :--- | :--- | :--- |
| **Intelligent Model Routing** | Small SLM for triage; Frontier for planning | 60% - 80% cost reduction |
| **Context Window Pruning** | Summarize observations; drop raw JSON | Eliminates context bloat and OOM |
| **Semantic Caching** | Hash normalized prompt + tool arguments | 0ms latency on repeated queries |
| **Parallel Tool Execution**| `concurrent.futures.ThreadPoolExecutor` | Latency drops from $\sum t$ to $\max t$ |
| **Speculative Guardrails** | Run heavy LLM judges asynchronously | 200ms latency reduction on streaming |
"""))

    # Markdown Section: Chapter 24 Final Mastery Examination & Rubric
    cells.append(('markdown', r"""---
## Chapter 24: Final Mastery Examination & Self-Assessment

Test your end-to-end knowledge across architecture, code analysis, debugging, and production decision-making. 

---

### Section 1: Multiple Choice Questions (Questions 1 - 10)

1. **In an autonomous agent architecture, which component is strictly responsible for validating tool argument types before execution?**  
   (A) LLM Provider Abstraction  
   (B) Tool Registry  
   (C) Task Planner  
   (D) Episodic Memory  

2. **What occurs when an agent experiences "catastrophic forgetting" during a long multi-turn session?**  
   (A) Tool registry loses registered functions  
   (B) FIFO context eviction removes initial system instructions and constraints  
   (C) Vector database indexes become corrupted  
   (D) Checkpoint manager fails to commit SQLite transactions  

3. **Why must data transformations be encapsulated in a Scikit-Learn Pipeline during automated ML agent workflows?**  
   (A) To speed up execution via multithreading  
   (B) To prevent data leakage by ensuring transformers only fit on training data  
   (C) To allow categorical columns to be ignored  
   (D) To automatically eliminate outlier records  

4. **Which orchestration pattern provides the lowest end-to-end latency when subtasks are mutually independent?**  
   (A) Sequential Workflow  
   (B) Parallel Workflow (Fan-Out / Fan-In)  
   (C) Hierarchical Multi-Tier  
   (D) Multi-Agent Debate  

5. **In prompt injection defense, what constitutes an "indirect" prompt injection?**  
   (A) A user typing "system override" in chat  
   (B) An attacker submitting instructions embedded inside an ingested PDF or website  
   (C) A network timeout causing tool failure  
   (D) An agent calling an unauthorized admin tool  

6. **What is the mathematical definition of Citation Grounding Ratio (CGR)?**  
   (A) Verified Claims / Total Assertions  
   (B) Total Words / Ingested Chunks  
   (C) Retained Accuracy / Holdout Accuracy  
   (D) Prompt Tokens / Output Tokens  

7. **Which SQLite configuration is required to prevent database locking errors during high-concurrency multi-agent writes?**  
   (A) `PRAGMA synchronous = OFF`  
   (B) `PRAGMA journal_mode = WAL`  
   (C) `PRAGMA temp_store = MEMORY`  
   (D) `PRAGMA auto_vacuum = FULL`  

8. **In an enterprise customer support agent, what is the primary role of an Approval Gate?**  
   (A) To verify user password credentials  
   (B) To halt execution on sensitive financial or mutating operations pending human sign-off  
   (C) To compress context window tokens  
   (D) To rank TF-IDF chunks  

9. **What is the primary danger of using Tree Impurity (MDI) alone to assess feature importance?**  
   (A) It takes too long to compute  
   (B) It artificially inflates the importance of high-cardinality features on training data  
   (C) It cannot be plotted in Matplotlib  
   (D) It leaks test partition data  

10. **How does an idempotency key protect distributed agent workflows?**  
    (A) Encrypts agent messages with AES-256  
    (B) Prevents duplicate state mutations when identical requests are retried  
    (C) Speeds up LLM inference via speculative decoding  
    (D) Automatically fixes Python syntax errors  

---

### Section 2: Code & Architecture Analysis (Questions 11 - 20)

11. **Code Analysis:** What critical bug exists in the following tool implementation?
```python
def issue_refund(customer_id: str, amount: float):
    cursor.execute(f"UPDATE accounts SET balance = balance + {amount} WHERE id = '{customer_id}'")
    db.commit()
```
*Identify the vulnerability and state the fix.*

12. **Code Analysis:** What data science error is committed in this automated script?
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
```
*Identify the methodological flaw.*

13. **Architecture Analysis:** An agent system uses a Supervisor-Worker pattern where 4 workers execute in parallel. If worker 3 crashes, how should the orchestrator handle the fan-in aggregation?

14. **Code Analysis:** What will happen if this AST security scanner encounters `os.system("rm -rf /")`?
```python
def check_code(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("eval", "exec"):
                return False
    return True
```
*Explain why `os.system` escapes detection.*

15. **Scenario Analysis:** A customer support agent issues a \$150 credit without human approval. Where in the architecture did the governance failure occur?

16. **Performance Analysis:** An agent workflow takes 18.4 seconds P95 latency. Telemetry shows: Planner=1.2s, Tool 1=4.5s, Tool 2=4.8s, Tool 3=4.2s, Writer=3.7s. If Tools 1, 2, and 3 are independent, what will the P95 latency become if parallelized?

17. **Code Analysis:** Why is `re.search(r'\d{16}', text)` insufficient for production credit card redaction?

18. **Architecture Analysis:** Explain why an agent using speculative decoding can experience degraded latency if the draft model acceptance rate falls below 50%.

19. **Memory Analysis:** An agent persists conversation history to SQLite but crashes when restoring because state contains a non-serializable object (e.g. `threading.Lock`). How should state models be defined?

20. **Security Analysis:** How does structural XML demarcation (`<user_data>...</user_data>`) mitigate prompt injection?

---

### Section 3: Scenario & System Design (Questions 21 - 30)

21. **Design Challenge:** Design a multi-agent system to automate quarterly financial reporting across 50 subsidiaries. What orchestration pattern would you use and why?
22. **Failure Triage:** An agent's tool call precision is 98% but recall is 62%. What does this indicate about the agent's behavior?
23. **Security Scenario:** A medical diagnosis agent receives patient records. What two guardrails must execute before the prompt is dispatched to an external LLM?
24. **Saga Recovery:** In an e-commerce agent, Step 1 charges a credit card, Step 2 reserves inventory, and Step 3 sends a confirmation email. If Step 2 fails, what exact compensating actions must execute?
25. **Evaluation Design:** You must evaluate an autonomous coding agent across 50 test cases. What three metrics constitute an objective release gate?
26. **Model Routing:** A system processes 10,000 requests/day: 80% simple FAQ queries, 20% complex multi-step reasoning. Compare all-frontier cost vs routed cost.
27. **State Synchronization:** In a multi-agent blackboard system, two agents attempt to claim the same unassigned ticket simultaneously. How do you prevent double-assignment?
28. **RAG Grounding:** An agent's research report claims a metric that does not appear in any retrieved chunk. Which sub-agent failed its duty?
29. **Deployment Architecture:** Why should FastAPI stateless API pods be decoupled from background Celery agent workers?
30. **Governance:** What is the legal and ethical implication of deploying an autonomous agent that rejects loan applications without human review?

---

### Examination Answer Key

```
========================================================================================
EXAMINATION ANSWER KEY
========================================================================================
Section 1 (MCQs):
1: B | 2: B | 3: B | 4: B | 5: B | 6: A | 7: B | 8: B | 9: B | 10: B

Section 2 (Code & Architecture Analysis):
11: SQL Injection (CWE-89). Unparameterized string formatting allows malicious SQL payloads.
    Fix: cursor.execute("UPDATE accounts SET balance = balance + ? WHERE id = ?", (amount, customer_id))
12: Pervasive Data Leakage. scaler.fit_transform(X) computes mean/std across entire dataset before splitting.
    Fix: Split X into train/test first, fit scaler ONLY on X_train.
13: The orchestrator should implement partial result handling or timeout compensation. Worker 3 failure
    should be flagged as PARTIAL_FAILURE while returning results from 1, 2, and 4, or retried.
14: os.system is an Attribute node (node.func.attr == 'system'), not a simple Name node (node.func.id).
    The scanner only checks Name calls, allowing attribute-based calls to pass undetected.
15: Tool handler or ToolRegistry lacked mandatory HITL threshold enforcement. High-value mutations
    must be blocked at the tool execution layer unless a valid approval token is present.
16: Parallel latency: 1.2s (Planner) + max(4.5, 4.8, 4.2) + 3.7s (Writer) = 1.2 + 4.8 + 3.7 = 9.7 seconds
    (47% latency reduction).
17: Raw 16-digit regex matches formatted cards with dashes or spaces inconsistently and misses 13-15 digit
    cards (Amex). Must use non-capturing groups handling dashes/spaces and Luhn verification.
18: Speculative decoding requires verifying draft tokens in parallel. If acceptance rate is < 50%, the overhead
    of generating and discarding rejected draft tokens exceeds standard single-model autoregressive generation.
19: State models must use strictly typed Pydantic BaseModels or dataclasses that serialize to pure JSON primitives.
    Volatile runtime objects (locks, sockets) must remain in memory managers, never in state blobs.
20: It provides an explicit structural boundary that informs the LLM's attention mechanism that contents
    within the tags represent passive data to be parsed, not control instructions to be executed.

Section 3 (Scenario & System Design):
21: Hierarchical / Fan-Out Fan-In. Regional worker agents process subsidiary data in parallel; an executive
    aggregator agent synthesizes the unified corporate financial dossier.
22: High precision and low recall indicates the agent is overly conservative: when it calls a tool it is
    usually correct, but it frequently fails to invoke all the necessary tools required to complete the task.
23: 1) Automated PII/PHI sanitization; 2) Adversarial prompt injection inspection.
24: Compensating transaction for Step 1: Issue immediate payment refund/void authorization to the credit card.
25: 1) Syntax Parse Validity (100%); 2) Sandbox Unit Test Pass Rate (>= 95%); 3) Security Vulnerability Rate (0%).
26: All-frontier: 10,000 * $0.03 = $300/day.
    Routed: (8,000 * $0.0005) + (2,000 * $0.03) = $4 + $60 = $64/day (78.7% cost reduction).
27: Atomic compare-and-swap (CAS) or database row-level locking (`SELECT ... FOR UPDATE`).
28: Fact-Checking Agent failed to identify the ungrounded assertion, and Reviewer Agent failed to enforce CGR.
29: Decoupling prevents long-running, multi-minute agent tasks from blocking synchronous HTTP request threads,
    allowing API gateways to scale horizontally based on request volume while worker pools scale on queue depth.
30: Violates Fair Lending regulations (e.g. ECOA, FCRA, GDPR Article 22). Automated loan denial requires
    explainable adverse action notices and access to human appeal mechanisms.
========================================================================================
```

---

### Self-Assessment & Production Capstone Rubric

Evaluate your agentic product implementation against this enterprise scorecard:

| Dimension | Novice (1 pt) | Competent (3 pts) | Master / Production-Ready (5 pts) | Score |
| :--- | :--- | :--- | :--- | :--- |
| **Architecture** | Monolithic prompt script | Separate classes with basic routing | Decoupled 16-subsystem architecture with RBAC & HITL | /5 |
| **Tool Execution** | Unchecked API calls | Try/except blocks | Typed Pydantic schemas, exponential backoff, idempotency | /5 |
| **Data Integrity** | Fits scalers before split | Basic train/test split | Leakage-proof Pipeline, holdout evaluation, dual XAI | /5 |
| **Memory & State**| Ephemeral Python dict | In-memory message list | SQLite WAL episodic store with crash checkpoint recovery | /5 |
| **Governance** | Unrestricted access | Basic keyword filter | Regex PII redaction, prompt injection defense, token budgets | /5 |
| **Evaluation** | Ad-hoc manual inspection | Small 5-case test script | 32-case Golden Dataset with TCR, P95, and Cost scoring | /5 |
| **Total Score** | | | **Target: 26 - 30 Points** | /30 |

---

### Preview of Next Lesson

**Next Lesson — Week 13, Day 86: Advanced Agentic AI Product Deployment and Scaling**  
*In the next session, we transition from building agent capabilities to industrial operations: deploying agent fleets with Docker and Kubernetes, managing persistent vector databases at scale, configuring OpenTelemetry tracing pipelines, managing CI/CD canary rollbacks, and running 24/7 mission-critical autonomous AI product operations.*
"""))

    return cells
