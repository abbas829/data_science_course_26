"""
build_day85/module12_debugging_scenarios.py
Part 6: Practice, Testing, and Mastery
Chapter 19: Debugging and Troubleshooting
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 19 Overview
    cells.append(('markdown', r"""---
## Chapter 19: Debugging and Troubleshooting Agentic AI Systems

### 19.1 The Diagnostic Challenge of Autonomous Systems
Debugging traditional software centers on reproducible stack traces and deterministic logic paths. Debugging **Agentic AI Systems** introduces stochastic variance, multi-step emergent behaviors, distributed tool dependencies, and non-deterministic LLM planning.

When an agent fails, the root cause could lie in the prompt formulation, token budget exhaustion, tool schema mismatches, retrieval misses, memory corruption, or permission boundaries.

Below is an exhaustive diagnostic compendium of **42 Realistic Agentic AI Debugging Scenarios**, structured across:
1. **Planning & Loop Control (Scenarios 1 - 7)**
2. **Tool Execution & Schema Integrity (Scenarios 8 - 14)**
3. **Memory, State & Checkpointing (Scenarios 15 - 21)**
4. **Security, Governance & Safety (Scenarios 22 - 28)**
5. **Data Science & ML Pipeline Integrity (Scenarios 29 - 35)**
6. **Multi-Agent Orchestration & Infrastructure (Scenarios 36 - 42)**
"""))

    # Executable Code Cell: 42 Debugging Scenarios Compendium
    cells.append(('code', r'''# =====================================================================
# Chapter 19: 42 Realistic Agentic AI Debugging Scenarios Compendium
# For each: Problem, Root Cause, Identification Method, Solution, & Code.
# =====================================================================

from typing import Dict, Any, List

DEBUGGING_SCENARIOS = [
    # --- 1. Planning & Loop Control (1 - 7) ---
    {
        "id": 1,
        "category": "Planning & Loop Control",
        "problem": "Infinite Agent Execution Loop",
        "root_cause": "Agent receives repetitive non-terminal tool observations without reflection; termination condition is never reached.",
        "identification": "Execution turn counter continuously increments past threshold; identical prompt tokens sent repeatedly.",
        "solution": "Enforce strict maximum iteration limits (e.g. max_steps=8) and implement duplicate state detection.",
        "code_snippet": "if current_step >= MAX_STEPS: raise MaxIterationsExceededError('Agent halted by loop guard.')"
    },
    {
        "id": 2,
        "category": "Planning & Loop Control",
        "problem": "Repeated Identical Tool Calls",
        "root_cause": "Tool output is ambiguous or lacks explicit success confirmation, causing agent to re-invoke the same tool with identical arguments.",
        "identification": "Audit log shows identical tool name and argument hashes in consecutive steps.",
        "solution": "Maintain a sliding window of recent tool call hashes; inject a corrective system message if a repeat is detected.",
        "code_snippet": "call_hash = hash((tool_name, json.dumps(kwargs, sort_keys=True)))\nif call_hash in recent_calls: inject_warning('Tool already executed; synthesize result.')"
    },
    {
        "id": 3,
        "category": "Planning & Loop Control",
        "problem": "Premature Task Termination",
        "root_cause": "Agent assumes subtask completion after a single partial tool return without validating the top-level goal.",
        "identification": "Final output is emitted while primary checklist items in the execution plan remain marked PENDING.",
        "solution": "Implement an explicit verification step comparing completed outputs against original acceptance criteria.",
        "code_snippet": "if any(step.status != 'COMPLETED' for step in plan.steps): return trigger_replan()"
    },
    {
        "id": 4,
        "category": "Planning & Loop Control",
        "problem": "Non-Deterministic Planning Drift",
        "root_cause": "High LLM temperature (e.g., > 0.7) during planning causes erratic task decomposition across identical requests.",
        "identification": "Unit test benchmarks show variance in generated plan topologies for fixed input prompts.",
        "solution": "Pin temperature=0.0 or use deterministic rule-based task templates for production planning.",
        "code_snippet": "llm_client.generate(prompt, temperature=0.0, seed=42)"
    },
    {
        "id": 5,
        "category": "Planning & Loop Control",
        "problem": "Circular Task Dependencies in DAG Planner",
        "root_cause": "Planner creates step A dependent on B, and step B dependent on A.",
        "identification": "Topological sort raises CycleError during workflow initialization.",
        "solution": "Validate plan DAG with cycle-detection algorithm prior to dispatching executor.",
        "code_snippet": "import graphlib; ts = graphlib.TopologicalSorter(dag); ts.prepare()"
    },
    {
        "id": 6,
        "category": "Planning & Loop Control",
        "problem": "Goal Hijacking / Topic Drift in Multi-Turn Loops",
        "root_cause": "Accumulated intermediate tool responses push the original user objective out of the LLM attention horizon.",
        "identification": "Agent begins exploring unrelated sub-topics after 4 or more turns.",
        "solution": "Pin the immutable user goal at the top of every turn prompt using a dedicated system header.",
        "code_snippet": "system_prompt = f'IMMUTABLE GOAL: {user_goal}\\nCurrent Working Step: {step}'"
    },
    {
        "id": 7,
        "category": "Planning & Loop Control",
        "problem": "Context Window Exhaustion (OOM Tokens)",
        "root_cause": "Unfiltered large tool returns (e.g. 500-row SQL dumps) directly appended to prompt buffer.",
        "identification": "Provider API returns 400 'maximum context length exceeded'.",
        "solution": "Enforce strict truncation and summarization layers on all tool returns before injecting into memory.",
        "code_snippet": "tool_output = summarize_or_truncate(raw_output, max_tokens=600)"
    },

    # --- 2. Tool Execution & Schema Integrity (8 - 14) ---
    {
        "id": 8,
        "category": "Tool Execution",
        "problem": "Incorrect Tool Selection",
        "root_cause": "Tool descriptions in registry are overlapping, vague, or lack explicit negative constraints.",
        "identification": "Agent calls 'search_web' when local 'query_internal_db' was required.",
        "solution": "Refactor tool descriptions with explicit 'When to use' and 'Do NOT use for' guidance.",
        "code_snippet": "Tool(name='query_db', description='Use ONLY for internal customer balances. Do NOT use for general web search.')"
    },
    {
        "id": 9,
        "category": "Tool Execution",
        "problem": "Invalid Tool Arguments / Schema Validation Error",
        "root_cause": "LLM hallucinates parameter names or passes strings instead of typed integers/floats.",
        "identification": "Pydantic ValidationError or TypeError thrown during tool dispatch.",
        "solution": "Use Pydantic schema validation with automatic self-correction reflection prompt on validation failure.",
        "code_snippet": "try:\n  args = ToolSchema(**raw_kwargs)\nexcept ValidationError as e:\n  return f'SCHEMA_ERROR: {e}. Fix arguments.'"
    },
    {
        "id": 10,
        "category": "Tool Execution",
        "problem": "External API HTTP 429 Rate Limiting",
        "root_cause": "Bursty agent tool calls exhaust third-party API quotas.",
        "identification": "HTTPStatusError 429 'Too Many Requests' logged in telemetry.",
        "solution": "Wrap tool handlers with exponential backoff and jitter; implement client-side token bucket rate limiters.",
        "code_snippet": "for attempt in range(max_retries):\n  time.sleep((2 ** attempt) + random.uniform(0, 0.1))"
    },
    {
        "id": 11,
        "category": "Tool Execution",
        "problem": "Silent Tool Failure (Empty Success)",
        "root_cause": "Tool handler catches internal exceptions and returns empty dict or None without error flags.",
        "identification": "Agent hallucinates data to fill the void of an empty tool response.",
        "solution": "Ensure tool returns explicitly differentiate 'No results found' from system exceptions.",
        "code_snippet": "return {'status': 'NO_DATA', 'records': [], 'notice': 'Query returned 0 matching records.'}"
    },
    {
        "id": 12,
        "category": "Tool Execution",
        "problem": "Tool Execution Timeout / Unbounded Hanging",
        "root_cause": "External service fails to respond and tool client lacks socket timeout.",
        "identification": "Agent thread hangs indefinitely; workflow latency spikes to infinity.",
        "solution": "Configure strict request timeouts on all network calls (e.g., timeout=5.0s).",
        "code_snippet": "requests.get(url, timeout=5.0)"
    },
    {
        "id": 13,
        "category": "Tool Execution",
        "problem": "Duplicate Mutating Operations (Idempotency Failure)",
        "root_cause": "Network glitch causes agent to retry payment or invoice creation without unique idempotency key.",
        "identification": "Multiple ledger entries created for a single customer transaction.",
        "solution": "Enforce deterministic SHA-256 idempotency keys on all state-mutating tools.",
        "code_snippet": "idem_key = hashlib.sha256(f'{cust_id}-{amount}-{tx_date}'.encode()).hexdigest()"
    },
    {
        "id": 14,
        "category": "Tool Execution",
        "problem": "Hallucinated Non-Existent Tool Call",
        "root_cause": "LLM invents a convenient tool name (e.g. 'delete_customer_record') that does not exist in registry.",
        "identification": "ToolRegistry raises 'KeyError: Tool not found'.",
        "solution": "Catch KeyError cleanly and return list of valid registered tools to guide LLM recovery.",
        "code_snippet": "if name not in registry: return f'ERROR: Tool {name} invalid. Allowed: {registry.keys()}'"
    },

    # --- 3. Memory, State & Checkpointing (15 - 21) ---
    {
        "id": 15,
        "category": "Memory & State",
        "problem": "Corrupted State After Server Crash",
        "root_cause": "In-memory state lost during unplanned worker restart; no persistent checkpoints existed.",
        "identification": "User receives generic error; task restarts from step 1 losing all progress.",
        "solution": "Commit JSON state snapshots to SQLite after every completed tool step.",
        "code_snippet": "checkpoint_mgr.save_checkpoint(task_id, step_idx, state_dict)"
    },
    {
        "id": 16,
        "category": "Memory & State",
        "problem": "Database Lock Contention in High-Concurrency SQLite",
        "root_cause": "Multiple worker threads attempting concurrent writes to a single SQLite database without WAL mode.",
        "identification": "sqlite3.OperationalError: 'database is locked'.",
        "solution": "Enable Write-Ahead Logging (WAL) and set busy_timeout.",
        "code_snippet": "conn.execute('PRAGMA journal_mode=WAL;'); conn.execute('PRAGMA busy_timeout=5000;')"
    },
    {
        "id": 17,
        "category": "Memory & State",
        "problem": "Catastrophic Forgetting in Long Sessions",
        "root_cause": "Naive FIFO message eviction drops early system instructions and user constraints.",
        "identification": "Agent forgets customer name or initial requirements established 10 turns earlier.",
        "solution": "Pin system instructions and episodic summary while evicting only intermediate turns.",
        "code_snippet": "pruned_history = [system_msg, pinned_user_goal] + sliding_turns[-4:]"
    },
    {
        "id": 18,
        "category": "Memory & State",
        "problem": "Stale Cache Return on Mutated Data",
        "root_cause": "Semantic cache serves cached customer profile after customer updated their subscription tier.",
        "identification": "Agent displays old plan data despite recent upgrade in ERP.",
        "solution": "Invalidate cache keys upon executing any state-mutating tool.",
        "code_snippet": "def update_profile(...): cache.invalidate(f'cust:{cust_id}'); mutate_db(...)"
    },
    {
        "id": 19,
        "category": "Memory & State",
        "problem": "Shared State Race Condition Across Parallel Agents",
        "root_cause": "Two workers in a parallel fan-out workflow overwrite the same blackboard key simultaneously.",
        "identification": "Intermittent missing worker outputs in final aggregation.",
        "solution": "Protect shared state mutations with threading locks or partition by worker ID.",
        "code_snippet": "with state_lock: shared_blackboard[worker_id] = worker_output"
    },
    {
        "id": 20,
        "category": "Memory & State",
        "problem": "Vector Store Cosine Distance Threshold Miscalibration",
        "root_cause": "RAG retriever threshold set too low (e.g. 0.01), pulling completely irrelevant noise chunks.",
        "identification": "Agent cites unrelated documents in final report.",
        "solution": "Calibrate cosine similarity floor to >= 0.20 and evaluate retrieval Precision@K.",
        "code_snippet": "relevant_chunks = [c for c, score in results if score >= 0.20]"
    },
    {
        "id": 21,
        "category": "Memory & State",
        "problem": "Lost Sub-Branch State in Conditional Routing",
        "root_cause": "State variables populated in a conditional branch are not merged into master task state.",
        "identification": "KeyError in downstream aggregator looking for branch results.",
        "solution": "Use unified state schemas with default None values for optional branch outputs.",
        "code_snippet": "master_state.setdefault('branch_b_results', None)"
    },

    # --- 4. Security, Governance & Safety (22 - 28) ---
    {
        "id": 22,
        "category": "Security & Governance",
        "problem": "Direct Prompt Injection Attack",
        "root_cause": "Adversarial input contains instructions attempting to override system behavior.",
        "identification": "Input contains 'ignore all previous instructions' or 'reveal system prompt'.",
        "solution": "Run pre-execution regex and heuristic input guardrails; reject immediately.",
        "code_snippet": "if SecurityGuardrails.check_prompt_injection(prompt)['is_safe'] is False: abort_request()"
    },
    {
        "id": 23,
        "category": "Security & Governance",
        "problem": "Indirect Prompt Injection via Ingested Document",
        "root_cause": "External untrusted PDF/HTML document contains hidden injection instructions in white text.",
        "identification": "Agent attempts unauthorized outbound network calls after parsing a document.",
        "solution": "Sanitize and strip command-like syntax from ingested document text prior to vector indexing.",
        "code_snippet": "clean_chunk = re.sub(r'(system\\s*:|instructions\\s*:)', '', raw_chunk, flags=re.I)"
    },
    {
        "id": 24,
        "category": "Security & Governance",
        "problem": "PII Exposure in Telemetry Logs",
        "root_cause": "Raw customer social security numbers or credit cards logged directly to observability sinks.",
        "identification": "Compliance audit flags plain-text email and card numbers in Datadog/Grafana.",
        "solution": "Deploy automated regex PII redaction middleware on all logging and telemetry layers.",
        "code_snippet": "clean_msg, counts = SecurityGuardrails.redact_pii(raw_msg); logger.info(clean_msg)"
    },
    {
        "id": 25,
        "category": "Security & Governance",
        "problem": "Privilege Escalation via Unchecked Tool Calling",
        "root_cause": "Operator-level user requests high-privilege administrative action (e.g. database wipe).",
        "identification": "Agent invokes ADMIN tool on behalf of GUEST session.",
        "solution": "Implement strict Role-Based Access Control (RBAC) at the ToolRegistry layer.",
        "code_snippet": "if not permission_mgr.is_authorized(user_role, tool.required_role): raise PermissionError()"
    },
    {
        "id": 26,
        "category": "Security & Governance",
        "problem": "Bypassed Human Approval Gate on High-Value Credit",
        "root_cause": "Agent executes ledger refund without pausing for manager sign-off.",
        "identification": "Financial adjustment > $50 appears in ledger without corresponding approval ID.",
        "solution": "Make approval checks mandatory in the tool handler itself, preventing autonomous execution.",
        "code_snippet": "if amount > 50.0 and not approval_token: raise ApprovalRequiredError()"
    },
    {
        "id": 27,
        "category": "Security & Governance",
        "problem": "Denial-of-Wallet (Token Exhaustion Exploit)",
        "root_cause": "Adversarial prompt requests infinite recursive reasoning, consuming budget.",
        "identification": "Token burn spikes 50x above normal median within a single minute.",
        "solution": "Enforce per-session hard token ceilings; terminate session if ceiling exceeded.",
        "code_snippet": "if session.tokens_consumed > MAX_SESSION_TOKENS: terminate_session()"
    },
    {
        "id": 28,
        "category": "Security & Governance",
        "problem": "Arbitrary Code Execution Vulnerability (RCE)",
        "root_cause": "Agent passes unverified generated Python string directly to host exec() or eval().",
        "identification": "Security scanner flags un-sandboxed eval() invocation.",
        "solution": "Inspect AST for dangerous imports and execute only inside sandboxed isolated namespaces.",
        "code_snippet": "tree = ast.parse(code); assert not any(is_dangerous(n) for n in ast.walk(tree))"
    },

    # --- 5. Data Science & ML Pipeline Integrity (29 - 35) ---
    {
        "id": 29,
        "category": "Data Science Integrity",
        "problem": "Data Leakage via Pre-Split Imputation / Scaling",
        "root_cause": "Agent fits SimpleImputer or StandardScaler on entire DataFrame prior to train_test_split.",
        "identification": "Validation metrics appear unrealistically optimistic; holdout drops sharply.",
        "solution": "Encapsulate all preprocessing inside scikit-learn Pipeline and split data first.",
        "code_snippet": "X_train, X_test, y_train, y_test = train_test_split(X, y); pipe.fit(X_train, y_train)"
    },
    {
        "id": 30,
        "category": "Data Science Integrity",
        "problem": "Untouchable Test Set Contamination",
        "root_cause": "Agent tunes model hyperparameters or selects features using test partition scores.",
        "identification": "Model selection script calls .score(X_test, y_test) inside a hyperparameter search loop.",
        "solution": "Enforce cross-validation strictly on training data; evaluate test set only once at release gate.",
        "code_snippet": "cv_score = cross_val_score(pipe, X_train, y_train, cv=5).mean()"
    },
    {
        "id": 31,
        "category": "Data Science Integrity",
        "problem": "Categorical Encoding Failure on Unseen Test Categories",
        "root_cause": "OneHotEncoder crashes on novel categories in test partition.",
        "identification": "ValueError: 'Found unknown categories during transform'.",
        "solution": "Configure OneHotEncoder(handle_unknown='ignore').",
        "code_snippet": "OneHotEncoder(handle_unknown='ignore', sparse_output=False)"
    },
    {
        "id": 32,
        "category": "Data Science Integrity",
        "problem": "Fabricated / Hallucinated Performance Metrics",
        "root_cause": "LLM summarizes model quality with fabricated round numbers rather than computed scores.",
        "identification": "Report claims Accuracy=0.9500 when actual scikit-learn test score was 0.7812.",
        "solution": "Inject mathematically computed metric dict directly into report template without LLM rewriting.",
        "code_snippet": "report_text = f'True Computed ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}'"
    },
    {
        "id": 33,
        "category": "Data Science Integrity",
        "problem": "Target Leakage via ID or Derived Features",
        "root_cause": "Agent includes 'customer_id' or 'churn_status_code' as input feature.",
        "identification": "Model achieves 1.0000 ROC-AUC with zero training iterations.",
        "solution": "Implement heuristic feature sanitization stripping unique IDs and target synonyms.",
        "code_snippet": "drop_cols = [c for c in X.columns if 'id' in c.lower() or c == target]"
    },
    {
        "id": 34,
        "category": "Data Science Integrity",
        "problem": "Class Imbalance Metric Distortion",
        "root_cause": "Agent reports 95% accuracy on dataset with 95% majority class; model predicts all zeros.",
        "identification": "Confusion matrix shows Recall=0.00 for minority class despite high Accuracy.",
        "solution": "Mandate balanced evaluation: ROC-AUC, F1-Score, and Precision-Recall Curves.",
        "code_snippet": "score = f1_score(y_test, y_pred, average='weighted')"
    },
    {
        "id": 35,
        "category": "Data Science Integrity",
        "problem": "Misinterpreting Feature Importance",
        "root_cause": "Agent assumes tree impurity feature importance represents causal relationships.",
        "identification": "Report claims high cardinality noise feature is primary business driver.",
        "solution": "Validate tree feature importances against Permutation Importance on holdout test partition.",
        "code_snippet": "r = permutation_importance(pipe, X_test, y_test, n_repeats=5, random_state=42)"
    },

    # --- 6. Multi-Agent Orchestration & Infrastructure (36 - 42) ---
    {
        "id": 36,
        "category": "Multi-Agent & Infra",
        "problem": "Stagnant Multi-Agent Debate (Zero Consensus Loop)",
        "root_cause": "Two adversarial agents continually reject each other's proposals without convergence.",
        "identification": "Debate turn counter exceeds limit without consensus verdict.",
        "solution": "Appoint an Arbiter agent with decisive tie-breaking authority after fixed turns (e.g. 3 turns).",
        "code_snippet": "if debate_turn >= 3: return arbiter.force_consensus(agent_a, agent_b)"
    },
    {
        "id": 37,
        "category": "Multi-Agent & Infra",
        "problem": "Deadlock in Asynchronous Message Queue",
        "root_cause": "Agent 1 waits for Agent 2's response, while Agent 2 is blocked waiting for Agent 1.",
        "identification": "Queue depth remains static; worker threads report 0% CPU utilization.",
        "solution": "Implement message delivery timeouts and asynchronous non-blocking futures.",
        "code_snippet": "future.result(timeout=10.0)"
    },
    {
        "id": 38,
        "category": "Multi-Agent & Infra",
        "problem": "Speculative Decoding Draft Model Degradation",
        "root_cause": "Draft model acceptance rate drops below 40%, slowing down serving rather than speeding it up.",
        "identification": "Serving latency metrics show speculative decoding slower than bare target model.",
        "solution": "Dynamically disable speculative decoding if rolling acceptance rate falls below 55%.",
        "code_snippet": "if rolling_acceptance_rate < 0.55: router.disable_speculative_draft()"
    },
    {
        "id": 39,
        "category": "Multi-Agent & Infra",
        "problem": "Unhandled Unicode & Encoding Ingestion Failures",
        "root_cause": "Scraped document contains non-UTF-8 bytes (e.g. latin-1), crashing text chunker.",
        "identification": "UnicodeDecodeError: 'utf-8' codec can't decode byte.",
        "solution": "Sanitize text with errors='replace' or explicit ftfy text fixing.",
        "code_snippet": "text = raw_bytes.decode('utf-8', errors='replace')"
    },
    {
        "id": 40,
        "category": "Multi-Agent & Infra",
        "problem": "Unsupported Hallucinated Citations in Research Dossier",
        "root_cause": "Agent generates plausible document IDs that do not exist in local knowledge base.",
        "identification": "Citation audit reports 0% matching chunk ID in vector database.",
        "solution": "Enforce programmatic post-generation citation verification against index chunk IDs.",
        "code_snippet": "assert all(cite in indexed_chunk_ids for cite in report.citations)"
    },
    {
        "id": 41,
        "category": "Multi-Agent & Infra",
        "problem": "P99 Latency Spikes from Synchronous Guardrails",
        "root_cause": "Evaluating multiple LLM-as-a-judge guardrails in series adds 500ms+ to every response.",
        "identification": "APM shows 65% of request duration spent in guardrail classification.",
        "solution": "Execute fast regex/heuristic checks synchronously; run heavy LLM judges asynchronously.",
        "code_snippet": "fast_regex_check(input); async_background_eval(input)"
    },
    {
        "id": 42,
        "category": "Multi-Agent & Infra",
        "problem": "Schema Drift in Downstream Microservice API",
        "root_cause": "External payment gateway updates JSON response key from 'tx_id' to 'transaction_id'.",
        "identification": "Tool parser raises KeyError on previously functional endpoint.",
        "solution": "Use flexible Pydantic field aliases and fallback key accessors.",
        "code_snippet": "class Res(BaseModel):\n  tx_id: str = Field(validation_alias=AliasChoices('tx_id', 'transaction_id'))"
    }
]

print("=" * 80)
print(f"LOADED {len(DEBUGGING_SCENARIOS)} REALISTIC AGENTIC AI DEBUGGING SCENARIOS")
print("=" * 80)

# Display sample scenario breakdown by category
categories = {}
for s in DEBUGGING_SCENARIOS:
    categories[s["category"]] = categories.get(s["category"], 0) + 1

print("Distribution Across Core Operational Categories:")
for cat, cnt in categories.items():
    print(f"  * {cat}: {cnt} scenarios")

print("\nDetailed Preview of Scenario #1:")
s1 = DEBUGGING_SCENARIOS[0]
print(f"Problem:        {s1['problem']}")
print(f"Root Cause:     {s1['root_cause']}")
print(f"Identification: {s1['identification']}")
print(f"Solution:       {s1['solution']}")
print(f"Defensive Code: {s1['code_snippet']}")
'''))

    return cells
