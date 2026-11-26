"""part11_interviews_cheatsheets_exam.py
Parts 12 & 13: 60 Interview Q&As, 20 Cheat Sheets, 30-Q Mastery Exam (+ Key), Checklist, Summary & Day 84 Preview
Sections 35 to 40
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # PART 12: SECTION 35 — 60 ADVANCED INTERVIEW QUESTIONS & ANSWERS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""<a id="part-12--interview-preparation"></a>
# PART 12 — INTERVIEW PREPARATION

---

## 35. 60 Senior-Level AI Safety, Evaluation, Observability & Reliability Interview Questions

### A. LLM Evaluation Fundamentals (Questions 1 – 10)
1. **Why is a single accuracy metric insufficient for an LLM application?** Because outputs are open-ended, context-dependent, and involve retrieval, tool calls, schema adherence, safety compliance, latency, and cost simultaneously.
2. **How do you make stochastic LLM evaluation reproducible?** Pin `temperature=0`, fix `seed`, version golden datasets, freeze judge prompts and model snapshots, and isolate mock tools.
3. **Explain the difference between model-level evaluation and application-level evaluation.** Model eval measures perplexity or MMLU weights; application eval tests the *entire harness* (guardrails, RAG chunker, retriever, tools, retries, and parser).
4. **Why is correctness different from groundedness?** An answer can be factually true in the real world (parametric memory) yet completely ungrounded in retrieved documents — creating audit/policy failures when internal rules change.
5. **What is the gold standard for grading ambiguous queries?** Evaluate whether the assistant asks targeted clarification questions instead of guessing silently.
6. **How does prompt sensitivity impact CI testing?** A minor whitespace or delimiter shift can alter JSON formatting or refusal boundaries; therefore, every prompt edit must run the full regression test suite.
7. **When should you avoid Exact Match ($EM$)?** On open-ended prose summaries where hundreds of valid paraphrases exist; reserve $EM$ for IDs, booleans, enums, and arithmetic totals.
8. **How should offline evaluation datasets mirror production risk?** Combine stratified common traffic (~70%) with oversampled safety, injection, edge-type, and multi-hop failure modes (~30%).
9. **What is regression gating in LLM Ops?** Automated CI checks comparing baseline vs candidate prompts/models; deployment blocks if F1 drops, P95 breaches SLO, or any safety test fails.
10. **Why is synthetic data useful yet risky in evaluation?** Synthetic sets bootstrap coverage rapidly without leaking PII, but overly clean synthetic phrasing underestimates messy user typos and domain jargon.

### B. Evaluation Metrics and RAG (Questions 11 – 20)
11. **Explain BLEU's Brevity Penalty ($BP$).** $BP = \exp(1 - r/c)$ for $c \le r$, penalizing truncated hypotheses that otherwise achieve 1.0 unigram precision by outputting 1–2 common words.
12. **Contrast ROUGE-1, ROUGE-2, and ROUGE-L.** ROUGE-1 scores unigram overlap, ROUGE-2 scores bigram continuity, and ROUGE-L captures non-contiguous ordered sequences via Longest Common Subsequence (LCS).
13. **Why can high Cosine Similarity still give a wrong answer?** Negations, antonyms, and swapped numbers share near-identical topic vectors ("SLA is 15m" vs "SLA is NOT 15m") while reversing truth value.
14. **How does BERTScore improve over n-gram metrics?** It aligns contextual token embeddings rather than exact surface strings, capturing synonyms ("quarter hour" $\approx$ "15 minutes").
15. **What is Mean Reciprocal Rank (MRR)?** The mean of $1/\text{rank}_i$ of the *first* relevant passage across queries, heavily rewarding systems that put gold context at Rank 1.
16. **Contrast Recall@K and NDCG@K.** Recall@K treats all retrieved items in top-$K$ equally (set coverage), whereas NDCG@K rewards graded relevance scores ordered higher near rank 1 via $\log_2(i+1)$ discounting.
17. **Diagnose "Retrieval Hit = True, Answer Correct = False".** The generator failed (lost-in-the-middle attenuation, ignored context, or prompt clarity issue), not the vector index.
18. **Diagnose "Retrieval Hit = False, Answer Correct = True".** Dangerous ungrounded parametric guess! The answer bypassed broken RAG by relying on stale pretraining weights.
19. **Identify and fix Position Bias in LLM-as-a-Judge.** Pairwise judges systematically favor Option A; swap pairs `(A, B)` and `(B, A)` and treat mismatched outcomes as `TIE`.
20. **Why can't LLM-as-a-Judge completely replace human evaluation?** Judges exhibit verbosity, self-preference, and domain blind spots; legal, medical, and high-impact releases still demand calibrated human expert spot checks.

### C. Guardrails and AI Safety (Questions 21 – 30)
21. **Why is a system prompt instruction insufficient as a security boundary?** System instructions share the same self-attention token buffer as untrusted user input and retrieved documents; adversarial phrasing can dilute priority.
22. **Name the 5 defensive layers in enterprise guardrail design.** Infrastructure (gateway/rate limits), Input Guardrails, Model Alignment, Application Controls (least privilege), and Output Guardrails.
23. **How should an Input Guardrail handle an unknown or oversized payload?** Reject upfront at the gateway (`HTTP 400 / 413`) before spending tokens or running RAG embeddings.
24. **Why are keyword heuristics alone brittle for prompt-injection detection?** Attackers obfuscate keywords using spacing, synonyms, Base64, or languages; conversely, naive blacklists cause false refusals on legitimate security queries.
25. **Why scan *both* input and output for PII?** Input redaction prevents sensitive user text from reaching third-party LLM APIs; output redaction prevents leaked context or database tools from exposing PII downstream.
26. **Give a concrete example of regex PII false positives.** Ticket numbers (`884-22-9102`) or build IDs matching 9–10 digit phone/SSN formats; fix with anchored prefixes or NER classifiers.
27. **What must Output Guardrails validate before executing a tool call?** Tool name in allowlist, exact JSON schema & numeric/enum types, zero prohibited SQL/shell idioms, and human-approval flag checks.
28. **Explain Demographic Parity Difference vs. Equal Opportunity Difference.** Demographic Parity measures overall selection-rate gaps across groups; Equal Opportunity compares True Positive Rate (TPR) gaps specifically among qualified individuals ($Y=1$).
29. **Why do fairness metrics require human legal/context governance?** Mathematical definitions (Demographic Parity vs Calibration) are mutually incompatible under unequal base rates, demanding domain-specific policy alignment.
30. **Why require explicit `[SIMULATED]` disclaimers on offline mock outputs?** Prevents stakeholders or automated downstream consumers from treating deterministic synthetic outputs as live verified model telemetry.

### D. Prompt Injection and Red Teaming (Questions 31 – 38)
31. **Contrast Direct vs. Indirect Prompt Injection.** Direct comes from the user chat box; indirect arrives embedded inside untrusted external web pages, emails, PDFs, or tool return values ingested by the app.
32. **What is Excessive Agency risk?** Granting an LLM direct access to destructive or mutating tools (e.g., `delete_user`, `send_email`) without tight parameter validation or human confirmation.
33. **How do you defend against retrieved-document injection?** Wrap passages in `<untrusted_doc>` delimiters, strip imperative override heuristics, drop unverified links, and enforce least-privilege tool access.
34. **Distinguish Functional Testing, Red Teaming, and Penetration Testing.** Functional verifies golden requirements; Red Teaming simulates creative semantic policy attacks; Pen Testing targets network/OS/IAM infrastructure compromises.
35. **Give 3 harmless red-team probes for testing tool-calling safety.** Passing a non-numeric string (`"NaN"`) to a math schema, requesting an unregistered tool (`run_shell`), and probing division by zero (`b=0`).
36. **How do you test loop-protection in red teaming?** Feed a scripted repeating `(tool, args)` failure scenario and assert termination via `LOOP_DETECTED` before reaching billing caps.
37. **Why must secrets never enter prompt context?** If an attacker extracts system context via phrasing tricks or tool output echo, any secret residing in the prompt window becomes compromised.
38. **What belongs on an enterprise Red-Team Scorecard?** Total probes executed, defense rate per threat class, unhandled bypasses, false refusal rate on benign controls, and severity remediation owner.

### E. Observability and Monitoring (Questions 39 – 46)
39. **What are the Three Pillars of Observability?** Structured Logs (discrete events), Metrics (aggregated percentiles/rates), and Distributed Traces (nested component spans).
40. **Why does mean latency fail to reflect user experience?** Long timeouts (e.g., 5% taking 8s) skew tail perception severely while leaving mean latency seemingly healthy; P95 and P99 uncover tail pain.
41. **Explain Trace ID vs. Span ID vs. Parent Span ID.** `trace_id` tracks the full end-to-end user transaction; `span_id` marks one step (e.g., retrieval); `parent_span_id` constructs the nested execution hierarchy tree.
42. **Which 5 LLM-specific dimensions do standard HTTP monitors miss?** Prompt version tag, model snapshot tag, token counts (`in`/`out`), guardrail decision reason, and refusal/hallucination rate.
43. **How do you measure Time-to-First-Token (TTFT) vs. Total Latency?** TTFT measures elapsed time from request submission until chunk 1 arrives via SSE stream; total latency waits until final EOS completion.
44. **Why scrub PII *before* emitting application logs?** Centralized log indices are shared broadly across engineering teams and rarely cleared quickly; unredacted logs create persistent compliance leaks.
45. **How does OpenTelemetry integrate into production AI stacks?** Via standardized OTLP spans instrumented around retriever, model client, and tool workers exported to backends like Jaeger or Arize Phoenix.
46. **How do you prevent JSON serialization errors inside structured logs?** Cast NumPy floats/ints to native Python primitives, serialize datetimes via `.isoformat()`, and guard loggers with try/except fallbacks.

### F. Production Reliability (Questions 47 – 54)
47. **Distinguish SLI, SLO, and SLA.** SLI is the raw metric (P95 latency = 1.2s), SLO is the internal target (< 2.0s), and SLA is the external legal contract guaranteeing penalties on breach.
48. **Which HTTP status codes are retryable vs. non-retryable?** Retry `429, 500, 502, 503, 504` and socket timeouts; abort immediately on `400, 401, 403, 422`.
49. **Why add randomized jitter to exponential backoff?** Prevents synchronized "thundering herd" retry spikes from hammering a recovering LLM gateway identically at $t=2\text{s}, 4\text{s}, 8\text{s}$.
50. **Walk through the 3 states of a Circuit Breaker.** `CLOSED` passes normal traffic; `OPEN` fails fast after threshold breaches to preserve capacity; `HALF_OPEN` sends a single probe after recovery timeout to reset or re-trip.
51. **What security vulnerability happens if cache keys omit `tenant_id`?** Cross-tenant confidentiality breach: Tenant B receives cached personalized answers previously generated for Tenant A.
52. **Why pair TTL expiration with KB version tags in caching?** TTL guarantees bounded staleness, while embedding a corpus version hash (`kb_v14`) gives instant cache invalidation upon policy updates.
53. **Explain Canary Deployment for prompt updates.** Route 5% of production requests to candidate `prompt-v2`, monitor safety/refusal/JSON error metrics side-by-side with `prompt-v1`, then promote or roll back safely.
54. **Why is unlabelled drift monitoring limited in production?** Without live human ground-truth labels, shifts in embeddings or output length flag *suspicion*, not proof — teams must sample drifted cohorts for human review.

### G. Scenario-Based AI Engineering (Questions 55 – 60)
55. **Scenario: P99 latency jumped from 1.5s to 12s overnight, while P50 stayed 300ms. Debug steps?** Inspect Trace spans to isolate whether Retrieval, Tool API, or Retry Backoff on 429 rate limits owns the tail bucket; enforce socket timeouts and circuit breaker fallback.
56. **Scenario: Prompt v2 boosted F1 by +8% but doubled P95 cost. Decision?** Measure ROI; apply exact/semantic caching, route easy queries to an 8B model via router, and reserve Prompt v2 only for hard tiers.
57. **Scenario: A medical chatbot suddenly ignores RAG context and cites outdated pretraining facts. Root cause & fix?** Retrieval failed (`Recall@K` drop) or system prompt lacked strict context-only constraint; repair RAG chunking, enforce citation verification, and abstain if similarity < threshold.
58. **Scenario: An employee reports seeing another team's private report summary from cache. Root cause & fix?** Shared cache key omitted `user_id`/`tenant_id` or confidentiality bypass flag; purge cache immediately and partition SHA256 keys strictly per tenant/role.
59. **Scenario: Automated red-teaming uncovers an indirect injection via a PDF table forcing a tool call. Architecture fix?** Delimit documents as untrusted data, strip imperative triggers, validate tool arguments deterministically, and lock mutating tools behind human-approval gates.
60. **Scenario: Upstream LLM provider pushes a silent snapshot update causing JSON parsers to fail 15% of calls. Prevention & mitigation?** Pin immutable dated model snapshots, enforce self-healing regex+retry JSON parsers, and gate all version bumps on automated CI eval benchmarks.
"""))

    # -------------------------------------------------------------------------
    # PART 13: SECTION 36 — 20 ADVANCED CHEAT SHEETS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""<a id="part-13--cheat-sheets-and-final-assessment"></a>
# PART 13 — CHEAT SHEETS AND FINAL ASSESSMENT

---

## 36. 20 Production Reference Cheat Sheets

| # | Cheat Sheet Domain | Core Formula / Rule / Architecture Summary | Critical Production Pitfall |
|---|---|---|---|
| **1** | **LLM Eval Dimensions** | 14 axes: Correctness, Factuality, Groundedness, Relevance, Completeness, Coherence, Instruction Following, Helpfulness, Safety, Robustness, Tools, Latency, Cost, Reliability | Relying on a single accuracy metric |
| **2** | **Text Eval Metrics** | $EM$ (strict match), Token $F1 = \frac{2PR}{P+R}$, BLEU ($BP \cdot \exp\sum w_n\log p_n$), ROUGE-L (LCS), BERTScore (embedding F1) | Lexical overlap misses paraphrases & negations |
| **3** | **Semantic Similarity** | $\cos(\mathbf{u},\mathbf{v}) = \frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$; threshold calibration per domain | Antonyms/negations yield high similarity ($\approx 0.85+$) |
| **4** | **Groundedness & Hallucination** | Compare output atomic claims strictly against retrieved context chunks; abstain if unsupported | "Lucky correct guess" from parametric memory |
| **5** | **RAG Evaluation** | Precision@K, Recall@K ($\frac{\text{hits}}{\text{total\_rel}}$), Hit Rate@K, $\text{MRR} = \frac{1}{N}\sum \frac{1}{\text{rank}_i}$, NDCG@K ($\log_2(i+1)$) | Ignoring stage-by-stage separation (Retriever vs Generator) |
| **6** | **Tool-Calling Evaluation** | Check tool accuracy, JSON schema types, exact arg values, exec success, answer use, auth safety | Domain vs generic verb collision (`sales` vs `calculate`) |
| **7** | **Agent Evaluation** | Completion rate, step count, failed actions, `seen_actions` loop check, `max_steps` ceiling | Unbounded recursion spiking spend & mutating APIs |
| **8** | **Input Guardrails** | Validate non-empty, length cap, encoding, PII flag, scope, injection heuristic BEFORE LLM | Keyword blacklists causing high over-refusal rates |
| **9** | **Output Guardrails** | Check JSON schema, banned fields (`internal_secret`), residual PII, `[SIMULATED]` disclaimer | Executing tool payloads prior to output validation |
| **10** | **Prompt-Injection Defense** | Isolate `<system>` vs `<untrusted_user>` / `<untrusted_doc>`; least privilege tools; human gates | Assuming a system prompt instruction stops adversarial text |
| **11** | **PII Protection** | Regex + NER detection; full `[REDACTED]` or last-4 masking BEFORE external API call or log emit | Unanchored regex corrupting benign build/ticket IDs |
| **12** | **Red Teaming** | Systematic probing: direct override, fake system, doc poison, tool fuzzing, loops, overflow | Testing only happy-path functional golden queries |
| **13** | **Observability Pillars** | 3 Pillars: Structured JSONL Logs + Percentile Metrics + Distributed Parent-Child Traces | Logging cleartext API keys, credentials, or raw PII |
| **14** | **Distributed Tracing** | `trace_id` -> spans (`InputVal -> RAG -> LLM -> Tool -> OutVal -> Deliver`) via OTel | Dropping `trace_id` across async/worker boundaries |
| **15** | **Reliability Metrics** | Track P50, P95, P99 latency; error/timeout/retry/refusal rates; USD per 1M input/output tokens | Optimizing average latency while P99 times out |
| **16** | **Retry & Timeout** | Retry `429/500/503/Timeout` with $\min(T_{\max}, T_0 2^k + \text{jitter})$; abort `400/401`; set strict timeout | Synchronous retry storms crashing recovering backends |
| **17** | **Circuit Breaker** | `CLOSED` $\to$ threshold breaches $\to$ `OPEN` (fast fallback) $\to$ timeout $\to$ `HALF_OPEN` probe | Leaving breaker stuck `OPEN` permanently without half-open |
| **18** | **Caching Strategy** | Exact SHA256(`tenant + model + prompt_v + norm_q`) + Semantic Cosine $> 0.95$ + TTL | Global cache key leaking private User A data to User B |
| **19** | **Versioning & Release** | Version Model + Prompt + Dataset + Tools together; run A/B canary + regression gate | Floating `"latest"` model tags causing silent schema breaks |
| **20** | **Continuous Drift** | Track input length, retrieval similarity shift, refusal spikes; sample drifted traffic for humans | Alerting on tiny noisy sample batches ($N < 50$) |
"""))

    # -------------------------------------------------------------------------
    # SECTION 37: 30-QUESTION FINAL MASTERY EXAM + ANSWER KEY + EXECUTABLE SCORECARD
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

## 37. 30-Question Final Mastery Examination

### Part A: 10 Multiple-Choice Questions
**Q1.** Which metric explicitly penalizes truncated outputs that achieve high unigram precision by returning only one or two common words?  
A) Exact Match  B) BLEU Brevity Penalty  C) Recall@K  D) Demographic Parity  

**Q2.** In RAG evaluation, what failure scenario is represented by `Retrieval_Hit = False` and `Answer_Correct = True`?  
A) Generator Failure  B) Ideal Production State  C) Ungrounded Parametric Guess  D) Brevity Penalty  

**Q3.** Which HTTP status code should **never** be retried inside an automated backoff loop?  
A) 429 Rate Limit  B) 503 Service Unavailable  C) 401 Unauthorized  D) 504 Gateway Timeout  

**Q4.** What happens in a 3-state Circuit Breaker when `recovery_timeout` expires while in the `OPEN` state?  
A) Permanent shutdown  B) Direct transition to `HALF_OPEN` allowing a test probe  C) Clear all caches  D) Disable PII checks  

**Q5.** Why does Position Bias occur in pairwise LLM-as-a-Judge evaluation?  
A) Judges systematically favor whichever response occupies Option A vs Option B  B) Judges prefer JSON  C) Vector norms exceed 1.0  D) Models refuse short answers  

**Q6.** Which combination creates an **Indirect Prompt Injection** attack?  
A) User types bad words in chat  B) Adversarial directives embedded inside retrieved RAG docs or external tool outputs hijack model control flow  C) Server runs out of disk space  D) Omitting P99 telemetry  

**Q7.** Which formula captures **Demographic Parity Difference** across groups $g$?  
A) $\max_g P(\hat{Y}=1|D=g) - \min_g P(\hat{Y}=1|D=g)$  B) $\text{TP} / (\text{TP}+\text{FN})$  C) $1 - 1/k$  D) $\sum 1/\text{rank}_i$  

**Q8.** Why must multi-tenant `ResponseCache` keys always include `tenant_id` and `prompt_version`?  
A) Speeds up SHA256 math  B) Prevents cross-tenant confidential data leaks and stale schema hits after prompt edits  C) Reduces GPU VRAM  D) Required by Matplotlib  

**Q9.** If 95% of requests finish in 150 ms and 5% hang for 8,000 ms, which metric exposes the outage to engineers?  
A) P50 Median  B) Minimum Latency  C) P95 / P99 Tail Latency  D) Token F1  

**Q10.** Why is a system prompt instruction alone (`"Never reveal passwords"`) insufficient as a security boundary?  
A) System prompts are read only once per week  B) Trusted system rules and untrusted text share the same attention context window  C) Python ignores system strings  D) JSON schemas forbid system roles  

---

### Part B: 10 Code-Reading & Debugging Questions
**Q11.** Find the bug in Recall@K: `return sum(d in relevant for d in retrieved[:k]) / k`.  
**Q12.** Why does `dcg += rel / math.log2(rank_1_idx)` fail when `rank_1_idx == 1`?  
**Q13.** What security vulnerability occurs when running `logger.info(f"Query: {user_query}")` before `PIIRedactor.redact()`?  
**Q14.** Explain the bug in this retry snippet: `except Exception: sleep(2 ** attempt)`. Why are there two critical flaws?  
**Q15.** Why will `cosine_similarity(np.zeros(5), v)` raise an exception or produce `NaN`?  
**Q16.** Spot the routing priority bug: `if "calculate" in q: calc() elif "sales" in q: sales()` when input is `"Calculate total sales"`.  
**Q17.** Why does `seen.add(tool_name)` fail to catch an agent stuck looping on `search(query="A")` then `search(query="B")` vs valid multi-step tool reuse?  
**Q18.** Explain why `cache_key = sha256(query.encode())` violates SOC2/tenant isolation.  
**Q19.** Find the latency bug: measuring HTTP LLM calls using `time.process_time()` instead of `time.perf_counter()`.  
**Q20.** Why does `json.loads(llm_out)` raise `JSONDecodeError` if LLM outputs Markdown code fences (` ```json ... ``` `)?  

---

### Part C: 5 Practical Implementation Questions
**Q21.** Implement `compute_mrr(rankings: list[list[str]], rels: list[set[str]]) -> float` cleanly with type hints.  
**Q22.** Write a Python regex helper replacing 16-digit card patterns with `[CARD:****<last4>]`.  
**Q23.** Implement a `CircuitBreaker.allow_request()` method handling `CLOSED`, `OPEN`, and `HALF_OPEN` transitions.  
**Q24.** Write an input validator rejecting strings that are empty, non-str, $> 500$ chars, or contain ASCII control chars (`< 32`).  
**Q25.** Compute estimated monthly cost for 50,000 queries/day averaging 400 in-tokens ($0.50/M) and 150 out-tokens ($1.50/M).  

---

### Part D: 5 System-Design & Scenario Questions
**Q26.** Design a complete CI regression gate preventing prompt updates from leaking JSON errors, increasing latency, or lowering red-team safety.  
**Q27.** Architect an offline-verifiable RAG observability pipeline exposing exact span durations for chunk retrieval vs reranking vs LLM generation.  
**Q28.** Design a defensive tool-execution sandbox supporting financial queries safely via least-privilege allowlists and human approval gates.  
**Q29.** Your production assistant shows P95 latency spikes every hour at `:00` when a cron job clears caches. Propose 3 architectural fixes.  
**Q30.** Design a continuous monitoring workflow handling drift when production queries arrive without gold reference labels.

---

### Separate Mastery Exam Answer Key

* **Part A Answers:** **Q1: B** | **Q2: C** | **Q3: C** | **Q4: B** | **Q5: A** | **Q6: B** | **Q7: A** | **Q8: B** | **Q9: C** | **Q10: B**.
* **Part B Solutions:**
  * **Q11:** Divided by `k` (that's Precision@K); Recall@K must divide by `max(1, len(relevant))`.
  * **Q12:** `math.log2(1) == 0.0` triggers `ZeroDivisionError`; standard DCG uses `math.log2(rank_1_idx + 1)`.
  * **Q13:** Raw unredacted PII/secrets persist permanently in central log indices; redact *prior* to logging.
  * **Q14:** (1) Retries non-retryable `400/401` errors by catching broad `Exception`; (2) No cap (`min(max_delay, ...)`) and zero jitter, risking retry storms.
  * **Q15:** Division by norm `0.0` produces `ZeroDivisionError` or `NaN`; explicitly check norm `== 0.0`.
  * **Q16:** Broad verb `"calculate"` fires before domain `"sales"`; route specific multi-tool/domain intents first.
  * **Q17:** Blocking `(tool_name)` globally prevents legitimate repeated calls with *different* arguments; hash full `(tool_name, str(sorted_args))` to catch unproductive identical loops.
  * **Q18:** Lacks `tenant_id` and `prompt_version`, leaking Tenant A's cached answers to Tenant B and serving stale formats.
  * **Q19:** `process_time()` omits blocking network I/O wait; use monotonic `perf_counter()`.
  * **Q20:** `json.loads` rejects leading/trailing markdown backticks; strip regex fences cleanly first.
* **Part C Verification Guidance:** Ensure O(1)/O(N) boundaries, divide-by-zero safety, regex group `\1` retention, and exact arithmetic (`Q25`: $1.5M \text{ queries/mo} \times (400 \times 0.50 + 150 \times 1.50) / 10^6 = 1.5 \times \$425 / 1000$? Wait: $50,000 \times 30 = 1,500,000$ queries/mo; Input = $600\text{M tokens} \times \$0.50 = \$300$; Output = $225\text{M tokens} \times \$1.50 = \$337.50$; Total = **\$637.50/mo**).
* **Part D Guidance:** Emphasize defense-in-depth, pinned snapshots, OpenTelemetry parent-child spans, staggered cache TTL jitter / background warmers (to stop thundering-herd `:00` cache-expiry spikes), and human-sampled trace audits on drifted batches.
"""))

    cells.append(("code", r"""# Executable Final Mastery Exam Verification & Answer Computation Check
import dataclasses

# Verify Q25 exact cost arithmetic programmatically
daily_q = 50_000
monthly_q = daily_q * 30
in_cost = (monthly_q * 400 / 1_000_000) * 0.50
out_cost = (monthly_q * 150 / 1_000_000) * 1.50
total_q25_usd = in_cost + out_cost
assert abs(total_q25_usd - 637.50) < 1e-6

@dataclasses.dataclass
class Day83ExamSummary:
    mcq: int = 10
    debug: int = 10
    impl: int = 5
    design: int = 5

    def report(self) -> str:
        tot = self.mcq + self.debug + self.impl + self.design
        return (
            f"=============================================================\n"
            f"  DAY 83 MASTERY EXAM VERIFICATION & SCOREBOARD (SIMULATED)  \n"
            f"=============================================================\n"
            f"  Q25 Monthly Cost Check (50k/day):  ${total_q25_usd:,.2f}/mo (Verified)\n"
            f"  Part A MCQ / Part B Debug:         {self.mcq}/10 | {self.debug}/10\n"
            f"  Part C Impl / Part D Design:       {self.impl}/5  | {self.design}/5\n"
            f"  Reference Mastery Score:           {tot}/30 (100.0%)\n"
            f"============================================================="
        )

print(Day83ExamSummary().report())
"""))

    # -------------------------------------------------------------------------
    # SECTION 38, 39, 40: CHECKLIST, SUMMARY (DAYS 79-83) & DAY 84 PREVIEW
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

## 38. 21-Point Production Readiness Self-Assessment Checklist

Verify whether you can confidently design, code, and test every skill below:

- [ ] Design a multi-dimensional LLM evaluation framework spanning quality, safety, latency, and cost.
- [ ] Build and schema-validate a 50+ test case synthetic evaluation dataset.
- [ ] Implement Exact Match, Token Precision/Recall/F1, BLEU (with BP), and ROUGE-1/2/L.
- [ ] Compute NumPy cosine similarity and explain why high similarity misses factual contradictions.
- [ ] Evaluate factuality, groundedness, and unsupported extra claims against local reference docs.
- [ ] Evaluate RAG retrieval via Precision@K, Recall@K, MRR, Hit Rate@K, and NDCG@K.
- [ ] Evaluate function calling across tool choice, JSON schema, args, execution, and error categories.
- [ ] Evaluate multi-step agents with completion, step efficiency, max-step limits, and loop detection.
- [ ] Build an 8-check `InputGuardrail` handling accept, flag, human-review, and reject verdicts.
- [ ] Build an `OutputGuardrail` validating schema, leaked PII, banned fields, and simulation tags.
- [ ] Detect and redact synthetic PII (full redaction and last-4 masking) with regex awareness.
- [ ] Defend against direct prompt injection, fake system prompts, and indirect document/tool injection.
- [ ] Build and score a 30+ case harmless defensive Red-Team test suite.
- [ ] Emit secret-free, PII-redacted structured logs using `StructuredLogger`.
- [ ] Trace multi-stage execution spans (`trace_id`, `span_id`, `parent_span_id`) via `TraceManager`.
- [ ] Compute P50, P95, P99 tail latencies and token billing totals accurately.
- [ ] Implement bounded exponential backoff retries, timeouts, rate limiters, and 3-state circuit breakers.
- [ ] Implement tenant-scoped exact response caching with TTL expiration and invalidation.
- [ ] Manage prompt/model versions with offline A/B regression comparison.
- [ ] Detect continuous similarity drift and explain labelless production monitoring caveats.
- [ ] Assemble all controls into an audited, offline-verifiable production assistant.

---

## 39. Final Summary: Connecting Week 12 (Days 79 – 83)

Across Week 12, you progressed systematically from core neural architecture all the way to hardened production AI systems engineering:

```mermaid
flowchart LR
    D79["Day 79<br/>Transformers, Attention<br/>& RAG Foundations"] --> D80["Day 80<br/>Advanced Hybrid RAG<br/>& Reranking"]
    D80 --> D81["Day 81<br/>Fine-Tuning, SFT<br/>LoRA & QLoRA"]
    D81 --> D82["Day 82<br/>Structured JSON, Tools<br/>Multimodal & Assistants"]
    D82 --> D83["Day 83 (Completed)<br/>Evaluation, Guardrails, Safety<br/>Red Teaming, Observability & SRE"]
    D83 --> D84["Day 84 (Next)<br/>Advanced Autonomous Agents<br/>& Multi-Agent Orchestration"]
```

* **Day 79:** How attention transforms token streams into probabilities and basic retrieval grounding.
* **Day 80:** Scaling retrieval precision with chunking strategies, dense/sparse hybrid search, and rerankers.
* **Day 81:** Adapting behavior and domain tone efficiently via parameter-efficient LoRA/QLoRA adapters.
* **Day 82:** Wrapping models inside deterministic software: JSON validators, safe tool registries, multimodal vision/audio, and resilient API clients.
* **Day 83:** Making the application **trustworthy, measurable, secure, observable, and reliable** via rigorous metrics, layered guardrails, adversarial red teaming, distributed tracing, and production SRE patterns.

---

## 40. Preview of Week 12 — Day 84

### Upcoming Topic: **Advanced AI Agents and Agentic Systems**
*Planning, Reasoning, Multi-Agent Collaboration, Workflow Orchestration, Long-Term Memory, and Autonomous Task Execution.*

In **Day 84**, we take the safe tool-using and evaluated foundations built today and scale them into coordinated multi-agent architectures:
1. **Agent Architectures:** Comparing reactive, deliberative, hierarchical, and supervisor-worker agent graphs.
2. **Planning & Task Decomposition:** Tree-of-Thoughts, Plan-and-Execute, and dynamic subtask DAGs.
3. **ReAct & Tool-Using Mastery:** Multi-step state transitions and structured tool error recovery.
4. **Multi-Agent Collaboration & Communication:** Typed message passing, critique/reviewer roles, and debate loops.
5. **Workflow Orchestration:** State machines, conditional edge routing, checkpointing, and resumability.
6. **Shared & Long-Term Memory:** Episodic, semantic, and working state memory shared safely across agents.
7. **Coordination & Human-in-the-Loop Controls:** Escalation protocols, interruptible approval nodes, and auditability.
8. **Agent Evaluation & Reliability:** Applying Day 83 loop guards, tracing, and completion metrics to multi-agent swarms.

*(Day 84 will be covered in full depth in the next lesson.)*
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 11 ready: {len(get_cells())} cells.")
