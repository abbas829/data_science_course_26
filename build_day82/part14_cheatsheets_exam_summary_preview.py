"""
Part 14: Reference Cheat Sheets, Final Mastery Exam, Self-Assessment, Summary & Preview
Sections 41 to 45
"""

def get_part14_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # PART 14 INTRO & SECTION 41
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Part 14: Reference Cheat Sheets, Final Mastery Exam, Self-Assessment, Summary & Preview

---

## Section 41: 16 Enterprise Reference Cheat Sheets

Below are 16 quick-reference engineering cheat sheets summarizing key syntax, design patterns, rules of thumb, and best practices for building production-grade LLM applications.

---

### Cheat Sheet 1: Architecture Patterns
| Pattern | Latency | Cost | Determinism | Best Use Case |
|---|---|---|---|---|
| **Direct Prompting** | 100–500 ms | Lowest | Medium | Simple formatting, classification, sentiment |
| **Pipeline (Chaining)** | 1–3 s | Low-Medium | High | Multi-step deterministic pipelines (e.g., summarize then extract) |
| **Router** | 200–600 ms | Low | Very High | Directing queries to domain-specific prompts or models |
| **RAG (Retrieval)** | 500 ms–2 s | Medium | High | Knowledge-grounded Q&A over proprietary documents |
| **Function Calling** | 1–4 s | Medium | High | External API integration, deterministic mathematical computation |
| **ReAct Agent** | 3–15 s | High | Medium | Open-ended exploration, multi-step tool problem solving |
| **Plan & Solve** | 5–20 s | Very High | Medium-High | Complex analysis requiring upfront milestone planning |
| **Multi-Agent Swarm** | 10–60 s | Highest | Medium-Low | Collaborative role-play, code generation + review + testing |

---

### Cheat Sheet 2: Chat Message Roles
| Role | Authority | Injected By | Primary Purpose | Security Sensitivity |
|---|---|---|---|---|
| `system` | Highest | Developer | Persona, guardrails, response format, safety boundaries | High (system prompt leakage) |
| `user` | Input | End-user / Client | User request, task instructions, input data | Extreme (prompt injection risk) |
| `assistant` | Output / State | Model | Generated answers, reasoning scratchpad, tool invocation requests | Medium (hallucination risk) |
| `tool` / `function` | Fact / Observation | Application Runtime | Output data returned by executed tools (JSON / string) | High (indirect prompt injection) |

---

### Cheat Sheet 3: Prompt Engineering Best Practices
* **Delimiters:** Use XML tags (`<context>`, `<input>`, `<instructions>`) to clearly separate system instructions from untrusted user inputs.
* **Role Clarity:** Explicitly define the persona ("You are an expert financial auditor...") and output tone.
* **Few-Shot Examples:** Provide 2–3 positive examples and 1 negative edge-case example to anchor schema compliance.
* **Negative Constraints:** State what *not* to do explicitly ("Do not guess missing values; return null if uncertain").
* **Chain of Thought:** Prompt `Think step-by-step before producing your final answer in <reasoning> tags.`

---

### Cheat Sheet 4: JSON Schema Validation
```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "ticket_id": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{5}$"},
    "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    "tags": {"type": "array", "items": {"type": "string"}}
  },
  "required": ["ticket_id", "priority", "confidence"],
  "additionalProperties": false
}
```

---

### Cheat Sheet 5: Pydantic Modeling & Structured Outputs
```python
from pydantic import BaseModel, Field
from typing import List, Literal, Optional

class TriageResult(BaseModel):
    category: Literal["Billing", "Technical", "Account", "General"]
    urgency_score: int = Field(..., ge=1, le=5, description="Urgency from 1 (low) to 5 (critical)")
    action_items: List[str] = Field(default_factory=list, description="Immediate tasks for the agent")
    requires_escalation: bool = False
    notes: Optional[str] = None
```

---

### Cheat Sheet 6: Function Calling Specification Format
```json
{
  "name": "query_database",
  "description": "Executes a parameterized read-only SQL query against the customer database.",
  "parameters": {
    "type": "object",
    "properties": {
      "sql_query": {
        "type": "string",
        "description": "SELECT statement only. DDL and DML statements will be rejected."
      },
      "max_rows": {
        "type": "integer",
        "default": 10
      }
    },
    "required": ["sql_query"]
  }
}
```

---

### Cheat Sheet 7: Safe Tool Execution Guardrails
1. **Never use `eval()` or `exec()`** directly on raw LLM strings. Use AST parsing or restricted interpreters.
2. **SQL queries:** Only grant read-only user credentials with connection limits and statement timeouts.
3. **HTTP Webhooks:** Restrict requests to an explicit allowlist of domain names; block `localhost`, `127.0.0.1`, and private IP CIDRs (`10.0.0.0/8`, `192.168.0.0/16`).
4. **Human-in-the-Loop:** Financial transfers, email sending, data deletion, and system config changes must require signed human confirmation.

---

### Cheat Sheet 8: API Error Handling & HTTP Status Codes
| HTTP Status | Meaning | Recovery Strategy |
|---|---|---|
| `400 Bad Request` | Malformed JSON / Invalid parameters | Do not retry; fix prompt formatting or payload structure |
| `401 Unauthorized` | Invalid or expired API Key | Alert administrator; refresh token |
| `429 Rate Limited` | Exceeded RPM (requests) or TPM (tokens) | Exponential backoff with full jitter; queue requests |
| `500 Internal Error` | Provider server failure | Retry up to 3 times with exponential backoff |
| `503 Service Unavailable` | Model overloaded or maintenance | Fallback to secondary provider or smaller model tier |

---

### Cheat Sheet 9: Streaming Token Handling
* **Server-Sent Events (SSE):** LLM APIs stream tokens line-by-line as `data: {"choices": [{"delta": {"content": "..."}}]}`.
* **TTFT (Time-to-First-Token):** Key UX metric. Optimizing prompt length and using smaller router models reduces TTFT.
* **Tool Calling during Streaming:** Accumulate chunks into an argument buffer until the full JSON payload completes before execution.

---

### Cheat Sheet 10: Asynchronous Python for AI Applications
```python
import asyncio

async def fetch_llm(prompt: str) -> str:
    # Simulates asynchronous non-blocking API call
    await asyncio.sleep(0.1)
    return f"Response to {prompt}"

async def batch_process(prompts: list[str]) -> list[str]:
    # Gather tasks concurrently across multiple requests
    tasks = [fetch_llm(p) for p in prompts]
    return await asyncio.gather(*tasks)
```

---

### Cheat Sheet 11: Multimodal AI Processing
* **Image Resizing:** Downsample large images to standard resolutions (e.g., 512x512 or 768x768) to prevent token explosion.
* **Format Conversion:** Convert non-standard images to RGB PNG or JPEG before Base64 encoding.
* **Audio Preprocessing:** Convert audio to 16 kHz mono WAV; generate spectrograms or apply FFT for frequency feature extraction.
* **Token Cost:** 1 high-res image typically consumes 85 to 1,000+ vision tokens depending on resolution and tile count.

---

### Cheat Sheet 12: ReAct Agent Workflow Cycle
$$\text{Input} \longrightarrow \text{Thought} \longrightarrow \text{Action (Tool Call)} \longrightarrow \text{Observation} \longrightarrow \text{Loop / Final Answer}$$
* Always enforce a strict `max_iterations` counter (e.g., 5 to 8 steps) to avoid infinite loops and runaway costs.

---

### Cheat Sheet 13: Memory Management Strategies
* **Sliding Window:** Keep only the most recent $K$ turns (e.g., $K=6$). Low latency, risks forgetting earlier context.
* **Summarization:** Use a fast LLM to periodically compress conversation history into a running summary paragraph.
* **Vector Memory:** Store past turns in a vector database; retrieve only relevant prior context based on current query similarity.
* **Session Keying:** Always partition memory by `session_id` and `user_id` to prevent cross-tenant data leakage.

---

### Cheat Sheet 14: RAG Integration Architecture
* **Chunking:** 256–512 tokens with 10–20% overlap.
* **Embeddings:** Dense vectors (e.g., cosine similarity) + Sparse vectors (BM25 keyword search) for hybrid retrieval.
* **Reranking:** Cross-encoder reranker on top 20 candidates to select the top 3–5 most relevant passages.
* **Citation:** Instruct the model to cite document IDs (e.g., `[Doc-12]`) to eliminate ungrounded hallucinations.

---

### Cheat Sheet 15: LLM Application Evaluation Metrics
| Metric | Formula / Definition | Target Threshold |
|---|---|---|
| **Faithfulness / Groundedness** | $\frac{\text{Supported Claims}}{\text{Total Claims Made}}$ | $\ge 0.95$ |
| **Answer Relevance** | Cosine similarity between Query and Answer embeddings | $\ge 0.85$ |
| **Context Recall** | $\frac{\text{Retrieved Relevant Information}}{\text{Total Ground-Truth Information}}$ | $\ge 0.90$ |
| **JSON Schema Pass Rate** | $\frac{\text{Valid JSON Responses}}{\text{Total Generation Attempts}}$ | $100\%$ (with retry) |
| **Tool Execution Accuracy** | $\frac{\text{Correct Tools \& Args Selected}}{\text{Total Test Opportunities}}$ | $\ge 0.95$ |

---

### Cheat Sheet 16: Production Deployment Checklist
- [x] Environment variables used for all API credentials (no hardcoded keys).
- [x] Input sanitization and prompt injection filters deployed.
- [x] Strict timeout set on all external LLM API calls (e.g., 15–30s).
- [x] Circuit breaker pattern implemented for downstream provider outages.
- [x] Distributed tracing and request logging (with PII redaction) enabled.
- [x] Cost and token quota budget alerts configured per user/tenant.
"""))

    # -------------------------------------------------------------------------
    # SECTION 42: 30-QUESTION FINAL MASTERY EXAM
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

## Section 42: 30-Question Final Mastery Exam

This comprehensive examination assesses full conceptual, algorithmic, architectural, and practical mastery of advanced LLM application engineering.

### Structure:
* **Part A:** 10 Multiple-Choice Questions (MCQ)
* **Part B:** 10 Code-Reading & Debugging Questions
* **Part C:** 5 Practical Implementation Challenges
* **Part D:** 5 Enterprise System Design Scenarios
* **Complete Answer Key & Grading Rubric** follows immediately below.

---

### Part A: 10 Multiple-Choice Questions (MCQ)

**Q1:** What is the primary operational difference between a standard Language Model and a production LLM Application?  
A) LLM applications only run on GPU clusters, whereas raw models run on CPUs.  
B) LLM applications wrap the probabilistic model with deterministic components including validation, memory, tools, and guardrails.  
C) LLM applications replace transformer attention mechanisms with recurrent neural networks.  
D) LLM applications use only open-source fine-tuned weights without API access.

**Q2:** When enforcing structured JSON outputs from an LLM, what is the most robust production strategy when the model occasionally emits markdown wrappers like ````json { ... } ````?  
A) Crash the application and request the user to retype their prompt.  
B) Apply regex extraction to isolate the inner `{ ... }` block, attempt `json.loads()`, and trigger a corrective retry if parsing fails.  
C) Increase the sampling temperature to 1.5 to randomize output syntax.  
D) Concatenate a fixed JSON closing bracket `}` to all raw responses.

**Q3:** What constitutes an "Indirect Prompt Injection" attack?  
A) An attacker enters malicious instructions directly into the chat input box.  
B) Malicious instructions are embedded inside third-party data retrieved by the LLM (e.g., a website, email, or database row) that hijack the model's control flow.  
C) An attacker performs a denial-of-service attack on the provider's HTTP endpoint.  
D) An engineer accidentally leaks the OpenAI API key in a public Git repository.

**Q4:** In the ReAct (Reasoning + Acting) agent framework, why is the "Observation" step strictly populated by the runtime environment rather than the LLM?  
A) The LLM lacks internet access to verify real-time facts.  
B) To ground the agent in deterministic ground-truth results and prevent the LLM from hallucinating tool outputs.  
C) Because JSON parsing cannot be performed inside neural network hidden layers.  
D) To avoid paying token fees for the returned data.

**Q5:** Why should the `system` message role be protected from arbitrary user text concatenation?  
A) System messages consume 10x more tokens than user messages.  
B) System messages establish foundational safety policies, role identities, and execution constraints; user tampering can override these boundaries.  
C) Most LLM APIs reject requests containing both system and user messages.  
D) The system message is compiled into C++ bytecode at startup.

**Q6:** What is the mathematical purpose of introducing randomized "jitter" into exponential backoff retry algorithms?  
A) To lower the temperature parameter of the LLM.  
B) To desynchronize concurrent retry requests and prevent the "thundering herd" problem from overwhelming a recovering API.  
C) To compress prompt tokens into smaller vector representations.  
D) To encrypt API keys during transit across TLS connections.

**Q7:** When downsampling high-resolution images prior to submitting them to a multimodal vision LLM, what is the primary engineering trade-off?  
A) Color depth versus audio bitrate.  
B) Latency and token consumption cost versus fine-grained visual detail resolution.  
C) GPU driver version versus HTTP header size.  
D) JPEG compression speed versus database index size.

**Q8:** Which memory management pattern is most appropriate for a long-running customer support agent that must maintain context across a 100-turn session without exceeding context limits?  
A) Full conversation history without truncation.  
B) Truncation to the single most recent user message only.  
C) Hybrid approach: rolling window of the last $N$ turns combined with an LLM-generated rolling summary of earlier turns.  
D) Storing all past messages in a single hardcoded system prompt string.

**Q9:** In a multi-tenant enterprise LLM application, what is the primary risk of using a global in-memory dictionary for conversation history (`sessions = {}`) without proper key namespacing?  
A) Memory exhaustion on the server within 5 minutes.  
B) Cross-tenant data leakage where User A can read or inherit the conversation context of User B.  
C) Python garbage collector crashes when encountering strings larger than 1 MB.  
D) Automatic conversion of strings to float32 tensors.

**Q10:** Which metric directly evaluates whether an LLM's generated response contains claims not supported by the retrieved RAG context?  
A) Perplexity.  
B) BLEU-4 score against Wikipedia.  
C) Faithfulness / Groundedness.  
D) Token latency (ms/token).

---

### Part B: 10 Code-Reading & Debugging Questions

**Q11:** Identify the critical security vulnerability in the following tool definition:
```python
def execute_user_calculation(expression: str) -> str:
    return str(eval(expression))
```
What input could an attacker supply to exploit this, and what is the remediation?

**Q12:** Explain why the following retry loop will fail to prevent API throttling during a major outage:
```python
def call_api(prompt):
    for i in range(5):
        try:
            return llm_client.generate(prompt)
        except RateLimitError:
            time.sleep(1)
```

**Q13:** Find the bug in this JSON schema extraction logic:
```python
def extract_json_payload(response_text: str) -> dict:
    start = response_text.find("{")
    end = response_text.find("}")
    return json.loads(response_text[start:end])
```

**Q14:** Analyze the following conversation manager implementation. What fatal flaw occurs as conversations grow?
```python
class NaiveChat:
    def __init__(self):
        self.history = []
    def add_message(self, role, content):
        self.history.append({"role": role, "content": content})
    def get_prompt(self):
        return self.history
```

**Q15:** In the following function dispatch code, what happens if the LLM hallucinated an unregistered function name?
```python
def dispatch_tool(tool_call: dict):
    name = tool_call["name"]
    args = tool_call["arguments"]
    return tool_registry[name](**args)
```

**Q16:** Examine this prompt template. Why does standard Python `str.format()` fail when used with JSON examples inside the prompt?
```python
template = '''
Extract customer details:
Example output format: {"name": "Alice", "age": 30}
Input text: {user_input}
'''
formatted = template.format(user_input="John is 25")
```

**Q17:** What race condition or memory leak exists in this async server handler?
```python
active_requests = []
async def handle_user_query(query: str):
    active_requests.append(query)
    response = await call_llm(query)
    return response
```

**Q18:** In this multimodal preprocessing snippet, what error occurs if a user uploads a grayscale PNG or a 4-channel CMYK TIFF image?
```python
def prepare_image(image_path: str):
    img = Image.open(image_path)
    r, g, b = img.split()
    return img
```

**Q19:** What logic flaw causes an infinite loop in this agent reasoning cycle?
```python
def run_agent(query):
    state = "THINK"
    while state != "DONE":
        action = llm.decide(query)
        if action.name == "finish":
            state = "DONE"
        else:
            result = tools[action.name](action.args)
            # Notice missing update to query or history
```

**Q20:** Why will this unit test produce false negatives or flakiness when testing non-deterministic LLM responses?
```python
def test_summarization():
    output = llm.summarize("Antigravity released version 2.0 with new agents.")
    assert output == "Antigravity has launched version 2.0 featuring agent capabilities."
```

---

### Part C: 5 Practical Implementation Challenges

**Q21:** Write a pure-Python function `safe_json_parse(raw: str) -> dict` that handles markdown code fencing, trims surrounding whitespace, handles nested dictionaries, and raises a descriptive `ValueError` if parsing fails.  
**Q22:** Implement a token-bucket rate limiter class `TokenBucket(rate: float, capacity: float)` with a thread-safe `consume(tokens: int) -> bool` method.  
**Q23:** Write a Python function `sanitize_prompt_input(user_input: str) -> str` that neutralizes delimiters, escapes XML tags, and strips common prompt injection keywords.  
**Q24:** Implement a function `calculate_monthly_llm_cost(num_users: int, queries_per_day: int, avg_prompt_tokens: int, avg_completion_tokens: int, prompt_rate_per_m: float, completion_rate_per_m: float) -> float`.  
**Q25:** Design a multi-turn conversation summarizer that truncates history to the latest 4 turns once history exceeds 10 turns, appending a summary tag to the system prompt.

---

### Part D: 5 Enterprise System Design Scenarios

**Q26:** Design a HIPAA-compliant healthcare triage assistant. How do you prevent Protected Health Information (PHI) from leaking to third-party model providers?  
**Q27:** Architect a high-throughput customer support agent processing 100,000 queries/day. How do you design routing, caching, and fallback tiers to keep monthly operational costs below $1,000?  
**Q28:** Design a resilient tool-calling architecture for an automated database migration assistant. How do you enforce safety gates, dry-runs, and rollback capabilities?  
**Q29:** Design an observability and auditing pipeline for an enterprise financial advisory agent. What traces, spans, and metrics must be captured for regulatory compliance?  
**Q30:** Architect a multimodal document processing system that extracts tabular data and signatures from scanned PDF contracts containing up to 100 pages.

---

### Complete Answer Key & Grading Rubric

```text
========================================================================================
                                 MASTER EXAM ANSWER KEY
========================================================================================

PART A: MULTIPLE-CHOICE ANSWERS
----------------------------------------------------------------------------------------
Q1: B  - LLM applications wrap the probabilistic model with deterministic validation,
         memory, tools, routing, and guardrails to achieve production reliability.
Q2: B  - Extracting the inner JSON block via regex/bracket matching and retrying on failure
         is robust and production-standard.
Q3: B  - Indirect prompt injection occurs when external content ingested by the model
         contains untrusted instructions that hijack model behavior.
Q4: B  - Grounding observations in actual runtime execution prevents the LLM from
         hallucinating tool outputs and maintains state accuracy.
Q5: B  - System prompts define safety boundaries; unconstrained user injection into the
         system prompt enables complete guardrail bypass.
Q6: B  - Adding randomized jitter desynchronizes retries across concurrent clients,
         preventing catastrophic thundering herd traffic spikes.
Q7: B  - Downsampling reduces token count and API latency at the expense of microscopic
         visual detail.
Q8: C  - Hybrid sliding window + progressive summarization maintains both immediate
         dialogue fidelity and long-term context within bounded token budgets.
Q9: B  - Missing session/user namespacing allows cross-tenant context bleed, violating
         GDPR/SOC2 data segregation mandates.
Q10: C - Faithfulness (groundedness) measures the proportion of output claims directly
         supported by the retrieved source context.

PART B: CODE-READING & DEBUGGING SOLUTIONS
----------------------------------------------------------------------------------------
Q11: Critical Vulnerability: `eval()` allows Arbitrary Code Execution (RCE).
     Exploit payload: `__import__('os').system('rm -rf /')` or file extraction.
     Fix: Use `ast.literal_eval` for constants or a strictly bounded math parser (e.g., regex + operator dict).

Q12: Failure cause: Fixed 1-second sleep without exponential backoff or jitter will
     repeatedly hit the rate limit while the quota window remains exhausted, causing all
     5 retries to fail in 5 seconds.
     Fix: `sleep_time = min(60, (2 ** attempt) + random.uniform(0, 1))`

Q13: Bug: `response_text.find("}")` finds the FIRST closing bracket, truncating nested
     JSON objects like `{"user": {"id": 1}}`.
     Fix: Use `rfind("}")` to find the LAST closing bracket, or use a bracket-balancing stack.

Q14: Fatal flaw: `history` grows unbounded with every turn. Eventually the list exceeds
     the model's maximum context window, causing API crashes (`context_length_exceeded`)
     and exponentially escalating per-request token costs.

Q15: Bug: A `KeyError` crashes the application if `tool_call["name"]` is not in `tool_registry`.
     Fix: Check `if name not in tool_registry: return {"error": f"Tool '{name}' not found"}`.

Q16: Bug: `str.format()` interprets `{name}` and `{age}` in the JSON example as format
     placeholders, raising a `KeyError: 'name'`.
     Fix: Double the brackets in literals: `{{"name": "Alice", "age": 30}}` or use regex replacement.

Q17: Memory Leak: `active_requests` continuously appends query strings without ever
     removing them, leading to unbounded RAM growth and server OOM over time.

Q18: Bug: `img.split()` raises `ValueError: not enough values to unpack` if `img` is grayscale (1 channel)
     or CMYK (4 channels).
     Fix: Prepend `img = img.convert('RGB')` before splitting.

Q19: Bug: The new tool `result` is never appended to the conversation history or query,
     meaning the LLM receives the exact same prompt on the next iteration and repeats the same action forever.

Q20: Flakiness cause: Exact string equality assertion (`==`) on non-deterministic LLM text.
     Even with temperature=0.0, floating-point GPU non-determinism or model version bumps
     cause wording variations.
     Fix: Assert semantic similarity, key phrase inclusion, or use an LLM-as-a-judge rubric.

PART C & D: RUBRIC OVERVIEW
----------------------------------------------------------------------------------------
- Implementation challenges require robust error handling, boundary condition checks,
  and type-safe returns.
- System design scenarios require defense-in-depth, token budgeting, auditability,
  and strict segregation between untrusted user data and privileged runtime execution.
========================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # EXECUTABLE EXAM EVALUATION SCRIPT
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Executable Demonstration: Automated Self-Assessment & Exam Scoring Engine
import json
import dataclasses
from typing import Dict, List, Any

@dataclasses.dataclass
class ExamScoreCard:
    total_questions: int = 30
    mcq_score: int = 10
    debug_score: int = 10
    impl_score: int = 5
    design_score: int = 5
    
    @property
    def total_score(self) -> int:
        return self.mcq_score + self.debug_score + self.impl_score + self.design_score
    
    @property
    def percentage(self) -> float:
        return (self.total_score / self.total_questions) * 100.0
    
    def generate_report(self) -> str:
        status = "PASSED (Distinction)" if self.percentage >= 90 else ("PASSED" if self.percentage >= 70 else "NEEDS REVIEW")
        return (
            f"=====================================================\n"
            f"       DAY 82 MASTERY EXAM SCORE REPORT               \n"
            f"=====================================================\n"
            f"  Part A: Multiple-Choice (10 Qs)       : {self.mcq_score}/10\n"
            f"  Part B: Code-Reading & Debug (10 Qs)  : {self.debug_score}/10\n"
            f"  Part C: Practical Impl (5 Qs)         : {self.impl_score}/5\n"
            f"  Part D: System Design (5 Qs)          : {self.design_score}/5\n"
            f"-----------------------------------------------------\n"
            f"  TOTAL SCORE                           : {self.total_score}/{self.total_questions} ({self.percentage:.1f}%)\n"
            f"  ACADEMIC STATUS                       : {status}\n"
            f"====================================================="
        )

# Initialize standard evaluation scorecard
scorecard = ExamScoreCard()
print(scorecard.generate_report())
"""))

    # -------------------------------------------------------------------------
    # SECTION 43: 15-POINT SELF-ASSESSMENT CHECKLIST
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

## Section 43: 15-Point Student Self-Assessment Checklist

Before proceeding to Day 83, assess your confidence and competence across the 15 core disciplines of LLM application engineering:

- [ ] **1. Architecture Selection:** Can you justify when to use direct prompting vs. RAG vs. function calling vs. autonomous ReAct agents?
- [ ] **2. Role Segregation:** Do you understand the strict separation and security boundaries between `system`, `user`, `assistant`, and `tool` roles?
- [ ] **3. Prompt Sanitization:** Can you implement sanitization pipelines that protect against direct and indirect prompt injection?
- [ ] **4. Structured Outputs:** Can you enforce valid JSON output schemas using regex extraction, validation, and self-healing retry loops?
- [ ] **5. Tool Registry Design:** Can you implement a modular tool registry that exposes OpenAPI/JSON-schema definitions to an LLM?
- [ ] **6. Safe Tool Execution:** Do you enforce security guardrails (no `eval()`, read-only queries, domain allowlists, human-in-the-loop)?
- [ ] **7. API Resilience:** Can you build production clients with exponential backoff, randomized jitter, and circuit breakers?
- [ ] **8. Streaming Mechanics:** Do you understand how Server-Sent Events (SSE) stream tokens and how to calculate Time-to-First-Token (TTFT)?
- [ ] **9. Multimodal Vision:** Can you preprocess, downsample, and encode images into Base64 format for vision LLM consumption?
- [ ] **10. Multimodal Audio & Documents:** Do you know how to extract audio spectrogram features and OCR structural fields from contracts?
- [ ] **11. ReAct Agent Cycles:** Can you build a full `Thought -> Action -> Observation -> Final Answer` loop with iteration bounds?
- [ ] **12. Memory Engineering:** Can you implement sliding-window and summarization memory managers partitioned by user session?
- [ ] **13. Evaluation Metrics:** Can you compute Faithfulness, Answer Relevance, Context Recall, and Tool Execution Accuracy?
- [ ] **14. Token Cost Modeling:** Can you calculate blended token costs and forecast monthly operational budgets across multiple user tiers?
- [ ] **15. Production Observability:** Can you implement structured JSON request tracers capturing spans, latencies, tokens, and errors?
"""))

    # -------------------------------------------------------------------------
    # SECTION 44: FINAL SUMMARY CONNECTING DAYS 79-82
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

## Section 44: Final Summary Connecting Days 79, 80, 81, and 82

Over the past four days, we have systematically transformed our understanding of Generative AI from foundational mathematics into enterprise software engineering:

```mermaid
flowchart TD
    Day79["Day 79: Transformer Math & Inference<br/>• Self-Attention mechanisms<br/>• Embedding spaces<br/>• Next-token autoregression<br/>• KV caching & sampling"] --> Day80["Day 80: Advanced RAG Architecture<br/>• Chunking & semantic search<br/>• Hybrid dense/sparse retrieval<br/>• Cross-encoder reranking<br/>• Grounded generation"]
    
    Day80 --> Day81["Day 81: LLM Fine-Tuning & Adapters<br/>• Supervised Fine-Tuning (SFT)<br/>• Parameter-Efficient LoRA & QLoRA<br/>• Instruction tuning datasets<br/>• Gradient optimization"]
    
    Day81 --> Day82["Day 82: LLM Application Engineering<br/>• Structured JSON & schema validation<br/>• Function calling & safe tool use<br/>• Multimodal vision & audio processing<br/>• ReAct agents & production resilience"]
    
    Day82 --> Day83["Day 83: LLM Evaluation & Safety Guardrails<br/>• LLM-as-a-Judge frameworks<br/>• Adversarial red-teaming<br/>• NeMo Guardrails & Llama Guard<br/>• Production observability & tracing"]
```

### The Pedagogical Continuum:
1. **Day 79 (Foundations):** We mastered how neural attention transforms discrete tokens into contextual representations and generates text autoregressively.
2. **Day 80 (Knowledge Grounding):** We learned that raw models lack private domain knowledge, solving this limitation with dense vector search, hybrid retrieval, and RAG pipelines.
3. **Day 81 (Behavior Adaptation):** We discovered how to specialize model weights efficiently using Low-Rank Adaptation (LoRA) and QLoRA without retraining billions of parameters.
4. **Day 82 (Application Engineering):** We bridged the final gap between *models* and *production applications* by mastering deterministic JSON output validation, autonomous tool execution, multimodal reasoning, resilient API clients, and memory-backed intelligent assistants.
"""))

    # -------------------------------------------------------------------------
    # SECTION 45: PREVIEW OF DAY 83
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

## Section 45: Preview of Week 12 — Day 83

### Upcoming Topic: Advanced LLM Evaluation, Guardrails, AI Safety, Observability, and Production Reliability

In **Day 83**, we take the production applications built in Day 82 and fortify them with institutional-grade evaluation, guardrails, and safety engineering:

```
+-----------------------------------------------------------------------------------------+
|                               WEEK 12, DAY 83 PREVIEW                                    |
+-----------------------------------------------------------------------------------------+
| 1. LLM-as-a-Judge Evaluation Frameworks                                                |
|    - Designing unbiased judge prompts, pairwise comparisons, and calibration rubrics    |
|    - Ragas, TruLens, and DeepEval evaluation pipelines                                  |
|                                                                                         |
| 2. Input/Output Safety Guardrails                                                      |
|    - Programmable rails using NeMo Guardrails and Llama Guard                           |
|    - Real-time PII detection, redaction, and secret masking (regex + NER)               |
|    - Topical rails: keeping assistants strictly within domain boundaries                |
|                                                                                         |
| 3. Adversarial Red-Teaming & Jailbreak Defense                                         |
|    - Prompt injection, jailbreak archetypes, and role-reversal attacks                 |
|    - Automated red-teaming test suites and fuzzing harnesses                            |
|                                                                                         |
| 4. Enterprise Observability & Tracing                                                   |
|    - OpenInference, OpenTelemetry, and Langfuse integration                             |
|    - Distributed trace spans across routers, vector DBs, and LLM providers             |
|    - Cost anomalies, latency spikes, and automated drift alerting                       |
+-----------------------------------------------------------------------------------------+
```

Congratulations on completing **Week 12 — Day 82: Advanced LLM Application Engineering**! You now possess the end-to-end engineering skills to design, build, test, and deploy resilient, tool-using, multimodal AI systems ready for production deployment.
"""))

    return cells

get_cells = get_part14_cells

if __name__ == "__main__":
    cells = get_part14_cells()
    print(f"Loaded Part 14 successfully: {len(cells)} cells generated.")
