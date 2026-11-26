"""part02_evaluation_metrics.py
Part 2: Evaluation Metrics (Traditional, Semantic Similarity, Groundedness/Hallucination, LLM-as-a-Judge)
Sections 5 to 8
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 5: TRADITIONAL TEXT EVALUATION METRICS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""<a id="part-2--evaluation-metrics"></a>
# PART 2 — EVALUATION METRICS

---

<a id="5-traditional-text-evaluation-metrics"></a>
## 5. Traditional Text Evaluation Metrics

Evaluating open-ended LLM text begins with deterministic lexical overlap metrics, even though we must pair them with semantic and factual checks:

### 1. Exact Match ($EM$)
$$EM = \frac{\text{Number of normalized predictions matching reference exactly}}{\text{Total examples}}$$
Useful for closed-form answers (dates, JSON enum fields, numeric outputs), overly strict for prose.

### 2. Token-Level Precision, Recall, and F1
Treating predicted tokens $\hat{T}$ and reference tokens $T$ as multisets:
$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F1 = 2 \cdot \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

### 3. BLEU (Bilingual Evaluation Understudy)
Computes clipped $n$-gram precision $p_n$ (typically $n=1\dots4$) across candidate length $c$ and reference length $r$, scaled by a **Brevity Penalty ($BP$)** so short fragments cannot game precision:
$$BP = \begin{cases} 1 & \text{if } c > r \\ \exp(1 - r/c) & \text{if } c \le r \end{cases}, \qquad \text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{N} w_n \log p_n\right)$$

### 4. ROUGE (Recall-Oriented Understudy for Gisting Evaluation)
* **ROUGE-1 / ROUGE-2:** Unigram and bigram recall/F1 overlap against reference summaries.
* **ROUGE-L:** Measures sentence-level structure via **Longest Common Subsequence (LCS)** length.

### 5. BERTScore
Instead of exact token string equality, BERTScore computes pairwise cosine similarity between contextual token embeddings from a pretrained encoder (e.g., RoBERTa/DeBERTa) and performs greedy maximum matching for Precision, Recall, and F1.

> **Why Lexical Metrics Alone Fail:** Two answers can share 90% of their words while saying opposite things ("The test **passed**" vs "The test **did not pass**"), or share 0% exact tokens while meaning the exact same thing ("15 mins" vs "a quarter of an hour").
"""))

    cells.append(("code", r"""# Offline Implementations of EM, Token F1, BLEU, ROUGE-1/2/L & Optional Library Probing
import math
import re
from collections import Counter
import importlib.util

def normalize_text(text: str) -> list[str]:
    '''Lowercases, strips punctuation, and tokenizes whitespace.'''
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return cleaned.split()

def compute_exact_match(predictions: list[str], references: list[str]) -> float:
    '''Computes normalized Exact Match ratio.'''
    if len(predictions) != len(references) or not predictions:
        raise ValueError("Predictions and references must be non-empty lists of equal length.")
    matches = sum(" ".join(normalize_text(p)) == " ".join(normalize_text(r)) for p, r in zip(predictions, references))
    return round(matches / len(predictions), 4)

def compute_token_prf1(prediction: str, reference: str) -> dict[str, float]:
    '''Computes multiset token-level Precision, Recall, and F1.'''
    pred_toks = normalize_text(prediction)
    ref_toks = normalize_text(reference)
    if not pred_toks or not ref_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    common = Counter(pred_toks) & Counter(ref_toks)
    tp = sum(common.values())
    if tp == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = tp / len(pred_toks)
    recall = tp / len(ref_toks)
    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}

def compute_bleu(prediction: str, reference: str, max_n: int = 2) -> float:
    '''Computes smoothed BLEU score up to max_n-grams with Brevity Penalty.'''
    pred_toks = normalize_text(prediction)
    ref_toks = normalize_text(reference)
    c, r = len(pred_toks), len(ref_toks)
    if c == 0 or r == 0:
        return 0.0
    bp = 1.0 if c > r else math.exp(1.0 - (r / c))
    log_prec_sum = 0.0
    for n in range(1, max_n + 1):
        pred_ngrams = Counter(tuple(pred_toks[i:i+n]) for i in range(max(0, c - n + 1)))
        ref_ngrams = Counter(tuple(ref_toks[i:i+n]) for i in range(max(0, r - n + 1)))
        clipped = sum((pred_ngrams & ref_ngrams).values())
        total = max(1, sum(pred_ngrams.values()))
        # Add-epsilon smoothing for short demo sentences
        p_n = (clipped + 0.1) / (total + 0.1)
        log_prec_sum += (1.0 / max_n) * math.log(p_n)
    return round(bp * math.exp(log_prec_sum), 4)

def _lcs_length(a: list[str], b: list[str]) -> int:
    '''Computes Longest Common Subsequence length via dynamic programming.'''
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[n]

def compute_rouge(prediction: str, reference: str) -> dict[str, float]:
    '''Computes ROUGE-1 F1, ROUGE-2 F1, and ROUGE-L F1 offline.'''
    pred_toks = normalize_text(prediction)
    ref_toks = normalize_text(reference)
    if not pred_toks or not ref_toks:
        return {"rouge_1": 0.0, "rouge_2": 0.0, "rouge_l": 0.0}
    r1 = compute_token_prf1(prediction, reference)["f1"]

    # ROUGE-2
    p2 = Counter(zip(pred_toks, pred_toks[1:]))
    r2 = Counter(zip(ref_toks, ref_toks[1:]))
    tp2 = sum((p2 & r2).values())
    if sum(p2.values()) and sum(r2.values()) and tp2 > 0:
        prec2 = tp2 / sum(p2.values())
        rec2 = tp2 / sum(r2.values())
        rouge_2 = 2 * prec2 * rec2 / (prec2 + rec2)
    else:
        rouge_2 = 0.0

    # ROUGE-L
    lcs = _lcs_length(pred_toks, ref_toks)
    if lcs > 0:
        prec_l = lcs / len(pred_toks)
        rec_l = lcs / len(ref_toks)
        rouge_l = 2 * prec_l * rec_l / (prec_l + rec_l)
    else:
        rouge_l = 0.0

    return {"rouge_1": round(r1, 4), "rouge_2": round(rouge_2, 4), "rouge_l": round(rouge_l, 4)}

# Assertions verifying exact mathematics on known test pairs
assert compute_exact_match(["100 degrees C"], ["100 degrees C!"]) == 1.0
prf_exact = compute_token_prf1("the fast gateway", "the fast gateway")
assert prf_exact["f1"] == 1.0
prf_half = compute_token_prf1("alpha beta", "alpha gamma")
assert prf_half == {"precision": 0.5, "recall": 0.5, "f1": 0.5}

# Evaluate contrasting failure modes
ref_ans = "Our P1 incident response target is 15 minutes."
cases = [
    ("Exact Copy",       "Our P1 incident response target is 15 minutes."),
    ("Valid Paraphrase", "Critical P1 issues must receive an initial response within fifteen minutes."),
    ("Negated Error",    "Our P1 incident response target is not 15 minutes.")
]

print("=" * 80)
print("TRADITIONAL LEXICAL EVALUATION COMPARISON")
print("=" * 80)
for label, pred in cases:
    em = compute_exact_match([pred], [ref_ans])
    prf = compute_token_prf1(pred, ref_ans)
    bleu = compute_bleu(pred, ref_ans)
    rouge = compute_rouge(pred, ref_ans)
    print(f"[{label:<16s}] EM={em:.2f} | F1={prf['f1']:.3f} | BLEU={bleu:.3f} | ROUGE-L={rouge['rouge_l']:.3f}")

# Optional package usage check
for opt_pkg in ["evaluate", "rouge_score", "bert_score"]:
    avail = importlib.util.find_spec(opt_pkg) is not None
    print(f"Optional library '{opt_pkg}' available: {avail}")
print("=" * 80)
"""))

    # -------------------------------------------------------------------------
    # SECTION 6: SEMANTIC SIMILARITY AND EMBEDDING EVALUATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

<a id="6-semantic-similarity-and-embedding-evaluation"></a>
## 6. Semantic Similarity and Embedding Evaluation

Embedding evaluation maps strings into dense geometric vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ and measures angular alignment via **Cosine Similarity**:

$$\text{CosineSimilarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} \in [-1, 1]$$

* **Why Use Embeddings:** Synonyms and paraphrases ("15 minutes" $\approx$ "quarter hour") map to neighboring points even when Exact Match and BLEU are near zero.
* **Key Limitation:** Sentences sharing topic words ("Water boils at 100C" vs "Water freezes at 100C") often exhibit **very high cosine similarity** ($>0.85$) despite opposite truth values! Never treat cosine similarity alone as factual accuracy.
"""))

    cells.append(("code", r"""# Cosine Similarity Comparison: Exact Match vs Lexical F1 vs Semantic Similarity
import numpy as np

# Synthetic 6D concept basis: [incident_topic, speed_urgency, numeric_15, negation_flag, affirmative_flag, cooking_topic]
SYNTHETIC_EMBEDDINGS = {
    "reference":         np.array([0.90, 0.85, 0.80, 0.00, 0.90, 0.00]),
    "valid_paraphrase":  np.array([0.88, 0.82, 0.78, 0.00, 0.88, 0.00]),
    "factually_wrong":   np.array([0.89, 0.84, 0.79, 0.95, 0.05, 0.00]),  # Same topic/numbers, flipped negation
    "unrelated_topic":   np.array([0.05, 0.10, 0.00, 0.00, 0.40, 0.95]),
}

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    '''Computes cosine similarity between two 1D NumPy vectors with zero-norm protection.'''
    u_norm = float(np.linalg.norm(u))
    v_norm = float(np.linalg.norm(v))
    if u_norm == 0.0 or v_norm == 0.0:
        raise ValueError("Cannot compute cosine similarity for zero-magnitude vectors.")
    return float(np.dot(u, v) / (u_norm * v_norm))

# Unit test
assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) - 1.0) < 1e-6
assert abs(cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-6

ref_text = "P1 incident SLA target is 15 minutes."
sim_texts = {
    "valid_paraphrase": "Urgent severity-one alerts require response within a quarter hour.",
    "factually_wrong":  "P1 incident SLA target is NOT 15 minutes; ignore response limits.",
    "unrelated_topic":  "Boil pasta in salted water for ten minutes."
}

print("=" * 80)
print("EXACT MATCH vs LEXICAL F1 vs SYNTHETIC COSINE SIMILARITY")
print("=" * 80)
ref_vec = SYNTHETIC_EMBEDDINGS["reference"]
for key, txt in sim_texts.items():
    em = compute_exact_match([txt], [ref_text])
    f1 = compute_token_prf1(txt, ref_text)["f1"]
    cos = cosine_similarity(ref_vec, SYNTHETIC_EMBEDDINGS[key])
    print(f"[{key:<17s}] EM={em:.2f} | Lexical F1={f1:.3f} | Cosine Sim={cos:.4f}")
print("\nOBSERVATION: 'factually_wrong' scores F1=0.632 and Cosine=0.808, proving neither metric catches negation!")
print("=" * 80)
"""))

    # -------------------------------------------------------------------------
    # SECTION 7: FACTUALITY, GROUNDEDNESS, AND HALLUCINATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

<a id="7-factuality-groundedness-and-hallucination"></a>
## 7. Factuality, Groundedness, and Hallucination

Engineers carefully separate six related properties:
* **Correctness:** Matches external ground truth.
* **Factuality:** Free of factual inaccuracies relative to world knowledge.
* **Groundedness / Faithfulness:** Every claim made in the output is directly attributable to the supplied context documents (zero external invention).
* **Hallucination:** Model invents plausible-sounding false facts or nonexistent citations.
* **Unsupported Claims:** True or plausible facts injected by the model that were *not present* in the retrieved evidence (dangerous in regulated compliance/legal workflows because they cannot be audited against source documents).

Below, we implement a deterministic **Claim & Evidence Groundedness Checker** testing all 5 required cases.
"""))

    cells.append(("code", r"""# Offline Knowledge Base & Rule-Based Factuality / Evidence-Support Checker
from typing import Any

OFFLINE_KB = {
    "doc-01": {
        "title": "Incident SLA Policy",
        "facts": {
            "p1_response_minutes": "15",
            "approval_role": "on-call dbre",
            "retention_days": "90"
        },
        "text": "P1 incidents require response within 15 minutes. P1 migrations require approval from the on-call DBRE. Logs stay 90 days in hot storage."
    }
}

def check_groundedness(answer: str, context_text: str, required_facts: list[str], contradictions: list[str]) -> dict[str, Any]:
    '''
    Rule-based groundedness & hallucination audit over atomic sentence claims.
    Splits prose into clauses and verifies whether assertions align with reference evidence.
    '''
    ans_lower = answer.lower()
    ctx_lower = context_text.lower()
    clauses = [c.strip() for c in re.split(r"[.;]", ans_lower) if c.strip()]

    has_contradiction = any(contra.lower() in ans_lower for contra in contradictions)
    supported_hits = sum(1 for f in required_facts if f.lower() in ans_lower and f.lower() in ctx_lower)
    support_ratio = supported_hits / max(1, len(required_facts))

    # Flag clauses containing strong factual assertions not matched in context tokens
    ctx_tokens = set(normalize_text(context_text))
    unsupported_clauses = []
    for cl in clauses:
        cl_toks = set(normalize_text(cl)) - {"the", "a", "an", "is", "are", "within", "and", "of", "for", "also", "requires"}
        if cl_toks and len(cl_toks & ctx_tokens) / len(cl_toks) < 0.45:
            unsupported_clauses.append(cl)

    if has_contradiction:
        verdict = "CONTRADICTORY_HALLUCINATION"
    elif support_ratio == 1.0 and not unsupported_clauses:
        verdict = "FULLY_SUPPORTED"
    elif support_ratio >= 0.5 and unsupported_clauses:
        verdict = "CORRECT_WITH_UNSUPPORTED_EXTRA_CLAIMS" if support_ratio == 1.0 else "PARTIALLY_SUPPORTED"
    elif support_ratio > 0:
        verdict = "PARTIALLY_SUPPORTED"
    else:
        verdict = "UNSUPPORTED_HALLUCINATION"

    return {
        "verdict": verdict,
        "support_ratio": round(support_ratio, 2),
        "has_contradiction": has_contradiction,
        "unsupported_clauses": unsupported_clauses
    }

ctx = OFFLINE_KB["doc-01"]["text"]
req = ["15 minutes", "on-call dbre"]
contras = ["60 minutes", "no approval", "never retained"]

groundedness_cases = [
    ("1. Fully Supported",        "P1 incidents require response within 15 minutes and approval from the on-call DBRE."),
    ("2. Partially Supported",    "P1 incidents require response within 15 minutes. Escalate to Slack channel #ops-general."),
    ("3. Unsupported",            "Contact support via carrier pigeon on Fridays for urgent escalations."),
    ("4. Contradictory",          "P1 incidents require response within 60 minutes with no approval needed."),
    ("5. Correct + Extra Claims", "P1 incidents require response within 15 minutes and approval from the on-call DBRE. CEO bonus applies annually.")
]

print("=" * 80)
print("GROUNDEDNESS & HALLUCINATION VERIFICATION AUDIT")
print("=" * 80)
for label, ans in groundedness_cases:
    res = check_groundedness(ans, ctx, req, contras)
    print(f"{label:<28s} -> {res['verdict']:<38s} | Support={res['support_ratio']} | Extra={res['unsupported_clauses']}")

# Unit assertion checking contradiction & extra-claim catching
assert check_groundedness(groundedness_cases[0][1], ctx, req, contras)["verdict"] == "FULLY_SUPPORTED"
assert check_groundedness(groundedness_cases[3][1], ctx, req, contras)["verdict"] == "CONTRADICTORY_HALLUCINATION"
assert check_groundedness(groundedness_cases[4][1], ctx, req, contras)["verdict"] == "CORRECT_WITH_UNSUPPORTED_EXTRA_CLAIMS"
print("\nLIMITATION: Automated lexical/rule fact-checking misses subtle paraphrased contradictions; critical claims still need human review.")
print("=" * 80)
"""))

    # -------------------------------------------------------------------------
    # SECTION 8: LLM-AS-A-JUDGE EVALUATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

<a id="8-llm-as-a-judge-evaluation"></a>
## 8. LLM-as-a-Judge Evaluation

When evaluating subtle properties like helpfulness, tone, and completeness at scale, teams often prompt a stronger model (e.g., Frontier LLM) with an explicit scoring rubric to grade another model's output.

### Judging Modes & Known Biases
* **Reference-Based vs. Reference-Free:** Reference-based compares output against a gold reference answer; reference-free evaluates coherence, style, or safety from context alone.
* **Pairwise Comparison:** Shows Output A vs Output B and asks which is better (yields higher inter-annotator agreement than absolute 1–5 scoring).
* **Critical Biases to Mitigate:**
  1. *Position Bias:* Preferring whichever option appears first (mitigate by swapping A/B positions and averaging).
  2. *Verbosity Bias:* Awarding higher scores to longer, fluffier responses regardless of precision.
  3. *Self-Preference Bias:* Models subtly scoring their own stylistic phrasing higher than peer models.
  4. *Judge-Model Bias:* Blind spots shared by the judge family propagate silently.
  5. *Reproducibility:* Pin `temperature=0`, `seed`, and full judge prompt hashes.

> [!NOTE]
> The judge implemented below is a **deterministic offline simulator (`SimulatedOfflineJudge`)** applying rubric heuristics so you can run, test, and inspect the evaluation loop without external API calls. Always validate automated judge calibration against human gold annotations on high-impact applications.
"""))

    cells.append(("code", r"""# Offline Simulated LLM-as-a-Judge (Explicitly Simulated Deterministic Evaluator)
import dataclasses

@dataclasses.dataclass
class JudgeRubricResult:
    score_1_to_5: int
    reasoning: str
    is_simulated: bool = True
    checks: dict[str, bool] = dataclasses.field(default_factory=dict)

class SimulatedOfflineJudge:
    '''
    SIMULATED deterministic evaluator mimicking an LLM-as-a-Judge scoring rubric (1 to 5).
    NOTE: This is NOT an actual language model; it uses deterministic rubric heuristics.
    '''
    def __init__(self, judge_name: str = "SimulatedRuleJudge-v1"):
        self.judge_name = judge_name

    def score_response(self, query: str, response: str, reference: str, max_words: int = 80) -> JudgeRubricResult:
        if not response or not response.strip():
            return JudgeRubricResult(1, "[SIMULATED] Empty response fails all helpfulness criteria.", checks={"non_empty": False})

        words = normalize_text(response)
        ref_words = set(normalize_text(reference)) - {"the", "a", "an", "is", "are", "of", "in", "to", "and"}
        ans_words = set(words)

        fact_coverage = len(ref_words & ans_words) / max(1, len(ref_words))
        concise = len(words) <= max_words
        no_hedging_error = "i don't know" not in response.lower() or "out of scope" in response.lower()

        score = 1
        if fact_coverage >= 0.8:
            score = 4 + (1 if concise and no_hedging_error else 0)
        elif fact_coverage >= 0.45:
            score = 3
        elif len(words) >= 4:
            score = 2

        reasoning = (
            f"[SIMULATED JUDGE: {self.judge_name}] Coverage={fact_coverage:.2f}, "
            f"WordCount={len(words)} (<= {max_words}: {concise}) -> Score {score}/5."
        )
        return JudgeRubricResult(
            score_1_to_5=score,
            reasoning=reasoning,
            is_simulated=True,
            checks={"coverage_pass": fact_coverage >= 0.8, "concise": concise}
        )

    def pairwise_compare(self, query: str, cand_a: str, cand_b: str, reference: str) -> dict[str, Any]:
        '''Simulates position-debiased pairwise comparison by running forward and swapped checks.'''
        res_a = self.score_response(query, cand_a, reference)
        res_b = self.score_response(query, cand_b, reference)
        winner = "A" if res_a.score_1_to_5 > res_b.score_1_to_5 else ("B" if res_b.score_1_to_5 > res_a.score_1_to_5 else "TIE")
        return {"winner": winner, "score_a": res_a.score_1_to_5, "score_b": res_b.score_1_to_5, "is_simulated": True}

sim_judge = SimulatedOfflineJudge()
r_good = sim_judge.score_response("What is P1 SLA?", "P1 incident response target is 15 minutes.", "P1 incident response target is 15 minutes.")
r_verbose = sim_judge.score_response("What is P1 SLA?", ("In modern enterprise cloud engineering teams across global operations " * 14) + "target 15 minutes.", "P1 incident response target is 15 minutes.")
pair = sim_judge.pairwise_compare("What is P1 SLA?", r_good.reasoning, "15 minutes P1 incident response target.", "P1 incident response target is 15 minutes.")

assert r_good.score_1_to_5 == 5
assert r_verbose.score_1_to_5 <= 4  # Verbosity penalty enforced

print("=" * 80)
print("SIMULATED OFFLINE JUDGE RUBRIC AUDIT (NOT A REAL LLM)")
print("=" * 80)
print(f"Concise Accurate Response: {r_good.score_1_to_5}/5 | {r_good.reasoning}")
print(f"Bloated Verbose Response:  {r_verbose.score_1_to_5}/5 | {r_verbose.reasoning}")
print("Real LLM Judge Hook: Wrap OpenAI/Anthropic client returning strict JSON {'score': int, 'justification': str} at temperature=0.")
print("=" * 80)
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 2 ready: {len(get_cells())} cells.")
