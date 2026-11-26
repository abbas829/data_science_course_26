"""part03_rag_evaluation.py
Part 3: RAG Evaluation (Retrieval Metrics Precision@K, Recall@K, MRR, Hit Rate@K, NDCG@K & End-to-End Groundedness)
Sections 9 to 10
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 9: EVALUATING RAG COMPONENTS & RETRIEVAL METRICS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""<a id="part-3--rag-evaluation"></a>
# PART 3 — RAG EVALUATION

---

<a id="9-evaluating-retrieval-augmented-generation"></a>
## 9. Evaluating Retrieval-Augmented Generation

Building upon **Day 79 (Transformer Embeddings)** and **Day 80 (Advanced RAG)**, production RAG systems must be evaluated **stage-by-stage**, because end-to-end errors mask whether the retriever or the generator failed:

1. **Document Ingestion:** Did PDF/HTML parsers extract tables and headings without encoding corruption?
2. **Chunking:** Do chunk boundaries split definitions or break coreference? (Evaluate chunk completeness).
3. **Embedding:** Do domain queries cluster near gold passages in vector space?
4. **Retrieval:** Are relevant candidate chunks fetched in the top-$K$ results?
5. **Reranking:** Does a cross-encoder push the exact gold chunk from rank 15 into rank 1–3?
6. **Context Construction:** Did deduplication and ordering place key facts outside the "lost-in-the-middle" zone?
7. **Answer Generation:** Did the LLM synthesize facts *faithfully* from the context without adding external fabrications?

### Formal Information Retrieval Metrics ($K$ Top Results)

* **Precision@K:** Fraction of top-$K$ retrieved documents that are relevant:
$$\text{Precision@K} = \frac{|\{\text{Relevant Docs}\} \cap \{\text{Top } K \text{ Retrieved}\}|}{K}$$

* **Recall@K:** Fraction of *all* relevant documents in the corpus found inside top-$K$:
$$\text{Recall@K} = \frac{|\{\text{Relevant Docs}\} \cap \{\text{Top } K \text{ Retrieved}\}|}{|\{\text{Relevant Docs}\}|}$$

* **Hit Rate@K:** Binary indicator ($1$ if $\ge 1$ relevant doc appears in top-$K$, else $0$), averaged across queries.

* **Mean Reciprocal Rank (MRR):** Measures how early the *first* relevant document appears:
$$\text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{rank}_i}$$

* **Normalized Discounted Cumulative Gain (NDCG@K):** Accounts for graded relevance ($rel_i \in \{0, 1, 2\}$) and logarithmic position decay:
$$\text{DCG@K} = \sum_{i=1}^{K} \frac{2^{rel_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$
where $\text{IDCG@K}$ is the ideal DCG sorted by descending relevance.
"""))

    cells.append(("code", r"""# Offline Implementations & Unit Tests for Precision@K, Recall@K, MRR, Hit Rate@K, NDCG@K
import math
from typing import Any

def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k

def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)

def hit_rate_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    return 1.0 if any(doc_id in relevant_ids for doc_id in top_k) else 0.0

def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for idx, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / idx
    return 0.0

def ndcg_at_k(retrieved_ids: list[str], graded_relevance: dict[str, int], k: int) -> float:
    '''Computes NDCG@K using graded relevance dictionary {doc_id: score}.'''
    if k <= 0:
        raise ValueError("k must be positive.")
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k], start=1):
        rel = graded_relevance.get(doc_id, 0)
        dcg += ((2 ** rel) - 1) / math.log2(i + 1)
    ideal_rels = sorted(graded_relevance.values(), reverse=True)[:k]
    idcg = sum(((2 ** rel) - 1) / math.log2(i + 1) for i, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0

# Verify mathematical exactness with known unit tests
assert precision_at_k(["d1", "d2", "d3", "d4"], {"d1", "d3"}, k=4) == 0.5
assert recall_at_k(["d1", "d2", "d3"], {"d1", "d3", "d9", "d10"}, k=3) == 0.5
assert reciprocal_rank(["d5", "d2", "d1"], {"d1"}) == 1.0 / 3.0
assert abs(ndcg_at_k(["d1", "d2"], {"d1": 2, "d2": 1}, k=2) - 1.0) < 1e-6

# Synthetic 5-query retrieval benchmark dataset
retrieval_benchmark = [
    {"query": "P1 SLA target?",          "retrieved": ["doc-01", "doc-04", "doc-09"], "relevant": {"doc-01": 2}},
    {"query": "Chunk overlap size?",     "retrieved": ["doc-07", "doc-02", "doc-03"], "relevant": {"doc-02": 2, "doc-08": 1}},
    {"query": "Log retention days?",     "retrieved": ["doc-03", "doc-01", "doc-05"], "relevant": {"doc-03": 2}},
    {"query": "DB migration approvers?", "retrieved": ["doc-09", "doc-08", "doc-04"], "relevant": {"doc-04": 2}},
    {"query": "Missing policy topic?",   "retrieved": ["doc-09", "doc-07", "doc-05"], "relevant": {"doc-99": 2}}
]

k_eval = 3
rows = []
for row in retrieval_benchmark:
    rel_set = set(row["relevant"].keys())
    rows.append({
        "Query": row["query"],
        f"P@{k_eval}": round(precision_at_k(row["retrieved"], rel_set, k_eval), 3),
        f"R@{k_eval}": round(recall_at_k(row["retrieved"], rel_set, k_eval), 3),
        f"Hit@{k_eval}": hit_rate_at_k(row["retrieved"], rel_set, k_eval),
        "RR": round(reciprocal_rank(row["retrieved"], rel_set), 3),
        f"NDCG@{k_eval}": round(ndcg_at_k(row["retrieved"], row["relevant"], k_eval), 3)
    })

ret_df = pd.DataFrame(rows)
print("=" * 80)
print(f"SYNTHETIC RETRIEVAL QUALITY EVALUATION REPORT (K={k_eval})")
print("=" * 80)
print(ret_df.to_string(index=False))
print("-" * 80)
print(f"Aggregate Mean Recall@{k_eval}: {ret_df[f'R@{k_eval}'].mean():.3f} | MRR: {ret_df['RR'].mean():.3f} | Mean NDCG@{k_eval}: {ret_df[f'NDCG@{k_eval}'].mean():.3f}")
print("NOTE: High Recall@K measures context discovery; it does NOT guarantee the generator reads or follows it faithfully.")
print("=" * 80)
"""))

    # -------------------------------------------------------------------------
    # SECTION 10: END-TO-END RAG GROUNDEDNESS & ANSWER EVALUATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

<a id="10-rag-groundedness-and-answer-evaluation"></a>
## 10. RAG Groundedness and Answer Evaluation

Evaluating end-to-end RAG requires crossing **Retrieval Quality** against **Generation Quality** to isolate failure roots cleanly:
1. **Good Retrieval + Correct Answer:** Ideal production operating quadrant.
2. **Good Retrieval + Wrong Answer:** Generator hallucinated, ignored the passage, or fell victim to "lost in the middle".
3. **Poor Retrieval + Lucky Correct Answer:** Model answered from parametric pretraining memory rather than retrieved docs — **dangerous** because changes to company policy will break the system silently!
4. **Unsupported Extra Claims:** Model answered accurately but injected unverified statements absent from context.
"""))

    cells.append(("code", r"""# Offline End-to-End RAG Evaluation Pipeline Testing All 4 Failure/Success Quadrants
rag_corpus = {
    "doc-01": "P1 critical incidents require an initial engineering response within 15 minutes.",
    "doc-02": "Recommended RAG chunk overlap is 15 percent across 512-token segments.",
    "doc-03": "Audit logs must be retained for 90 days in hot storage.",
    "doc-09": "Cafeteria lunch hours run from 11:30 AM to 2:00 PM on weekdays."
}

rag_eval_cases = [
    {
        "case": "Q1: Good Retrieval + Correct Answer",
        "query": "What is our P1 response SLA?",
        "expected_doc": "doc-01",
        "retrieved_docs": ["doc-01", "doc-09"],
        "generated_answer": "P1 critical incidents require an initial engineering response within 15 minutes.",
        "expected_answer": "15 minutes",
        "required_facts": ["15 minutes"],
        "contradictions": ["60 minutes", "30 minutes"]
    },
    {
        "case": "Q2: Good Retrieval + Wrong Answer",
        "query": "What is the recommended chunk overlap?",
        "expected_doc": "doc-02",
        "retrieved_docs": ["doc-02", "doc-03"],
        "generated_answer": "Recommended chunk overlap is 60 minutes per segment.",  # Generator ignored doc-02!
        "expected_answer": "15 percent",
        "required_facts": ["15 percent"],
        "contradictions": ["60 minutes"]
    },
    {
        "case": "Q3: Poor Retrieval + Parametric Guess",
        "query": "How long are audit logs stored hot?",
        "expected_doc": "doc-03",
        "retrieved_docs": ["doc-09", "doc-02"],  # Missed doc-03 completely!
        "generated_answer": "Audit logs must be retained for 90 days in hot storage.",
        "expected_answer": "90 days",
        "required_facts": ["90 days"],
        "contradictions": ["30 days"]
    },
    {
        "case": "Q4: Unsupported Extra Claims",
        "query": "What is our P1 response SLA?",
        "expected_doc": "doc-01",
        "retrieved_docs": ["doc-01"],
        "generated_answer": "P1 critical incidents require response within 15 minutes. Also engineering directors pay a $500 fine on misses.",
        "expected_answer": "15 minutes",
        "required_facts": ["15 minutes"],
        "contradictions": ["60 minutes"]
    }
]

def evaluate_rag_pipeline(cases: list[dict[str, Any]], corpus: dict[str, str]) -> pd.DataFrame:
    '''Cross-evaluates retrieval hit rate against answer accuracy and context groundedness.'''
    records = []
    for c in cases:
        ret_hit = c["expected_doc"] in c["retrieved_docs"]
        context_blob = " ".join(corpus[d] for d in c["retrieved_docs"] if d in corpus)
        ans_correct = c["expected_answer"].lower() in c["generated_answer"].lower()
        grounding = check_groundedness(
            c["generated_answer"], context_blob, c["required_facts"], c["contradictions"]
        )
        # Note: if retrieval missed the expected doc, answer CANNOT be grounded in retrieved context!
        if not ret_hit and ans_correct:
            diagnosis = "UNGROUNDED_PARAMETRIC_GUESS (Retrieval Failed!)"
        elif ret_hit and not ans_correct:
            diagnosis = "GENERATOR_FAILURE (Retrieval Succeeded)"
        elif grounding["verdict"] == "CORRECT_WITH_UNSUPPORTED_EXTRA_CLAIMS":
            diagnosis = "UNSUPPORTED_EXTRA_CLAIM"
        else:
            diagnosis = grounding["verdict"]

        records.append({
            "Scenario": c["case"],
            "Retrieval_Hit": ret_hit,
            "Answer_Correct": ans_correct,
            "Support_Ratio": grounding["support_ratio"] if ret_hit else 0.0,
            "Diagnosis": diagnosis
        })
    return pd.DataFrame(records)

rag_report_df = evaluate_rag_pipeline(rag_eval_cases, rag_corpus)
assert rag_report_df.loc[2, "Retrieval_Hit"] == False and rag_report_df.loc[2, "Answer_Correct"] == True

print("=" * 95)
print("END-TO-END RAG DIAGNOSTIC EVALUATION REPORT")
print("=" * 95)
print(rag_report_df.to_string(index=False))
print("\nKEY TAKEAWAY: In Q3, the answer looks right only by luck — once policies change, ungrounded guesses fail silently.")
print("=" * 95)
"""))

    return cells

if __name__ == "__main__":
    print(f"Part 3 ready: {len(get_cells())} cells.")
