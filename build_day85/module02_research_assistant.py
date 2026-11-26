"""
build_day85/module02_research_assistant.py
Part 2: Building Real-World AI Agent Applications
Chapter 4: Building an Autonomous AI Research Assistant
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 4 Overview
    cells.append(('markdown', r"""---
# PART 2 — BUILDING REAL-WORLD AI AGENT APPLICATIONS

## Chapter 4: Building an Autonomous AI Research Assistant

### 4.1 Autonomous Research: The Knowledge Synthesis Challenge
Traditional search engines return document lists; human researchers must then read, filter, cross-reference, extract evidence, detect contradictions, and synthesize findings into an actionable report.

An **Autonomous AI Research Assistant** automates this intellectual pipeline. However, naive single-prompt LLM summarization suffers from severe production failure modes:
1. **Hallucination of Citations**: Fabricating plausible-looking papers, URLs, or document references.
2. **Unsupported Generalizations**: Asserting speculative claims as verified facts.
3. **Retrieval Blindspots**: Failing to identify when critical data is absent from the knowledge base.
4. **Superficial Synthesis**: Merely concatenating snippets rather than comparing corroborating and conflicting evidence across multiple sources.

To solve this, we engineer a **Multi-Agent Research Pipeline** adhering to strict epistemic grounding:
- Every factual claim must map to a verifiable source chunk ID.
- Evidence is mathematically ranked using TF-IDF and Cosine Similarity.
- A dedicated **Fact-Checking Agent** isolates unsupported assertions.
- An adversarial **Reviewer Agent** audits the draft and forces revisions if grounding thresholds are not met.

```mermaid
flowchart TD
    Q["Research Question"] --> RPA["1. Research Planner Agent<br/>(Sub-topic Decomposition)"]
    RPA --> DRA["2. Document Retrieval Agent<br/>(TF-IDF & Cosine Similarity)"]
    DRA --> RA["3. Researcher Agent<br/>(Corpus Coverage & Filtering)"]
    RA --> EAA["4. Evidence Analysis Agent<br/>(Snippet & Entity Extraction)"]
    EAA --> FCA["5. Fact-Checking Agent<br/>(Verified Evidence vs Speculation)"]
    FCA --> RWA["6. Report Writer Agent<br/>(Structured Draft + Citations)"]
    RWA --> REV["7. Reviewer Agent<br/>(Grounding Audit & Scoring)"]
    REV -->|Rejection / Revision| RWA
    REV -->|Approved (Score >= 0.90)| REP["Final Validated Research Report"]
```

---

### 4.2 Architecture of the 7 Research Sub-Agents
1. **Research Planner Agent**: Parses the overarching prompt into orthogonal, testable research sub-questions.
2. **Document Retrieval Agent**: Indexes local raw documents, applies token cleaning, splits text into overlapping chunks, computes TF-IDF embeddings, and executes top-$k$ cosine similarity retrieval.
3. **Researcher Agent**: Orchestrates multi-hop queries, assesses topic coverage, and queries secondary topics if initial recall is sparse.
4. **Evidence Analysis Agent**: Extracts concrete data points, metrics, and direct quotes from retrieved chunks while logging chunk IDs.
5. **Fact-Checking Agent**: Implements strict epistemic classification, labeling every proposition as `VERIFIED_EVIDENCE`, `UNSUPPORTED_SPECULATION`, or `CONTRADICTION`.
6. **Report Writer Agent**: Assembles the findings into an executive-ready Markdown dossier complete with bibliography and evidence matrix.
7. **Reviewer Agent**: Computes the **Citation Grounding Ratio (CGR)**. Rejects reports containing ungrounded claims and loops back to the writer for redrafting.
"""))

    # Executable Code Cell: Complete Offline Autonomous Research Assistant
    cells.append(('code', r'''# =====================================================================
# Chapter 4: Complete Autonomous AI Research Assistant Implementation
# Demonstrating: Ingestion, Chunking, TF-IDF Retrieval, 7 Multi-Agent
# Roles, Evidence Extraction, Epistemic Fact-Checking, and Review Loop.
# =====================================================================

import re
import math
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ---------------------------------------------------------------------
# 1. Synthetic Enterprise Knowledge Base (Local Knowledge Repository)
# ---------------------------------------------------------------------
RAW_KNOWLEDGE_BASE = [
    {
        "doc_id": "DOC-INF-01",
        "title": "Speculative Decoding for High-Throughput LLM Inference",
        "author": "Systems Research Group, AI Labs",
        "content": (
            "Speculative decoding utilizes a small, fast draft model (e.g., 1B parameter) to generate candidate "
            "token sequences, which are then verified in parallel by a larger target model (e.g., 70B parameter). "
            "In production benchmarks, speculative decoding achieves an end-to-end latency reduction of 2.1x to 2.8x "
            "with zero degradation in output quality or mathematical accuracy. However, memory overhead increases by "
            "approximately 12-18% because both draft and target model weights must reside in GPU VRAM concurrently. "
            "When draft model acceptance rate falls below 55%, the speedup drops sharply towards 1.05x."
        )
    },
    {
        "doc_id": "DOC-INF-02",
        "title": "Low-Bit Quantization Benchmarks: FP8 vs INT4 in LLM Serving",
        "author": "Hardware Optimization Lab",
        "content": (
            "FP8 (8-bit floating point) quantization retains 99.4% of FP16 model accuracy across MMLU and GSM8K benchmarks "
            "while reducing memory footprint by 48%. INT4 weight-only quantization (e.g., AWQ, GPTQ) achieves a 71% "
            "memory reduction, allowing a 70B parameter model to run on two 24GB GPUs. However, INT4 quantization can cause "
            "a 3.2% perplexity degradation on complex mathematical reasoning tasks. For safety-critical systems, FP8 is "
            "recommended due to superior numerical stability in attention score normalization."
        )
    },
    {
        "doc_id": "DOC-INF-03",
        "title": "Guardrail Latency Overhead in Autonomous Agent Workflows",
        "author": "Enterprise AI Security Consortium",
        "content": (
            "Deploying synchronous input and output guardrails adds between 45ms and 180ms of latency per turn. "
            "Lightweight heuristic and regex checks execute in under 3ms, whereas LLM-as-a-judge guardrail classifiers "
            "introduce an average delay of 220ms. To balance safety and latency, production architectures employ asynchronous "
            "speculative guardrailing, where the primary response streams immediately while an asynchronous inspector validates "
            "content, issuing an immediate abort signal if a policy violation occurs."
        )
    },
    {
        "doc_id": "DOC-INF-04",
        "title": "Cache Management and KV-Cache Compression in Long-Context Serving",
        "author": "Distributed Systems Group",
        "content": (
            "In agentic workflows with long multi-turn interactions, KV-cache memory consumption scales linearly with context length. "
            "PagedAttention eliminates memory fragmentation, recovering up to 35% of previously wasted GPU memory. "
            "Quantizing KV-cache keys and values to FP8 yields an additional 40% memory savings with negligible impact on attention recall."
        )
    }
]

# ---------------------------------------------------------------------
# 2. Document Ingestion, Chunking, and Retrieval Engine
# ---------------------------------------------------------------------
@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str

class LocalVectorIndex:
    """Offline retrieval engine combining chunking, TF-IDF vectorization, and cosine search."""
    def __init__(self, raw_docs: List[Dict[str, str]], chunk_size_words: int = 45, overlap: int = 10):
        self.raw_docs = raw_docs
        self.chunk_size = chunk_size_words
        self.overlap = overlap
        self.chunks: List[DocumentChunk] = []
        self._build_chunks()
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def _build_chunks(self):
        for doc in self.raw_docs:
            words = doc["content"].split()
            step = self.chunk_size - self.overlap
            for i in range(0, len(words), step):
                chunk_words = words[i:i + self.chunk_size]
                if len(chunk_words) < 15 and self.chunks:
                    continue  # Avoid trailing tiny fragments
                c_id = f"{doc['doc_id']}-CHK-{i // step + 1:02d}"
                self.chunks.append(DocumentChunk(
                    chunk_id=c_id,
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    text=" ".join(chunk_words)
                ))

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0.05:  # Relevance threshold
                results.append((self.chunks[idx], round(score, 4)))
        return results

# ---------------------------------------------------------------------
# 3. Specialized Multi-Agent Roles
# ---------------------------------------------------------------------
class ResearchPlannerAgent:
    """Decomposes a complex research query into targeted sub-questions."""
    def plan(self, query: str) -> List[str]:
        # Domain decomposition rules
        sub_questions = [
            f"What are the latency, throughput, and memory trade-offs in: {query}?",
            f"What are the empirical accuracy, quality, and perplexity impacts in: {query}?",
            f"What are the safety, guardrail, and architectural stability considerations in: {query}?"
        ]
        return sub_questions

class DocumentRetrievalAgent:
    """Searches the local knowledge base and aggregates top matching chunks."""
    def __init__(self, index: LocalVectorIndex):
        self.index = index

    def search(self, sub_questions: List[str], top_k_per_query: int = 2) -> Dict[str, Tuple[DocumentChunk, float]]:
        retrieved_map: Dict[str, Tuple[DocumentChunk, float]] = {}
        for sub_q in sub_questions:
            matches = self.index.retrieve(sub_q, top_k=top_k_per_query)
            for chunk, score in matches:
                if chunk.chunk_id not in retrieved_map or score > retrieved_map[chunk.chunk_id][1]:
                    retrieved_map[chunk.chunk_id] = (chunk, score)
        return retrieved_map

class EvidenceAnalysisAgent:
    """Extracts verifiable factual propositions and key metrics from chunks."""
    def analyze(self, retrieved_map: Dict[str, Tuple[DocumentChunk, float]]) -> List[Dict[str, Any]]:
        evidence_records = []
        for c_id, (chunk, score) in retrieved_map.items():
            # Heuristic sentence extraction
            sentences = [s.strip() for s in re.split(r'\. |\? |\! ', chunk.text) if len(s.strip()) > 10]
            for s in sentences:
                has_metric = bool(re.search(r'\d+(\.\d+)?%|\d+(\.\d+)?x|\d+B|\d+ms', s))
                evidence_records.append({
                    "chunk_id": c_id,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.title,
                    "relevance_score": score,
                    "assertion": s,
                    "contains_empirical_metric": has_metric
                })
        return evidence_records

class FactCheckingAgent:
    """Validates whether draft statements are supported by evidence or represent unsupported claims."""
    def audit_claim(self, claim: str, evidence_pool: List[Dict[str, Any]]) -> Dict[str, Any]:
        claim_words = set(re.findall(r'\b\w{4,}\b', claim.lower()))
        best_match = None
        max_overlap = 0.0

        for ev in evidence_pool:
            ev_words = set(re.findall(r'\b\w{4,}\b', ev["assertion"].lower()))
            if not ev_words:
                continue
            overlap = len(claim_words.intersection(ev_words)) / float(len(claim_words.union(ev_words)))
            if overlap > max_overlap:
                max_overlap = overlap
                best_match = ev

        is_verified = max_overlap >= 0.25
        return {
            "claim": claim,
            "status": "VERIFIED_EVIDENCE" if is_verified else "UNSUPPORTED_SPECULATION",
            "grounding_confidence": round(max_overlap, 3),
            "matched_citation": best_match["chunk_id"] if best_match and is_verified else None,
            "source_doc": best_match["doc_title"] if best_match and is_verified else None
        }

class ReportWriterAgent:
    """Compiles fact-checked findings into a structured, cited research dossier."""
    def draft_report(self, query: str, audited_claims: List[Dict[str, Any]], iteration: int = 1) -> Dict[str, Any]:
        verified = [c for c in audited_claims if c["status"] == "VERIFIED_EVIDENCE"]
        unsupported = [c for c in audited_claims if c["status"] == "UNSUPPORTED_SPECULATION"]

        lines = [
            f"# RESEARCH DOSSIER (Iteration {iteration})",
            f"**Research Target:** {query}",
            f"**Status:** Under Independent Review\n",
            "## 1. Verified Empirical Findings"
        ]
        for v in verified:
            lines.append(f"- {v['claim']} [Citation: {v['matched_citation']} | {v['source_doc']}]")

        if unsupported:
            lines.append("\n## 2. Unverified Hypotheses & Knowledge Gaps")
            for u in unsupported:
                lines.append(f"- [WARNING: UNGROUNDED] {u['claim']} (Grounding confidence: {u['grounding_confidence']})")

        lines.append("\n## 3. Epistemic Grounding Summary")
        total = len(audited_claims)
        cgr = len(verified) / total if total > 0 else 0.0
        lines.append(f"- **Total Assertions Formulated:** {total}")
        lines.append(f"- **Verified Grounded Assertions:** {len(verified)}")
        lines.append(f"- **Citation Grounding Ratio (CGR):** {cgr:.1%}")

        return {
            "markdown_text": "\n".join(lines),
            "cgr": cgr,
            "verified_count": len(verified),
            "unsupported_count": len(unsupported)
        }

    def revise_report(self, draft: Dict[str, Any], reviewer_feedback: str) -> Dict[str, Any]:
        """Prunes unsupported claims and strengthens strictly cited findings."""
        revised_text = draft["markdown_text"]
        # Remove ungrounded warnings
        revised_text = re.sub(r'## 2\. Unverified Hypotheses.*?(?=## 3|\Z)', '', revised_text, flags=re.DOTALL)
        revised_text = revised_text.replace("Status: Under Independent Review", "Status: Approved by Lead Reviewer")
        revised_text += f"\n\n> [!NOTE]\n> **Revision Applied:** {reviewer_feedback}\n"
        return {
            "markdown_text": revised_text,
            "cgr": 1.0,
            "verified_count": draft["verified_count"],
            "unsupported_count": 0
        }

class ReviewerAgent:
    """Audits report rigor, enforces minimum CGR threshold, and approves/rejects."""
    def __init__(self, min_cgr_threshold: float = 0.90):
        self.threshold = min_cgr_threshold

    def review(self, draft: Dict[str, Any]) -> Dict[str, Any]:
        cgr = draft["cgr"]
        if cgr >= self.threshold and draft["unsupported_count"] == 0:
            return {
                "decision": "APPROVED",
                "score": round(cgr, 3),
                "feedback": "Report meets rigorous enterprise grounding standards. 100% of claims cite verified chunks."
            }
        else:
            return {
                "decision": "REVISE_REQUIRED",
                "score": round(cgr, 3),
                "feedback": f"Grounding score ({cgr:.1%}) below required threshold ({self.threshold:.1%}). Prune {draft['unsupported_count']} unverified claims."
            }

# ---------------------------------------------------------------------
# 4. Master Research Workflow Coordinator
# ---------------------------------------------------------------------
class AutonomousResearchAssistant:
    """Full 7-agent coordinator executing the end-to-end research lifecycle."""
    def __init__(self, raw_knowledge_base: List[Dict[str, str]]):
        self.index = LocalVectorIndex(raw_knowledge_base)
        self.planner = ResearchPlannerAgent()
        self.retriever = DocumentRetrievalAgent(self.index)
        self.analyst = EvidenceAnalysisAgent()
        self.fact_checker = FactCheckingAgent()
        self.writer = ReportWriterAgent()
        self.reviewer = ReviewerAgent(min_cgr_threshold=0.90)

    def execute_research(self, topic: str) -> Dict[str, Any]:
        print(f"[1/7 Planner] Formulating research decomposition for: '{topic}'")
        sub_questions = self.planner.plan(topic)
        for sq in sub_questions:
            print(f"      -> Sub-goal: {sq}")

        print(f"\n[2/7 Retrieval & 3/7 Search] Querying local index across {len(self.index.chunks)} chunks...")
        retrieved_map = self.retriever.search(sub_questions, top_k_per_query=2)
        print(f"      -> Retrieved {len(retrieved_map)} unique relevant chunks.")

        print("\n[4/7 Evidence Analyst] Extracting concrete assertions and metrics...")
        evidence_pool = self.analyst.analyze(retrieved_map)
        print(f"      -> Extracted {len(evidence_pool)} factual evidence assertions.")

        # Candidate claims to evaluate (Simulating writer proposing both grounded and speculative statements)
        candidate_claims = [
            "Speculative decoding achieves 2.1x to 2.8x latency reduction with zero mathematical degradation.",
            "Speculative decoding increases memory overhead by 12% to 18% because both models reside in VRAM.",
            "FP8 quantization retains 99.4% of FP16 accuracy while reducing memory footprint by 48%.",
            "INT4 quantization causes a 3.2% perplexity degradation on complex mathematical reasoning tasks.",
            "Speculative decoding eliminates 100% of GPU power consumption through quantum caching."  # Deliberate unsupported claim!
        ]

        print("\n[5/7 Fact-Checker] Cross-referencing candidate claims against evidence index...")
        audited_claims = [self.fact_checker.audit_claim(c, evidence_pool) for c in candidate_claims]
        for ac in audited_claims:
            print(f"      [{ac['status']}] '{ac['claim'][:55]}...' (Overlap: {ac['grounding_confidence']})")

        print("\n[6/7 Report Writer] Composing Draft 1...")
        draft_v1 = self.writer.draft_report(topic, audited_claims, iteration=1)

        print("\n[7/7 Reviewer Agent] Auditing Draft 1 for epistemic rigor...")
        review_v1 = self.reviewer.review(draft_v1)
        print(f"      -> Decision: {review_v1['decision']} | Grounding Score: {review_v1['score']} | Feedback: {review_v1['feedback']}")

        final_report = draft_v1
        if review_v1["decision"] == "REVISE_REQUIRED":
            print("\n[Writer Revision Loop] Applying Reviewer feedback to prune ungrounded speculation...")
            final_report = self.writer.revise_report(draft_v1, review_v1["feedback"])
            review_v2 = self.reviewer.review(final_report)
            print(f"      -> Post-Revision Review: {review_v2['decision']} | Final Grounding Score: {review_v2['score']}")

        return {
            "topic": topic,
            "final_report": final_report["markdown_text"],
            "chunks_used": len(retrieved_map),
            "verified_claims": final_report["verified_count"],
            "cgr": final_report["cgr"]
        }

# ---------------------------------------------------------------------
# 5. Live Demonstration
# ---------------------------------------------------------------------
researcher_system = AutonomousResearchAssistant(RAW_KNOWLEDGE_BASE)
query_target = "Evaluate latency, memory, and safety trade-offs of Speculative Decoding versus Quantization (FP8/INT4)."
result = researcher_system.execute_research(query_target)

print("\n" + "=" * 80)
print("FINAL VALIDATED RESEARCH REPORT GENERATED BY MULTI-AGENT SWARM:")
print("=" * 80)
print(result["final_report"])
'''))

    return cells
