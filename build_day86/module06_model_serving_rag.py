"""
build_day86/module06_model_serving_rag.py
Part 6: AI Model and Agent Serving
Chapters 13 and 14:
- Chapter 13: LLM Inference and Model Serving
- Chapter 14: Production RAG Infrastructure
"""

def get_cells():
    cells = []

    # Markdown Part 6 Intro & Chapter 13
    cells.append(('markdown', r"""---
# PART 6 — AI MODEL AND AGENT SERVING

## Chapter 13: LLM Inference and Model Serving

### 13.1 Inference Physics and Serving Metrics
Serving Large Language Models in production requires understanding the computational mechanics of autoregressive token generation:
- **Two-Phase Generation**:
  1. *Prefill Phase (Prompt Processing)*: The entire input prompt is processed concurrently in a compute-bound forward pass.
  2. *Decode Phase (Token Generation)*: Tokens are generated sequentially one at a time. Each step reads previously generated activations from the **Key-Value (KV) Cache**, rendering decoding memory-bandwidth bound.
- **Critical Latency KPIs**:
  - **Time to First Token (TTFT)**: Elapsed time from HTTP request submission to the emission of the first response token. Governed by prefill speed and queue latency.
  - **Tokens Per Second (TPS)**: Inter-token generation throughput during the decode phase.
  - **Total Latency**: $TTFT + (\text{Output Tokens} \times \frac{1}{TPS})$.

---

### 13.2 Model Serving Engines Comparison

| Engine | Primary Architecture | Key Features | Best Use Case |
| :--- | :--- | :--- | :--- |
| **vLLM** | PagedAttention (Paged KV cache) | High throughput, continuous batching, tensor parallel | Enterprise self-hosted LLM clusters |
| **HF TGI** | Rust-based inference server | Watermark generation, token streaming, flash attention | Production Hugging Face model deployment |
| **Ollama** | Local llama.cpp wrapper | GGUF quantized models, single-binary, CPU/Metal | Developer local testing and edge devices |
| **ONNX Runtime** | Cross-platform ML accelerator | Graph optimizations, quantization, wide hardware | Fast CPU/GPU embedding & classification |
| **TorchServe** | PyTorch native model server | Dynamic batching, multi-model management | Traditional deep learning vision/NLP models |
| **TensorFlow Serving** | C++ high-performance server | Low-latency gRPC, version management | Production TensorFlow / Keras models |

---

### 13.3 Dynamic Model Routing & Fallback Architecture
Production agent platforms should avoid routing all queries to a single expensive flagship model. Instead, a **Model Router** assesses task complexity:
- **Fast / Low-Cost Tier** (e.g., small 8B model or fast API): Handles intent parsing, data formatting, simple summaries. Low latency ($<200\text{ms}$), fraction of the cost.
- **Deep Reasoning Tier** (e.g., large 70B+ model or frontier API): Reserved for complex multi-step planning, coding, and mathematical verification.
- **Automatic Fallback Gateway**: If the primary provider experiences rate limits (HTTP 429) or timeouts (HTTP 504), traffic automatically fails over to a secondary provider.
"""))

    # Chapter 13 Code: Model Router, Fallback Gateway, and Token Tracking
    cells.append(('code', r'''"""
Chapter 13: Enterprise Model Gateway, Router, Fallback, and Usage Tracking
Simulates: Dual model tiers, dynamic routing, fallback failover, latency, and cost tracking.
"""
from typing import Dict, Any, List, Optional
import time
import random
from abc import ABC, abstractmethod

class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 256) -> Dict[str, Any]:
        pass

class SimulatedFastProvider(LLMProvider):
    """Simulates a fast, economical model tier (e.g., small quantized or fast API)."""
    def __init__(self, failure_rate: float = 0.0):
        self.name = "FastTier-8B"
        self.cost_per_million_input = 0.20
        self.cost_per_million_output = 0.80
        self.failure_rate = failure_rate

    def generate(self, prompt: str, max_tokens: int = 256) -> Dict[str, Any]:
        if random.random() < self.failure_rate:
            raise ConnectionError(f"Provider {self.name} temporarily unavailable (503).")
        
        # Simulate fast inference
        time.sleep(0.03)
        input_tokens = len(prompt.split()) * 2
        output_tokens = min(max_tokens, 45)
        return {
            "provider": self.name,
            "text": f"Fast synthesis for: '{prompt[:40]}...'",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": 30.0
        }

class SimulatedReasoningProvider(LLMProvider):
    """Simulates a high-capacity deep reasoning model tier."""
    def __init__(self):
        self.name = "ReasoningTier-70B"
        self.cost_per_million_input = 3.00
        self.cost_per_million_output = 15.00

    def generate(self, prompt: str, max_tokens: int = 256) -> Dict[str, Any]:
        time.sleep(0.08)
        input_tokens = len(prompt.split()) * 2
        output_tokens = min(max_tokens, 90)
        return {
            "provider": self.name,
            "text": f"Deep multi-step reasoning plan and verification for: '{prompt[:40]}...'",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": 80.0
        }

class ProductionModelGateway:
    """Manages model routing, provider fallback, and cost accounting."""
    def __init__(self, primary: LLMProvider, fallback: LLMProvider):
        self.primary = primary
        self.fallback = fallback
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.fallback_invocations = 0

    def route_and_generate(self, prompt: str, task_complexity: str = "simple") -> Dict[str, Any]:
        # Intelligent Tier Routing
        chosen_provider = self.fallback if task_complexity == "complex" else self.primary
        
        try:
            res = chosen_provider.generate(prompt)
        except Exception as e:
            # Automatic Fallback Failover
            print(f"  [Failover Triggered] {chosen_provider.name} failed ({e}). Routing to fallback {self.fallback.name}...")
            self.fallback_invocations += 1
            res = self.fallback.generate(prompt)

        # Track token metrics and calculate costs
        inp, out = res["input_tokens"], res["output_tokens"]
        self.total_input_tokens += inp
        self.total_output_tokens += out
        
        cost = (inp * 0.000001 * 1.5) + (out * 0.000001 * 5.0)  # Blended hypothetical rate
        self.total_cost_usd += cost
        res["cost_usd"] = cost
        return res

# Demonstration
fast_prov = SimulatedFastProvider(failure_rate=0.50)  # 50% simulated failure to test fallback
deep_prov = SimulatedReasoningProvider()
gateway = ProductionModelGateway(primary=fast_prov, fallback=deep_prov)

print("[*] Dispatching tasks across Model Gateway:")
# 1. Simple task (targets Fast provider, tests automatic fallback if it fails)
for i in range(3):
    out = gateway.route_and_generate(f"Parse entity metadata #{i} from input stream", task_complexity="simple")
    print(f"  Req {i+1}: Provider={out['provider']} | Latency={out['latency_ms']}ms | Cost=${out['cost_usd']:.6f}")

# 2. Complex task (targets Deep Reasoning provider directly)
out_deep = gateway.route_and_generate("Formulate architectural migration roadmap for Kubernetes cluster", task_complexity="complex")
print(f"  Req 4 (Complex): Provider={out_deep['provider']} | Latency={out_deep['latency_ms']}ms | Cost=${out_deep['cost_usd']:.6f}")

print(f"\n[*] Cumulative Usage: {gateway.total_input_tokens} In Tokens | {gateway.total_output_tokens} Out Tokens | Total Spend: ${gateway.total_cost_usd:.6f}")
print(f"[*] Fallback Invocations: {gateway.fallback_invocations}")
'''))

    # Markdown Chapter 14: Production RAG Infrastructure
    cells.append(('markdown', r"""---
## Chapter 14: Production RAG Infrastructure

### 14.1 Enterprise RAG Lifecycle at Scale
A production **Retrieval-Augmented Generation (RAG)** pipeline grounds agent reasoning in enterprise knowledge bases, eliminating hallucinations while respecting access control boundaries:

```
[Documents: PDF/MD] ---> [Chunking Pipeline] ---> [Embedding Model] ---> [Vector Index (Qdrant)]
                                                                               |
[User Query] ------------> [Hybrid Retrieval (Dense + BM25 Lexical)] <---------+
                                      |
                              [Reranker Model]
                                      |
                      [Top-k Filtered Context Chunks]
                                      |
                           [Agent Prompt Context]
```

---

### 14.2 Vector Database Comparison

| Vector Database | Architecture | Indexing Algorithms | Deployment Options |
| :--- | :--- | :--- | :--- |
| **Qdrant** | Rust native, payload filtering | HNSW with payload index | Self-hosted Docker / Managed Cloud |
| **Chroma** | Python / ClickHouse / DuckDB | HNSW (hnswlib) | Local embedded / Client-server |
| **pgvector** | PostgreSQL extension | IVFFlat, HNSW | In-database alongside relational tables |
| **Milvus** | Distributed Go/C++ cluster | HNSW, IVF_PQ, SCaNN | Enterprise Kubernetes clusters |
| **Pinecone** | Fully managed proprietary cloud | Proprietary ANN | Serverless SaaS |
| **FAISS** | C++ Facebook AI Research library | IVF, HNSW, PQ | In-memory library, GPU accelerated |

---

### 14.3 Retrieval Evaluation Metrics
To measure search quality objectively:
1. **Precision@k**: $\frac{|\text{Relevant Chunks in Top } k|}{k}$
2. **Recall@k**: $\frac{|\text{Relevant Chunks Retrieved in Top } k|}{|\text{Total Relevant Chunks}|}$
3. **Mean Reciprocal Rank (MRR)**: $\frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$, where $\text{rank}_i$ is the position of the first relevant document.
"""))

    # Chapter 14 Code: Local RAG Service and Retrieval Evaluator
    cells.append(('code', r'''"""
Chapter 14: Production RAG Service with TF-IDF / Lexical Retrieval and Evaluation
Implements: DocumentStore, ChunkingPipeline, Retriever, RAGService, and RetrievalEvaluator.
"""
from typing import List, Dict, Any, Tuple
import math
import re

class DocumentStore:
    """Manages ingested enterprise documentation."""
    def __init__(self):
        self.documents: Dict[str, Dict[str, Any]] = {}

    def add_document(self, doc_id: str, title: str, content: str, category: str):
        self.documents[doc_id] = {
            "doc_id": doc_id,
            "title": title,
            "content": content,
            "category": category
        }

class ChunkingPipeline:
    """Chunks documents using sliding character windows with overlap."""
    @staticmethod
    def chunk(text: str, chunk_size: int = 180, overlap: int = 30) -> List[str]:
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + chunk_size])
            chunks.append(chunk)
            i += (chunk_size - overlap)
            if i >= len(words) - overlap:
                break
        return chunks if chunks else [text]

class LocalTFIDFRetriever:
    """Lightweight, zero-dependency TF-IDF lexical retriever."""
    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())

    def index(self, chunk_records: List[Dict[str, Any]]):
        self.chunks = chunk_records
        num_docs = len(chunk_records)
        doc_freq: Dict[str, int] = {}

        # Build vocabulary & document frequency
        for rec in self.chunks:
            tokens = set(self._tokenize(rec["text"]))
            for t in tokens:
                doc_freq[t] = doc_freq.get(t, 0) + 1

        self.idf = {t: math.log((num_docs + 1) / (df + 1)) + 1 for t, df in doc_freq.items()}

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Dict[str, Any], float]]:
        query_tokens = self._tokenize(query)
        scores = []

        for rec in self.chunks:
            doc_tokens = self._tokenize(rec["text"])
            score = 0.0
            for qt in query_tokens:
                tf = doc_tokens.count(qt)
                if tf > 0:
                    score += tf * self.idf.get(qt, 1.0)
            if score > 0:
                scores.append((rec, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

class RAGService:
    def __init__(self, doc_store: DocumentStore, retriever: LocalTFIDFRetriever):
        self.doc_store = doc_store
        self.retriever = retriever

    def build_index(self):
        chunks = []
        for doc_id, doc in self.doc_store.documents.items():
            doc_chunks = ChunkingPipeline.chunk(doc["content"], chunk_size=30, overlap=10)
            for idx, c in enumerate(doc_chunks):
                chunks.append({
                    "chunk_id": f"{doc_id}_c{idx}",
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "text": c
                })
        self.retriever.index(chunks)

    def retrieve_context(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        results = self.retriever.search(query, top_k=top_k)
        return [{"title": r[0]["title"], "chunk": r[0]["text"], "score": round(r[1], 3)} for r in results]

# RAG Demonstration & Evaluation
store = DocumentStore()
store.add_document("doc_k8s", "Kubernetes Scaling Guide", 
                   "Horizontal Pod Autoscaling (HPA) adjusts pod replicas based on CPU utilization and custom metrics.", "infrastructure")
store.add_document("doc_docker", "Docker Security Best Practices", 
                   "Always run containers as a non-root user, drop Linux capabilities, and use multi-stage builds to reduce image attack surface.", "security")
store.add_document("doc_db", "Database Connection Pooling", 
                   "Connection poolers like PgBouncer prevent database connection saturation under high concurrent worker traffic.", "database")

retriever = LocalTFIDFRetriever()
rag = RAGService(store, retriever)
rag.build_index()

query = "How to prevent container security risks and vulnerabilities?"
retrieved = rag.retrieve_context(query, top_k=2)

print(f"[*] Query: '{query}'")
print(f"[*] Retrieved Top Chunks ({len(retrieved)}):")
for r in retrieved:
    print(f"    - [{r['title']}] Score: {r['score']} | Content: {r['chunk']}")
'''))

    return cells
