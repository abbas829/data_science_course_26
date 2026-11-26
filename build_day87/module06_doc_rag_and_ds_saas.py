"""
build_day87/module06_doc_rag_and_ds_saas.py
Part 6: File Processing, RAG, and AI Product Features
Chapters 17 and 18:
- Chapter 17: Building a Commercial AI Document Assistant
- Chapter 18: Building an AI Data Science SaaS Product
"""

def get_cells():
    cells = []

    # Chapter 17 Markdown
    cells.append(('markdown', r"""---
# PART 6 — FILE PROCESSING, RAG, AND AI PRODUCT FEATURES

## Chapter 17: Building a Commercial AI Document Assistant

### 17.1 Multi-Tenant Document & RAG Pipeline
A commercial document intelligence SaaS (e.g., legal contract review or policy Q&A) must safely process untrusted user files and guarantee **zero cross-tenant retrieval**:
1. **File Validation**: Check allowed extensions (`.txt`, `.md`, `.csv`), verify actual file size against per-file limits, and strip path-traversal characters (`../`).
2. **Tenant Storage Quota**: Track cumulative bytes stored per tenant (`TenantStorageManager`) and reject uploads exceeding tier storage caps.
3. **Text Extraction & Chunking**: Extract clean UTF-8 text and split into overlapping chunks (`ChunkingService`) preserving source document IDs for citations.
4. **Tenant-Isolated Retrieval**: Build TF-IDF vectors (`sklearn.feature_extraction.text.TfidfVectorizer`) or vector embeddings strictly filtered by `tenant_id`—never pooling chunks across tenants without mandatory pre/post-filtering.
5. **Evidence-Based Mock LLM Synthesis**: Ground summaries strictly in retrieved chunks with explicit source citations, and track tokens/cost.

### 17.2 Optional Integrations (Not Required for Core Execution)
- **PDF Parsing**: `pypdf` or `pdfplumber` or `pymupdf` (`fitz`) to extract text and page numbers from PDFs.
- **DOCX Parsing**: `python-docx` for Microsoft Word documents.
- **Dense Embeddings & Vector DBs**: `sentence-transformers` + `faiss`, `qdrant`, or `pgvector` for semantic retrieval in production.
"""))

    # Chapter 17 Code Cell: Full Commercial Document Assistant + Cross-Tenant Block
    cells.append(('code', r'''"""
Chapter 17 Implementation: Offline-First Commercial AI Document Assistant
Implements FileValidationService, TenantStorageManager, TextExtractionService,
ChunkingService, Retriever, DocumentManager, and DocumentAssistant.
"""
import os
import re
import uuid
import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class FileValidationService:
    ALLOWED_EXTENSIONS = {".txt", ".md", ".csv"}

    def __init__(self, max_file_bytes: int = 512_000):
        self.max_file_bytes = max_file_bytes

    def validate(self, filename: str, raw_bytes: bytes) -> str:
        safe_name = os.path.basename(filename)
        if ".." in filename or "/" in filename or "\\" in filename:
            raise ValueError(f"SecurityError: invalid path characters in filename '{filename}'.")
        _, ext = os.path.splitext(safe_name.lower())
        if ext not in self.ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(self.ALLOWED_EXTENSIONS)}")
        if len(raw_bytes) == 0:
            raise ValueError("Uploaded file is empty.")
        if len(raw_bytes) > self.max_file_bytes:
            raise ValueError(f"File size {len(raw_bytes)} exceeds max single-file limit ({self.max_file_bytes} bytes).")
        return safe_name

class TenantStorageManager:
    def __init__(self):
        self.tenant_limits_bytes: Dict[str, int] = {}
        self.tenant_used_bytes: Dict[str, int] = {}

    def set_limit(self, tenant_id: str, limit_bytes: int):
        self.tenant_limits_bytes[tenant_id] = limit_bytes

    def check_and_allocate(self, tenant_id: str, new_bytes: int):
        limit = self.tenant_limits_bytes.get(tenant_id, 1_000_000)
        used = self.tenant_used_bytes.get(tenant_id, 0)
        if used + new_bytes > limit:
            raise ValueError(f"StorageQuotaExceeded: Tenant '{tenant_id}' ({used} + {new_bytes} > {limit} bytes).")
        self.tenant_used_bytes[tenant_id] = used + new_bytes

class TextExtractionService:
    def extract(self, raw_bytes: bytes) -> str:
        text = raw_bytes.decode("utf-8", errors="replace")
        return re.sub(r"\s+", " ", text).strip()

class ChunkingService:
    def chunk(self, text: str, chunk_words: int = 35, overlap_words: int = 8) -> List[str]:
        words = text.split()
        if not words:
            return []
        chunks = []
        step = max(1, chunk_words - overlap_words)
        for i in range(0, len(words), step):
            segment = " ".join(words[i : i + chunk_words])
            chunks.append(segment)
            if i + chunk_words >= len(words):
                break
        return chunks

class DocumentManager:
    def __init__(self, validator: FileValidationService, storage: TenantStorageManager, extractor: TextExtractionService, chunker: ChunkingService):
        self.validator = validator
        self.storage = storage
        self.extractor = extractor
        self.chunker = chunker
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.chunks_by_tenant: Dict[str, List[Dict[str, str]]] = {}

    def upload_document(self, tenant_id: str, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        safe_name = self.validator.validate(filename, raw_bytes)
        self.storage.check_and_allocate(tenant_id, len(raw_bytes))
        text = self.extractor.extract(raw_bytes)
        doc_id = f"doc_{uuid.uuid4().hex[:8]}"
        chunks = self.chunker.chunk(text)
        self.documents[doc_id] = {"doc_id": doc_id, "tenant_id": tenant_id, "filename": safe_name, "bytes": len(raw_bytes), "num_chunks": len(chunks)}
        self.chunks_by_tenant.setdefault(tenant_id, [])
        for idx, ch in enumerate(chunks):
            self.chunks_by_tenant[tenant_id].append({"doc_id": doc_id, "filename": safe_name, "chunk_idx": str(idx), "text": ch})
        return self.documents[doc_id]

class Retriever:
    def __init__(self, doc_manager: DocumentManager):
        self.doc_manager = doc_manager

    def retrieve(self, active_tenant_id: str, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        # STRICT TENANT ISOLATION: Only index/search chunks belonging to active_tenant_id
        tenant_chunks = self.doc_manager.chunks_by_tenant.get(active_tenant_id, [])
        if not tenant_chunks:
            return []
        corpus = [c["text"] for c in tenant_chunks]
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(corpus + [query])
        sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if sims[idx] > 0:
                results.append({**tenant_chunks[idx], "score": round(float(sims[idx]), 4)})
        return results

class DocumentAssistant:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        self.usage_log: List[Dict[str, Any]] = []

    def answer_and_report(self, active_tenant_id: str, query: str) -> Dict[str, Any]:
        hits = self.retriever.retrieve(active_tenant_id, query, top_k=2)
        if not hits:
            summary = "No tenant-authorized evidence found matching your query."
            citations = []
        else:
            evidence_lines = [f"[{h['filename']}#chunk{h['chunk_idx']}] {h['text']}" for h in hits]
            summary = f"Mock-LLM Evidence Summary for '{query}': " + " | ".join(evidence_lines)
            citations = [f"{h['filename']}#chunk{h['chunk_idx']} (sim={h['score']})" for h in hits]

        in_tokens = len(query.split()) * 2 + sum(len(h["text"].split()) for h in hits)
        out_tokens = len(summary.split())
        self.usage_log.append({"tenant_id": active_tenant_id, "query": query, "in_tokens": in_tokens, "out_tokens": out_tokens})

        report_md = f"# Tenant Document Report ({active_tenant_id})\n**Query:** {query}\n**Summary:** {summary}\n**Citations:** {', '.join(citations) if citations else 'None'}"
        return {"summary": summary, "citations": citations, "report_markdown": report_md, "tokens": in_tokens + out_tokens}

# Demonstrate Commercial Document Assistant & Cross-Tenant Isolation
storage_mgr = TenantStorageManager()
storage_mgr.set_limit("ten_alpha", 10_000)
storage_mgr.set_limit("ten_beta", 10_000)

doc_mgr = DocumentManager(FileValidationService(max_file_bytes=5_000), storage_mgr, TextExtractionService(), ChunkingService())
retriever = Retriever(doc_mgr)
assistant = DocumentAssistant(retriever)

doc_mgr.upload_document("ten_alpha", "alpha_sla.txt", b"Alpha Corp guarantees 99.95% uptime SLA and 24-hour incident response for enterprise clients.")
doc_mgr.upload_document("ten_beta", "beta_merger_secret.txt", b"CONFIDENTIAL: Beta Corp plans to acquire Gamma Systems for 45 million dollars in Q1.")

alpha_res = assistant.answer_and_report("ten_alpha", "What is our uptime SLA?")
print("Alpha Authorized Query Result:\n ", alpha_res["summary"])

# Cross-tenant retrieval attempt: Alpha asks about Beta's confidential merger!
cross_res = assistant.answer_and_report("ten_alpha", "Beta Corp acquisition Gamma Systems 45 million")
print("\nCross-Tenant Retrieval Check (Alpha searching Beta's secret):")
print(" ", cross_res["summary"], "| Citations:", cross_res["citations"])
'''))

    # Chapter 18 Markdown
    cells.append(('markdown', r"""---
## Chapter 18: Building an AI Data Science SaaS Product

### 18.1 Commercial Value & Customer Groups
An **AI Data Science SaaS** empowers non-expert teams to upload tabular CSVs and receive automated EDA, preprocessing diagnostics, and benchmark ML models:
- **Customer Groups**: SMB operations managers (churn/demand), e-commerce founders (LTV/return prediction), healthcare/finance analysts (risk triage), and data science teams needing fast baselines.
- **Differentiation**: Unlike black-box "magic" AutoML tools, trustworthy commercial tools enforce **zero data leakage**, report **honest holdout metrics**, enforce **subscription dataset/compute limits**, and clearly warn when human validation is required before deployment.
"""))

    # Chapter 18 Code Cell: AI Data Science SaaS Service (Leak-Free Sklearn Pipeline)
    cells.append(('code', r'''"""
Chapter 18 Implementation: Educational AI Data Science SaaS Prototype
Enforces tier dataset limits, runs EDA, recommends preprocessing, trains & compares candidate
scikit-learn Pipelines with strict train/test isolation, and computes usage/cost.
"""
import io
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

class DataScienceSaaSService:
    PLAN_LIMITS = {
        "Free": {"max_rows": 500, "max_cols": 10, "allow_ensemble": False},
        "Professional": {"max_rows": 20_000, "max_cols": 50, "allow_ensemble": True},
    }

    def run_automl_pipeline(self, tenant_id: str, plan_name: str, csv_text: str, target_col: str) -> Dict[str, Any]:
        limits = self.PLAN_LIMITS[plan_name]
        df = pd.read_csv(io.StringIO(csv_text))

        # 1. Validate dataset & subscription bounds
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found.")
        if len(df) > limits["max_rows"] or df.shape[1] > limits["max_cols"]:
            raise ValueError(f"PlanLimitError: Dataset ({df.shape[0]}x{df.shape[1]}) exceeds {plan_name} limit ({limits['max_rows']}x{limits['max_cols']}).")

        # 2. EDA & Missing Value Inspection
        missing_counts = df.isnull().sum().to_dict()
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
        cat_cols = [c for c in df.select_dtypes(exclude=[np.number]).columns if c != target_col]

        recommendations = []
        if any(v > 0 for v in missing_counts.values()):
            recommendations.append("Apply median imputation for numeric missing values and most_frequent for categoricals.")
        if numeric_cols:
            recommendations.append("Apply StandardScaler inside Pipeline (fit on training folds only to prevent leakage).")
        if cat_cols:
            recommendations.append("Apply OneHotEncoder(handle_unknown='ignore') inside ColumnTransformer.")

        # 3. Strict Train/Test Split BEFORE any fitting/imputation/scaling
        X = df.drop(columns=[target_col])
        y = df[target_col]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
            ]
        )

        candidates = {"LogisticRegression_Baseline": LogisticRegression(max_iter=500, random_state=42)}
        if limits["allow_ensemble"]:
            candidates["RandomForest_Candidate"] = RandomForestClassifier(n_estimators=60, max_depth=6, random_state=42)

        # 4. Model selection strictly on X_train via Cross-Validation (X_test remains untouched!)
        cv_results = {}
        best_name, best_cv_f1, best_pipe = None, -1.0, None
        for name, model in candidates.items():
            pipe = Pipeline([("prep", preprocessor), ("clf", model)])
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=3, scoring="f1")
            mean_cv = float(np.mean(cv_scores))
            cv_results[name] = round(mean_cv, 4)
            if mean_cv > best_cv_f1:
                best_cv_f1 = mean_cv
                best_name = name
                best_pipe = pipe

        # 5. Final fit on X_train and single evaluation on untouched X_test
        best_pipe.fit(X_train, y_train)
        preds = best_pipe.predict(X_test)
        probs = best_pipe.predict_proba(X_test)[:, 1]
        test_metrics = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1_score": round(float(f1_score(y_test, preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }

        compute_cost_usd = round(0.015 + 0.00005 * len(df) * len(candidates), 4)
        return {
            "tenant_id": tenant_id,
            "plan": plan_name,
            "dataset_shape": df.shape,
            "missing_values": missing_counts,
            "summary_stats_preview": df[numeric_cols[:3]].describe().round(2).to_dict(),
            "preprocessing_recommendations": recommendations,
            "cv_f1_comparison": cv_results,
            "selected_model": best_name,
            "untouched_test_metrics": test_metrics,
            "compute_cost_usd": compute_cost_usd,
            "readiness_disclaimer": "NOT AUTOMATICALLY PRODUCTION-READY: Requires domain review, bias/fairness checks, calibration, and shadow monitoring.",
        }

# Generate synthetic churn CSV with missing values and categorical feature
X_syn, y_syn = make_classification(n_samples=450, n_features=5, n_informative=3, random_state=42)
syn_df = pd.DataFrame(X_syn, columns=[f"feat_{i}" for i in range(5)])
ds_rng = np.random.default_rng(42)
syn_df["plan_segment"] = ds_rng.choice(["basic", "pro", "ent"], size=len(syn_df))
syn_df.loc[ds_rng.choice(len(syn_df), size=15, replace=False), "feat_0"] = np.nan
syn_df["churned"] = y_syn
csv_payload = syn_df.to_csv(index=False)

ds_svc = DataScienceSaaSService()
ds_report = ds_svc.run_automl_pipeline("ten_pro_01", "Professional", csv_payload, "churned")
print("AI Data Science SaaS Evaluation Report:")
for k, v in ds_report.items():
    print(f"  {k}: {v}")
'''))

    return cells
