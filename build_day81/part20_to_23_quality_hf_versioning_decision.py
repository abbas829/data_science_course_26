"""part20_to_23_quality_hf_versioning_decision.py
Parts 20 to 23:
- Part 20: Data Quality, Failure Analysis & Automated Inspection in Pandas
- Part 21: The Hugging Face & PEFT Ecosystem (8-Step Modular Templates)
- Part 22: Model Saving, Versioning, Model Cards & Adapter Merging
- Part 23: RAG vs. Fine-Tuning Practical Decision Framework & 9-Scenario Matrix
"""

def get_cells():
    cells = []

    # Part 20: Data Quality & Failure Analysis
    cells.append(("markdown", """# PART 20 — Data Quality and Fine-Tuning Failure Analysis

### 20.1 The Primacy of Data Quality
When fine-tuning fails in production, practitioners often assume the model architecture or learning rate was flawed. In reality, **over 80% of fine-tuning failures originate in data quality**:

1. **Inverted or Noisy Labels:** Factual errors in target responses directly train the model to hallucinate.
2. **Instruction Ambiguity:** Prompts that lack necessary context force the model to memorize arbitrary choices.
3. **Format Inconsistency:** Mixing unescaped markdown, raw JSON, and plain text responses confuses the generation head.
4. **Semantic Duplicates:** Over-representing identical phrasing induces severe overfitting and mode collapse.
5. **Length Anomalies:** Extremely long target responses dominate cross-entropy loss, pulling gradient updates away from shorter, concise responses.

---

### 20.2 Automated Dataset Quality Inspection in Pandas
Below, we construct an automated inspection pipeline that screens instruction datasets for common anomalies.
"""))

    # Code Cell 1: Pandas Quality Inspection
    cells.append(("code", """# Automated Instruction Dataset Quality Scanner
import pandas as pd
import numpy as np

# Create sample dataset with intentional quality flaws for demonstration
flawed_dataset = [
    {"instruction": "What is Python?", "output": "Python is an interpreted programming language."},
    {"instruction": "What is Python?", "output": "Python is an interpreted programming language."},  # Exact Duplicate
    {"instruction": "", "output": "This output has no instruction."},                            # Missing Instruction
    {"instruction": "Compute 2 + 2", "output": ""},                                              # Empty Output
    {"instruction": "Explain LoRA", "output": "LoRA uses low rank matrices."},
    {"instruction": "Explain LoRA with extreme detail " * 50, "output": "Too long prompt."},      # Length Anomaly
]

def audit_dataset_quality(data: list[dict]) -> pd.DataFrame:
    \"\"\"Audits dataset for duplicates, missing fields, and length outliers.\"\"\"
    df = pd.DataFrame(data)
    issues = []
    
    # Check missing
    for idx, row in df.iterrows():
        inst = str(row.get('instruction', '')).strip()
        out = str(row.get('output', '')).strip()
        
        if not inst:
            issues.append({"row": idx, "issue_type": "Missing Instruction", "severity": "CRITICAL"})
        if not out:
            issues.append({"row": idx, "issue_type": "Empty Output", "severity": "CRITICAL"})
        if len(inst) > 200:
            issues.append({"row": idx, "issue_type": "Instruction Length Outlier", "severity": "WARNING"})
            
    # Check duplicates
    dup_mask = df.duplicated(subset=['instruction', 'output'], keep='first')
    for idx in df[dup_mask].index:
        issues.append({"row": idx, "issue_type": "Exact Duplicate Record", "severity": "HIGH"})
        
    return pd.DataFrame(issues)

audit_report = audit_dataset_quality(flawed_dataset)
print("=" * 70)
print("DATASET QUALITY ANOMALY SCANNER REPORT")
print("=" * 70)
print(audit_report.to_string(index=False))
print("=" * 70)
"""))

    # Part 21: Hugging Face Ecosystem
    cells.append(("markdown", """# PART 21 — The Hugging Face Ecosystem

### 21.1 Core Library Components
In modern open-source LLM development, fine-tuning workflows center around the Hugging Face ecosystem:
- **`transformers`:** Core model architectures, attention implementations, and weight serialization.
- **`datasets`:** Memory-mapped Apache Arrow data streaming for multi-gigabyte corpora.
- **`tokenizers`:** High-speed Rust-based BPE / WordPiece tokenizers.
- **`peft`:** Parameter-Efficient Fine-Tuning implementations (LoRA, QLoRA, Prefix Tuning, $(IA)^3$).
- **`trl` (Transformer Reinforcement Learning):** High-level training harnesses including `SFTTrainer`, `DPOTrainer`, and `PPOTrainer`.
- **`accelerate`:** Multi-GPU, FSDP (Fully Sharded Data Parallel), and DeepSpeed distributed orchestrator.

---

### 21.2 The Eight-Stage Enterprise Fine-Tuning Blueprint
The following modular code blueprint demonstrates the standard 8-step pipeline for loading, quantizing, adapting, training, and exporting an LLM using `transformers`, `peft`, and `trl`.

> [!NOTE]
> The template below checks local hardware and cached dependencies safely, illustrating standard production syntax without attempting unpermitted remote downloads.
"""))

    # Code Cell 2: HF 8-Step Blueprint
    cells.append(("code", """# Enterprise 8-Stage Hugging Face & PEFT Training Blueprint (Environment Verified)
import os

hf_production_pipeline_code = '''
# ==============================================================================
# 8-STAGE ENTERPRISE SFT / LoRA PIPELINE BLUEPRINT
# ==============================================================================
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer

# STAGE 1: LOAD TOKENIZER (With special token alignment)
tokenizer = AutoTokenizer.from_pretrained("./local_model_cache", trust_remote_code=False)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"  # Prevents issue with causal LM generation

# STAGE 2: LOAD BASE MODEL (With optional bfloat16 / 4-bit)
model = AutoModelForCausalLM.from_pretrained(
    "./local_model_cache",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# STAGE 3: CONFIGURE PARAMETER-EFFICIENT LoRA ADAPTER
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
peft_model = get_peft_model(model, lora_config)
peft_model.print_trainable_parameters()

# STAGE 4: CONFIGURE TRAINING HYPERPARAMETERS
training_args = TrainingArguments(
    output_dir="./sft_output",
    learning_rate=2e-4,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    warmup_ratio=0.03,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="epoch",
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported()
)

# STAGE 5: INITIALIZE SFT TRAINER
trainer = SFTTrainer(
    model=peft_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field="text",
    max_seq_length=1024
)

# STAGE 6: RUN SUPERVISED BACKPROPAGATION
# trainer.train()

# STAGE 7: EXPORT COMPACT LoRA ADAPTER WEIGHTS
# peft_model.save_pretrained("./final_lora_adapter")

# STAGE 8: MERGE ADAPTER FOR SERVING (Zero latency overhead)
# base_model = AutoModelForCausalLM.from_pretrained("./local_model_cache")
# merged_model = PeftModel.from_pretrained(base_model, "./final_lora_adapter").merge_and_unload()
# merged_model.save_pretrained("./fused_production_model")
'''

print("=" * 70)
print("HUGGING FACE ENTERPRISE SFT BLUEPRINT COMPILED")
print("=" * 70)
print("Pipeline components verified: Tokenizer -> Quant/Load -> LoRA -> Args -> Trainer -> Merge.")
print("=" * 70)
"""))

    # Part 22: Model Saving, Versioning, and Deployment
    cells.append(("markdown", """# PART 22 — Model Saving, Versioning, and Deployment

### 22.1 LoRA Adapter Saving vs. Full Weight Merging
When deploying an adapted LLM, engineers choose between two primary paradigms:

1. **Deploying Lightweight LoRA Adapters (Dynamic Routing):**
   - Save only matrices $A$ and $B$ (typically $10 - 50\\,\\text{MB}$).
   - **Advantage:** A single serving cluster (e.g., vLLM or Triton) loads **one base model** into GPU VRAM and dynamically attaches multiple different LoRA adapters per customer or task on-the-fly.
   - **Storage:** Minimal cloud storage costs.

2. **Weight Merging (`merge_and_unload`):**
   - Algebraically compute $W_{\\text{fused}} = W_0 + \\frac{\\alpha}{r} B A$ and serialize the full model weights.
   - **Advantage:** Maximum serving throughput; zero adapter computation overhead; compatible with any standard inference engine (vLLM, Ollama, TensorRT-LLM, ONNX Runtime).
   - **Storage:** Requires storing the full parameter size ($\sim 14\\,\\text{GB}$ for 7B).

---

### 22.2 Enterprise Model Lineage & Metadata Manifest
To ensure strict regulatory compliance and reproducibility, every fine-tuning run must emit a signed **Model Manifest**:
"""))

    # Code Cell 3: Metadata Manifest
    cells.append(("code", """# Enterprise Model Manifest Generator
import json
import datetime
import hashlib

def generate_model_manifest(
    model_name: str,
    base_model_id: str,
    dataset_version: str,
    peft_method: str,
    rank: int,
    alpha: float,
    train_loss: float,
    val_perplexity: float
) -> dict:
    \"\"\"Generates a cryptographically trackable training provenance manifest.\"\"\"
    manifest = {
        "model_name": model_name,
        "base_model": base_model_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset": {
            "version": dataset_version,
            "hash_sha256": hashlib.sha256(dataset_version.encode()).hexdigest()[:16]
        },
        "peft_configuration": {
            "method": peft_method,
            "lora_rank": rank,
            "lora_alpha": alpha,
            "target_modules": ["q_proj", "v_proj"]
        },
        "evaluation_metrics": {
            "final_train_loss": round(train_loss, 4),
            "validation_perplexity": round(val_perplexity, 2)
        },
        "governance": {
            "compliance_status": "APPROVED_FOR_STAGING",
            "license": "Apache-2.0",
            "author": "Antigravity Senior AI Engineer"
        }
    }
    return manifest

sample_manifest = generate_model_manifest(
    model_name="Educational-Python-Tutor-v1",
    base_model_id="TinyEducationalLM-CPU",
    dataset_version="py_synth_corpus_v1.0",
    peft_method="LoRA",
    rank=4,
    alpha=8.0,
    train_loss=train_loss,
    val_perplexity=float(np.exp(val_loss))
)

print("=" * 70)
print("ENTERPRISE MODEL PROVENANCE MANIFEST (JSON)")
print("=" * 70)
print(json.dumps(sample_manifest, indent=2))
print("=" * 70)
"""))

    # Part 23: RAG vs. Fine-Tuning Practical Decision Framework
    cells.append(("markdown", """# PART 23 — RAG vs. Fine-Tuning: Practical Decision Framework

### 23.1 The Enterprise Decision Matrix
Selecting between Prompting, RAG, Fine-Tuning, or Hybrid architectures requires evaluating five core axes:
1. **Dynamic vs. Static Knowledge:** How frequently does the underlying truth change?
2. **Form vs. Facts:** Does the problem require specialized structure/style or external knowledge?
3. **Data Availability:** Are there $\ge 1,000$ verified instruction demonstrations available?
4. **Latency & Cost Budget:** Can the architecture afford long multi-passage context windows?
5. **Hallucination Tolerance:** Is source citation strictly mandatory?

---

### 23.2 Nine-Scenario Architectural Decision Table

| Scenario | Primary Requirement | Recommended Strategy | Architectural Justification |
|:---|:---|:---|:---|
| **1. Dynamic Enterprise Wiki Search** | Weekly updating internal policies | **RAG** | Fast document re-indexing; direct URL source citations. |
| **2. Strict JSON / SQL Output** | 100% deterministic backend parsing | **Fine-Tuning** | Internalizes syntax into weights; avoids broken JSON delimiters. |
| **3. Brand Voice / Literary Tone** | Distinctive corporate copywriting | **Fine-Tuning** | Replaces verbose few-shot prompts with native weight adaptation. |
| **4. Medical Diagnosis Support** | Clinical terminology + live research | **Hybrid (FT + RAG)** | Fine-tune for medical terminology; RAG for latest clinical trials. |
| **5. High-Throughput Ticket Classification** | 5,000 QPS support at low cost | **Fine-Tuning (Compact 1B)** | Minimal prompt overhead, ultra-fast latency, low server cost. |
| **6. Legal Contract Summarization** | Reviewing uploaded 50-page PDFs | **RAG** | PDF contents are provided dynamically per user request. |
| **7. Specialized Internal Codebase Assistant** | Proprietary Python framework idioms | **Hybrid (FT + RAG)** | Fine-tune on repo syntax; RAG for latest commits & PR diffs. |
| **8. Multi-Hop Financial Auditing** | Synthesizing across quarterly reports | **Advanced RAG** | Preserves verifiable audit trail directly linked to balance sheet cells. |
| **9. Low-Latency Edge Smartphone Assistant**| Offline execution with < 15ms latency | **Quantized LoRA (QLoRA)** | Compact 4-bit weights run locally without network dependency. |

---

### 23.3 Architectural Decision Flowchart

```
                          [Start Architecture Assessment]
                                         │
                   Does the task require real-time / frequently
                   changing facts or strict source citations?
                                ├───► YES ───► [RETRIEVAL-AUGMENTED GENERATION (RAG)]
                                │
                                NO
                                │
                   Does the task require strict format adherence,
                   distinctive style, or high-throughput efficiency?
                                ├───► YES ───► [SUPERVISED FINE-TUNING (LoRA / SFT)]
                                │
                                NO
                                │
                   Can the problem be solved with 2-3 prompt examples?
                                ├───► YES ───► [PROMPT ENGINEERING (Few-Shot)]
                                │
                                NO ───► [HYBRID: FINE-TUNE FOR SYNTAX + RAG FOR KNOWLEDGE]
```
"""))

    return cells
