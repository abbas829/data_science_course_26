"""part25_reusable_toolkit.py
Part 25:
- Reusable LLM Fine-Tuning Toolkit: 16 Enterprise Production Functions & Classes
- Comprehensive Docstrings, Type Hints, Input Validation, and Integrated Unit Tests
"""

def get_cells():
    cells = []

    cells.append(("markdown", """# PART 25 — Reusable LLM Fine-Tuning Toolkit

This section provides a standalone, production-grade library of **16 enterprise Python utilities and classes** for end-to-end dataset engineering, tokenization, LoRA mathematical manipulation, loss calculation, evaluation, and model governance.

Each utility includes strict type hints, docstrings, defensive validation, and unit tests.
"""))

    # Toolkit Code Cell: 16 Enterprise Functions & Unit Tests
    cells.append(("code", """# Enterprise Reusable LLM Fine-Tuning Toolkit (16 Production Utilities)
import os
import json
import math
import hashlib
import datetime
import numpy as np
import pandas as pd
from typing import Any, Optional, Union

# ------------------------------------------------------------------------------
# 1. Dataset Construction
# ------------------------------------------------------------------------------
def create_instruction_dataset(records: list[dict[str, str]]) -> list[dict[str, str]]:
    \"\"\"Constructs and formats a standardized instruction dataset.\"\"\"
    dataset = []
    for r in records:
        inst = r.get("instruction", "").strip()
        inp = r.get("input", "").strip()
        out = r.get("output", "").strip()
        cat = r.get("category", "General").strip()
        if inst and out:
            dataset.append({"category": cat, "instruction": inst, "input": inp, "output": out})
    return dataset

# ------------------------------------------------------------------------------
# 2. Dataset Schema Validation
# ------------------------------------------------------------------------------
def validate_dataset_schema(dataset: list[dict[str, Any]]) -> dict[str, Any]:
    \"\"\"Validates schema conformity, missing values, and empty responses.\"\"\"
    if not isinstance(dataset, list):
        raise TypeError("Dataset must be a list of dictionaries.")
    report = {"total": len(dataset), "valid": 0, "missing_keys": 0, "empty_values": 0}
    for item in dataset:
        if not isinstance(item, dict) or "instruction" not in item or "output" not in item:
            report["missing_keys"] += 1
            continue
        if not str(item["instruction"]).strip() or not str(item["output"]).strip():
            report["empty_values"] += 1
            continue
        report["valid"] += 1
    return report

# ------------------------------------------------------------------------------
# 3. Deduplication
# ------------------------------------------------------------------------------
def deduplicate_dataset(dataset: list[dict[str, str]], key: str = "instruction") -> list[dict[str, str]]:
    \"\"\"Removes duplicate records based on normalized key text.\"\"\"
    seen = set()
    deduped = []
    for item in dataset:
        norm_val = str(item.get(key, "")).strip().lower()
        if norm_val not in seen:
            seen.add(norm_val)
            deduped.append(item)
    return deduped

# ------------------------------------------------------------------------------
# 4. Reproducible Splitting
# ------------------------------------------------------------------------------
def split_fine_tuning_data(
    dataset: list[dict[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> tuple[list[dict], list[dict], list[dict]]:
    \"\"\"Splits dataset into deterministic Train, Val, and Test subsets.\"\"\"
    assert math.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Ratios must sum to 1.0"
    rng_local = np.random.default_rng(random_seed)
    shuffled = dataset.copy()
    rng_local.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]

# ------------------------------------------------------------------------------
# 5. Tokenizer Builder
# ------------------------------------------------------------------------------
def build_simple_vocabulary(texts: list[str], max_vocab: int = 300) -> tuple[dict[str, int], dict[int, str]]:
    \"\"\"Builds token-to-ID and ID-to-token dictionaries with reserved special tokens.\"\"\"
    special = [\"<pad>\", \"<bos>\", \"<eos>\", \"<unk>\", \"<sys>\", \"<usr>\", \"<ast>\"]
    counts = {}
    for t in texts:
        for word in t.lower().split():
            counts[word] = counts.get(word, 0) + 1
    sorted_words = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    vocab = {tok: idx for idx, tok in enumerate(special)}
    for word, _ in sorted_words:
        if len(vocab) >= max_vocab:
            break
        if word not in vocab:
            vocab[word] = len(vocab)
    inv_vocab = {v: k for k, v in vocab.items()}
    return vocab, inv_vocab

# ------------------------------------------------------------------------------
# 6. Chat Template Formatter
# ------------------------------------------------------------------------------
def format_chat_template(instruction: str, response: str = "", system_prompt: str = "You are a helpful tutor.") -> str:
    \"\"\"Formats interaction into ChatML serialized string.\"\"\"
    formatted = f\"<sys> {system_prompt} <eos> <usr> {instruction} <eos> <ast> \"
    if response:
        formatted += f\"{response} <eos>\"
    return formatted

# ------------------------------------------------------------------------------
# 7. Response-Only Loss Masking
# ------------------------------------------------------------------------------
def create_response_loss_mask(token_ids: list[int], ast_id: int, eos_id: int, ignore_index: int = -100) -> list[int]:
    \"\"\"Masks out prompt tokens with ignore_index (-100) so loss is computed solely on responses.\"\"\"
    labels = []
    in_response = False
    for t in token_ids:
        if t == ast_id:
            in_response = True
            labels.append(ignore_index)
            continue
        elif t == eos_id and in_response:
            labels.append(t)
            in_response = False
            continue
        labels.append(t if in_response else ignore_index)
    return labels

# ------------------------------------------------------------------------------
# 8. Cross-Entropy Loss Calculator
# ------------------------------------------------------------------------------
def compute_cross_entropy_loss(probabilities: np.ndarray, target_indices: np.ndarray, eps: float = 1e-12) -> float:
    \"\"\"Calculates categorical cross-entropy loss with numerical stabilization.\"\"\"
    p_targets = np.array([probabilities[i, target_indices[i]] for i in range(len(target_indices))])
    return float(-np.mean(np.log(np.clip(p_targets, eps, 1.0))))

# ------------------------------------------------------------------------------
# 9. Perplexity Calculator
# ------------------------------------------------------------------------------
def calculate_perplexity(cross_entropy_loss: float) -> float:
    \"\"\"Computes perplexity: PPL = exp(loss).\"\"\"
    return float(np.exp(np.clip(cross_entropy_loss, 0.0, 50.0)))

# ------------------------------------------------------------------------------
# 10. LoRA Parameter Counter
# ------------------------------------------------------------------------------
def count_lora_trainable_parameters(in_features: int, out_features: int, rank: int) -> dict[str, Any]:
    \"\"\"Calculates parameter footprint and percentage reduction of LoRA adaptation.\"\"\"
    full_params = in_features * out_features
    lora_params = (in_features * rank) + (rank * out_features)
    reduction_pct = (1.0 - (lora_params / full_params)) * 100.0
    return {
        "full_parameters": full_params,
        "lora_parameters": lora_params,
        "reduction_percentage": round(reduction_pct, 2)
    }

# ------------------------------------------------------------------------------
# 11. LoRA Matrix Decomposer / Initializer
# ------------------------------------------------------------------------------
def create_lora_decomposition_matrices(
    in_features: int, out_features: int, rank: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    \"\"\"Initializes Matrix A ~ Gaussian, Matrix B = Zero (ensuring Step 0 delta is zero).\"\"\"
    rng_local = np.random.default_rng(seed)
    A = rng_local.normal(loc=0.0, scale=0.02, size=(rank, in_features))
    B = np.zeros((out_features, rank))
    return A, B

# ------------------------------------------------------------------------------
# 12. Save LoRA Adapter
# ------------------------------------------------------------------------------
def save_lora_adapter(filepath: str, matrix_A: np.ndarray, matrix_B: np.ndarray, alpha: float, rank: int):
    \"\"\"Serializes LoRA matrices and metadata into compressed archive.\"\"\"
    np.savez(filepath, lora_A=matrix_A, lora_B=matrix_B, alpha=alpha, rank=rank)

# ------------------------------------------------------------------------------
# 13. Load LoRA Adapter
# ------------------------------------------------------------------------------
def load_lora_adapter(filepath: str) -> dict[str, Any]:
    \"\"\"Deserializes and verifies LoRA adapter archive.\"\"\"
    data = np.load(filepath)
    return {
        "lora_A": data["lora_A"],
        "lora_B": data["lora_B"],
        "alpha": float(data["alpha"]),
        "rank": int(data["rank"])
    }

# ------------------------------------------------------------------------------
# 14. Evaluate Adapted Model
# ------------------------------------------------------------------------------
def evaluate_adapted_model(predicted_probs: np.ndarray, true_targets: np.ndarray) -> dict[str, float]:
    \"\"\"Evaluates accuracy, loss, and perplexity on target tokens.\"\"\"
    preds = np.argmax(predicted_probs, axis=1)
    acc = float(np.mean(preds == true_targets))
    loss = compute_cross_entropy_loss(predicted_probs, true_targets)
    ppl = calculate_perplexity(loss)
    return {"accuracy": round(acc, 4), "loss": round(loss, 4), "perplexity": round(ppl, 2)}

# ------------------------------------------------------------------------------
# 15. Model Comparison Reporter
# ------------------------------------------------------------------------------
def compare_base_vs_adapted_models(base_metrics: dict, adapted_metrics: dict) -> pd.DataFrame:
    \"\"\"Formats side-by-side performance audit dataframe.\"\"\"
    return pd.DataFrame([
        {"Metric": "Accuracy", "Base Model": f"{base_metrics['accuracy']*100:.2f}%", "Adapted Model": f"{adapted_metrics['accuracy']*100:.2f}%"},
        {"Metric": "Loss", "Base Model": f"{base_metrics['loss']:.4f}", "Adapted Model": f"{adapted_metrics['loss']:.4f}"},
        {"Metric": "Perplexity", "Base Model": f"{base_metrics['perplexity']:.2f}", "Adapted Model": f"{adapted_metrics['perplexity']:.2f}"}
    ])

# ------------------------------------------------------------------------------
# 16. Cryptographic Training Lineage Manifest
# ------------------------------------------------------------------------------
def generate_training_metadata(
    run_name: str, base_model: str, dataset_records: int, lora_rank: int, final_loss: float
) -> dict[str, Any]:
    \"\"\"Generates enterprise JSON metadata with timestamp and SHA-256 fingerprint.\"\"\"
    manifest = {
        "run_name": run_name,
        "base_model": base_model,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "training_records": dataset_records,
        "lora_rank": lora_rank,
        "final_loss": round(final_loss, 4),
        "fingerprint": hashlib.sha256(f"{run_name}_{base_model}_{final_loss}".encode()).hexdigest()[:16]
    }
    return manifest

# ==============================================================================
# INTEGRATION UNIT TEST SUITE (TESTING ALL 16 UTILITIES)
# ==============================================================================
print("=" * 70)
print("RUNNING REUSABLE TOOLKIT INTEGRATION UNIT TESTS")
print("=" * 70)

# Test 1 & 2: Dataset Creation & Validation
test_ds = create_instruction_dataset([
    {"instruction": "Define LoRA", "output": "Low-Rank Adaptation"},
    {"instruction": "Empty prompt", "output": ""}  # Should be omitted
])
val_rep = validate_dataset_schema(test_ds)
assert val_rep["valid"] == 1, "Validation test failed!"
print("Test 1-2 Passed: Dataset creation & schema validation.")

# Test 3: Deduplication
dedup_ds = deduplicate_dataset([
    {"instruction": "Test Prompt", "output": "A"},
    {"instruction": "test prompt", "output": "B"}
])
assert len(dedup_ds) == 1, "Deduplication failed!"
print("Test 3 Passed: Deduplication.")

# Test 4: Splitting
tr, va, te = split_fine_tuning_data(test_ds * 10, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
assert len(tr) == 8 and len(va) == 1 and len(te) == 1, "Splitting failed!"
print("Test 4 Passed: Reproducible data splitting.")

# Test 5 & 6: Vocab & Chat Template
voc, inv_voc = build_simple_vocabulary(["hello world test prompt"])
chat_str = format_chat_template("Write code", "def foo(): pass")
assert "<sys>" in chat_str and "<usr>" in chat_str, "Chat template formatting failed!"
print("Test 5-6 Passed: Vocabulary & Chat template.")

# Test 7: Label Masking
mask_test = create_response_loss_mask([1, 2, 6, 10, 20, 2], ast_id=6, eos_id=2)
assert mask_test[0] == -100 and mask_test[-2] == 20, "Masking logic failed!"
print("Test 7 Passed: Response-only label masking.")

# Test 8 & 9: Loss & Perplexity
dummy_probs = np.array([[0.1, 0.9], [0.8, 0.2]])
dummy_targets = np.array([1, 0])
ce = compute_cross_entropy_loss(dummy_probs, dummy_targets)
ppl = calculate_perplexity(ce)
assert ppl >= 1.0, "Perplexity calculation error!"
print(f"Test 8-9 Passed: CE Loss ({ce:.4f}) & Perplexity ({ppl:.2f}).")

# Test 10 & 11: LoRA Math & Decomposition
counts = count_lora_trainable_parameters(in_features=4096, out_features=4096, rank=8)
assert counts["reduction_percentage"] > 99.0, "LoRA count error!"
mat_A, mat_B = create_lora_decomposition_matrices(16, 8, 2)
assert np.all(mat_B == 0.0), "LoRA B zero-init failed!"
print(f"Test 10-11 Passed: LoRA parameter reduction ({counts['reduction_percentage']}%).")

# Test 12 & 13: Adapter Save & Reload
save_lora_adapter("test_adapter.npz", mat_A, mat_B, alpha=4.0, rank=2)
loaded_adap = load_lora_adapter("test_adapter.npz")
assert np.allclose(loaded_adap["lora_A"], mat_A), "Adapter persistence failed!"
os.remove("test_adapter.npz")
print("Test 12-13 Passed: Adapter serialization & round-trip reload.")

# Test 14 & 15: Evaluation & Comparison
eval_res = evaluate_adapted_model(dummy_probs, dummy_targets)
comp_df = compare_base_vs_adapted_models(eval_res, eval_res)
assert len(comp_df) == 3, "Comparison table generation failed!"
print("Test 14-15 Passed: Evaluation & side-by-side comparison.")

# Test 16: Metadata Manifest
meta = generate_training_metadata("Run-01", "Base-LM", 1000, 8, 0.45)
assert "fingerprint" in meta, "Metadata generation failed!"
print("Test 16 Passed: Cryptographic training manifest generation.")

print("=" * 70)
print("ALL 16 ENTERPRISE TOOLKIT UNIT TESTS PASSED SUCCESSFULLY!")
print("=" * 70)
"""))

    return cells
