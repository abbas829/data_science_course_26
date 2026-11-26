"""part27_50_exercises.py
Part 27:
- 50 Hands-On Practical Exercises with Clear Objectives, Tasks, and Starter Code
- Dedicated Reference Solutions Subsection with In-Depth Technical Explanations
"""

def get_cells():
    cells = []

    cells.append(("markdown", """# PART 27 — 50 Hands-On Progressive Exercises

This section provides **50 hands-on engineering exercises** covering the complete spectrum of fine-tuning, PEFT, LoRA, QLoRA, tokenization, loss formulation, evaluation, and deployment.

Work through the exercises independently in Section 27.1, then review the verified reference solutions in Section 27.2.
"""))

    # Section 27.1: Exercises 1 to 50
    cells.append(("markdown", """### Section 27.1: Exercise Problem Statements

#### Domain 1: Fine-Tuning Fundamentals (Exercises 1 – 5)
1. **Exercise 1 (Prompting vs. Fine-Tuning):** Define an automated heuristic function `select_adaptation_strategy(task_type: str, data_frequency: str, format_critical: bool) -> str` that returns either `"PROMPT"`, `"RAG"`, or `"FINE_TUNE"` based on task attributes.
2. **Exercise 2 (Scratch vs. SFT Parameter Magnitude):** Given initial weight $W_0 = [1.0, 2.0]$ and fine-tuned weight $W_{\\text{ft}} = [1.02, 1.98]$, compute the Frobenius norm delta $\\|W_{\\text{ft}} - W_0\\|_F$ and explain why SFT updates are small.
3. **Exercise 3 (Catastrophic Forgetting Quantification):** Calculate catastrophic forgetting score $F = \\max(0, \\text{Acc}_{\\text{pre}} - \\text{Acc}_{\\text{post}})$ given baseline accuracy $0.85$ and post-finetune general accuracy $0.62$.
4. **Exercise 4 (Domain Adaptation Data Sizing):** Estimate token requirements for Continued Pretraining vs. SFT for a legal domain LLM and write a dictionary summary.
5. **Exercise 5 (Teacher Forcing vs. Free Generation):** Write a Python function comparing teacher forcing token feeding with autoregressive generation.

#### Domain 2: Dataset Engineering (Exercises 6 – 10)
6. **Exercise 6 (Alpaca to ChatML Conversion):** Write a function converting an Alpaca record `{"instruction": "...", "input": "...", "output": "..."}` into OpenAI ChatML format.
7. **Exercise 7 (Dataset Deduplication via Hashing):** Write a function that deduplicates a list of 1,000 instruction dictionaries using MD5 hashing of normalized instructions.
8. **Exercise 8 (Length Anomaly Detection):** Write a function that calculates prompt token lengths and returns records exceeding the 95th percentile.
9. **Exercise 9 (Template Leakage Prevention):** Implement group-based train/test splitting where records sharing the same template ID remain in the same partition.
10. **Exercise 10 (Instruction Quality Validator):** Write a validator checking that instruction text has at least 3 words and output text is not identical to input.

#### Domain 3: Tokenization & Chat Templates (Exercises 11 – 15)
11. **Exercise 11 (Special Token Injection):** Write a function that prepends `<|begin_of_text|>` and appends `<|end_of_text|>` to an input string.
12. **Exercise 12 (Left Padding Implementation):** Given a batch of token lists of variable length, pad them on the **left** to uniform length using pad token ID `0`.
13. **Exercise 13 (Attention Mask Generator):** Given a left-padded 2D tensor, generate the binary attention mask where `1` represents non-pad tokens and `0` represents pads.
14. **Exercise 14 (ChatML Serializer):** Write a function that accepts a list of turn dictionaries `[{"role": "user", "content": "..."}, ...]` and returns a ChatML string.
15. **Exercise 15 (EOS Position Detector):** Write a function that identifies the index of the first EOS token in an emitted sequence to stop decoding.

#### Domain 4: Training Mathematics & Cross-Entropy (Exercises 16 – 20)
16. **Exercise 16 (Softmax from Logits):** Implement numerically stable Softmax in NumPy: $\\sigma(z)_i = \\frac{\\exp(z_i - \\max(z))}{\\sum \\exp(z_j - \\max(z))}$.
17. **Exercise 17 (Categorical Cross-Entropy):** Compute negative log-likelihood loss for a 5-class probability vector given true class index `2`.
18. **Exercise 18 (Masked Loss Averaging):** Given unmasked token losses $[1.2, 0.8, 2.5, 0.4]$ and binary mask $[0, 0, 1, 1]$, compute the normalized masked sequence loss.
19. **Exercise 19 (Gradient Accumulation Step Simulation):** Simulate accumulating gradients across 4 micro-batches before executing an optimizer update step.
20. **Exercise 20 (Perplexity Calculation):** Compute perplexity given an average cross-entropy loss of $2.3026$.

#### Domain 5: Supervised Fine-Tuning (SFT) (Exercises 21 – 25)
21. **Exercise 21 (Response-Only Label Masking):** Write a function replacing all prompt token IDs with `-100` while preserving assistant response token IDs.
22. **Exercise 22 (Causal LM Target Shifting):** Given token IDs $[10, 20, 30, 40]$, create input sequence $X$ and target sequence $Y$ shifted by one position.
23. **Exercise 23 (Effective Batch Size Formula):** Compute effective batch size $B_{\\text{eff}} = B_{\\text{micro}} \\times N_{\\text{accum}} \\times N_{\\text{GPUs}}$ for $B_{\\text{micro}}=2, N_{\\text{accum}}=8, N_{\\text{GPUs}}=4$.
24. **Exercise 24 (Linear Warmup Schedule):** Write a function computing learning rate at step $t$ given peak LR $2\\text{e-}4$ and 100 warmup steps: $\\eta_t = \\eta_{\\text{peak}} \\times \\min(1.0, t / t_{\\text{warmup}})$.
25. **Exercise 25 (Loss Gradient Analytical Computation):** Compute analytical cross-entropy gradient $\\frac{\\partial \\mathcal{L}}{\\partial z} = p - y$ for predicted probabilities and one-hot target.

#### Domain 6: Full Fine-Tuning & Memory Footprint (Exercises 26 – 30)
26. **Exercise 26 (AdamW Memory Calculation):** Calculate exact bytes required to store a 7-Billion parameter model and its AdamW optimizer states in FP32 master weights.
27. **Exercise 27 (Static vs. Activation Memory):** Explain why activation memory grows quadratically with sequence length ($O(S^2)$) in standard self-attention.
28. **Exercise 28 (Weight Checkpoint Sizing):** Compute the disk storage required to save 5 checkpoints of an uncompressed FP16 13B model.
29. **Exercise 29 (Learning Rate Decay):** Implement cosine learning rate decay given step $t$, max steps $T$, initial LR $\\eta_0$, and min LR $\\eta_{\\min}$.
30. **Exercise 30 (Gradient Norm Calculation):** Implement Euclidean $L_2$ norm calculation across a list of gradient tensors: $\\|G\\|_2 = \\sqrt{\\sum \\|g_i\\|^2}$.

#### Domain 7: PEFT & Bottleneck Adapters (Exercises 31 – 35)
31. **Exercise 31 (Bottleneck Adapter Parameter Count):** Calculate parameters for a bottleneck adapter with $d=4096, m=64$ with down-projection and up-projection.
32. **Exercise 32 (Prefix Tuning Parameter Count):** Calculate parameters for virtual prefix tokens of length $l=20$ across $L=32$ layers with $d=4096$ for Key and Value projections.
33. **Exercise 33 (Prompt Tuning Embedding Sizing):** Calculate parameter count for 50 virtual prompt embeddings in dimension $d=4096$.
34. **Exercise 34 ($(IA)^3$ Scaling Vector Sizing):** Calculate parameter count for $(IA)^3$ scaling vectors for $K, V$, and intermediate MLP layers in a 32-layer model.
35. **Exercise 35 (PEFT Serving Overhead Comparison):** Compare serving latency impact of LoRA vs. Bottleneck Adapters.

#### Domain 8: LoRA Mathematics & Implementation (Exercises 36 – 40)
36. **Exercise 36 (LoRA Trainable Parameter Counter):** Write a function calculating LoRA parameter count for $W \\in \\mathbb{R}^{d \\times k}$ given rank $r$.
37. **Exercise 37 (LoRA Alpha Scaling):** Given rank $r=16$ and alpha $\\alpha=32$, calculate the effective scaling multiplier $\\gamma = \\frac{\\alpha}{r}$.
38. **Exercise 38 (LoRA Zero-Initialization Guarantee):** Write a NumPy test verifying that $\\Delta W = B \\cdot A = 0$ when $B=0$ regardless of $A$.
39. **Exercise 39 (LoRA Weight Fusion):** Given $W_0 \\in \\mathbb{R}^{4 \\times 4}$, $A \\in \\mathbb{R}^{2 \\times 4}$, $B \\in \\mathbb{R}^{4 \\times 2}$, and scaling $2.0$, compute fused weights $W_{\\text{fused}} = W_0 + 2.0 \\cdot (B A)$.
40. **Exercise 40 (LoRA Rank Selection Heuristic):** Write a function recommending LoRA rank based on downstream task complexity (formatting vs. deep reasoning).

#### Domain 9: QLoRA & Quantization (Exercises 41 – 45)
41. **Exercise 41 (NF4 Memory Reduction):** Compute memory footprint of a 7B model in 4-bit NF4 vs. 16-bit FP16.
42. **Exercise 42 (Double Quantization Savings):** Calculate memory saved by Double Quantization for a 65B model assuming 0.37 bits/param reduction.
43. **Exercise 43 (Paged Optimizer Mechanics):** Explain how CUDA Unified Memory prevents OOM spikes during long sequence batches in QLoRA.
44. **Exercise 44 (Dequantize-On-The-Fly Formula):** Write a Python function dequantizing an INT4 scale-zero point representation back to FP16.
45. **Exercise 45 (QLoRA vs. Full FT GPU Hardware Budget):** Create a cost-comparison table for training a 70B model with Full FT vs. QLoRA.

#### Domain 10: Evaluation, DPO & Deployment (Exercises 46 – 50)
46. **Exercise 46 (Exact Match Evaluator):** Implement an Exact Match metric function comparing predicted strings against reference strings.
47. **Exercise 47 (DPO Loss Implementation in NumPy):** Implement the DPO loss function: $\\mathcal{L} = -\\log \\sigma(\\beta \\log(\\pi_w / \\text{ref}_w) - \\beta \\log(\\pi_l / \\text{ref}_l))$.
48. **Exercise 48 (ROUGE-1 Unigram Recall):** Write a function computing ROUGE-1 recall given generated and reference word lists.
49. **Exercise 49 (Model Provenance Fingerprint):** Write a function computing a SHA-256 hash of serialized adapter weights for audit logging.
50. **Exercise 50 (Dynamic Adapter Routing Simulator):** Write a class simulating loading a single base model and switching between 3 tenant LoRA adapters.
"""))

    # Section 27.2: Comprehensive Reference Solutions
    cells.append(("markdown", """### Section 27.2: Comprehensive Reference Solutions with In-Depth Technical Explanations

Below are the complete, verified implementations and technical explanations for all 50 exercises.

---

#### Solutions for Domain 1: Fine-Tuning Fundamentals (Exercises 1 – 5)

```python
# Solution 1: Adaptation Strategy Selection Heuristic
def select_adaptation_strategy(task_type: str, data_frequency: str, format_critical: bool) -> str:
    \"\"\"Determines optimal LLM adaptation approach.\"\"\"
    if data_frequency in ["realtime", "daily", "weekly"]:
        return "RAG"
    elif format_critical or task_type in ["classification", "extraction", "syntax_specialization"]:
        return "FINE_TUNE"
    else:
        return "PROMPT"

# Explanation: Real-time data requires RAG because retraining model weights daily is cost-prohibitive.
# Deterministic formatting or specialized syntax requires fine-tuning to permanently alter output probability distributions.

# Solution 2: SFT Parameter Delta Magnitude
import numpy as np

W_0 = np.array([1.0, 2.0])
W_ft = np.array([1.02, 1.98])
delta_norm = np.linalg.norm(W_ft - W_0)
# Explanation: delta_norm = 0.02828. SFT updates represent subtle steering of pretrained weights
# rather than large orthogonal disruptions, preserving the base model's generalized language manifold.

# Solution 3: Catastrophic Forgetting Quantification
def compute_catastrophic_forgetting(acc_pre: float, acc_post: float) -> float:
    return max(0.0, acc_pre - acc_post)

# Explanation: Returns 0.23 (23% degradation). Any positive value indicates representation regression on the reference task.

# Solution 4: Domain Adaptation Token Sizing
def estimate_token_requirements() -> dict[str, str]:
    return {
        "Continued_Pretraining": "1 Billion to 50 Billion tokens (Unsupervised raw legal text)",
        "Supervised_Fine_Tuning": "10,000 to 100,000 instruction-response pairs (~5M to 50M tokens)"
    }
# Explanation: Continued pretraining internalizes novel legal vocabulary; SFT teaches task adherence.

# Solution 5: Teacher Forcing vs. Autoregressive Generation
def compare_generation_modes(model, input_ids, targets, mode="teacher_forcing"):
    if mode == "teacher_forcing":
        # Pass ground truth target sequence simultaneously
        return model(input_ids)
    else:
        # Autoregressively generate one token at a time
        generated = list(input_ids)
        for _ in range(len(targets)):
            next_tok = model.predict_next(generated)
            generated.append(next_tok)
        return generated
```

---

#### Solutions for Domain 2: Dataset Engineering (Exercises 6 – 10)

```python
# Solution 6: Alpaca to ChatML Conversion
def convert_alpaca_to_chatml(alpaca_record: dict) -> dict:
    user_content = alpaca_record["instruction"]
    if alpaca_record.get("input", "").strip():
        user_content += "\\nContext: " + alpaca_record["input"].strip()
    return {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": alpaca_record["output"]}
        ]
    }

# Solution 7: Dataset Deduplication via Hashing
import hashlib

def deduplicate_dataset_hashing(records: list[dict]) -> list[dict]:
    seen_hashes = set()
    unique_records = []
    for r in records:
        norm_text = r["instruction"].strip().lower().encode("utf-8")
        h = hashlib.md5(norm_text).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique_records.append(r)
    return unique_records

# Solution 8: Length Anomaly Detection
def detect_length_anomalies(records: list[dict], percentile: float = 95.0) -> list[dict]:
    lengths = [len(r["instruction"].split()) for r in records]
    cutoff = np.percentile(lengths, percentile)
    return [r for r in records if len(r["instruction"].split()) > cutoff]

# Solution 9: Template-Aware Group Splitting
def group_split_by_template(records: list[dict], test_ratio: float = 0.2) -> tuple[list[dict], list[dict]]:
    template_groups = {}
    for r in records:
        t_id = r.get("template_id", "default")
        template_groups.setdefault(t_id, []).append(r)
    
    train, test = [], []
    for t_id, group in template_groups.items():
        if np.random.rand() < test_ratio:
            test.extend(group)
        else:
            train.extend(group)
    return train, test

# Solution 10: Instruction Quality Validator
def validate_instruction_record(record: dict) -> bool:
    inst = record.get("instruction", "").strip()
    out = record.get("output", "").strip()
    if len(inst.split()) < 3:
        return False
    if inst.lower() == out.lower():
        return False
    return True
```

---

#### Solutions for Domain 3: Tokenization & Chat Templates (Exercises 11 – 15)

```python
# Solution 11: Special Token Injection
def wrap_special_tokens(text: str, bos: str = "<|begin_of_text|>", eos: str = "<|end_of_text|>") -> str:
    return f"{bos} {text.strip()} {eos}"

# Solution 12: Left Padding Implementation
def left_pad_sequences(token_lists: list[list[int]], pad_id: int = 0) -> list[list[int]]:
    max_len = max(len(s) for s in token_lists)
    return [[pad_id] * (max_len - len(s)) + s for s in token_lists]

# Solution 13: Attention Mask Generator
def create_attention_mask(padded_batch: list[list[int]], pad_id: int = 0) -> list[list[int]]:
    return [[0 if tok == pad_id else 1 for tok in seq] for seq in padded_batch]

# Solution 14: ChatML Serializer
def serialize_chatml(messages: list[dict]) -> str:
    chat_str = ""
    for m in messages:
        chat_str += f"<|im_start|>{m['role']}\\n{m['content']}<|im_end|>\\n"
    return chat_str

# Solution 15: EOS Position Detector
def detect_eos_position(generated_tokens: list[int], eos_id: int) -> int:
    try:
        return generated_tokens.index(eos_id)
    except ValueError:
        return len(generated_tokens)
```

---

#### Solutions for Domain 4: Training Mathematics & Cross-Entropy (Exercises 16 – 20)

```python
# Solution 16: Numerically Stable Softmax
def stable_softmax_solution(z: np.ndarray) -> np.ndarray:
    shift_z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(shift_z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

# Solution 17: Categorical Cross-Entropy
def compute_single_ce_loss(probs: np.ndarray, target_class: int) -> float:
    return float(-np.log(np.clip(probs[target_class], 1e-12, 1.0)))

# Solution 18: Masked Loss Averaging
def compute_masked_loss(token_losses: np.ndarray, mask: np.ndarray) -> float:
    active_loss = np.sum(token_losses * mask)
    denom = max(np.sum(mask), 1.0)
    return float(active_loss / denom)

# Solution 19: Gradient Accumulation Step Simulation
def simulate_gradient_accumulation(micro_batches: list[np.ndarray], lr: float = 0.01) -> np.ndarray:
    accumulated_grad = np.zeros_like(micro_batches[0])
    N = len(micro_batches)
    for g_micro in micro_batches:
        accumulated_grad += g_micro / N
    weights_updated = -lr * accumulated_grad
    return weights_updated

# Solution 20: Perplexity Calculation
def perplexity_from_loss(ce_loss: float) -> float:
    return float(np.exp(ce_loss))
# For ce_loss = 2.3026, perplexity is exactly 10.0.
```

---

#### Solutions for Domain 5: Supervised Fine-Tuning (SFT) (Exercises 21 – 25)

```python
# Solution 21: Response-Only Label Masking
def mask_prompt_labels(token_ids: list[int], prompt_len: int, ignore_idx: int = -100) -> list[int]:
    return [ignore_idx if i < prompt_len else token_ids[i] for i in range(len(token_ids))]

# Solution 22: Causal LM Target Shifting
def shift_tokens_for_causal_lm(tokens: list[int]) -> tuple[list[int], list[int]]:
    input_seq = tokens[:-1]
    target_seq = tokens[1:]
    return input_seq, target_seq

# Solution 23: Effective Batch Size Formula
def compute_effective_batch_size(b_micro: int, n_accum: int, n_gpus: int) -> int:
    return b_micro * n_accum * n_gpus  # 2 * 8 * 4 = 64

# Solution 24: Linear Warmup Schedule
def linear_warmup_lr(current_step: int, peak_lr: float, warmup_steps: int) -> float:
    return peak_lr * min(1.0, current_step / max(1, warmup_steps))

# Solution 25: Analytical Cross-Entropy Gradient
def cross_entropy_gradient(probs: np.ndarray, target_idx: int) -> np.ndarray:
    grad = probs.copy()
    grad[target_idx] -= 1.0
    return grad
```

---

#### Solutions for Domain 6: Full Fine-Tuning & Memory Footprint (Exercises 26 – 30)

```python
# Solution 26: AdamW Memory Calculation
def compute_adamw_memory_gb(params_billion: float) -> float:
    # 2 bytes weight + 2 bytes grad + 4 bytes master + 4 bytes mom + 4 bytes var = 16 bytes/param
    bytes_total = params_billion * 1e9 * 16
    return bytes_total / (1024**3)
# For 7B: 7e9 * 16 / 1024^3 = 104.3 GB static memory.

# Solution 27: Self-Attention Activation Memory Explanation
# In standard full self-attention, the attention matrix A = Softmax(Q K^T / sqrt(d)) has shape (Seq_Len, Seq_Len).
# Storing these pairwise attention weights across H heads and L layers scales as O(B * H * L * S^2).

# Solution 28: Weight Checkpoint Sizing
def calculate_checkpoint_storage_gb(params_billion: float, num_checkpoints: int) -> float:
    bytes_per_fp16 = 2
    return (params_billion * 1e9 * bytes_per_fp16 * num_checkpoints) / (1024**3)
# For 13B with 5 checkpoints: 13 * 2 * 5 = 130 GB (~121.07 GiB).

# Solution 29: Cosine Learning Rate Decay
def cosine_decay_lr(step: int, total_steps: int, lr_init: float, lr_min: float = 1e-6) -> float:
    if step >= total_steps:
        return lr_min
    decay_ratio = step / total_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return lr_min + coeff * (lr_init - lr_min)

# Solution 30: Gradient L2 Norm
def compute_gradient_l2_norm(grads: list[np.ndarray]) -> float:
    return float(np.sqrt(sum(np.sum(g**2) for g in grads)))
```

---

#### Solutions for Domain 7: PEFT & Bottleneck Adapters (Exercises 31 – 35)

```python
# Solution 31: Bottleneck Adapter Parameters
def bottleneck_adapter_params(d: int, m: int) -> int:
    down_proj = d * m + m
    up_proj = m * d + d
    return down_proj + up_proj
# For d=4096, m=64: (4096*64+64) + (64*4096+4096) = 262,208 + 266,240 = 528,448 parameters.

# Solution 32: Prefix Tuning Parameter Count
def prefix_tuning_params(l: int, L: int, d: int) -> int:
    return 2 * l * L * d  # Factor 2 for K and V
# For l=20, L=32, d=4096: 2 * 20 * 32 * 4096 = 5,242,880 parameters (~5.24M).

# Solution 33: Prompt Tuning Embedding Sizing
def prompt_tuning_params(prompt_len: int, d: int) -> int:
    return prompt_len * d
# For 50 tokens in d=4096: 50 * 4096 = 204,800 parameters.

# Solution 34: (IA)^3 Parameter Count
def ia3_parameter_count(L: int, d: int) -> int:
    # 3 vectors per layer: l_k (d), l_v (d), l_ffn (d_ff approx 2.67*d)
    d_ff = int(d * 8 / 3)
    return L * (d + d + d_ff)

# Solution 35: PEFT Serving Overhead Explanation
# LoRA adds ZERO serving latency because Delta W = (alpha/r)*B*A can be fused directly into W_0 prior to deployment.
# Bottleneck adapters cannot be fused into linear weights; they add sequential MLP layers, increasing latency by 5-15%.
```

---

#### Solutions for Domain 8: LoRA Mathematics & Implementation (Exercises 36 – 40)

```python
# Solution 36: LoRA Trainable Parameter Counter
def count_lora_params(d: int, k: int, r: int) -> int:
    return (d * r) + (r * k)

# Solution 37: LoRA Alpha Scaling Multiplier
def lora_scaling_factor(alpha: float, rank: int) -> float:
    return alpha / rank

# Solution 38: LoRA Zero-Init Verification
def verify_lora_zero_init(d: int, k: int, r: int) -> bool:
    A = np.random.normal(0, 0.02, size=(r, k))
    B = np.zeros((d, r))
    delta_W = B @ A
    return np.allclose(delta_W, 0.0)

# Solution 39: LoRA Weight Fusion
def fuse_lora_weights(W_0: np.ndarray, A: np.ndarray, B: np.ndarray, scaling: float) -> np.ndarray:
    return W_0 + scaling * (B @ A)

# Solution 40: LoRA Rank Recommendation Heuristic
def recommend_lora_rank(task_type: str) -> int:
    if task_type in ["json_formatting", "entity_extraction", "classification"]:
        return 4
    elif task_type in ["domain_adaptation", "medical_dialogue", "code_generation"]:
        return 16
    elif task_type in ["complex_math_reasoning", "multilingual_translation"]:
        return 64
    return 8
```

---

#### Solutions for Domain 9: QLoRA & Quantization (Exercises 41 – 45)

```python
# Solution 41: NF4 Memory Footprint Reduction
def qlora_model_weight_memory_gb(params_billion: float) -> dict[str, float]:
    fp16_gb = (params_billion * 1e9 * 2) / (1024**3)
    nf4_gb = (params_billion * 1e9 * 0.5) / (1024**3)  # 4 bits = 0.5 bytes
    return {"FP16_GB": round(fp16_gb, 2), "NF4_GB": round(nf4_gb, 2), "Reduction": "75.0%"}

# Solution 42: Double Quantization Savings
def double_quantization_savings(params_billion: float) -> float:
    # Saves 0.37 bits per parameter = 0.37 / 8 bytes/param
    bytes_saved = params_billion * 1e9 * (0.37 / 8)
    return bytes_saved / (1024**3)
# For 65B: 65e9 * (0.37 / 8) / 1024^3 = 2.80 GiB saved.

# Solution 43: Paged Optimizers Explanation
# When an unusually long sequence enters the training batch, activation and gradient memory spikes.
# Paged Optimizers allocate page-locked host CPU memory and automatically evict non-active optimizer states
# over PCIe without crashing the CUDA runtime, preventing sudden out-of-memory errors.

# Solution 44: Scale-Zero Point Dequantization
def dequantize_int4(q_val: int, scale: float, zero_point: int) -> float:
    return float((q_val - zero_point) * scale)

# Solution 45: 70B Hardware Budget Comparison
def qlora_hardware_budget() -> pd.DataFrame:
    return pd.DataFrame([
        {"Method": "Full Fine-Tuning", "GPU Required": "8 x 80GB A100 (Cluster)", "Est. Cloud Cost": "$24.00 / hr"},
        {"Method": "QLoRA (NF4)", "GPU Required": "1 x 48GB A6000 / A100", "Est. Cloud Cost": "$1.50 / hr"}
    ])
```

---

#### Solutions for Domain 10: Evaluation, DPO & Deployment (Exercises 46 – 50)

```python
# Solution 46: Exact Match Evaluator
def exact_match_score(predictions: list[str], references: list[str]) -> float:
    matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    return matches / max(1, len(predictions))

# Solution 47: Direct Preference Optimization (DPO) Loss
def compute_dpo_loss(pi_chosen: float, ref_chosen: float, pi_rejected: float, ref_rejected: float, beta: float = 0.1) -> float:
    log_ratio_chosen = math.log(pi_chosen / ref_chosen)
    log_ratio_rejected = math.log(pi_rejected / ref_rejected)
    h = beta * (log_ratio_chosen - log_ratio_rejected)
    # Loss = -log(sigmoid(h)) = log(1 + exp(-h))
    return math.log(1.0 + math.exp(-h))

# Solution 48: ROUGE-1 Recall
def rouge_1_recall(generated: str, reference: str) -> float:
    gen_words = set(generated.lower().split())
    ref_words = reference.lower().split()
    if not ref_words:
        return 0.0
    matched = sum(1 for w in ref_words if w in gen_words)
    return matched / len(ref_words)

# Solution 49: SHA-256 Provenance Fingerprint
def hash_model_artifact(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

# Solution 50: Dynamic Multi-Tenant LoRA Router Simulator
class MultiTenantLoRARouter:
    def __init__(self, base_model_name: str):
        self.base_model = base_model_name
        self.adapters = {}
        
    def register_adapter(self, tenant_id: str, adapter_weights: dict):
        self.adapters[tenant_id] = adapter_weights
        
    def route_inference(self, tenant_id: str, input_text: str) -> str:
        adapter = self.adapters.get(tenant_id)
        if not adapter:
            raise ValueError(f"Unknown tenant adapter: {tenant_id}")
        return f"[Base: {self.base_model} + Adapter: {tenant_id}] Output for '{input_text}'"
```
"""))

    return cells
