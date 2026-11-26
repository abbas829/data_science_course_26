"""part30_to_32_cheatsheets_exam_preview.py
Parts 30, 31, and 32:
- Part 30: 15 Comprehensive Reference Cheat Sheets & Mathematical Formulation Guide
- Part 31: 30-Question Final Mastery Exam with Detailed Answer Key & Self-Assessment Rubric
- Part 32: Preview of Week 12, Day 82 (Structured Outputs, Function Calling, Tool Use & Intelligent AI Assistants)
"""

def get_cells():
    cells = []

    # Part 30: 15 Cheat Sheets
    cells.append(("markdown", """# PART 30 — Reference Cheat Sheets and Revision Notes

This section serves as your rapid-reference engineering desk guide, condensing the complete fine-tuning and parameter-efficient adaptation curriculum into **15 structured reference tables and mathematical formulations**.

---

### Cheat Sheet 1: Prompting vs. RAG vs. Fine-Tuning
| Dimension | Prompt Engineering | Retrieval-Augmented Gen (RAG) | Supervised Fine-Tuning (SFT / LoRA) |
|:---|:---|:---|:---|
| **Weights Changed** | No (100% frozen) | No (100% frozen) | Yes (Adapters or full weights updated) |
| **Knowledge Source** | In-context tokens | External Vector DB / Lexical Index | Internalized into model weights |
| **Compute Required** | Zero training compute | Embedding & indexing compute | GPU/CPU backpropagation compute |
| **Format Reliability** | $80\\% - 92\\%$ (Prompt injection risk) | $85\\% - 95\\%$ (Depends on context) | **$99.5\\%+ (Deterministic output adherence)** |
| **Best Used For** | Fast prototyping, exploratory queries | Volatile enterprise facts, policy Q&A | Strict schemas, distinctive tone, high volume |

---

### Cheat Sheet 2: The SFT Production Workflow
| Stage | Input Artifact | Core Action | Output Artifact | Verification Gate |
|:---|:---|:---|:---|:---|
| **1. Curation** | Raw documents / logs | Deduplicate, sanitize, format pairs | Raw JSONL dataset | MinHash Jaccard $< 0.85$ |
| **2. Tokenization** | Clean text pairs | Format chat template, append EOS | Input IDs + Masked Labels | Verified EOS presence |
| **3. Adaptation** | Base model weights | Inject LoRA adapters, freeze base | PEFT Model graph | Zero-init check ($\\Delta W = 0$) |
| **4. Optimization** | Tokenized batches | Backpropagate on assistant tokens | Checkpointed adapters | Val loss / PPL tracking |
| **5. Evaluation** | Held-out test set | Measure Exact Match, Perplexity, AST | Model Card + Audit report | PPL $< \\text{threshold}$ |
| **6. Deployment** | Trained adapter weights | Fuse weights or load dynamically | Production vLLM endpoint | Bit-exact consistency check |

---

### Cheat Sheet 3: Fine-Tuning Mathematical Formulations
- **Forward Pass Logits:** $z_t = W_{\\text{head}} h_t + b \\in \\mathbb{R}^V$
- **Softmax Probabilities:** $p_t(w) = \\frac{\\exp(z_{t,w})}{\\sum_{j=1}^V \\exp(z_{t,j})}$
- **Categorical Cross-Entropy:** $\\mathcal{L}_t = -\\log p_t(y_t^*)$
- **Masked Sequence Loss:** $\\mathcal{L}_{\\text{seq}} = -\\frac{1}{\\sum_{t=1}^T m_t} \\sum_{t=1}^T m_t \\log p_t(y_t^*)$, where $m_t \\in \\{0, 1\\}$
- **Perplexity:** $\\text{PPL} = \\exp(\\mathcal{L}_{\\text{seq}})$

---

### Cheat Sheet 4: Canonical Dataset Formats
- **Alpaca Format:**
  `{"instruction": "...", "input": "...", "output": "..."}`
- **OpenAI / ShareGPT Chat Format:**
  `{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
- **DPO Preference Format:**
  `{"prompt": "...", "chosen": "...", "rejected": "..."}`

---

### Cheat Sheet 5: Tokenization & Special Token Definitions
- **`<|begin_of_text|>` (BOS):** Signals generation start; primes attention keys.
- **`<|end_of_text|>` (EOS):** Signals generation termination; prevents run-away loops.
- **`<|pad|>` (PAD):** Aligns variable sequence lengths in mini-batches.
- **`-100` (Ignore Index):** PyTorch/TRL convention to mask non-target tokens from loss computation.
- **Right Padding:** Required during training for causal masking.
- **Left Padding:** Mandatory during batched inference for causal autoregressive generation.

---

### Cheat Sheet 6: Training Hyperparameters Reference
| Hyperparameter | Recommended Range | Function |
|:---|:---|:---|
| **Learning Rate (LoRA)** | $1\\text{e-}4 - 3\\text{e-}4$ | Step size for adapter weights. |
| **Learning Rate (Full FT)**| $1\\text{e-}5 - 2\\text{e-}5$ | Step size for full weights; kept small to prevent collapse. |
| **Warmup Ratio** | $0.03 - 0.05$ | Linear ramp-up from 0 to peak LR over initial $3\\% - 5\\%$ steps. |
| **LoRA Rank ($r$)** | $4 - 64$ | Inner dimension of adapter matrices $A$ and $B$. |
| **LoRA Alpha ($\\alpha$)** | $\\alpha = 2r$ or $\\alpha = r$ | Multiplier scaling adapter contribution ($\\frac{\\alpha}{r}$). |
| **Max Gradient Norm** | $0.3 - 1.0$ | Threshold clipping gradient vectors to prevent explosion. |

---

### Cheat Sheet 7: Full Fine-Tuning Memory Consumption (AdamW)
$$\\text{Static VRAM} = N_{\\text{params}} \\times [2\\,\\text{(Weights)} + 2\\,\\text{(Gradients)} + 12\\,\\text{(AdamW)}] = N_{\\text{params}} \\times 16\\,\\text{bytes}$$
- **7B Model:** $7 \\times 10^9 \\times 16 = 112\\,\\text{GB}$ static VRAM.
- **13B Model:** $13 \\times 10^9 \\times 16 = 208\\,\\text{GB}$ static VRAM.
- **70B Model:** $70 \\times 10^9 \\times 16 = 1,120\\,\\text{GB (1.12 TB)}$ static VRAM.

---

### Cheat Sheet 8: Parameter-Efficient Fine-Tuning (PEFT) Family
| Method | Target Location | Trainable % | Latency Penalty |
|:---|:---|:---|:---|
| **LoRA** | Attention & MLP Projections | $0.05\\% - 0.5\\%$ | **Zero (Can be fused into weights)** |
| **QLoRA** | 4-bit Quantized Projections | $0.05\\% - 0.5\\%$ | **Zero (Can be fused after dequant)** |
| **Bottleneck Adapters** | Injected MLP layers | $1.0\\% - 3.0\\%$ | $5\\% - 15\\%$ slower |
| **Prefix Tuning** | Virtual Key/Value states | $0.1\\% - 1.0\\%$ | Small (consumes KV cache) |
| **Prompt Tuning** | Input embedding layer | $0.01\\% - 0.1\\%$ | Small (consumes prompt context) |
| **$(IA)^3$** | Activation scaling vectors | $0.01\\% - 0.05\\%$ | **Zero (Can be folded into weights)** |

---

### Cheat Sheet 9: Low-Rank Adaptation (LoRA) Equations
- **Update Decomposition:** $\\Delta W = \\frac{\\alpha}{r} B \\cdot A$
- **Adapter Dimensions:** $A \\in \\mathbb{R}^{r \\times k}$, $B \\in \\mathbb{R}^{d \\times r}$
- **Initialization:** $A \\sim \\mathcal{N}(0, \\sigma^2), \\quad B = 0 \\implies \\Delta W = 0$ at step 0.
- **Parameter Count:** $N_{\\text{LoRA}} = r(d + k)$ vs. $N_{\\text{Full}} = d \\cdot k$
- **Fused Serving:** $W_{\\text{fused}} = W_0 + \\frac{\\alpha}{r} B A$

---

### Cheat Sheet 10: QLoRA Innovations
1. **NF4 (NormalFloat4):** Optimal empirical quantile quantization for normally distributed weights.
2. **Double Quantization:** Quantizes FP32 scale factors to FP8, saving $0.37\\,\\text{bits/param}$.
3. **Paged Optimizers:** Uses CUDA Unified Memory to page optimizer memory to host RAM during sequence spikes.

---

### Cheat Sheet 11: Bottleneck Adapter Equations (Houlsby / Pfeiffer)
$$z = \\sigma(W_{\\text{down}} x + b_{\\text{down}}), \\quad W_{\\text{down}} \\in \\mathbb{R}^{m \\times d}$$
$$h = x + W_{\\text{up}} z + b_{\\text{up}}, \\quad W_{\\text{up}} \\in \\mathbb{R}^{d \\times m}, \\quad m \\ll d$$

---

### Cheat Sheet 12: Evaluation Metrics
- **Exact Match (EM):** Binary string equality $\\mathbb{I}(\\hat{y} = y^*)$.
- **ROUGE-1 / ROUGE-2 / ROUGE-L:** Recall/F1 overlap of unigrams, bigrams, and Longest Common Subsequence.
- **BLEU:** Precision-oriented $n$-gram matching with brevity penalty.
- **Execution Accuracy (EX):** Percentage of code/SQL generations that execute and pass unit tests.

---

### Cheat Sheet 13: Preference Alignment Objectives (RLHF vs. DPO)
- **Bradley-Terry Preference:** $P(y_w \\succ y_l \\mid x) = \\sigma(r(x, y_w) - r(x, y_l))$
- **DPO Objective:**
  $$\\mathcal{L}_{\\text{DPO}} = -\\mathbb{E}_{(x, y_w, y_l)} \\left[ \\log \\sigma \\left( \\beta \\log \\frac{\\pi_\\theta(y_w \\mid x)}{\\pi_{\\text{ref}}(y_w \\mid x)} - \\beta \\log \\frac{\\pi_\\theta(y_l \\mid x)}{\\pi_{\\text{ref}}(y_l \\mid x)} \\right) \\right]$$

---

### Cheat Sheet 14: Hugging Face Ecosystem Matrix
- **`transformers`:** Model definitions, attention kernels, weight loading.
- **`datasets`:** Memory-mapped data streaming.
- **`peft`:** LoRA, QLoRA, adapter implementations.
- **`trl`:** `SFTTrainer`, `DPOTrainer`, sequence packing.
- **`accelerate`:** Multi-GPU, FSDP, DeepSpeed distributed orchestration.

---

### Cheat Sheet 15: Model Governance & Artifact Checklist
- [ ] Signed `manifest.json` with base model Git commit hash.
- [ ] SHA-256 cryptographic hashes for training dataset and adapter files.
- [ ] Documented hyperparameters: learning rate, rank ($r$), alpha ($\\alpha$), warmup ratio.
- [ ] Quantitative benchmark scores: Train/Val loss, Perplexity, and Task Accuracy.
- [ ] Model Card documenting intended use, limitations, and safety evaluations.
"""))

    # Part 31: Final Mastery Exam
    cells.append(("markdown", """# PART 31 — Final Mastery Exam

This examination consists of **30 comprehensive questions** spanning fine-tuning theory, mathematics, LoRA implementation, QLoRA, debugging, evaluation, and system design.

Complete the exam independently before reviewing the Answer Key in Section 31.2.

---

### Section 31.1: Examination Questions

#### Multiple Choice Questions (Questions 1 – 10)

**Q1:** Why is matrix $B$ in Low-Rank Adaptation (LoRA) strictly initialized to all zeros?
- A) To prevent numerical underflow during FP16 multiplication.
- B) To ensure the initial weight update $\\Delta W = B \\cdot A$ is identically zero, so training begins exactly at base model behavior.
- C) To bypass gradient computation on matrix $B$ during the first epoch.
- D) To allow the tokenizer to synchronize special tokens.

**Q2:** When fine-tuning an autoregressive decoder-only LLM, why must labels for user prompt tokens be replaced with `-100`?
- A) To prevent the GPU from running out of memory.
- B) Because PyTorch cross-entropy loss ignores positions with index `-100`, ensuring the model is trained exclusively to generate assistant responses.
- C) To instruct the model to automatically delete the user's prompt during inference.
- D) Because `-100` represents the EOS token in Hugging Face.

**Q3:** How does QLoRA achieve significant memory savings compared to standard LoRA?
- A) It deletes the multi-head self-attention layers.
- B) It stores the frozen base model weights in 4-bit NormalFloat (NF4) while maintaining 16-bit LoRA adapters.
- C) It trains only during the forward pass without backpropagation.
- D) It replaces the tokenizer with a character-level encoder.

**Q4:** A team changes LoRA rank from $r=8$ to $r=32$ while leaving $\\alpha=16$ constant. What happens to the effective adapter update magnitude?
- A) It increases by $4\\times$.
- B) It decreases by $4\\times$ because the scaling factor $\\frac{\\alpha}{r}$ drops from $2.0$ to $0.5$.
- C) It remains strictly unchanged.
- D) It causes an immediate division-by-zero error.

**Q5:** During batched autoregressive inference generation, which padding configuration is mandatory?
- A) Right padding.
- B) Left padding, so prompt tokens align at the end of the context adjacent to the first generated token.
- C) Center padding.
- D) No padding is mathematically possible.

**Q6:** How does Direct Preference Optimization (DPO) differ fundamentally from traditional RLHF?
- A) DPO requires three reward models instead of one.
- B) DPO eliminates the reward model and PPO reinforcement learning loop entirely, optimizing policy weights directly on preference pairs.
- C) DPO only works on encoder models like BERT.
- D) DPO does not require human preference data.

**Q7:** What is the primary operational advantage of LoRA over series Bottleneck Adapters during production deployment?
- A) LoRA requires more VRAM.
- B) LoRA adapters can be mathematically fused into the base weights ($W_{\\text{fused}} = W_0 + \\frac{\\alpha}{r}BA$), incurring zero serving latency overhead.
- C) Bottleneck adapters cannot be saved to disk.
- D) LoRA does not require a tokenizer.

**Q8:** What is the static memory required to store a 70B parameter model and its AdamW optimizer states in full FP16/FP32 precision?
- A) Exactly 140 GB.
- B) Approximately 1,120 GB (1.12 TB) based on the 16 bytes/parameter rule.
- C) Exactly 48 GB.
- D) Approximately 35 GB.

**Q9:** In modern instruction tuning, what is Sequence Packing?
- A) Compressing dataset text files with gzip.
- B) Concatenating multiple short instruction-response pairs into a single sequence up to max context length to eliminate zero-padding token waste.
- C) Quantizing model weights from 16-bit to 4-bit.
- D) Splitting a single image into multiple patches.

**Q10:** Which metric is most suitable for evaluating a model fine-tuned for deterministic SQL query generation?
- A) ROUGE-1 recall.
- B) Execution Accuracy (EX) against a test database combined with AST parsing.
- C) Perplexity alone.
- D) BLEU score with brevity penalty.

---

#### Short Conceptual Questions (Questions 11 – 15)

**Q11:** Explain the difference between Catastrophic Forgetting and Overfitting in LLM fine-tuning.

**Q12:** Define Perplexity and explain why a fine-tuned model with a lower perplexity can still generate poor real-world answers.

**Q13:** What is Teacher Forcing and why is it employed during Supervised Fine-Tuning?

**Q14:** Explain the function of Double Quantization in QLoRA and identify how many bits per parameter it typically saves.

**Q15:** In what architectural scenario should an enterprise combine both RAG and Fine-Tuning?

---

#### Code Analysis and Debugging Questions (Questions 16 – 20)

**Q16 (Masking Error):** Identify the bug in this loss masking function:
```python
def mask_labels(tokens, ast_id):
    labels = tokens.copy()
    for i in range(len(tokens)):
        if tokens[i] != ast_id:
            labels[i] = -100
    return labels
```

**Q17 (Causal Shift Bug):** Why does this custom causal LM loss function fail to train next-token prediction properly?
```python
loss = loss_fn(logits, labels)  # Where logits has shape (B, S, V) and labels has shape (B, S)
```

**Q18 (Zero Gradients):** A developer attaches LoRA adapters but observes `loss` remains completely constant across 5 epochs. Name the two most likely PyTorch tensor flags causing this.

**Q19 (EOS Omission):** What observable symptom occurs during deployment if target demonstrations omit the EOS token during training?

**Q20 (Quantized Fusion Crash):** Why does `model.merge_and_unload()` crash or output corrupted gibberish when executed directly on an un-dequantized 4-bit base model?

---

#### Architectural Scenario Questions (Questions 21 – 25)

**Q21 (Multi-Tenant LoRA Serving):** An enterprise SaaS provider needs to serve 200 customized domain models (one per corporate client) on a shared Kubernetes GPU cluster. Propose the deployment architecture to minimize GPU cost.

**Q22 (Medical Discharge Summarizer):** A hospital needs an LLM to transform messy doctor audio transcriptions into structured JSON discharge summaries. Propose the data curation, fine-tuning strategy, and safety guardrails.

**Q23 (High-Throughput Extraction):** An insurance firm processes 5,000 documents per minute to extract policyholder IDs. Frontier API costs are \$50,000/month. Design an on-premises fine-tuned alternative.

**Q24 (Zero-Downtime Adapter Rollout):** Outline an automated Canary Deployment strategy for updating a production LoRA adapter from `v1.2` to `v2.0` on a live vLLM cluster.

**Q25 (Legal Contract Q&A with Evolving Statutes):** A legal research tool must answer questions on corporate contracts while incorporating new regulatory laws passed weekly. Should this system use RAG, Fine-Tuning, or Hybrid? Justify your decision.

---

#### Numerical Calculation Questions (Questions 26 – 30)

**Q26 (LoRA Parameter Calculation):** Calculate the total trainable parameter count for LoRA adapters applied to $W_Q$ and $W_V$ projections across $L=32$ layers with $d_{\\text{model}}=4096$ and rank $r=8$.

**Q27 (AdamW Memory Calculation):** Calculate the exact static memory in Gigabytes (GB) required to train a 13-Billion parameter model using AdamW in full 16-bit mixed precision.

**Q28 (QLoRA Memory Sizing):** Calculate the weight memory in Gigabytes (GB) for a 70B model stored in 4-bit NormalFloat precision (assume $0.5\\,\\text{bytes/param}$).

**Q29 (Perplexity Calculation):** A fine-tuned language model achieves an average cross-entropy loss of $\\mathcal{L} = 1.79175$ on the test set. Calculate its exact Perplexity.

**Q30 (Effective Batch Size):** A training run uses per-device micro-batch size $B_{\\text{micro}}=2$, gradient accumulation steps $K=8$, and runs distributed across $N=8$ GPUs. Calculate the effective batch size $B_{\\text{eff}}$.
"""))

    # Section 31.2: Answer Key & Explanations
    cells.append(("markdown", """### Section 31.2: Comprehensive Answer Key & In-Depth Technical Explanations

#### Multiple Choice Answers (Questions 1 – 10)

- **Q1: Correct Answer: B**
  - *Explanation:* Since $\\Delta W = \\frac{\\alpha}{r} B \\cdot A$, initializing $B = 0$ guarantees that $\\Delta W = 0$ at step 0. The model starts with the exact behavior of the pretrained base model, preventing catastrophic disruption to learned representations on the first forward pass.
  - *Distractor Analysis:* A is incorrect because underflow is governed by exponent bits; C is incorrect because $B$ receives gradients immediately on step 1; D is unrelated to tokenization.

- **Q2: Correct Answer: B**
  - *Explanation:* PyTorch's `nn.CrossEntropyLoss(ignore_index=-100)` ignores all targets set to `-100`. Setting prompt tokens to `-100` ensures gradients are computed strictly on assistant response tokens.
  - *Distractor Analysis:* A is incorrect because masking tokens does not reduce activation memory; C is false; D is incorrect because `-100` is an internal PyTorch loss constant, not a vocabulary token ID.

- **Q3: Correct Answer: B**
  - *Explanation:* QLoRA freezes the base model in a specialized 4-bit NormalFloat (NF4) representation, slashing base weight memory by $4\\times$ compared to FP16, while attaching 16-bit BF16 trainable LoRA adapter matrices.
  - *Distractor Analysis:* A is false because attention layers are preserved; C is absurd as backpropagation is required for adapters; D is false.

- **Q4: Correct Answer: B**
  - *Explanation:* The scaling factor is $\\gamma = \\frac{\\alpha}{r}$. For $r=8, \\alpha=16$, $\\gamma = \\frac{16}{8} = 2.0$. For $r=32, \\alpha=16$, $\\gamma = \\frac{16}{32} = 0.5$. The update magnitude decreases by $\\frac{2.0}{0.5} = 4\\times$.

- **Q5: Correct Answer: B**
  - *Explanation:* In decoder-only causal language models, generation appends tokens to the right of the sequence. Left padding ensures all prompt tokens align at the end of the input context immediately preceding the first generated position.

- **Q6: Correct Answer: B**
  - *Explanation:* DPO reparameterizes the reward function analytically using the log-ratio of policy and reference model probabilities, deriving the loss function directly from preference pairs without training a separate reward model or tuning PPO actor-critic loops.

- **Q7: Correct Answer: B**
  - *Explanation:* LoRA adapters can be fused directly into the base weights ($W_{\\text{fused}} = W_0 + \\frac{\\alpha}{r}BA$) prior to deployment. Serving executes as a single standard GEMM projection with zero latency penalty.

- **Q8: Correct Answer: B**
  - *Explanation:* By the 16 bytes/parameter rule (2 bytes weight + 2 bytes grad + 12 bytes AdamW states), a 70B model requires $70 \\times 10^9 \\times 16 = 1,120\\,\\text{GB}$ ($\sim 1.12\\,\\text{TB}$) of static VRAM.

- **Q9: Correct Answer: B**
  - *Explanation:* Sequence packing concatenates multiple short prompt-response records into a single sequence up to the maximum context length (e.g., 4096 tokens), separated by EOS tokens, eliminating padding token waste and accelerating training by up to $5\\times$.

- **Q10: Correct Answer: B**
  - *Explanation:* SQL is a formal executable language. Execution accuracy (EX) runs the query on a test database to verify returned table correctness, while AST parsing verifies syntax. Text overlap metrics like BLEU penalize semantically identical queries that use different aliases.

---

#### Short Conceptual Answers (Questions 11 – 15)

- **Q11 (Catastrophic Forgetting vs. Overfitting):**
  - *Catastrophic Forgetting:* The model loses general capabilities (e.g., commonsense reasoning or grammar) learned during pretraining because new updates overwrite older weight configurations.
  - *Overfitting:* The model memorizes the training examples, performing exceptionally well on training data but failing to generalize to new, unseen examples within the *same* specialized domain.

- **Q12 (Perplexity Limitations):**
  - *Definition:* $\\text{PPL} = \\exp(\\mathcal{L}_{\\text{CE}})$, measuring next-token prediction uncertainty.
  - *Limitation:* Lower perplexity does not guarantee response quality. A model can achieve low perplexity by generating repetitive loops (e.g., repeating "the the the") or memorizing stylistic mannerisms while outputting hallucinated facts.

- **Q13 (Teacher Forcing):**
  - *Explanation:* During training, the model receives the ground-truth sequence as input and predicts all next tokens in parallel using causal masking. At step $t+1$, the model receives true token $y_t$ rather than its own prediction $\\hat{y}_t$, preventing error accumulation and accelerating convergence.

- **Q14 (Double Quantization in QLoRA):**
  - *Explanation:* In 4-bit quantization, every block of 64 parameters requires a 32-bit floating-point scale factor. Double Quantization quantizes these FP32 scales into 8-bit integers with a second-level 32-bit scale, saving $0.37$ bits per parameter ($\sim 3\\,\\text{GB}$ on a 65B model).

- **Q15 (Hybrid RAG + Fine-Tuning):**
  - *Scenario:* When a task demands both specialized form and volatile content. For example, fine-tuning an 8B model to output medical prescriptions in strict HL7 FHIR JSON, while using RAG to inject the patient's latest real-time lab results.

---

#### Code Analysis and Debugging Answers (Questions 16 – 20)

- **Q16 (Masking Error Fix):**
  - *Bug:* The function checks `if tokens[i] != ast_id: labels[i] = -100`. This masks every token that is not the assistant delimiter itself, meaning all assistant response tokens are masked out!
  - *Correction:* Implement a state machine boolean `in_assistant_turn` that toggles `True` after `ast_id` and toggles `False` after `eos_id`.

- **Q17 (Causal Shift Bug Fix):**
  - *Bug:* The loss function evaluates logits against unshifted labels, forcing the model to predict token $t$ from token $t$ rather than predicting next-token $t+1$.
  - *Correction:*
    ```python
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss = loss_fn(shift_logits.view(-1, vocab_size), shift_labels.view(-1))
    ```

- **Q18 (Zero Gradients Flags):**
  - *Root Cause:* Either base and adapter layers have `requires_grad = False`, or the model is executed inside `with torch.no_grad():`.

- **Q19 (EOS Omission Symptom):**
  - *Symptom:* The model never terminates generation at inference time, producing repetitive babble or repeating words until hitting the `max_new_tokens` ceiling.

- **Q20 (Quantized Fusion Crash):**
  - *Root Cause:* LoRA adapter products $\\frac{\\alpha}{r}BA$ are floating-point matrices. Adding them directly to 4-bit quantized integer weights causes severe numerical corruption or tensor type errors. The base model must be dequantized to FP16/BF16 first before calling `merge_and_unload()`.

---

#### Architecture Scenario Answers (Questions 21 – 25)

- **Q21 (Multi-Tenant LoRA Serving Architecture):**
  - *Architecture:* Deploy vLLM or Triton Inference Server with dynamic LoRA routing enabled. Load a single base model (e.g., LLaMA-3 8B) into GPU VRAM. Store the 200 client LoRA adapter folders on fast SSD / S3. When client $K$ sends an API request, the server applies adapter $K$ dynamically in the execution micro-batch, serving 200 customized models on 1–2 GPUs.

- **Q22 (Medical Discharge Summarizer Architecture):**
  - *Data Pipeline:* Anonymize audio transcripts using Microsoft Presidio (HIPAA compliance); curate 2,000 gold-standard JSON summaries verified by physicians.
  - *Fine-Tuning Strategy:* QLoRA on an 8B model targeting all linear layers ($r=16, \\alpha=32$), using response-only loss masking.
  - *Guardrails:* Schema validation gate rejecting outputs that fail JSON schema checks.

- **Q23 (High-Throughput Extraction Architecture):**
  - *Architecture:* Fine-tune a compact 1B–3B model (e.g., LLaMA-3.2 1B or Qwen-2.5 1.5B) on 5,000 verified document-extraction pairs. Deploy via TensorRT-LLM on a single on-premises GPU server. This handles 5,000 docs/min with $< 20\\,\\text{ms}$ latency at a fraction of cloud API costs.

- **Q24 (Canary Adapter Deployment):**
  - *Strategy:* Deploy `v2.0` adapter alongside `v1.2` on the vLLM serving cluster. Route $5\\%$ of traffic to `v2.0` via Envoy API Gateway. Monitor schema parsing error rate, latency, and user thumbs-down signals. If error rates remain $< 0.01\\%$ for 1 hour, ramp traffic: $5\\% \\to 25\\% \\to 50\\% \\to 100\\%$. If errors spike, route $100\\%$ back to `v1.2` instantly.

- **Q25 (Legal Contract Q&A Architecture):**
  - *Strategy:* **Hybrid Architecture**. Fine-tune the model on corporate contract language and legal reasoning conventions (SFT/LoRA). Use **RAG** to index and retrieve newly passed statutes and regulations weekly. This guarantees adherence to legal phrasing while grounding answers in up-to-date legal statutes.

---

#### Numerical Calculation Answers (Questions 26 – 30)

- **Q26 (LoRA Parameter Calculation):**
  - *Formula per projection:* $(d_{\\text{in}} \\times r) + (r \\times d_{\\text{out}}) = (4096 \\times 8) + (8 \\times 4096) = 32,768 + 32,768 = 65,536$ parameters.
  - *Projections:* $W_Q$ and $W_V$ (2 projections per layer).
  - *Per layer:* $2 \\times 65,536 = 131,072$ parameters.
  - *Total across 32 layers:* $32 \\times 131,072 = \\mathbf{4,194,304 \\text{ parameters}}$ ($\\sim 4.19\\,\\text{M}$).

- **Q27 (AdamW Memory Calculation):**
  - *Formula:* $N \\times 16\\,\\text{bytes}$.
  - *Calculation:*
    $$\\text{Memory} = 13 \\times 10^9 \\times 16\\,\\text{bytes} = 208,000,000,000\\,\\text{bytes}$$
    $$\\text{In GiB} = \\frac{208 \\times 10^9}{1024^3} = \\frac{208 \\times 10^9}{1,073,741,824} \\approx \\mathbf{193.71\\,\\text{GiB}} \\quad (\\text{or } 208\\,\\text{GB})$$

- **Q28 (QLoRA Memory Sizing):**
  - *Calculation:*
    $$\\text{Memory} = 70 \\times 10^9 \\times 0.5\\,\\text{bytes} = 35,000,000,000\\,\\text{bytes}$$
    $$\\text{In GiB} = \\frac{35 \\times 10^9}{1024^3} \\approx \\mathbf{32.60\\,\\text{GiB}} \\quad (\\text{or } 35\\,\\text{GB})$$
  - *Operational Insight:* A 70B model fits comfortably on a single 48 GB GPU (e.g., RTX 6000 Ada or A100 80GB) in 4-bit precision!

- **Q29 (Perplexity Calculation):**
  - *Formula:* $\\text{PPL} = \\exp(\\mathcal{L})$.
  - *Calculation:* $\\text{PPL} = \\exp(1.79175) = \\mathbf{6.00}$.

- **Q30 (Effective Batch Size):**
  - *Formula:* $B_{\\text{eff}} = B_{\\text{micro}} \\times K \\times N$.
  - *Calculation:* $B_{\\text{eff}} = 2 \\times 8 \\times 8 = \\mathbf{128}$.

---

### Section 31.3: Self-Assessment Grading Rubric

| Score Range | Proficiency Tier | Architectural Readiness Assessment | Actionable Recommendation |
|:---|:---|:---|:---|
| **26 – 30 Correct** | **Senior Generative AI Architect** | Demonstrates complete mastery across mathematical foundations, LoRA/QLoRA mechanics, loss masking, memory budgeting, and serving. | Ready to lead enterprise fine-tuning initiatives, design multi-tenant serving infrastructure, and guide AI investments. |
| **20 – 25 Correct** | **Proficient GenAI Engineer** | Solid applied foundation; minor gaps in low-level memory mechanics (AdamW states, DQ) or multi-turn masking edge cases. | Review Section 4 (Math Foundations), Section 11 (LoRA Math), and Section 26 (Debugging Post-Mortems). |
| **14 – 19 Correct** | **Developing Practitioner** | Understands prompting and basic fine-tuning, but struggles with PEFT mathematical allocations and causal LM loss mechanics. | Re-implement the NumPy LoRA layer (Part 11) and work through Part 24 (Capstone Project) step-by-step. |
| **0 – 13 Correct** | **Foundational Student** | Requires review of deep learning fundamentals, causal language modeling, and tokenization principles. | Review Day 79 & 80 Transformer and RAG foundations before re-attempting Day 81 exercises. |
"""))

    # Part 32: Day 82 Preview
    cells.append(("markdown", """# PART 32 — Looking Ahead to Week 12, Day 82

Congratulations on mastering **LLM Fine-Tuning and Parameter-Efficient Training**!

In Day 81, we bridged the gap between frozen foundational models and customized enterprise intelligence:
- We dissected when to use Prompting, RAG, Fine-Tuning, or Hybrid architectures across real-world business scenarios.
- We derived the exact mathematical formulations of masked cross-entropy, teacher forcing, and the $16\\times$ static memory footprint of AdamW.
- We proved the parameter reduction of Low-Rank Adaptation (LoRA) and implemented a zero-initialized LoRA layer from first principles.
- We analyzed QLoRA's 4-bit NormalFloat (NF4), double quantization, and paged optimizers that enable fine-tuning 70B models on commodity hardware.
- We constructed a complete 21-step educational capstone project, verified bit-exact adapter reload fidelity, and examined 30 realistic debugging post-mortems.

---

### Preview: Week 12, Day 82 — Advanced LLM Application Engineering
#### Structured Outputs, Function Calling, Tool Use, API Integration, Multimodal AI, and Building Autonomous Agents

In **Day 82**, we take the customized models we know how to fine-tune and connect them to external tools, software APIs, and autonomous reasoning loops:

```
+----------------------------------------------------------------------------------------------------+
|                                    DAY 82 ARCHITECTURAL HORIZON                                    |
|                                                                                                    |
|  [Deterministic Structured Outputs] ---> JSON Schema Constrained Decoding, BNF Grammars, Outlines  |
|                 │                                                                                  |
|  [Function Calling & Tool Use]      ---> Tool Definitions, Argument Generation, Dispatch & Return   |
|                 │                                                                                  |
|  [Autonomous Agent Architectures]   ---> ReAct Framework, Plan-and-Solve, Memory & State Machines  |
|                 │                                                                                  |
|  [Multimodal Language Systems]      ---> Vision-Language Models (VLMs), Image Grounding & Audio    |
|                 │                                                                                  |
|  [Production Agent Observability]   ---> Tracing, Token Cost Economics, Hallucination Guardrails   |
+----------------------------------------------------------------------------------------------------+
```

#### Key Architectural Topics for Day 82:
1. **Constrained Decoding & Structured Outputs:** How formal BNF grammars and finite state machines (FSMs) force LLMs to emit $100\\%$ syntactically valid JSON/Pydantic schemas at the token generation level.
2. **Function Calling & Tool Dispatch:** Defining OpenAPI/JSON schema tools, parsing model-generated function calls, executing backend APIs safely, and returning results into conversational context.
3. **Autonomous Agent Architectures:** Implementing the ReAct (Reasoning + Acting) loop, Plan-and-Execute patterns, multi-agent collaboration, and persistent conversational memory.
4. **Multimodal AI Integration:** Architecting Vision-Language Models (VLMs), visual question answering, and document image parsing.
5. **Production Agent Guardrails:** Implementing semantic input firewalls, hallucination detectors, tool timeout breakers, and token-cost monitors.

---

### Bridging Preparation: Connect Day 81 to Day 82
Notice how today's fine-tuning expertise directly empowers Day 82's application engineering:
- The **JSON schema fine-tuning** we explored in Part 1 and Part 5 makes models natively proficient at function calling argument generation.
- The **Chat templates and role markers** mastered in Part 7 and Part 18 form the exact structure used to inject tool definitions (`role: tool`) into agent conversations.
- The **LoRA parameter-efficient adaptation** enables hosting specialized function-calling adapters on lightweight models for sub-10ms agent decision cycles.

*Keep your notebook open, review the cheat sheets, and prepare to build enterprise-grade autonomous AI agents in Day 82!*
"""))

    return cells
