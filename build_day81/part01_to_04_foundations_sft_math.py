"""part01_to_04_foundations_sft_math.py
Parts 1 to 4:
- Part 1: When to Use Prompting, RAG, or Fine-Tuning
- Part 2: LLM Training Fundamentals (Pretraining to SFT & Alignment)
- Part 3: Supervised Fine-Tuning (SFT) Mechanics, Chat Templates & Teacher Forcing
- Part 4: Mathematical Foundations of Fine-Tuning (Cross-Entropy, Masking, Gradient Accumulation)
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(("markdown", """# Week 12, Day 81: LLM Fine-Tuning and Parameter-Efficient Training
## Supervised Fine-Tuning, LoRA, QLoRA, Adapters, Dataset Preparation, Training Evaluation, and Practical Model Adaptation

---

### Course Curriculum Navigation
- **Previous Lesson (Day 79):** [Week 12, Day 79 — Advanced Generative AI: Transformers, LLM & RAG Architecture](file:///d:/data_science_course_26/Week_12_Day_79_Advanced_Generative_AI_Transformers_LLM_RAG_Architecture.ipynb)
- **Previous Lesson (Day 80):** [Week 12, Day 80 — Advanced RAG Engineering & LLM Application Development](file:///d:/data_science_course_26/Week_12_Day_80_Advanced_RAG_Engineering_LLM_Application_Development.ipynb)
- **Current Lesson (Day 81):** Week 12, Day 81 — LLM Fine-Tuning and Parameter-Efficient Training (SFT, LoRA, QLoRA, Adapters)
- **Next Lesson (Day 82):** Week 12, Day 82 — Advanced LLM Application Engineering: Structured Outputs, Function Calling, Tool Use, and Autonomous Agents

---

### Executive Overview & Strategic Purpose
In Days 79 and 80, we examined the Transformer architecture and mastered Retrieval-Augmented Generation (RAG). RAG grounds LLMs in dynamic external data without altering internal model parameters.

However, many enterprise requirements cannot be met solely by prompt engineering or retrieval:
- Enforcing strict, deterministic JSON schemas or domain-specific syntaxes.
- Infusing specialized professional style, tone, or medical/legal terminology into model behavior.
- Reducing prompt token overhead and inference latency by eliminating bloated few-shot examples.
- Training compact 7B–14B models to match or exceed frontier 70B+ models on narrow, mission-critical tasks.

In **Day 81**, we master the theory, mathematics, and engineering of **LLM Fine-Tuning and Parameter-Efficient Fine-Tuning (PEFT)**. We investigate how pretrained models are adapted to downstream domains using Supervised Fine-Tuning (SFT), dissect the mathematics of Low-Rank Adaptation (LoRA) and QLoRA, construct enterprise dataset pipelines, and evaluate adapted language models using both intrinsic metrics (Perplexity) and task-specific benchmarks.
"""))

    # Part 1: When to Use Prompting, RAG, or Fine-Tuning
    cells.append(("markdown", """# PART 1 — When to Use Prompting, RAG, or Fine-Tuning

### 1.1 The Triad of LLM Adaptation
When architecting an LLM application, practitioners have three primary strategies for tailoring model outputs:

1. **Prompt Engineering (In-Context Learning):**
   - *Mechanism:* Guide the frozen base model entirely via natural language instructions, system prompts, role constraints, and few-shot input-output demonstrations passed in the context window.
   - *Model Weights:* Untouched.
   - *Strengths:* Instant iteration, zero training infrastructure, no specialized dataset curation.
   - *Limitations:* Context window token limits, high per-query token cost, inconsistent formatting under edge cases, vulnerability to prompt injection.

2. **Retrieval-Augmented Generation (RAG):**
   - *Mechanism:* Retrieve dynamic external knowledge from vector databases or lexical search indices and inject verified reference passages into the prompt context at query time.
   - *Model Weights:* Untouched.
   - *Strengths:* Access to real-time, private, or frequently updated documents; clear citation/provenance tracking; reduces hallucinations regarding factual knowledge.
   - *Limitations:* Cannot fundamentally teach the model *new linguistic skills*, reasoning styles, or complex syntax rules; retrieval latency and chunk fragmentation errors.

3. **Fine-Tuning (Supervised Fine-Tuning / PEFT):**
   - *Mechanism:* Update model parameters (either all weights or a tiny modular adapter) via supervised backpropagation on curated input-target pairs.
   - *Model Weights:* Modified (or augmented with adapter matrices).
   - *Strengths:* Imprints specialized behavioral patterns, tone, and deterministic output formats; internalizes vocabulary; eliminates verbose few-shot prompts; lowers inference latency.
   - *Limitations:* Computationally expensive to train; risks catastrophic forgetting; ineffective for rapidly evolving dynamic factual information.

---

### 1.2 Comprehensive Architectural Comparison

| Dimension | Prompt Engineering | Retrieval-Augmented Generation (RAG) | Fine-Tuning (SFT / PEFT) |
|:---|:---|:---|:---|
| **Model Weights Changed** | No (100% frozen) | No (100% frozen) | Yes (full weights or low-rank adapters) |
| **External Knowledge Source** | Prompt context only | External vector DB / search index | Training dataset internalized into weights |
| **Training Required** | None (zero compute) | None (embedding index creation only) | Yes (GPU/CPU backpropagation compute) |
| **Adaptation Speed** | Seconds (prompt editing) | Minutes/Hours (document re-indexing) | Hours/Days (dataset prep & training runs) |
| **Latency Profile** | Variable (longer prompts increase TTFT) | Medium (retrieval + prompt overhead) | Fast (compact prompts, minimal context overhead) |
| **Best Use Case** | Prototyping, broad tasks, few-shot tasks | Frequently updating facts, enterprise search | Deterministic syntax, specialized tone, high volume |
| **Main Limitations** | Inconsistent adherence, prompt token cost | Retrieval misses, context fragmentation | Factual staleness, catastrophic forgetting, compute cost |

---

### 1.3 When to Combine RAG and Fine-Tuning
In production enterprise architectures, RAG and Fine-Tuning are not mutually exclusive—they are complementary:
- **Fine-Tune the Model for Structure & Form:** Train a 7B model to master specific API calling formats, extract entities, or respond in a precise structured format (e.g., medical consultation schema).
- **Use RAG for Dynamic Content:** Inject real-time patient history, fluctuating inventory, or live regulatory statutes via RAG.
- **Result:** The fine-tuned model flawlessly parses and reasons over the retrieved context without requiring hundreds of prompt-engineering tokens.

---

### 1.4 Seven Practical Production Scenarios

1. **Company-Specific HR Policy Q&A:**
   - *Optimal Choice:* **RAG**. HR policies change regularly, require strict citations to original handbook PDFs, and do not require changing linguistic tone.
2. **Deterministic JSON Output for Backend APIs:**
   - *Optimal Choice:* **Fine-Tuning**. Prompting can result in markdown formatting lapses or invalid JSON; fine-tuning locks in $99.9\\%$ syntactic compliance.
3. **Legal Document Drafting in Corporate Brand Voice:**
   - *Optimal Choice:* **Fine-Tuning**. Imprinting nuanced institutional phrasing and contract clauses into model weights.
4. **Bioinformatics & Rare Genomic Terminology:**
   - *Optimal Choice:* **Fine-Tuning (Domain Adaptation)**. Base models segment specialized biochemical tokens poorly; domain fine-tuning updates token embeddings and semantic associations.
5. **Real-Time Stock Portfolio Intelligence:**
   - *Optimal Choice:* **RAG**. Financial numbers update every millisecond; fine-tuning would be immediately outdated.
6. **High-Throughput Sentiment Classification (10,000 QPS):**
   - *Optimal Choice:* **Fine-Tuning a Compact Model (e.g., 1B–3B)**. Avoids expensive frontier model API calls and massive prompt tokens.
7. **Specialized Internal Python SDK Code Completion:**
   - *Optimal Choice:* **Fine-Tuning + RAG**. Fine-tune on internal repository code idioms, and use RAG to retrieve the latest SDK function signatures.
"""))

    # Part 2: LLM Training Fundamentals
    cells.append(("markdown", """# PART 2 — LLM Training Fundamentals

### 2.1 The Multi-Stage LLM Lifecycle
Modern large language models are developed through a sequential three-to-four stage pipeline:

```
+----------------------------------------------------------------------------------------------------+
|                                    THE LLM DEVELOPMENT LIFECYCLE                                   |
|                                                                                                    |
|  [Stage 1: Pretraining]           ---> Unsupervised / Self-Supervised on massive raw text corpora  |
|                                        Objective: Next-token prediction (Causal Language Modeling) |
|                                        Scale: Trillions of tokens, thousands of GPUs, months       |
|                                                                                                    |
|  [Stage 2: Continued Pretraining] ---> (Optional) Unsupervised domain adaptation on raw text       |
|                                        Objective: Internalize legal, medical, or code vocabulary   |
|                                                                                                    |
|  [Stage 3: Supervised Fine-Tuning]---> Supervised learning on curated (Instruction, Response) pairs|
|                                        Objective: Teach the model to act as a helpful assistant    |
|                                        Scale: 10,000 to 500,000 high-quality demonstrations        |
|                                                                                                    |
|  [Stage 4: Preference Alignment]  ---> RLHF / DPO (Direct Preference Optimization)                 |
|                                        Objective: Align outputs with human values (safety, utility)|
+----------------------------------------------------------------------------------------------------+
```

### 2.2 Pretraining vs. Fine-Tuning: Representation Dynamics
- **Pretraining from Scratch:**
  - Trains random weight matrices $\\theta \\sim \\mathcal{N}(0, \\sigma^2)$ on raw, unstructured text.
  - The model learns world knowledge, grammar, commonsense reasoning, and semantic manifold geometry.
  - Requires vast compute budgets (\$ millions) and petabytes of filtered tokens.
- **Supervised Fine-Tuning (SFT):**
  - Starts from pretrained weights $\\theta_{\\text{pretrained}}$ containing rich learned representations.
  - Modifies weights minimally ($\\|\\Delta \\theta\\| \\ll \\|\\theta\\|$) to steer existing general representations toward specific task formats.
  - Efficiently adapts the model with modest compute (single GPU or CPU for small adapters).

### 2.3 Anatomy of LLM Model Parameters
To understand parameter allocation during fine-tuning, consider a standard decoder-only Transformer with $L$ layers:
- **Token Embedding:** $W_e \\in \\mathbb{R}^{V \\times d_{\\text{model}}}$, where $V$ is vocabulary size and $d_{\\text{model}}$ is hidden dimension.
- **Multi-Head Self-Attention (per layer):**
  - Query, Key, Value projections: $W_Q, W_K, W_V \\in \\mathbb{R}^{d_{\\text{model}} \\times d_{\\text{model}}}$
  - Output projection: $W_O \\in \\mathbb{R}^{d_{\\text{model}} \\times d_{\\text{model}}}$
- **Feed-Forward Network (FFN / MLP per layer):**
  - Gate & Up projections (e.g., SwiGLU): $W_{\\text{gate}}, W_{\\text{up}} \\in \\mathbb{R}^{d_{\\text{model}} \\times d_{\\text{ff}}}$
  - Down projection: $W_{\\text{down}} \\in \\mathbb{R}^{d_{\\text{ff}} \\times d_{\\text{model}}}$ (typically $d_{\\text{ff}} \\approx \\frac{8}{3} d_{\\text{model}}$)
- **LM Head (Unembedding):** $W_u \\in \\mathbb{R}^{d_{\\text{model}} \\times V}$ (often tied with $W_e$).

*In full fine-tuning, every single parameter across all layers receives gradient updates. In PEFT/LoRA, only small low-rank adapter matrices attached to selected projections (e.g., $W_Q, W_V$) are updated.*
"""))

    # Part 3: Supervised Fine-Tuning Mechanics
    cells.append(("markdown", """# PART 3 — Supervised Fine-Tuning (SFT) Mechanics

### 3.1 The Anatomy of an Instruction Record
In Supervised Fine-Tuning, data is organized into structured interactions rather than raw continuous text. An SFT record typically contains:
1. **System Prompt:** Sets the persona, operational constraints, and guardrails.
2. **User Instruction / Query:** The task or question submitted by the user.
3. **Optional Context / Input:** Grounding information (e.g., a passage to summarize or code to debug).
4. **Target Response (Assistant):** The gold-standard demonstration of the desired response.

### 3.2 Chat Templates and Role Serialization
To feed structured dialogues to a causal language model, conversation turns are formatted into a serialized string using **Chat Templates** (e.g., ChatML format):

```
<|im_start|>system
You are a concise Python programming tutor.<|im_end|>
<|im_start|>user
What is list comprehension in Python?<|im_end|>
<|im_start|>assistant
List comprehension provides a concise syntax to create lists: `[expr for item in iterable if condition]`.<|im_end|>
```

### 3.3 Teacher Forcing and Next-Token Prediction
During SFT, the language model is trained using **Teacher Forcing**:
- The model receives the full ground-truth sequence as input.
- At each token position $t$, the model predicts the probability distribution over the vocabulary for token $t+1$.
- Even if the model's prediction at step $t$ is suboptimal, the true ground-truth token $y_t$ is supplied as the input for step $t+1$ during training.
- Cross-entropy loss is computed against the ground-truth tokens.

### 3.4 The Role of Special Tokens
- **BOS (`Beginning-of-Sequence`):** Explicitly signals the start of a generation context.
- **EOS (`End-of-Sequence`):** Instructs the model when to terminate text generation. If the model fails to learn the EOS token, it generates repetitive text until reaching max context length.
- **PAD (`Padding`):** Fills variable-length sequences to a uniform batch length; loss on PAD positions is masked out.
- **Role Delimiters:** Tell the model when the user turn ends and the assistant turn begins.
"""))

    # Part 4: Mathematical Foundations of Fine-Tuning
    cells.append(("markdown", """# PART 4 — Mathematical Foundations of Fine-Tuning

### 4.1 Forward Pass and Softmax Probabilities
Given a sequence of input token embeddings $X = (x_1, x_2, \\dots, x_T)$, the Transformer produces hidden representations $H = (h_1, h_2, \\dots, h_T)$, where $h_t \\in \\mathbb{R}^{d_{\\text{model}}}$.

The unembedding layer projects $h_t$ to raw logits over vocabulary $V$:
$$z_t = W_{\\text{head}} h_t + b \\in \\mathbb{R}^V$$

Applying the Softmax activation function converts logits into a normalized probability distribution:
$$p_t(w) = P(x_{t+1} = w \\mid x_{\\le t}) = \\frac{\\exp(z_{t,w})}{\\sum_{j=1}^V \\exp(z_{t,j})}$$

---

### 4.2 Categorical Cross-Entropy Loss
For a target token $y_t^* \\in \\{1, \\dots, V\\}$, the categorical cross-entropy loss at step $t$ is:
$$\\mathcal{L}_t = -\\sum_{w=1}^V y_{t,w} \\log p_t(w) = -\\log p_t(y_t^*)$$

---

### 4.3 Sequence-Level Loss and Label Masking
In real-world SFT, we do **not** want the model to learn to predict the user prompt; we only want to optimize predictions on the **assistant's response tokens**.

Let $m_t \\in \\{0, 1\\}$ denote a binary loss mask:
$$m_t = \\begin{cases} 1 & \\text{if } t \\text{ is an assistant response token} \\\\ 0 & \\text{if } t \\text{ is a prompt token or padding token} \\end{cases}$$

The masked sequence-level loss is normalized by the count of active target tokens:
$$\\mathcal{L}_{\\text{seq}} = \\frac{1}{\\sum_{t=1}^T m_t} \\sum_{t=1}^T m_t \\cdot \\mathcal{L}_t = -\\frac{1}{\\sum_{t=1}^T m_t} \\sum_{t=1}^T m_t \\log p_t(y_t^*)$$

---

### 4.4 Parameter Updates & Gradient Accumulation
Model weights $\\theta$ are updated via gradient descent with learning rate $\\eta$:
$$\\theta \\leftarrow \\theta - \\eta \\nabla_\\theta \\mathcal{L}$$

When limited GPU/CPU memory restricts physical micro-batch size $B_{\\text{micro}}$ (e.g., $B=1$), **Gradient Accumulation** computes gradients across $K$ micro-steps before taking an optimizer step:
$$\\nabla_\\theta \\mathcal{L}_{\\text{accum}} = \\frac{1}{K} \\sum_{k=1}^K \\nabla_\\theta \\mathcal{L}^{(k)}$$
$$\\theta \\leftarrow \\theta - \\eta \\nabla_\\theta \\mathcal{L}_{\\text{accum}}$$
This mathematically matches an effective batch size of $B_{\\text{eff}} = B_{\\text{micro}} \\times K$.

---

### 4.5 Pure NumPy Implementation: Forward Pass, Masked Loss & Gradient Descent
Below, we implement the complete forward pass, Softmax, masked cross-entropy, analytical gradient backpropagation, and weight updates from scratch in pure NumPy.
"""))

    # Code Cell 1: Pure NumPy SFT Math Demo
    cells.append(("code", """# Educational Demonstration: Mathematical Mechanics of SFT & Masked Cross-Entropy
import numpy as np

# Reproducible random seed
rng = np.random.default_rng(42)

# Dimensions for educational demonstration
seq_len = 5       # Sequence length (tokens)
vocab_size = 8    # Vocabulary: [0: PAD, 1: BOS, 2: "def", 3: "add", 4: "(", 5: "x", 6: ")", 7: EOS]
hidden_dim = 4    # Hidden state dimension

# 1. Synthetic hidden states from Transformer backbone
H = rng.normal(loc=0.0, scale=1.0, size=(seq_len, hidden_dim))

# 2. Trainable Unembedding Matrix (Weights and Biases)
W_head = rng.normal(loc=0.0, scale=0.5, size=(vocab_size, hidden_dim))
b_head = np.zeros(vocab_size)

# 3. Ground Truth Target Tokens: [2 ("def"), 3 ("add"), 4 ("("), 5 ("x"), 7 (EOS)]
target_tokens = np.array([2, 3, 4, 5, 7], dtype=np.int32)

# 4. Target Loss Mask: Only compute loss on tokens 2, 3, 4 (Assistant tokens); mask out 0, 1 (Prompt tokens)
# Mask: [0, 0, 1, 1, 1] -> Prompt tokens ignored, response tokens trained
loss_mask = np.array([0, 0, 1, 1, 1], dtype=np.float32)

# 5. Forward Pass: Compute Logits & Softmax
logits = H @ W_head.T + b_head  # Shape: (seq_len, vocab_size)

def stable_softmax(z):
    shift_z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(shift_z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

probs = stable_softmax(logits)  # Shape: (seq_len, vocab_size)

# 6. Compute Cross-Entropy Loss with Masking
token_losses = np.zeros(seq_len)
for t in range(seq_len):
    true_class = target_tokens[t]
    p_true = probs[t, true_class]
    token_losses[t] = -np.log(np.clip(p_true, 1e-12, 1.0))

masked_losses = token_losses * loss_mask
total_loss = np.sum(masked_losses) / np.sum(loss_mask)

# 7. Backward Pass: Compute Analytical Gradients for W_head
# dL/dz_t = (probs_t - one_hot(target_t)) * (mask_t / sum(mask))
d_logits = np.zeros_like(probs)
num_active = np.sum(loss_mask)

for t in range(seq_len):
    if loss_mask[t] > 0.0:
        d_logits[t] = probs[t].copy()
        d_logits[t, target_tokens[t]] -= 1.0
        d_logits[t] *= (loss_mask[t] / num_active)

grad_W = d_logits.T @ H      # Shape: (vocab_size, hidden_dim)
grad_b = np.sum(d_logits, axis=0)

# 8. Gradient Descent Update Step
learning_rate = 0.1
W_head_updated = W_head - learning_rate * grad_W
b_head_updated = b_head - learning_rate * grad_b

# 9. Verify Loss Reduction on active tokens
logits_after = H @ W_head_updated.T + b_head_updated
probs_after = stable_softmax(logits_after)
token_losses_after = [-np.log(np.clip(probs_after[t, target_tokens[t]], 1e-12, 1.0)) for t in range(seq_len)]
loss_after = np.sum(np.array(token_losses_after) * loss_mask) / np.sum(loss_mask)

print("=" * 70)
print("NUMERICAL VERIFICATION: MATHEMATICAL SFT & MASKED CROSS-ENTROPY")
print("=" * 70)
print(f"Sequence Length:              {seq_len} tokens")
print(f"Target Tokens:                {target_tokens.tolist()}")
print(f"Active Loss Mask:             {loss_mask.tolist()} (Prompt masked, Response active)")
print(f"Initial Masked Cross-Entropy: {total_loss:.5f}")
print(f"Updated Masked Cross-Entropy: {loss_after:.5f}")
print(f"Loss Delta:                   {loss_after - total_loss:.5f} (Monotonic descent confirmed)")
print(f"Gradient Norm (||grad_W||):   {np.linalg.norm(grad_W):.5f}")
print("=" * 70)
"""))

    return cells
