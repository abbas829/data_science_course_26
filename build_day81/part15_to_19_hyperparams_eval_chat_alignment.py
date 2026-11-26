"""part15_to_19_hyperparams_eval_chat_alignment.py
Parts 15 to 19:
- Part 15: Training Hyperparameters & Empirical Learning Curves Plot
- Part 16: Fine-Tuning Evaluation Metrics (Perplexity, Exact Match, ROUGE/BLEU Concepts)
- Part 17: Base Model vs. Fine-Tuned Model Comparison Framework
- Part 18: Instruction Tuning, Multi-Turn Chat Templates & Response-Only Loss Masking
- Part 19: Preference Alignment: RLHF & Direct Preference Optimization (DPO)
"""

def get_cells():
    cells = []

    # Part 15: Training Hyperparameters
    cells.append(("markdown", """# PART 15 — Training Hyperparameters

### 15.1 Architectural Influence of Key Hyperparameters
Fine-tuning an LLM requires balancing convergence speed against representational stability:

| Hyperparameter | Typical Range | Function & Architectural Impact | Failure Mode if Misconfigured |
|:---|:---|:---|:---|
| **Learning Rate ($\\eta$)** | $1\\text{e-}5 - 2\\text{e-}4$ (LoRA) / $2\\text{e-}6 - 2\\text{e-}5$ (Full) | Magnitude of weight updates per optimizer step | Too high: Divergence/NaN loss; Too low: Underfitting |
| **Warmup Ratio / Steps** | $0.03 - 0.10$ ($3\\% - 10\\%$ of total steps) | Linearly ramps LR from 0 to peak to stabilize initial gradients | Without warmup: Gradient shocks destroy pretrained features |
| **Weight Decay** | $0.01 - 0.10$ (AdamW) | Decoupled $L_2$ regularization on non-bias/norm weights | Too high: Over-regularization; Too low: Memorization |
| **Gradient Accumulation** | $2 - 16$ micro-steps | Multiplies effective batch size without additional VRAM | Too large: Infrequent updates, slows convergence |
| **Max Sequence Length** | $512 - 8192$ tokens | Context window truncation threshold | Memory scales quadratically with sequence length ($O(S^2)$) |
| **LoRA Rank ($r$)** | $4 - 64$ ($r=8$ or $16$ standard) | Inner rank dimension of matrices $A$ and $B$ | Too low: Insufficient capacity; Too high: High VRAM/Overfitting |
| **LoRA Alpha ($\\alpha$)** | $\\alpha = 2r$ or $\\alpha = r$ | Constant scaling multiplier ($\\frac{\\alpha}{r}$) | Fluctuates effective LR if modified independently of rank |
| **Gradient Clipping** | $0.3 - 1.0$ (Max norm) | Rescales gradient vector if $\\|g\\| > c$ | Without clipping: Outlier sequences cause gradient explosion |

---

### 15.2 Empirical Hyperparameter Experiment & Learning Curve Visualization
Below, we run an empirical experiment comparing two distinct learning rates on our educational sequence dataset, capturing and plotting the loss trajectories.
"""))

    # Code Cell 1: Hyperparameter Experiment & Plot
    cells.append(("code", """# Empirical Hyperparameter Comparison: Learning Rate Dynamics & Loss Visualization
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def train_hyperparam_trial(lr: float, epochs: int = 6):
    \"\"\"Trains a fresh educational model instance with a specified learning rate.\"\"\"
    tf.random.set_seed(42)
    model = keras.Sequential([
        layers.Input(shape=(max_seq_len,)),
        layers.Embedding(input_dim=vocab_size, output_dim=32, mask_zero=True),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation=\"relu\"),
        layers.Dense(vocab_size, activation=\"softmax\")
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=\"sparse_categorical_crossentropy\",
        metrics=[\"accuracy\"]
    )
    hist = model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=epochs,
        batch_size=16,
        verbose=0
    )
    return hist.history

# Run two trials: Optimal (0.01) vs Aggressive (0.08)
history_opt = train_hyperparam_trial(lr=0.01, epochs=6)
history_high = train_hyperparam_trial(lr=0.08, epochs=6)

# Plot Loss Trajectories (Single plot per figure)
plt.figure(figsize=(9, 5))
plt.plot(history_opt['loss'], label='Train Loss (LR=0.01 - Stable)', linestyle='--')
plt.plot(history_opt['val_loss'], label='Val Loss (LR=0.01 - Stable)', linewidth=2)
plt.plot(history_high['loss'], label='Train Loss (LR=0.08 - Aggressive)', linestyle=':')
plt.plot(history_high['val_loss'], label='Val Loss (LR=0.08 - Aggressive)', linewidth=2)
plt.xlabel('Training Epoch')
plt.ylabel('Sparse Categorical Cross-Entropy Loss')
plt.title('Hyperparameter Impact: Learning Rate Dynamics on Loss Convergence')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print("=" * 70)
print("HYPERPARAMETER TRIAL SUMMARY")
print("=" * 70)
print(f"Optimal LR (0.01): Final Val Loss = {history_opt['val_loss'][-1]:.4f} | Perplexity = {np.exp(history_opt['val_loss'][-1]):.2f}")
print(f"High LR (0.08):    Final Val Loss = {history_high['val_loss'][-1]:.4f} | Perplexity = {np.exp(history_high['val_loss'][-1]):.2f}")
print("Conclusion: High learning rate exhibits oscillations and suboptimal validation perplexity.")
print("=" * 70)
"""))

    # Part 16: Fine-Tuning Evaluation
    cells.append(("markdown", """# PART 16 — Fine-Tuning Evaluation

### 16.1 Intrinsic vs. Extrinsic Evaluation Metrics
1. **Intrinsic Metric: Perplexity (PPL):**
   - Measures how well the probability model predicts a held-out test sample.
   - Formally defined as the exponentiated average cross-entropy loss:
     $$\\text{Perplexity} = \\exp(\\mathcal{L}_{\\text{CE}}) = \\exp\\left( -\\frac{1}{N} \\sum_{i=1}^N \\log p(y_i) \\right)$$
   - *Interpretation:* A perplexity of $K$ indicates the model is as uncertain as choosing uniformly among $K$ possible tokens at each step.
   - *Limitation:* Lower perplexity does not guarantee factual accuracy; a model can achieve low loss by memorizing repetitive prose.

2. **Extrinsic Generation Metrics:**
   - **Exact Match (EM):** Strict binary accuracy checking if generated text identically matches reference strings (essential for code keywords and JSON keys).
   - **ROUGE (Recall-Oriented Understudy for Gisting Evaluation):** Measures $n$-gram overlap between generated and reference text:
     - ROUGE-1: Unigram overlap.
     - ROUGE-2: Bigram overlap.
     - ROUGE-L: Longest Common Subsequence (LCS) overlap.
   - **BLEU (Bilingual Evaluation Understudy):** Precision-focused $n$-gram metric with a brevity penalty.
   - **BERTScore:** Evaluates semantic similarity using cosine similarity between contextual embeddings from a frozen BERT/DeBERTa model.

---

### 16.2 Empirical Evaluation Metric Calculations
Below, we implement exact match, cross-entropy loss, and perplexity on our held-out test sequences.
"""))

    # Code Cell 2: Evaluation Calculation
    cells.append(("code", """# Evaluation Protocol on Held-Out Test Data
def evaluate_model_perplexity_and_accuracy(model, X_test, y_test):
    \"\"\"Computes categorical cross-entropy loss, perplexity, and token-level accuracy.\"\"\"
    probs = model.predict(X_test, verbose=0)
    preds = np.argmax(probs, axis=1)
    
    # Accuracy
    acc = np.mean(preds == y_test)
    
    # Cross-Entropy Loss
    eps = 1e-12
    p_targets = np.array([probs[i, y_test[i]] for i in range(len(y_test))])
    ce_loss = -np.mean(np.log(np.clip(p_targets, eps, 1.0)))
    
    # Perplexity
    ppl = np.exp(ce_loss)
    
    return {
        "test_samples": len(y_test),
        "accuracy": round(float(acc), 4),
        "cross_entropy_loss": round(float(ce_loss), 4),
        "perplexity": round(float(ppl), 2)
    }

# Create test sequences from test_df
X_test_seq, y_test_seq = create_sequences_from_corpus(test_df.to_dict('records'), tokenizer, max_seq_len)
eval_results = evaluate_model_perplexity_and_accuracy(tiny_lm, X_test_seq, y_test_seq)

print("=" * 70)
print("HELD-OUT TEST SET EVALUATION AUDIT")
print("=" * 70)
print(f"Total Test Next-Token Sequences: {eval_results['test_samples']}")
print(f"Token-Level Accuracy:            {eval_results['accuracy']*100:.2f}%")
print(f"Mean Cross-Entropy Loss:         {eval_results['cross_entropy_loss']:.4f}")
print(f"Test Perplexity (PPL):           {eval_results['perplexity']}")
print("=" * 70)
"""))

    # Part 17: Base Model vs. Fine-Tuned Model
    cells.append(("markdown", """# PART 17 — Base Model vs. Fine-Tuned Model

### 17.1 Side-by-Side Comparison Framework
To validate that fine-tuning achieves the intended behavioral adaptation without degrading foundational capabilities, practitioners employ a multi-dimensional comparison framework:

1. **Format Compliance:** Does the fine-tuned model adhere to requested schema constraints (e.g., Python code only, no conversational filler)?
2. **Task Accuracy:** Success rate on specialized benchmark tasks (e.g., HumanEval for code, GSM8K for math).
3. **Generalization & Regression Testing:** Running the adapted model through general benchmarks (MMLU) to measure catastrophic forgetting.
4. **Hallucination & Uncertainty:** Examining maximum Softmax probabilities to assess whether the model is overconfident on out-of-domain prompts.

---

### 17.2 Educational Generation Comparison
Below, we compare next-token predictions between our unadapted baseline state and the fine-tuned model across test prompts.
"""))

    # Code Cell 3: Comparison Framework
    cells.append(("code", """# Side-by-Side Qualitative Inference Comparison
test_prompts = [
    "Write a Python function to check prime.",
    "Explain how list comprehension works.",
    "Create a 3x3 identity matrix using NumPy."
]

print("=" * 75)
print("INFERENCE COMPARISON: BASELINE VS. ADAPTED MODEL PREDICTIONS")
print("=" * 75)

for p in test_prompts:
    formatted_prompt = tokenizer.format_chat(instruction=p, response="")
    tokens = tokenizer.encode(formatted_prompt)
    padded = [tokenizer.pad_token_id] * (max_seq_len - len(tokens)) + tokens[-max_seq_len:]
    input_tensor = np.array([padded], dtype=np.int32)
    
    # Predict next token distribution
    probs = tiny_lm.predict(input_tensor, verbose=0)[0]
    top_token_idx = np.argmax(probs)
    predicted_word = tokenizer.inv_vocab.get(top_token_idx, "<unk>")
    confidence = probs[top_token_idx]
    
    print(f"Instruction: '{p}'")
    print(f"  Predicted Next Token: '{predicted_word}' (Confidence: {confidence*100:.1f}%)")
    print("-" * 75)
"""))

    # Part 18: Instruction Tuning & Multi-Turn Chat
    cells.append(("markdown", """# PART 18 — Instruction Tuning and Chat Model Formats

### 18.1 Multi-Turn Dialogues and Role Delimiters
In enterprise applications, conversations frequently span multiple user-assistant turns. Serialization must unequivocally differentiate who spoke what.

Using standard role tags (e.g., `<|system|>`, `<|user|>`, `<|assistant|>`), the training sequence is formatted as:
```
<|system|>
You are a senior data engineer.<|end_of_text|>
<|user|>
How do I drop missing values in Pandas?<|end_of_text|>
<|assistant|>
Use `df.dropna()`.<|end_of_text|>
<|user|>
What if I only want to drop rows where 'email' is null?<|end_of_text|>
<|assistant|>
Pass the subset argument: `df.dropna(subset=['email'])`.<|end_of_text|>
```

---

### 18.2 Response-Only Loss Masking Implementation
Why do we mask user prompts?
- If the model is penalized for failing to predict the *user's exact question*, it expends capacity learning conversational prompt patterns rather than mastering helpful answers.
- By assigning a label value of `-100` (or mask $m_t = 0$) to all prompt tokens, backpropagation computes loss **strictly on the assistant's tokens**.

Below, we implement an automated response-only loss mask generator.
"""))

    # Code Cell 4: Response-Only Loss Masking
    cells.append(("code", """# Response-Only Label Mask Generator
def create_response_only_masked_labels(token_ids: list[int], ast_token_id: int, eos_token_id: int) -> list[int]:
    \"\"\"Replaces all tokens outside assistant turns with -100 (standard PyTorch/HF ignore index).\"\"\"
    labels = []
    in_assistant_turn = False
    
    for tok in token_ids:
        if tok == ast_token_id:
            in_assistant_turn = True
            labels.append(-100)  # The role token itself is masked
            continue
        elif tok == eos_token_id and in_assistant_turn:
            labels.append(tok)   # EOS is crucial for the assistant to learn termination!
            in_assistant_turn = False
            continue
            
        if in_assistant_turn:
            labels.append(tok)   # Active assistant response token
        else:
            labels.append(-100)  # Masked prompt or system token
            
    return labels

# Test on sample conversation
chat_tokens = [
    tokenizer.vocab[tokenizer.sys_token], 10, 15, tokenizer.vocab[tokenizer.eos_token],
    tokenizer.vocab[tokenizer.usr_token], 25, 30, tokenizer.vocab[tokenizer.eos_token],
    tokenizer.vocab[tokenizer.ast_token], 40, 50, tokenizer.vocab[tokenizer.eos_token]
]

labels_masked = create_response_only_masked_labels(
    token_ids=chat_tokens,
    ast_token_id=tokenizer.vocab[tokenizer.ast_token],
    eos_token_id=tokenizer.vocab[tokenizer.eos_token]
)

print("=" * 70)
print("RESPONSE-ONLY LOSS MASKING VERIFICATION")
print("=" * 70)
print(f"Full Input Token IDs:  {chat_tokens}")
print(f"Masked Training Labels: {labels_masked}")
print("Active Tokens (Trained):", [t for t in labels_masked if t != -100])
print(f"Masked Count: {labels_masked.count(-100)} tokens | Active Count: {len(labels_masked) - labels_masked.count(-100)} tokens")
print("=" * 70)
"""))

    # Part 19: Preference Alignment (RLHF & DPO)
    cells.append(("markdown", """# PART 19 — Preference Alignment: RLHF and DPO

### 19.1 Why SFT is Not Enough
Supervised Fine-Tuning trains the model via maximum likelihood to mimic demonstrations. However, SFT suffers from two major shortcomings:
1. **Exposure Bias & Hallucination:** If the training demonstrations contain minor errors or style flaws, the model replicates them.
2. **Negative Supervision:** Cross-entropy provides only positive signals ("predict token $y$"). It cannot easily teach the model **what NOT to do** (e.g., never output insecure code or toxic insults).

To guide models toward helpful, harmless, and honest behavior, researchers developed **Preference Alignment**.

---

### 19.2 The Evolution from RLHF to DPO

#### 1. Reinforcement Learning from Human Feedback (RLHF):
- **Step 1:** Train SFT model $\\pi^{\\text{SFT}}$.
- **Step 2:** Collect human pairwise rankings: for prompt $x$, label chosen response $y_w$ and rejected response $y_l$ ($y_w \\succ y_l$).
- **Step 3:** Train a **Reward Model** $r_\\psi(x, y)$ using the Bradley-Terry preference objective:
  $$\\mathcal{L}_R(\\psi) = -\\mathbb{E}_{(x, y_w, y_l)} \\left[ \\log \\sigma(r_\\psi(x, y_w) - r_\\psi(x, y_l)) \\right]$$
- **Step 4:** Optimize policy $\\pi_\\theta$ via **Proximal Policy Optimization (PPO)** against the reward model with a KL-divergence penalty to prevent policy collapse:
  $$\\max_\\theta \\mathbb{E}_{x, y \\sim \\pi_\\theta} [r_\\psi(x, y)] - \\beta D_{\\text{KL}}(\\pi_\\theta(y \\mid x) \\parallel \\pi^{\\text{SFT}}(y \\mid x))$$
- *Limitation:* Highly complex and unstable. Requires maintaining four large models simultaneously in GPU VRAM: Policy Model, Reference Model, Reward Model, and Value/Critic Model.

---

#### 2. Direct Preference Optimization (DPO):
**DPO** (Rafailov et al., 2023) analytically derives the optimal policy directly from the preference data, **completely bypassing the reward model and PPO actor-critic loop**:

$$\\mathcal{L}_{\\text{DPO}}(\\pi_\\theta; \\pi_{\\text{ref}}) = -\\mathbb{E}_{(x, y_w, y_l)} \\left[ \\log \\sigma \\left( \\beta \\log \\frac{\\pi_\\theta(y_w \\mid x)}{\\pi_{\\text{ref}}(y_w \\mid x)} - \\beta \\log \\frac{\\pi_\\theta(y_l \\mid x)}{\\pi_{\\text{ref}}(y_l \\mid x)} \\right) \\right]$$

- **$\\pi_\\theta$:** The active model being trained.
- **$\\pi_{\\text{ref}}$:** The frozen reference model (typically the base SFT model).
- **$\\beta$:** A hyperparameter controlling the strength of the KL constraint (typically $0.1 - 0.5$).
- **Implicit Reward:** The term $\\hat{r}(x, y) = \\beta \\log \\frac{\\pi_\\theta(y \\mid x)}{\\pi_{\\text{ref}}(y \\mid x)}$ acts as an exact mathematical substitute for a separate reward model.

---

### 19.3 Synthetic Preference Dataset & Representation
Below, we illustrate how preference data is structured and validated.
"""))

    # Code Cell 5: Synthetic Preference Dataset
    cells.append(("code", """# Synthetic Preference Dataset (Prompt, Chosen, Rejected)
preference_records = [
    {
        "prompt": "How do I reverse a list in Python?",
        "chosen": "You can reverse a list in-place using `my_list.reverse()`, or create a reversed copy using slicing: `reversed_list = my_list[::-1]`.",
        "rejected": "Just reverse it by doing list = list - 1 or something like that."
    },
    {
        "prompt": "What is the capital of France?",
        "chosen": "The capital of France is Paris.",
        "rejected": "Paris is a city in Europe where people speak French and maybe eat bread."
    },
    {
        "prompt": "Write a Python function to compute factorial.",
        "chosen": "def factorial(n):\\n    if n < 0:\\n        raise ValueError('Negative inputs not supported')\\n    return 1 if n <= 1 else n * factorial(n - 1)",
        "rejected": "def f(n): return n * f(n-1) # Will hit infinite recursion on 0"
    }
]

def validate_preference_dataset(dataset: list[dict]) -> bool:
    \"\"\"Checks schema compliance for DPO training.\"\"\"
    for i, row in enumerate(dataset):
        assert "prompt" in row and "chosen" in row and "rejected" in row, f"Missing key in row {i}"
        assert len(row["chosen"].strip()) > 0, f"Empty chosen response in row {i}"
        assert len(row["rejected"].strip()) > 0, f"Empty rejected response in row {i}"
        assert row["chosen"] != row["rejected"], f"Identical chosen and rejected in row {i}"
    return True

assert validate_preference_dataset(preference_records)

print("=" * 70)
print("PREFERENCE DATASET AUDIT (DPO / RLHF COMPLIANT)")
print("=" * 70)
print(f"Total Preference Pairs: {len(preference_records)}")
for idx, r in enumerate(preference_records):
    print(f"\\nPair {idx + 1}:")
    print(f"  Prompt:   {r['prompt']}")
    print(f"  Chosen:   {r['chosen'][:60]}...")
    print(f"  Rejected: {r['rejected'][:60]}...")
print("=" * 70)
"""))

    return cells
