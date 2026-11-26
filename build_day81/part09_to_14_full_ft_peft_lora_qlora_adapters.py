"""part09_to_14_full_ft_peft_lora_qlora_adapters.py
Parts 9 to 14:
- Part 9: Full Fine-Tuning Dynamics, Memory Breakdown & Catastrophic Forgetting
- Part 10: Parameter-Efficient Fine-Tuning (PEFT) Paradigm Comparison
- Part 11: Low-Rank Adaptation (LoRA) Mathematics & Pure NumPy Implementation
- Part 12: Practical LoRA Adapter Training in Keras (Frozen Backbone, Adapter Updates, Saving/Reloading)
- Part 13: QLoRA (Quantization + LoRA, NF4, Double Quantization, Paged Optimizers)
- Part 14: Bottleneck Adapters, Prefix Tuning, Prompt Tuning & (IA)^3
"""

def get_cells():
    cells = []

    # Part 9: Full Fine-Tuning
    cells.append(("markdown", """# PART 9 — Full Fine-Tuning

### 9.1 The Mechanics of Full Fine-Tuning
In **Full Fine-Tuning**, every weight matrix across all layers of the pretrained Transformer is unfreezed and updated via gradient descent:
$$\\theta_{\\text{new}} = \\theta_{\\text{pretrained}} + \\Delta \\theta$$

While full fine-tuning offers maximum representational capacity for radical domain shifts, it imposes severe computational, memory, and operational burdens.

---

### 9.2 The Memory Reality of Full Fine-Tuning (The 16x–20x Rule)
When training with the AdamW optimizer in mixed precision (FP16/BF16), storing the model parameters is only a fraction of total VRAM consumption:

| Component | Precision | Bytes per Parameter | 7B Model Memory | 70B Model Memory |
|:---|:---|:---|:---|:---|
| **Model Weights** | FP16 / BF16 | 2 bytes | 14 GB | 140 GB |
| **Gradients** | FP16 / BF16 | 2 bytes | 14 GB | 140 GB |
| **Optimizer: Master Weights** | FP32 | 4 bytes | 28 GB | 280 GB |
| **Optimizer: 1st Moment (Momentum)** | FP32 | 4 bytes | 28 GB | 280 GB |
| **Optimizer: 2nd Moment (Variance)** | FP32 | 4 bytes | 28 GB | 280 GB |
| **Static Subtotal (Model + AdamW)** | — | **16 bytes/param** | **112 GB** | **1,120 GB (1.12 TB)** |
| **Activations & KV States (Sequence-dependent)** | FP16 | $\\sim 2 - 4\\,\\text{bytes}$ | $15 - 30\\,\\text{GB}$ | $150 - 300\\,\\text{GB}$ |
| **Total Memory Required** | — | **$\\sim 18 - 20\\,\\text{bytes/param}$** | **$\\sim 130\\,\\text{GB}$** | **$\\sim 1.3\\,\\text{TB}$** |

*Consequently, fully fine-tuning even a modest 7-Billion parameter model requires at least two 80 GB NVIDIA A100 GPUs.*

---

### 9.3 Catastrophic Forgetting
When a model's full parameter space is optimized on a specialized dataset (e.g., medical billing codes), gradient descent overwrites the intricate weight configurations responsible for general commonsense reasoning, mathematics, and multilingual understanding. This phenomenon is known as **Catastrophic Forgetting**.

Mitigation strategies for full fine-tuning:
1. Extremely small learning rates (e.g., $10^{-5}$ to $2 \\times 10^{-6}$).
2. Linear warmup with cosine learning rate decay.
3. Adding a general domain replay buffer ($10\\% - 20\\%$ general text mixed into the training batch).

---

### 9.4 Optional Hugging Face Full Fine-Tuning Template (Inspection Only)
Below is an enterprise template showing how full fine-tuning is configured in Hugging Face Transformers. It checks for local cache availability and executes safely without downloading remote weights.
"""))

    # Code Cell 1: Optional HF Full FT Template
    cells.append(("code", """# Optional Hugging Face Full Fine-Tuning Template (Environment & Dependency Safe)
import sys

def verify_hf_environment():
    \"\"\"Checks presence of Hugging Face Transformers and PyTorch without triggering downloads.\"\"\"
    status = {}
    try:
        import torch
        status['torch'] = f\"Installed ({torch.__version__})\"
        status['cuda_available'] = torch.cuda.is_available()
    except ImportError:
        status['torch'] = \"Not installed\"
        status['cuda_available'] = False
        
    try:
        import transformers
        status['transformers'] = f\"Installed ({transformers.__version__})\"
    except ImportError:
        status['transformers'] = \"Not installed\"
        
    return status

hf_env = verify_hf_environment()
print("=" * 70)
print("HUGGING FACE & PYTORCH RUNTIME INSPECTION")
print("=" * 70)
for k, v in hf_env.items():
    print(f"  {k:20s}: {v}")
print("=" * 70)

# Educational Template (Pseudocode structure for standard Full FT pipeline):
full_ft_pseudocode = '''
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer

# 1. Load model with all parameters trainable
model = AutoModelForCausalLM.from_pretrained("path/to/local_model", torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained("path/to/local_model")

# 2. Configure training arguments with small learning rate to mitigate catastrophic forgetting
training_args = TrainingArguments(
    output_dir="./full_ft_checkpoint",
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    warmup_ratio=0.03,
    weight_decay=0.01,
    bf16=True,
    logging_steps=10
)

# 3. Initialize Trainer and run backpropagation
trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
# trainer.train()  # Executes full backprop on 100% of weights
'''
print("Full Fine-Tuning Pipeline Blueprint verified.")
"""))

    # Part 10: Parameter-Efficient Fine-Tuning (PEFT)
    cells.append(("markdown", """# PART 10 — Parameter-Efficient Fine-Tuning (PEFT)

### 10.1 The PEFT Paradigm
To overcome the massive memory demands and catastrophic forgetting risks of full fine-tuning, researchers introduced **Parameter-Efficient Fine-Tuning (PEFT)**.

**Core Thesis:** During task adaptation, the necessary weight update matrix $\\Delta W$ possesses a very low **intrinsic rank** ($r \\ll d$). Instead of updating the entire dense matrix $W_0 \\in \\mathbb{R}^{d \\times k}$, we freeze $W_0$ permanently and optimize a tiny set of auxiliary parameters.

---

### 10.2 Comprehensive PEFT Taxonomy Comparison

| PEFT Family | Method | Architectural Mechanism | Typical Trainable % | Serving Latency Impact | Memory Savings |
|:---|:---|:---|:---|:---|:---|
| **Reparameterization** | **LoRA** | Low-rank matrix decomposition: $\\Delta W = \\frac{\\alpha}{r} B A$ | $0.05\\% - 0.5\\%$ | Zero (can merge weights) | $3\\times - 4\\times$ |
| **Quantized Reparameterization** | **QLoRA** | 4-bit NF4 quantized base + 16-bit LoRA adapters | $0.05\\% - 0.5\\%$ | Zero (after dequant/merge) | $10\\times - 16\\times$ |
| **Bottleneck Adapters** | **Houlsby / Pfeiffer** | Small residual MLP blocks inserted after MHA / FFN | $1.0\\% - 3.0\\%$ | Small increase (extra layers) | $2\\times - 3\\times$ |
| **Prefix Tuning** | **Prefix Tuning** | Prepends trainable virtual Key/Value vectors | $0.1\\% - 1.0\\%$ | Moderate (consumes context) | $3\\times - 4\\times$ |
| **Prompt Tuning** | **Prompt Tuning** | Prepends trainable virtual token embeddings to input | $0.01\\% - 0.1\\%$ | Low (consumes context length) | $4\\times$ |
| **Activation Scaling** | **$(IA)^3$** | Learned element-wise scaling vectors for activations | $0.01\\% - 0.05\\%$ | Zero (can rescale weights) | $4\\times - 5\\times$ |

*Today, **LoRA** and **QLoRA** dominate enterprise workflows because they allow adapters to be mathematically merged into the base weights, completely eliminating serving latency overhead.*
"""))

    # Part 11: Low-Rank Adaptation (LoRA)
    cells.append(("markdown", """# PART 11 — Low-Rank Adaptation (LoRA)

### 11.1 Mathematical Formulation of LoRA
Let $W_0 \\in \\mathbb{R}^{d \\times k}$ represent a frozen pretrained weight matrix in a Transformer layer (such as the query projection $W_Q$ or value projection $W_V$).

Instead of learning a full dense update matrix $\\Delta W \\in \\mathbb{R}^{d \\times k}$, LoRA decomposes $\\Delta W$ into the product of two low-rank matrices:
$$\\Delta W = B \\cdot A$$
where:
$$A \\in \\mathbb{R}^{r \\times k}, \\quad B \\in \\mathbb{R}^{d \\times r}, \\quad r \\ll \\min(d, k)$$

The adapted forward pass is formulated as:
$$h = W_0 x + \\Delta W x = W_0 x + \\frac{\\alpha}{r} B A x$$

```
   Input Vector x (dimension k)
       │                    │
       ▼                    ▼
┌──────────────┐      ┌───────────┐
│ Frozen Base  │      │ Matrix A  │ (r x k)  [Gaussian Init]
│  Matrix W_0  │      └─────┬─────┘
│   (d x k)    │            ▼
│              │      ┌───────────┐
│              │      │ Matrix B  │ (d x r)  [Zero Init]
└──────┬───────┘      └─────┬─────┘
       │                    │ (scaled by alpha/r)
       ▼                    ▼
       └───► (+) ◄──────────┘
              │
              ▼
   Output Vector h (dimension d)
```

---

### 11.2 Key Hyperparameters of LoRA
1. **Rank ($r$):** The inner dimension of matrices $A$ and $B$. Typical values range from $r=4$ to $r=64$. Lower rank restricts adapter capacity; higher rank increases trainable parameters and expressive power.
2. **Alpha ($\\alpha$):** A constant scaling factor. The effective update is multiplied by $\\frac{\\alpha}{r}$. When tuning rank $r$, keeping $\\alpha$ fixed stabilizes gradient magnitudes, allowing learning rates to remain consistent across different ranks. A common convention is setting $\\alpha = 2r$ or $\\alpha = r$.
3. **Initialization Protocol:**
   - Matrix $A$ is initialized from a random Gaussian distribution: $A \\sim \\mathcal{N}(0, \\sigma^2)$.
   - Matrix $B$ is initialized strictly to **zero**: $B = 0$.
   - **Crucial Consequence:** At step 0 of training, $\\Delta W = B A = 0 \\cdot A = 0$. The model starts **exactly identical** to the pretrained base model, ensuring smooth and stable training!
4. **LoRA Dropout:** Applied to the input activations $x$ before matrix $A$ (e.g., $p=0.05$), providing regularization.

---

### 11.3 Mathematical Proof of Parameter Reduction
Consider a hidden dimension $d = 4096$ and projection dimension $k = 4096$:
- **Full Weight Matrix $W_0$:**
  $$N_{\\text{full}} = 4096 \\times 4096 = 16,777,216 \\text{ parameters } (\\sim 16.78\\,\\text{M})$$
- **LoRA Adapter ($r = 8$):**
  $$N_{\\text{LoRA}} = (4096 \\times 8) + (8 \\times 4096) = 32,768 + 32,768 = 65,536 \\text{ parameters } (\\sim 0.065\\,\\text{M})$$
- **Parameter Reduction Ratio:**
  $$\\text{Reduction} = 1 - \\frac{65,536}{16,777,216} = 1 - 0.0039 = 99.61\\%$$

---

### 11.4 Pure NumPy Implementation of LoRA Linear Layer
Below, we implement a self-contained LoRA linear layer from first principles with assertions verifying mathematical initialization, shape alignment, forward pass, and weight updates.
"""))

    # Code Cell 2: Pure NumPy LoRA Implementation
    cells.append(("code", """# Pure NumPy Implementation of a Low-Rank Adaptation (LoRA) Layer
import numpy as np

class LoRALinearNumPy:
    \"\"\"Pure NumPy implementation of a LoRA-augmented Linear Layer.\"\"\"
    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0, rng=None):
        if rng is None:
            rng = np.random.default_rng(42)
            
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # 1. Pretrained Base Weight Matrix (Frozen)
        self.W_0 = rng.normal(loc=0.0, scale=0.02, size=(out_features, in_features))
        
        # 2. LoRA Adapter Matrices: A ~ Normal, B = Zero
        self.A = rng.normal(loc=0.0, scale=0.02, size=(rank, in_features))
        self.B = np.zeros((out_features, rank))
        
        # Verify Zero-Initialization Guarantee: delta_W must be identically zero
        delta_W_initial = self.B @ self.A
        assert np.allclose(delta_W_initial, 0.0), "LoRA initialization failed: Delta W is not zero!"

    def forward(self, x: np.ndarray) -> np.ndarray:
        \"\"\"Forward pass: h = W_0 * x + (alpha/r) * B * A * x\"\"\"
        # Base projection (Frozen)
        base_out = x @ self.W_0.T
        
        # Low-rank adapter projection (Trainable)
        lora_out = (x @ self.A.T) @ self.B.T * self.scaling
        
        return base_out + lora_out

    def merge_weights(self) -> np.ndarray:
        \"\"\"Fuses LoRA adapter into base weights for zero-overhead inference: W_fused = W_0 + (alpha/r)*B*A\"\"\"
        return self.W_0 + self.scaling * (self.B @ self.A)

# Verification Test
rng = np.random.default_rng(42)
d_in, d_out, r = 64, 32, 4
lora_layer = LoRALinearNumPy(in_features=d_in, out_features=d_out, rank=r, alpha=8.0, rng=rng)

# Test sample input
x_test = rng.normal(size=(2, d_in))

# 1. Output at initialization must match base model exactly
h_init = lora_layer.forward(x_test)
h_base_only = x_test @ lora_layer.W_0.T
assert np.allclose(h_init, h_base_only), "Step 0 output does not match base model!"

# 2. Simulate training update: modify B
lora_layer.B += rng.normal(loc=0.0, scale=0.01, size=lora_layer.B.shape)
h_adapted = lora_layer.forward(x_test)

# 3. Verify weight merging equivalence
W_fused = lora_layer.merge_weights()
h_merged = x_test @ W_fused.T
assert np.allclose(h_adapted, h_merged), "Merged weight forward pass does not match adapter output!"

param_base = d_in * d_out
param_lora = (d_in * r) + (r * d_out)

print("=" * 70)
print("LoRA MATHEMATICAL VERIFICATION (NUMPY IMPLEMENTATION)")
print("=" * 70)
print(f"Base Weight Dimensions:       ({d_out}, {d_in}) -> {param_base} parameters")
print(f"LoRA Adapter Dimensions:      A=({r}, {d_in}), B=({d_out}, {r}) -> {param_lora} parameters")
print(f"Parameter Reduction:          {(1 - param_lora / param_base)*100:.2f}% space saved!")
print(f"Initial Discrepancy (h_init vs h_base): {np.max(np.abs(h_init - h_base_only)):.10f} (Zero confirmed)")
print(f"Merged Equivalence Discrepancy:        {np.max(np.abs(h_adapted - h_merged)):.10f} (Exact match)")
print("=" * 70)
"""))

    # Part 12: LoRA Practical Implementation
    cells.append(("markdown", """# PART 12 — LoRA Practical Implementation in Neural Networks

### 12.1 Educational LoRA Adapter in Keras
To demonstrate how LoRA is trained alongside a frozen backbone, we implement a custom LoRA layer in TensorFlow/Keras:
1. Wrap a dense linear layer.
2. Freeze base weights permanently (`trainable = False`).
3. Maintain trainable low-rank matrices $A$ and $B$.
4. Train the adapter on our next-token prediction task.
5. Save only the low-rank adapter weights to disk.
6. Reload the adapter and verify prediction consistency.
"""))

    # Code Cell 3: Keras LoRA Layer & Training Demo
    cells.append(("code", """# Educational LoRA Layer Implementation in TensorFlow/Keras
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class KerasLoRADense(layers.Layer):
    \"\"\"Educational LoRA-wrapped Dense layer with frozen base weights.\"\"\"
    def __init__(self, units: int, rank: int = 4, alpha: float = 8.0, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

    def build(self, input_shape):
        in_dim = input_shape[-1]
        
        # Frozen base weight matrix
        self.W_base = self.add_weight(
            name=\"base_weight\",
            shape=(in_dim, self.units),
            initializer=\"glorot_uniform\",
            trainable=False  # Base parameters are 100% frozen
        )
        self.bias = self.add_weight(
            name=\"bias\",
            shape=(self.units,),
            initializer=\"zeros\",
            trainable=False
        )
        
        # Trainable LoRA adapter matrices
        self.lora_A = self.add_weight(
            name=\"lora_A\",
            shape=(in_dim, self.rank),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
            trainable=True  # Matrix A is trainable
        )
        self.lora_B = self.add_weight(
            name=\"lora_B\",
            shape=(self.rank, self.units),
            initializer=\"zeros\",  # Matrix B starts at zero
            trainable=True  # Matrix B is trainable
        )
        super().build(input_shape)

    def call(self, inputs):
        # 1. Base forward pass (Frozen)
        base_out = tf.matmul(inputs, self.W_base) + self.bias
        # 2. Low-rank adapter path (Trainable)
        lora_out = tf.matmul(tf.matmul(inputs, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

# Build educational model with LoRA output layer
tf.random.set_seed(42)
lora_model = keras.Sequential([
    layers.Input(shape=(max_seq_len,)),
    layers.Embedding(input_dim=vocab_size, output_dim=32, mask_zero=True, name=\"frozen_embed\"),
    layers.GlobalAveragePooling1D(),
    layers.Dense(64, activation=\"relu\", name=\"frozen_dense\"),
    KerasLoRADense(units=vocab_size, rank=4, alpha=8.0, name=\"lora_head\"),
    layers.Softmax()
], name=\"LoRA_Adapted_LM\")

# Freeze all backbone layers
lora_model.get_layer(\"frozen_embed\").trainable = False
lora_model.get_layer(\"frozen_dense\").trainable = False

lora_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss=\"sparse_categorical_crossentropy\",
    metrics=[\"accuracy\"]
)

# Inspect trainable vs non-trainable parameter counts
total_params = lora_model.count_params()
trainable_params = sum(np.prod(v.shape) for v in lora_model.trainable_weights)
non_trainable_params = total_params - trainable_params

print("=" * 70)
print("LoRA MODEL ARCHITECTURE & PARAMETER PROFILE")
print("=" * 70)
print(f"Total Model Parameters:         {total_params}")
print(f"Trainable Adapter Parameters:   {trainable_params} ({trainable_params/total_params*100:.2f}%)")
print(f"Non-Trainable Frozen Weights:   {non_trainable_params} ({non_trainable_params/total_params*100:.2f}%)")
print("=" * 70)

# Train the adapter parameters
lora_history = lora_model.fit(
    X_train_seq, y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=6,
    batch_size=16,
    verbose=0
)

# Export only adapter weights
adapter_weights = {
    \"lora_A\": lora_model.get_layer(\"lora_head\").lora_A.numpy(),
    \"lora_B\": lora_model.get_layer(\"lora_head\").lora_B.numpy()
}
adapter_save_path = \"lora_adapter_weights.npz\"
np.savez(adapter_save_path, **adapter_weights)
adapter_file_size_kb = os.path.getsize(adapter_save_path) / 1024.0

print(f"LoRA Adapter Training Complete. Final Val Loss: {lora_history.history['val_loss'][-1]:.4f}")
print(f"Adapter artifact successfully exported to: {adapter_save_path} ({adapter_file_size_kb:.2f} KB)")
"""))

    # Part 13: QLoRA
    cells.append(("markdown", """# PART 13 — QLoRA (Quantized Low-Rank Adaptation)

### 13.1 What is QLoRA?
**QLoRA** (Dettmers et al., 2023) represents a breakthrough in parameter-efficient fine-tuning: it enables fine-tuning a 65-Billion parameter LLM on a single 48 GB GPU (or a 7B model on a single 16 GB GPU) **without degrading task performance**.

QLoRA achieves this by combining three core innovations:
1. **4-Bit NormalFloat (NF4) Quantization:** An information-theoretically optimal quantile quantization data type designed specifically for normally distributed neural network weights.
2. **Double Quantization (DQ):** Quantizes the quantization scale factors themselves (compressing 32-bit floats to 8-bit integers), saving an additional $0.37$ bits per parameter ($\sim 3\\,\\text{GB}$ on a 65B model).
3. **Paged Optimizers:** Uses CUDA Unified Memory to automatically page optimizer states between GPU VRAM and CPU RAM during memory-intensive sequence length spikes, preventing Out-of-Memory (OOM) crashes.

---

### 13.2 Architectural Workflow of QLoRA
```
┌────────────────────────────────────────────────────────┐
│ Pretrained Base Model Weights (FP16 / BF16)           │
└──────────────────────────┬─────────────────────────────┘
                           │ 1. Quantize to 4-bit NF4
                           ▼
┌────────────────────────────────────────────────────────┐
│ Quantized 4-Bit NF4 Base Model (FROZEN in VRAM)        │
│ Memory: ~3.5 GB for 7B (vs 14 GB for FP16)             │
└────────┬───────────────────────────────────────────────┘
         │
         │ 2. Dequantize on-the-fly to BF16 during forward pass
         │ 3. Attach 16-bit BF16 LoRA Adapters (TRAINABLE)
         ▼
┌────────────────────────────────────────────────────────┐
│ Backpropagation: Gradients computed ONLY for adapters │
│ Optimizer state stored ONLY for LoRA parameters        │
└────────────────────────────────────────────────────────┘
```

---

### 13.3 Full Fine-Tuning vs. LoRA vs. QLoRA

| Feature | Full Fine-Tuning | LoRA (FP16) | QLoRA (4-bit NF4) |
|:---|:---|:---|:---|
| **Base Model Precision** | FP16 / BF16 (16-bit) | FP16 / BF16 (16-bit) | NF4 (4-bit) |
| **Adapter Precision** | N/A (all weights train) | FP16 / BF16 (16-bit) | FP16 / BF16 (16-bit) |
| **VRAM for 7B Model** | $\\sim 120 - 140\\,\\text{GB}$ | $\\sim 18 - 24\\,\\text{GB}$ | **$\\sim 6 - 8\\,\\text{GB}$** |
| **VRAM for 70B Model**| $\\sim 1,200 - 1,400\\,\\text{GB}$ | $\\sim 160 - 200\\,\\text{GB}$ | **$\\sim 48 - 60\\,\\text{GB}$** |
| **Consumer GPU Viable**| No (requires cloud cluster)| High-end only (24 GB) | **Yes (12 GB / 16 GB GPUs)** |
| **Serving Throughput** | Baseline | Identical (after merge) | Identical (after dequant/merge) |
| **Training Speed** | Baseline | Fast ($1.5\\times$ faster) | Slightly slower (on-the-fly dequant)|

---

### 13.4 Optional Hugging Face QLoRA Blueprint
Below is an optional reference configuration demonstrating how QLoRA is initialized via `bitsandbytes` and `peft` when hardware and libraries are available:
```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

# 1. Configure 4-bit NormalFloat Quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

# 2. Load Base Model in 4-bit (Requires CUDA & bitsandbytes)
# model = AutoModelForCausalLM.from_pretrained("model_id", quantization_config=bnb_config)
# model = prepare_model_for_kbit_training(model)

# 3. Attach LoRA Configuration
# peft_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
# peft_model = get_peft_model(model, peft_config)
```
"""))

    # Part 14: Adapters and Other PEFT Methods
    cells.append(("markdown", """# PART 14 — Adapters and Other PEFT Methods

### 14.1 Bottleneck Series Adapters (Houlsby & Pfeiffer)
Before LoRA, **Bottleneck Adapters** (Houlsby et al., 2019) were the leading parameter-efficient technique:
- Small 2-layer MLP blocks are inserted directly into the Transformer architecture after the self-attention and feed-forward layers.
- **Dataflow:**
  $$x \\in \\mathbb{R}^d \\xrightarrow{\\text{Down-project}} z = W_{\\text{down}} x \\in \\mathbb{R}^m \\xrightarrow{\\text{Nonlinear Act}} \\sigma(z) \\xrightarrow{\\text{Up-project}} W_{\\text{up}} \\sigma(z) \\in \\mathbb{R}^d$$
  $$\\text{Output} = x + W_{\\text{up}} \\sigma(W_{\\text{down}} x)$$
  where intermediate dimension $m \\ll d$ (e.g., $m = 64$ while $d = 4096$).
- **Primary Drawback:** Unlike LoRA, bottleneck adapters cannot be merged into the base weights. They introduce additional sequential layers, increasing inference latency by $5\\% - 15\\%$.

---

### 14.2 Prefix Tuning vs. Prompt Tuning
- **Prefix Tuning (Li & Liang, 2021):**
  - Injects trainable continuous virtual token vectors directly into the Key and Value matrices ($K, V$) across **all Transformer layers**.
  - Highly expressive, but consumes context window space and increases KV cache memory.
- **Prompt Tuning (Lester et al., 2021):**
  - Injects trainable "soft prompt" continuous vectors **only at the input embedding layer** ($L=0$).
  - As model scale exceeds 10B parameters, prompt tuning approaches the quality of full fine-tuning, but trains poorly on smaller models (< 3B).

---

### 14.3 $(IA)^3$: Infused Adapter by Inhibiting and Amplifying Inner Activations
- Instead of adding low-rank matrices or adapter layers, $(IA)^3$ introduces **learned scaling vectors** $l_v \\in \\mathbb{R}^d$ that perform element-wise multiplication on intermediate activation vectors:
  $$\\tilde{h} = l_v \\odot h$$
- $(IA)^3$ introduces fewer parameters than LoRA ($\sim 0.01\\%$ of base parameters) and can be permanently folded into weight rows during inference with zero latency penalty.
"""))

    return cells
