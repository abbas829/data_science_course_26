"""part05_to_08_datasets_tokenization_tiny_model.py
Parts 5 to 8:
- Part 5: Fine-Tuning Dataset Engineering (Synthetic Python Dataset >= 30 examples, Formats, Validation)
- Part 6: Training, Validation, and Test Splits (Leakage Prevention, Reproducible Stratification)
- Part 7: Tokenization and Chat Templates (Educational Tokenizer, Special Tokens, Prompt Formatting)
- Part 8: Lightweight Language Model Training Demonstration (Embedding, Training, Validation, Text Generation)
"""

def get_cells():
    cells = []

    # Part 5: Fine-Tuning Dataset Engineering
    cells.append(("markdown", """# PART 5 — Fine-Tuning Dataset Engineering

### 5.1 Principles of High-Quality Instruction Datasets
In modern LLM adaptation, empirical research (such as the LIMA paper, *Less Is More for Alignment*) demonstrates that **data quality far outweighs raw data quantity**. 1,000 meticulously curated, diverse, and verified instruction demonstrations often outperform 50,000 noisy, scraped, or repetitive examples.

Key pillars of instruction dataset engineering:
1. **Instruction Clarity:** Clear, unambiguous user prompts with explicit constraints.
2. **Response Quality & Truthfulness:** Factual accuracy, complete reasoning steps, and zero hallucinations.
3. **Format Consistency:** Uniform syntax and tone (e.g., Markdown code blocks, JSON schemas).
4. **Data Diversity:** Covering broad problem variants, edge cases, error handling, and multiple difficulty tiers.
5. **Deduplication:** Removing semantic and near-exact duplicates to prevent overfitting on repetitive patterns.
6. **Contamination & Leakage Prevention:** Ensuring test benchmarks never leak into the fine-tuning corpus.
7. **Compliance & Safety:** Filtering toxic language, private personally identifiable information (PII), and copyrighted material.

---

### 5.2 Canonical Fine-Tuning Dataset Formats
Fine-tuning datasets typically adhere to one of three standard schemas:

1. **Alpaca Format (Instruction-Input-Output):**
   ```json
   {
     "instruction": "Summarize the given function.",
     "input": "def add(a, b): return a + b",
     "output": "Returns the arithmetic sum of numbers a and b."
   }
   ```

2. **OpenAI / ShareGPT Chat Format (Messages List):**
   ```json
   {
     "messages": [
       {"role": "system", "content": "You are an expert Python engineer."},
       {"role": "user", "content": "How do I filter a list of numbers?"},
       {"role": "assistant", "content": "Use list comprehension: `[x for x in nums if x > 0]`."}
     ]
   }
   ```

3. **JSONL Serialization:** Each line is a self-contained JSON object, enabling memory-mapped streaming during large-scale training.

---

### 5.3 Synthetic Technical Instruction Dataset (35 Examples)
Below, we construct and validate a comprehensive synthetic dataset of 35 diverse Python, Data Science, and Machine Learning instruction-response pairs.
"""))

    # Code Cell 1: Dataset Creation & Validation
    cells.append(("code", """# Construction of a 35-sample curated technical instruction dataset
import json
import pandas as pd
import numpy as np

# Synthetic instruction dataset: Python, NumPy, Pandas, Scikit-Learn, Deep Learning
raw_instruction_corpus = [
    {"category": "Python", "instruction": "Write a Python function to check if a number is prime.", "input": "", "output": "def is_prime(n):\\n    if n < 2:\\n        return False\\n    for i in range(2, int(n**0.5) + 1):\\n        if n % i == 0:\\n            return False\\n    return True"},
    {"category": "Python", "instruction": "Explain how list comprehension works in Python.", "input": "", "output": "List comprehension provides a concise syntax: `[expression for item in iterable if condition]`. It evaluates the expression for each item meeting the condition and returns a new list."},
    {"category": "Python", "instruction": "Convert a list of strings into uppercase.", "input": "words = ['data', 'science', 'model']", "output": "uppercase_words = [w.upper() for w in words]"},
    {"category": "Python", "instruction": "Reverse a string using Python slicing.", "input": "text = 'antigravity'", "output": "reversed_text = text[::-1]"},
    {"category": "Python", "instruction": "Demonstrate dictionary comprehension in Python.", "input": "", "output": "squares = {x: x**2 for x in range(5)}"},
    {"category": "Python", "instruction": "Safely retrieve a value from a dictionary with a fallback default.", "input": "data = {'id': 101}", "output": "value = data.get('missing_key', 'default_value')"},
    {"category": "Python", "instruction": "Create a generator function that yields Fibonacci numbers.", "input": "", "output": "def fib():\\n    a, b = 0, 1\\n    while True:\\n        yield a\\n        a, b = b, a + b"},
    
    {"category": "NumPy", "instruction": "Create a 3x3 identity matrix using NumPy.", "input": "", "output": "import numpy as np\\nidentity = np.eye(3)"},
    {"category": "NumPy", "instruction": "Normalize a NumPy array to have zero mean and unit variance.", "input": "arr = np.array([10.0, 20.0, 30.0, 40.0])", "output": "normalized = (arr - np.mean(arr)) / np.std(arr)"},
    {"category": "NumPy", "instruction": "Compute the dot product of two 1D NumPy arrays.", "input": "a = np.array([1, 2]), b = np.array([3, 4])", "output": "dot_val = np.dot(a, b)"},
    {"category": "NumPy", "instruction": "Reshape a 1D array of 12 elements into a 3x4 2D matrix.", "input": "x = np.arange(12)", "output": "matrix = x.reshape(3, 4)"},
    {"category": "NumPy", "instruction": "Find indices of elements in a NumPy array greater than a threshold.", "input": "x = np.array([5, 12, 3, 19, 8])", "output": "indices = np.where(x > 10)[0]"},
    {"category": "NumPy", "instruction": "Compute element-wise clipping on a NumPy tensor.", "input": "t = np.array([-2.5, 0.5, 3.2])", "output": "clipped = np.clip(t, 0.0, 1.0)"},
    {"category": "NumPy", "instruction": "Calculate the L2 Euclidean norm of a vector.", "input": "v = np.array([3.0, 4.0])", "output": "norm = np.linalg.norm(v)"},

    {"category": "Pandas", "instruction": "Filter a DataFrame for rows where age is over 30.", "input": "df with column 'age'", "output": "subset = df[df['age'] > 30]"},
    {"category": "Pandas", "instruction": "Group a DataFrame by 'department' and calculate mean 'salary'.", "input": "", "output": "grouped = df.groupby('department')['salary'].mean()"},
    {"category": "Pandas", "instruction": "Handle missing values by filling numeric columns with their median.", "input": "df with missing values", "output": "df.fillna(df.median(numeric_only=True), inplace=True)"},
    {"category": "Pandas", "instruction": "Convert a string column of dates into datetime objects in Pandas.", "input": "df['date_str']", "output": "df['date'] = pd.to_datetime(df['date_str'])"},
    {"category": "Pandas", "instruction": "Drop duplicate rows based on a specific column.", "input": "df with column 'user_id'", "output": "df_dedup = df.drop_duplicates(subset=['user_id'])"},
    {"category": "Pandas", "instruction": "Pivot a table to show total sales by region and product.", "input": "", "output": "pivot = df.pivot_table(index='region', columns='product', values='sales', aggfunc='sum')"},
    {"category": "Pandas", "instruction": "One-hot encode categorical features using Pandas.", "input": "df[['color', 'size']]", "output": "df_encoded = pd.get_dummies(df, columns=['color', 'size'], drop_first=True)"},

    {"category": "ML", "instruction": "Split features X and labels y into 80% train and 20% test sets.", "input": "", "output": "from sklearn.model_selection import train_test_split\\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"},
    {"category": "ML", "instruction": "Scale continuous features using StandardScaler in Scikit-Learn.", "input": "", "output": "from sklearn.preprocessing import StandardScaler\\nscaler = StandardScaler()\\nX_train_scaled = scaler.fit_transform(X_train)\\nX_test_scaled = scaler.transform(X_test)"},
    {"category": "ML", "instruction": "Train a Random Forest classifier with 100 estimators.", "input": "", "output": "from sklearn.ensemble import RandomForestClassifier\\nclf = RandomForestClassifier(n_estimators=100, random_state=42)\\nclf.fit(X_train, y_train)"},
    {"category": "ML", "instruction": "Compute classification precision, recall, and F1 score.", "input": "y_true, y_pred", "output": "from sklearn.metrics import classification_report\\nreport = classification_report(y_true, y_pred)"},
    {"category": "ML", "instruction": "Perform 5-fold cross-validation on a model.", "input": "model, X, y", "output": "from sklearn.model_selection import cross_val_score\\nscores = cross_val_score(model, X, y, cv=5, scoring='accuracy')"},
    {"category": "ML", "instruction": "Compute the ROC-AUC score for binary classification probabilities.", "input": "y_true, y_probs", "output": "from sklearn.metrics import roc_auc_score\\nauc = roc_auc_score(y_true, y_probs)"},
    {"category": "ML", "instruction": "Tune hyperparameters using GridSearchCV.", "input": "estimator, param_grid", "output": "from sklearn.model_selection import GridSearchCV\\ngrid = GridSearchCV(estimator, param_grid, cv=3, n_jobs=-1)\\ngrid.fit(X, y)"},

    {"category": "GenAI", "instruction": "Explain the concept of Low-Rank Adaptation (LoRA).", "input": "", "output": "LoRA freezes the pretrained model weights and injects trainable rank decomposition matrices A and B into Transformer layers, drastically reducing trainable parameters."},
    {"category": "GenAI", "instruction": "What is the difference between SFT and Pretraining?", "input": "", "output": "Pretraining learns general linguistic and world representations via unsupervised next-token prediction on massive corpora. SFT tunes model behavior on curated prompt-response pairs."},
    {"category": "GenAI", "instruction": "Why is the EOS token essential during LLM inference?", "input": "", "output": "The End-of-Sequence (EOS) token signals the generator to stop emitting tokens. Without it, generation continues until the maximum sequence length limit."},
    {"category": "GenAI", "instruction": "Define Perplexity in language model evaluation.", "input": "", "output": "Perplexity is the exponentiated average cross-entropy loss: PPL = exp(mean(CE_Loss)). Lower perplexity indicates higher predictive confidence."},
    {"category": "GenAI", "instruction": "What is QLoRA and how does it save GPU memory?", "input": "", "output": "QLoRA quantizes frozen base model weights to 4-bit NormalFloat (NF4) while attaching 16-bit LoRA adapter matrices, slashing memory while retaining full-precision gradient flow."},
    {"category": "GenAI", "instruction": "Explain why loss is masked on prompt tokens during SFT.", "input": "", "output": "Prompt masking ensures backpropagation updates weights only on the assistant's generated response tokens, preventing the model from memorizing prompt distributions."},
    {"category": "GenAI", "instruction": "What is Catastrophic Forgetting in model fine-tuning?", "input": "", "output": "Catastrophic forgetting occurs when aggressive fine-tuning on a narrow task overwrites the model's broader pretrained capabilities and commonsense reasoning."}
]

# Validation Pipeline
def validate_instruction_dataset(dataset: list[dict]) -> dict:
    \"\"\"Validates schema conformity, missing values, duplicates, and minimum lengths.\"\"\"
    required_keys = {"instruction", "output"}
    report = {
        "total_records": len(dataset),
        "valid_records": 0,
        "missing_fields": 0,
        "empty_outputs": 0,
        "duplicates": 0,
        "categories": {}
    }
    
    seen_instructions = set()
    for idx, item in enumerate(dataset):
        # 1. Key validation
        if not required_keys.issubset(item.keys()):
            report["missing_fields"] += 1
            continue
        # 2. Empty response validation
        if not item["instruction"].strip() or not item["output"].strip():
            report["empty_outputs"] += 1
            continue
        # 3. Deduplication check
        norm_inst = item["instruction"].strip().lower()
        if norm_inst in seen_instructions:
            report["duplicates"] += 1
            continue
        seen_instructions.add(norm_inst)
        
        # 4. Category tally
        cat = item.get("category", "General")
        report["categories"][cat] = report["categories"].get(cat, 0) + 1
        report["valid_records"] += 1
        
    return report

validation_report = validate_instruction_dataset(raw_instruction_corpus)
print("=" * 70)
print("INSTRUCTION DATASET AUDIT & VALIDATION SUMMARY")
print("=" * 70)
print(f"Total Ingested Records: {validation_report['total_records']}")
print(f"Valid Validated Records: {validation_report['valid_records']}")
print(f"Missing Fields:          {validation_report['missing_fields']}")
print(f"Empty Outputs:           {validation_report['empty_outputs']}")
print(f"Exact Duplicates:        {validation_report['duplicates']}")
print(f"Category Distribution:   {validation_report['categories']}")
print("=" * 70)
"""))

    # Part 6: Training, Validation, and Test Splits
    cells.append(("markdown", """# PART 6 — Training, Validation, and Test Splits

### 6.1 Principles of Leakage-Free Splitting
Splitting data for LLM fine-tuning requires strict isolation:
- **Random Splitting:** Acceptable only if examples are entirely independent and generated without shared templates.
- **Group-Based Splitting:** If multiple instruction pairs originate from the same documentation file or API class, all variations must reside in either the training, validation, or test split. Splitting them across sets introduces **Template Leakage**.
- **Test Set Quarantine:** The test set must remain locked during hyperparameter sweeps (learning rate, LoRA rank) to provide an unbiased benchmark of generalization.

---

### 6.2 Reproducible Stratified Splitting
We partition our 35-sample dataset into:
- **Training Set (70% — 25 samples):** Gradient updates during training.
- **Validation Set (15% — 5 samples):** Early stopping and hyperparameter tuning.
- **Test Set (15% — 5 samples):** Held-out final evaluation.
"""))

    # Code Cell 2: Splits Implementation
    cells.append(("code", """# Splitting dataset with category balance and strict reproducibility
from sklearn.model_selection import train_test_split

df_corpus = pd.DataFrame(raw_instruction_corpus)

# Stratified split on category to ensure all domains are represented
train_df, temp_df = train_test_split(
    df_corpus,
    test_size=10,
    random_state=42,
    stratify=df_corpus["category"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=5,
    random_state=42,
    stratify=temp_df["category"]
)

print("=" * 70)
print("DATASET PARTITION PROFILE")
print("=" * 70)
print(f"Training Set:   {len(train_df)} samples ({len(train_df)/len(df_corpus)*100:.1f}%)")
print(f"Validation Set: {len(val_df)} samples ({len(val_df)/len(df_corpus)*100:.1f}%)")
print(f"Test Set:       {len(test_df)} samples ({len(test_df)/len(df_corpus)*100:.1f}%)")
print("\\nCategory Balance across Splits:")
split_summary = pd.DataFrame({
    "Train": train_df["category"].value_counts(),
    "Val": val_df["category"].value_counts(),
    "Test": test_df["category"].value_counts()
}).fillna(0).astype(int)
print(split_summary)
print("=" * 70)
"""))

    # Part 7: Tokenization and Chat Templates
    cells.append(("markdown", """# PART 7 — Tokenization and Chat Templates

### 7.1 The Critical Role of Tokenizer Consistency
In language modeling, the tokenizer defines the model's vocabulary and maps arbitrary strings into numerical token indices:
- A pretrained model's embedding matrix $W_e$ has fixed dimensions $\\mathbb{R}^{V \\times d_{\\text{model}}}$.
- If a fine-tuning pipeline uses a different tokenizer, the token IDs will point to incorrect embedding vectors, resulting in immediate degradation.
- Special tokens (BOS, EOS, PAD) must have distinct, reserved IDs that never collide with normal text tokens.

---

### 7.2 Educational Word/Subword Tokenizer Implementation
To illuminate the mechanics of token IDs, special tokens, padding, truncation, and attention masks without external black-box libraries, we construct an educational vocabulary tokenizer below.
"""))

    # Code Cell 3: Educational Tokenizer
    cells.append(("code", """# Educational Vocabulary Tokenizer with Special Tokens & Chat Formatting
import re

class EducationalLLMTokenizer:
    \"\"\"Educational whitespace/punctuation tokenizer supporting special tokens and masking.\"\"\"
    def __init__(self):
        # Reserved special tokens
        self.pad_token = \"<|pad|>\"
        self.bos_token = \"<|begin_of_text|>\"
        self.eos_token = \"<|end_of_text|>\"
        self.unk_token = \"<|unk|>\"
        self.sys_token = \"<|system|>\"
        self.usr_token = \"<|user|>\"
        self.ast_token = \"<|assistant|>\"
        
        self.special_tokens = [
            self.pad_token, self.bos_token, self.eos_token, self.unk_token,
            self.sys_token, self.usr_token, self.ast_token
        ]
        
        self.vocab = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        self.inv_vocab = {idx: tok for tok, idx in self.vocab.items()}
        self.pad_token_id = self.vocab[self.pad_token]
        self.eos_token_id = self.vocab[self.eos_token]
        self.bos_token_id = self.vocab[self.bos_token]
        
    def _tokenize_text(self, text: str) -> list[str]:
        # Simple regex splitting on words and punctuation
        tokens = re.findall(r\"\\w+|[^\w\\s]\", text.lower())
        return tokens

    def build_vocab(self, texts: list[str], max_vocab_size: int = 250):
        \"\"\"Populates vocabulary with highest-frequency tokens.\"\"\"
        counts = {}
        for text in texts:
            for tok in self._tokenize_text(text):
                counts[tok] = counts.get(tok, 0) + 1
        
        # Sort by frequency
        sorted_tokens = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        for tok, _ in sorted_tokens:
            if len(self.vocab) >= max_vocab_size:
                break
            if tok not in self.vocab:
                idx = len(self.vocab)
                self.vocab[tok] = idx
                self.inv_vocab[idx] = tok

    def encode(self, text: str) -> list[int]:
        tokens = self._tokenize_text(text)
        return [self.vocab.get(t, self.vocab[self.unk_token]) for t in tokens]

    def decode(self, token_ids: list[int]) -> str:
        words = [self.inv_vocab.get(i, self.unk_token) for i in token_ids]
        return \" \".join(words)

    def format_chat(self, instruction: str, response: str = \"\") -> str:
        \"\"\"Serializes dialogue into ChatML representation.\"\"\"
        chat = f\"{self.sys_token} You are a helpful Python coding tutor. {self.eos_token} \"
        chat += f\"{self.usr_token} {instruction} {self.eos_token} \"
        chat += f\"{self.ast_token} \"
        if response:
            chat += f\"{response} {self.eos_token}\"
        return chat

# Build tokenizer on our dataset
all_texts = [ex[\"instruction\"] + \" \" + ex[\"output\"] for ex in raw_instruction_corpus]
tokenizer = EducationalLLMTokenizer()
tokenizer.build_vocab(all_texts, max_vocab_size=200)

sample_chat = tokenizer.format_chat(
    instruction=\"Write a Python function to check prime.\",
    response=\"def is_prime(n): return n > 1\"
)
sample_ids = tokenizer.encode(sample_chat)

print("=" * 70)
print("EDUCATIONAL TOKENIZER VERIFICATION")
print("=" * 70)
print(f"Vocabulary Size:          {len(tokenizer.vocab)} tokens")
print(f"Special Tokens:           {tokenizer.special_tokens}")
print(f"Formatted Chat Text:\\n  {sample_chat}")
print(f"Encoded Token IDs:\\n  {sample_ids}")
print(f"Decoded Round-Trip:\\n  {tokenizer.decode(sample_ids)}")
print("=" * 70)
"""))

    # Part 8: Tiny Language Model Training Demonstration
    cells.append(("markdown", """# PART 8 — Build a Tiny Language Model Training Demonstration

### 8.1 Purpose and Educational Framing
> [!IMPORTANT]
> The neural network implemented below is a lightweight educational language model designed to demonstrate next-token prediction, embedding lookups, teacher forcing, and loss minimization on a standard CPU. It is **not** a multi-billion-parameter LLM, but it illustrates the identical mathematical training mechanics employed when fine-tuning production models.

---

### 8.2 Model Architecture
Our educational language model consists of:
1. **Token Embedding Layer:** Maps token IDs to continuous dense vectors ($d_{\\text{embed}} = 32$).
2. **Dense Hidden Layer:** Simulates sequence context integration.
3. **Unembedding Output Head:** Projects representations to vocabulary logits ($V = \\text{vocab size}$) with Softmax activation.
"""))

    # Code Cell 4: Tiny Language Model in TensorFlow/Keras
    cells.append(("code", """# Lightweight Next-Token Prediction Model in TensorFlow/Keras
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Prepare sequence dataset from synthetic corpus
max_seq_len = 16
vocab_size = len(tokenizer.vocab)

def create_sequences_from_corpus(corpus, tokenizer, max_len=16):
    X, y = [], []
    for item in corpus:
        text = tokenizer.format_chat(item[\"instruction\"], item[\"output\"])
        tokens = tokenizer.encode(text)
        # Create sliding next-token pairs
        for i in range(1, min(len(tokens), max_len)):
            input_seq = tokens[:i]
            target_token = tokens[i]
            # Pad input sequence
            padded_input = [tokenizer.pad_token_id] * (max_len - len(input_seq)) + input_seq
            X.append(padded_input)
            y.append(target_token)
    return np.array(X, dtype=np.int32), np.array(y, dtype=np.int32)

X_train_seq, y_train_seq = create_sequences_from_corpus(train_df.to_dict('records'), tokenizer, max_seq_len)
X_val_seq, y_val_seq = create_sequences_from_corpus(val_df.to_dict('records'), tokenizer, max_seq_len)

# Lightweight Model Definition
tf.random.set_seed(42)
tiny_lm = keras.Sequential([
    layers.Input(shape=(max_seq_len,)),
    layers.Embedding(input_dim=vocab_size, output_dim=32, mask_zero=True, name=\"token_embeddings\"),
    layers.GlobalAveragePooling1D(name=\"context_pool\"),
    layers.Dense(64, activation=\"relu\", name=\"intermediate_dense\"),
    layers.Dense(vocab_size, activation=\"softmax\", name=\"lm_head\")
], name=\"TinyEducationalLM\")

tiny_lm.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss=\"sparse_categorical_crossentropy\",
    metrics=[\"accuracy\"]
)

print(tiny_lm.summary())

# Train for 8 epochs
history = tiny_lm.fit(
    X_train_seq, y_train_seq,
    validation_data=(X_val_seq, y_val_seq),
    epochs=8,
    batch_size=16,
    verbose=0
)

train_acc = history.history['accuracy'][-1]
val_acc = history.history['val_accuracy'][-1]
train_loss = history.history['loss'][-1]
val_loss = history.history['val_loss'][-1]

print("=" * 70)
print("TINY LANGUAGE MODEL TRAINING COMPLETE")
print("=" * 70)
print(f"Total Next-Token Training Samples:   {len(X_train_seq)}")
print(f"Total Next-Token Validation Samples: {len(X_val_seq)}")
print(f"Final Train Loss: {train_loss:.4f} | Train Accuracy: {train_acc*100:.2f}%")
print(f"Final Val Loss:   {val_loss:.4f} | Val Accuracy:   {val_acc*100:.2f}%")
print(f"Validation Perplexity: {np.exp(val_loss):.2f}")
print("=" * 70)
"""))

    return cells
