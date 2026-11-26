"""
part08_text_representations_and_sparse.py
PART 9 — Text Feature Representation
Lexical Engineering, TF-IDF Vectorization, N-Grams, Sparse vs. Dense Memory Dynamics, and ColumnTransformer Integration
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Text Representations in Tabular ML and Sparse Matrices
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART 9 — Text Feature Representation

---

## 1. Bridging Unstructured Text with Tabular Machine Learning

In enterprise applications, tabular transaction records frequently include free-form text strings: customer notes, transaction memos, merchant descriptions, or customer service tickets (`customer_description`).

Rather than treating text as a separate deep learning modality requiring heavy transformers (e.g., BERT), tabular machine learning relies on **sparse term-frequency representations and lexical surface features**:
- **Lexical Metadata Features:** Character count, word count, digit ratio, uppercase character ratio, specific alert keyword counts.
- **Sparse N-Gram Vectorization:** TF-IDF matrices capturing unigrams and bigrams.

---

## 2. The Mathematics of Term Frequency - Inverse Document Frequency (TF-IDF)

Given document $d \in \mathcal{D}$ and term $t$:

$$
\text{TF}(t, d) = \frac{f_{t, d}}{\sum_{t' \in d} f_{t', d}}
$$

$$
\text{IDF}(t, \mathcal{D}) = \ln\left(\frac{1 + |\mathcal{D}|}{1 + |\{d \in \mathcal{D} : t \in d\}|}\right) + 1
$$

$$
\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t, \mathcal{D})
$$

The resulting vector is $L_2$-normalized: $\mathbf{v}_{\text{norm}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$.

### Vocabulary Governance:
- **`min_df=5`:** Discards terms occurring in fewer than 5 documents (eliminates typographical noise and unique identifiers).
- **`max_df=0.85`:** Discards terms occurring in more than $85\%$ of documents (eliminates domain stop-words like `'purchase'`).
- **`ngram_range=(1, 2)`:** Captures bi-grams like `'wire transfer'` or `'gift card'` where word order reverses semantic meaning.

---

## 3. The Sparse vs. Dense Memory Reality

A real-world vocabulary may span $V = 50,000$ terms across $N = 100,000$ records.

### The Dense Array Trap:
A dense 2D floating-point NumPy array stores $N \times V$ 64-bit floats:
$$
\text{RAM} = 100,000 \times 50,000 \times 8 \ \text{bytes} = 40,000,000,000 \ \text{bytes} \approx 37.25 \ \text{GB}
$$
Calling `.toarray()` on such a matrix causes an immediate `MemoryError` and crashes the production Python process.

### The Compressed Sparse Row (CSR) Salvation:
Since an average transaction memo contains only $6$ active terms, the matrix is $99.988\%$ sparse. A `scipy.sparse.csr_matrix` stores only non-zero values, column indices, and row pointers:
$$
\text{RAM}_{\text{CSR}} \approx (100,000 \times 6) \times (8 + 4) \ \text{bytes} + (100,001 \times 4) \ \text{bytes} \approx 7.6 \ \text{MB}
$$
**A 5,000-fold reduction in memory footprint!**
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Text Feature Engineering and TF-IDF Vectorization
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# EXTRACTING LEXICAL AND TF-IDF TEXT REPRESENTATIONS
# =============================================================================

# 1. Lexical Surface Feature Engineering Function
def extract_lexical_features(text_series: pd.Series) -> pd.DataFrame:
    """
    Extract deterministic surface metadata features from raw text strings.
    """
    out = pd.DataFrame(index=text_series.index)
    s = text_series.fillna("").astype(str)
    
    out['text_char_count'] = s.str.len()
    out['text_word_count'] = s.str.split().str.len()
    out['text_digit_count'] = s.str.count(r'\d')
    out['text_uppercase_count'] = s.str.count(r'[A-Z]')
    
    # Specific financial alert keyword triggers
    alert_keywords = ['urgent', 'wire', 'overseas', 'crypto', 'unauthorized', 'emergency', 'luxury']
    pattern = r'\b(' + '|'.join(alert_keywords) + r')\b'
    out['alert_keyword_count'] = s.str.lower().str.count(pattern)
    out['has_alert_keyword'] = (out['alert_keyword_count'] > 0).astype(int)
    
    return out

# Extract lexical features
X_lex_train = extract_lexical_features(df_train['customer_description'])
X_lex_val = extract_lexical_features(df_val['customer_description'])

# 2. Fitting TF-IDF Vectorizer Strictly on Training Set
tfidf_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.85,
    max_features=80, # Cap at top 80 most informative n-grams
    lowercase=True,
    stop_words='english'
)

# Fit strictly on train!
X_tfidf_sparse_train = tfidf_vectorizer.fit_transform(df_train['customer_description'])
X_tfidf_sparse_val = tfidf_vectorizer.transform(df_val['customer_description'])

# Memory comparison
mem_sparse_mb = get_memory_usage_mb(X_tfidf_sparse_train)
# Calculate hypothetical dense memory for 24,500 x 80 floats (or full vocabulary)
mem_dense_mb = (X_tfidf_sparse_train.shape[0] * X_tfidf_sparse_train.shape[1] * 8) / (1024 ** 2)

print("=" * 80)
print("TEXT REPRESENTATION AND MEMORY PROFILE")
print("=" * 80)
print(f"TF-IDF Matrix Shape (Train) : {X_tfidf_sparse_train.shape[0]:,} rows x {X_tfidf_sparse_train.shape[1]} columns")
print(f"Matrix Sparsity             : {(1.0 - X_tfidf_sparse_train.nnz / (X_tfidf_sparse_train.shape[0] * X_tfidf_sparse_train.shape[1])) * 100:.2f}% zeros")
print(f"Sparse CSR Memory Footprint : {mem_sparse_mb:.3f} MB")
print(f"Equivalent Dense Memory     : {mem_dense_mb:.3f} MB")
print(f"\nSample Learned Vocabulary Tokens (out of {len(tfidf_vectorizer.get_feature_names_out())}):")
print(tfidf_vectorizer.get_feature_names_out()[:20])

print("\nLexical Features Summary (Training Split):")
print(X_lex_train.describe().round(2))
'''))

    return cells
