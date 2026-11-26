"""part03_text_feature_engineering.py
Week 11 Day 73 - Part 03:
Section 4: Advanced Text Feature Engineering:
4.1 Unstructured Text as Machine Learning Input
4.2 Text Cleaning & Regex Normalization
4.3 Handcrafted Linguistic & Structural Statistics
4.4 Bag-of-Words & CountVectorizer Parameters
4.5 Term Frequency–Inverse Document Frequency (TF-IDF)
4.6 Support Ticket Classification Pipeline & Evaluation
4.7 Model Interpretability & Class-Specific Vocabulary Coefficients
4.8 Text Feature Selection via Chi-Square (chi2)
4.9 Multimodal ColumnTransformer Fusion (Text + Metadata)
4.10 Limitations of Classical Text Feature Engineering
Code Cell 05: Text Preprocessing, Linguistic Statistics & Vectorization
Code Cell 06: Ticket Classification, Feature Importances & Multimodal Pipeline
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 4 Theory & Foundations
    md_sec4 = r"""# Section 4 — Advanced Text Feature Engineering

Unstructured text is the lifeblood of enterprise customer interactions, incident tickets, clinical narratives, and product reviews. Unlike tabular records where each feature occupies a predefined column with bounded numerical or categorical semantics, text consists of **variable-length sequences of discrete linguistic symbols**.

---

## 4.1 Text as High-Dimensional Sparse Input

```
+----------------------------------------------------------------------------------------------------+
|                                    TEXT FEATURE REPRESENTATION                                     |
+----------------------------------------------------------------------------------------------------+
| Level               Representation Mechanism                        Output Format                  |
+----------------------------------------------------------------------------------------------------+
| 1. Structural Stats Length, uppercase ratios, digit counts, regex   Dense O(10) numerical features |
| 2. Bag-of-Words     Token frequency counts (CountVectorizer)        Sparse O(10,000) integer matrix|
| 3. TF-IDF           Rarity-weighted normalized term importance       Sparse O(10,000) float matrix  |
| 4. N-Grams          Multi-word phrases ("error_code", "late_fee")   Expands vocabulary richness    |
+----------------------------------------------------------------------------------------------------+
```

---

## 4.2 Text Cleaning Principles: What to Keep vs. What to Drop

Early NLP workflows aggressively stripped all punctuation, digits, and casing. In production classification, **aggressive cleaning often discards the most informative predictive signals**:
- In fraud and phishing detection, URLs, uppercase ratios (`"URGENT"`), and exclamation points (`"!!!"`) correlate strongly with malicious intent.
- In technical support, digits and error codes (`"error 500"`, `"port 443"`) are the primary discriminative markers.
- **Rule:** Clean whitespace and control characters, normalize casing for bag-of-words vocabularies, but extract structural statistics (uppercase counts, punctuation counts, regex patterns) **before** lowercasing.

---

## 4.3 Bag-of-Words vs. Term Frequency–Inverse Document Frequency (TF-IDF)

1. **Bag-of-Words (`CountVectorizer`):** Represents document $d$ as a vector of term occurrence counts $\mathbf{x}_d = [c(t_1, d), \dots, c(t_V, d)]$.
   - *Limitation:* Ubiquitous stop words (`"the"`, `"and"`, `"is"`) achieve massive counts, dominating dot products without providing discriminative value.
2. **TF-IDF (`TfidfVectorizer`):** Balances local term frequency with global corpus specificity:
   $$
   \text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)
   $$
   Where:
   - $\text{TF}(t, d) = \frac{f_{t, d}}{\sum_{t' \in d} f_{t', d}}$ is the relative frequency of term $t$ in document $d$.
   - $\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$ is the inverse document frequency (smooth IDF in scikit-learn).
   - If a word appears in every support ticket (`"please"`, `"help"`), $\text{IDF} \approx \log(1) + 1 = 1.0$ (minimal weight). If a word appears only in refund tickets (`"rma"`, `"chargeback"`), $\text{IDF}$ is high, amplifying the term's discriminative leverage.

---

## 4.4 Multimodal ColumnTransformer Fusion

In real-world customer support platforms, tickets do not arrive in isolation; they carry structured metadata (customer segment, account tier, ticket age, priority).
- Scikit-learn's `ColumnTransformer` enables **multimodal feature fusion**:
  - Sparse text branch: `TfidfVectorizer(max_features=300)`
  - Categorical branch: `OneHotEncoder(handle_unknown='ignore')`
  - Numerical branch: `StandardScaler()` applied to message length and interaction counts.
- Downstream linear models or gradient boosters ingest the combined feature space simultaneously.
"""
    cells.append(("markdown", md_sec4))

    # Code Cell 5: Text Preprocessing & Linguistic Statistics
    code_text_prep = """# Code Cell 05: Text Preprocessing, Linguistic Statistics & Vectorization
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

print("=" * 85)
print("EXTRACTING HANDCRAFTED LINGUISTIC STATISTICS & TEXT NORMALIZATION")
print("=" * 85)

df_tickets_feat = df_tickets.copy()

# 1. Handcrafted Linguistic and Structural Text Statistics
def compute_text_statistics(text_series: pd.Series) -> pd.DataFrame:
    stats = pd.DataFrame()
    stats['char_count'] = text_series.apply(len)
    stats['word_count'] = text_series.apply(lambda s: len(s.split()))
    stats['avg_word_len'] = stats['char_count'] / np.maximum(stats['word_count'], 1)
    stats['uppercase_count'] = text_series.apply(lambda s: sum(1 for c in s if c.isupper()))
    stats['uppercase_ratio'] = stats['uppercase_count'] / np.maximum(stats['char_count'], 1)
    stats['digit_count'] = text_series.apply(lambda s: sum(1 for c in s if c.isdigit()))
    stats['exclamation_count'] = text_series.apply(lambda s: s.count('!'))
    stats['question_count'] = text_series.apply(lambda s: s.count('?'))
    stats['has_error_code'] = text_series.apply(lambda s: int(bool(re.search(r'error|code|port|500|403|443', s, re.I))))
    stats['has_financial_term'] = text_series.apply(lambda s: int(bool(re.search(r'\\$|charge|billed|invoice|refund|tax', s, re.I))))
    return stats

df_text_stats = compute_text_statistics(df_tickets_feat['message_text'])
df_tickets_feat = pd.concat([df_tickets_feat, df_text_stats], axis=1)

print(f"Dataset B Augmented with {df_text_stats.shape[1]} Structural Linguistic Features:")
print(df_tickets_feat[['ticket_id', 'ticket_category', 'char_count', 'word_count', 'uppercase_ratio', 'has_error_code', 'has_financial_term']].head(5).to_string(index=False))
print("-" * 85)

# 2. Vectorization: Bag-of-Words vs. TF-IDF
sample_corpus = df_tickets_feat['message_text'].head(100).tolist()

cv_unigram = CountVectorizer(stop_words='english', min_df=2)
X_bow = cv_unigram.fit_transform(sample_corpus)

tfidf_ngram = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2, max_features=250)
X_tfidf = tfidf_ngram.fit_transform(sample_corpus)

print("Vectorization Comparison on Sample Corpus:")
print(f"  CountVectorizer (Unigrams):  Shape = {X_bow.shape} | Non-zero entries: {X_bow.nnz}")
print(f"  TfidfVectorizer (Uni+Bigram): Shape = {X_tfidf.shape} | Sparse Matrix Density: {(X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1]))*100:.2f}%")
print(f"  Sample Extracted Bigrams:    {[feat for feat in tfidf_ngram.get_feature_names_out() if '_' in feat or ' ' in feat][:6]}")
print("=" * 85)

# Visualizing Word Count Distribution by Ticket Category (One chart per figure)
fig_wc, ax_wc = plt.subplots(figsize=(7, 4.5))
for cat in df_tickets_feat['ticket_category'].unique():
    subset = df_tickets_feat[df_tickets_feat['ticket_category'] == cat]
    ax_wc.hist(subset['word_count'], bins=15, alpha=0.5, label=cat)
ax_wc.set_title("Customer Support Ticket Word Count Distribution by Category")
ax_wc.set_xlabel("Word Count")
ax_wc.set_ylabel("Ticket Frequency")
ax_wc.legend(loc='upper right')
ax_wc.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_text_prep))

    # Code Cell 6: Ticket Classification & Multimodal Fusion
    code_text_pipeline = """# Code Cell 06: Ticket Classification, Feature Importances & Multimodal Pipeline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

print("=" * 85)
print("CUSTOMER SUPPORT TICKET CLASSIFICATION & MULTIMODAL FUSION")
print("=" * 85)

# 1. Day 1 Split: 80% Train, 20% Untouched Test
X_text_df = df_tickets_feat[['message_text', 'customer_segment', 'char_count', 'word_count', 'uppercase_ratio', 'has_error_code', 'has_financial_term']]
y_ticket_cat = df_tickets_feat['ticket_category'].values

X_tr_text, X_te_text, y_tr_text, y_te_text = train_test_split(
    X_text_df, y_ticket_cat, test_size=0.20, stratify=y_ticket_cat, random_state=GLOBAL_SEED
)

print(f"Training Text Set:  {len(X_tr_text):,} tickets (TF-IDF strictly fitted on this partition)")
print(f"Holdout Test Set:   {len(X_te_text):,} tickets (FROZEN)")
print("-" * 85)

# 2. Text-Only Pipeline (TF-IDF + Logistic Regression)
pipe_text_only = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2, max_features=300)),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

pipe_text_only.fit(X_tr_text['message_text'], y_tr_text)
preds_text_only = pipe_text_only.predict(X_te_text['message_text'])
acc_text_only = accuracy_score(y_te_text, preds_text_only)

# 3. Text Feature Selection Pipeline (TF-IDF -> Chi2 SelectKBest -> Logistic Regression)
pipe_text_select = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2, max_features=300)),
    ('chi2_sel', SelectKBest(score_func=chi2, k=100)),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

pipe_text_select.fit(X_tr_text['message_text'], y_tr_text)
preds_text_select = pipe_text_select.predict(X_te_text['message_text'])
acc_text_select = accuracy_score(y_te_text, preds_text_select)

# 4. Multimodal Fusion Pipeline (Text TF-IDF + Metadata OHE + Linguistic Stats Scaler)
multimodal_preprocessor = ColumnTransformer([
    ('text_branch', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), min_df=2, max_features=250), 'message_text'),
    ('meta_cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['customer_segment']),
    ('meta_num', StandardScaler(), ['char_count', 'word_count', 'uppercase_ratio', 'has_error_code', 'has_financial_term'])
])

pipe_multimodal = Pipeline([
    ('prep', multimodal_preprocessor),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

pipe_multimodal.fit(X_tr_text, y_tr_text)
preds_multimodal = pipe_multimodal.predict(X_te_text)
acc_multimodal = accuracy_score(y_te_text, preds_multimodal)

print("CLASSIFICATION ACCURACY BENCHMARK (Holdout Test Set):")
print(f"  1. Text-Only Pipeline (300 TF-IDF features):      Accuracy = {acc_text_only*100:.2f}%")
print(f"  2. Selected Text Pipeline (100 Chi2 features):     Accuracy = {acc_text_select*100:.2f}% (66% Dimension Reduction)")
print(f"  3. Multimodal Pipeline (Text + Metadata + Stats): Accuracy = {acc_multimodal*100:.2f}%")
print("-" * 85)

# Inspect Top Predictive Words per Category from Text-Only Model
vectorizer = pipe_text_only.named_steps['tfidf']
classifier = pipe_text_only.named_steps['clf']
feature_names = np.array(vectorizer.get_feature_names_out())

print("INTERPRETABLE VOCABULARY COEFFICIENTS (Top 3 Indicator Words per Class):")
for i, class_label in enumerate(classifier.classes_):
    top_indices = np.argsort(classifier.coef_[i])[-3:][::-1]
    top_terms = [f"{feature_names[idx]} (+{classifier.coef_[i][idx]:.2f})" for idx in top_indices]
    print(f"  {class_label:18s}: {', '.join(top_terms)}")
print("-" * 85)

# Visualizing Confusion Matrix (One chart per figure)
fig_cm, ax_cm = plt.subplots(figsize=(6.5, 5))
cm = confusion_matrix(y_te_text, preds_multimodal, labels=classifier.classes_)
im = ax_cm.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax_cm.set_title(f"Multimodal Ticket Classification Confusion Matrix (Acc = {acc_multimodal*100:.1f}%)")
fig_cm.colorbar(im)
tick_marks = np.arange(len(classifier.classes_))
ax_cm.set_xticks(tick_marks)
ax_cm.set_xticklabels(classifier.classes_, rotation=35, ha='right')
ax_cm.set_yticks(tick_marks)
ax_cm.set_yticklabels(classifier.classes_)

# Annotate cells with counts
for r in range(cm.shape[0]):
    for c in range(cm.shape[1]):
        ax_cm.text(c, r, format(cm[r, c], 'd'), ha="center", va="center",
                   color="white" if cm[r, c] > cm.max() / 2.0 else "black")

ax_cm.set_xlabel("Predicted Category")
ax_cm.set_ylabel("True Category")
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_text_pipeline))

    return cells
