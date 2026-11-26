"""
part05_categorical_datetime_text.py
Week 9 Day 57: Feature Engineering: Feature Creation, Transformation, and Practical Implementation
Covers:
- Part 9: Categorical Feature Encoding (Nominal vs Ordinal, OHE, Ordinal, Frequency, Rare Pooling, Out-of-Fold Target Encoding)
- Part 10: Date and Time Feature Engineering (Calendar Components, Elapsed Days, Cyclical Sine/Cosine, Point-in-Time Correctness)
- Part 11: Text Feature Engineering (Lexical Statistics, Keyword Flags, TF-IDF Vectorization, Preventing Vocabulary Leakage)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 9: Categorical Feature Encoding
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 9: Categorical Feature Encoding

Categorical variables represent qualitative or discrete states rather than continuous measurements. Machine learning algorithms operate on numerical vectors; hence, categorical attributes must be mathematically encoded.

### 1. Nominal vs. Ordinal Categories
* **Nominal Variables:** Categories possess no intrinsic mathematical ranking or distance metric (e.g., `neighborhood` $\in \{\text{Downtown, Suburbs, Uptown, Waterfront, Historic}\}$, `property_type` $\in \{\text{Single\_Family, Townhouse, Condo, Multi\_Family}\}$).
  * *Fatal Pitfall:* Applying naive integer label encoding (`Downtown`=0, `Suburbs`=1, `Uptown`=2) imposes a false mathematical topology: $0 < 1 < 2$ and $\text{Uptown} - \text{Suburbs} = \text{Suburbs} - \text{Downtown}$. A linear model will assume an artificial monotonic slope across unrelated neighborhoods!
* **Ordinal Variables:** Categories possess a strictly defined natural order, but the spacing between levels may not be uniform (e.g., `condition` $\in \{\text{Poor} < \text{Fair} < \text{Good} < \text{Very\_Good} < \text{Excellent}\}$).
  * *Correct Strategy:* Encode explicitly with ordered integers ($1, 2, 3, 4, 5$).

---

### 2. Comprehensive Encoding Taxonomy

| Encoding Method | Formulation / Mechanics | Ideal Use Case | Critical Vulnerability / Pitfall |
| :--- | :--- | :--- | :--- |
| **One-Hot Encoding (OHE)** | Binary indicator columns for each category level $\mathbb{I}(C = c_k)$. | Low cardinality nominal variables ($\le 15$ levels). | Dimensionality explosion for high-cardinality features; sparsity; dummy variable trap if unregularized. |
| **Ordinal Encoding** | Maps ordered levels to monotonic integers: $c_1 \mapsto 1, c_2 \mapsto 2, \dots$ | Truly ordered categories with documented ranking. | Destructive if applied to unordered nominal variables. |
| **Frequency / Count Encoding** | Replaces level with its empirical marginal probability $P(C = c_k) = \frac{n_k}{N}$. | Medium to high cardinality where popularity carries predictive signal. | Collides two completely different categories that happen to have the same frequency. |
| **Rare Category Pooling** | Groups categories with frequency $< \tau$ (e.g., $1\%$) into a single `'Other'` bucket. | High cardinality with long-tail rare levels. | Masks subtle niche signals if threshold $\tau$ is set too high. |
| **Out-of-Fold Target Encoding** | Replaces category with expected target value $\mathbb{E}[y \mid C = c_k]$ smoothed with global prior. | High-cardinality nominal variables (e.g., zip codes, product IDs). | **Catastrophic target leakage** if calculated globally without out-of-fold cross-validation and smoothing! |

---

### 3. Mathematical Formulation of Smoothed Target Encoding
For a category level $k$ with $n_k$ observations in training, empirical category mean $\bar{y}_k$, and global dataset target mean $\mu_y$, empirical Bayes smoothing prevents overfitting on small sample sizes via smoothing weight $m$:
$$\hat{S}_k = \frac{n_k \bar{y}_k + m \cdot \mu_y}{n_k + m}$$
* When $n_k \gg m$ (large sample), $\hat{S}_k \approx \bar{y}_k$ (relies on category data).
* When $n_k \to 0$ (rare category), $\hat{S}_k \approx \mu_y$ (shrinks safely to global prior).
"""))

    cells.append(("code", """# Categorical Encoding Implementations
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import KFold

# 1. One-Hot Encoding with handle_unknown='ignore'
ohe_cols = ['property_type']
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe_train = ohe.fit_transform(df_train[ohe_cols])
ohe_feature_names = ohe.get_feature_names_out(ohe_cols)
df_ohe_demo = pd.DataFrame(ohe_train, columns=ohe_feature_names, index=df_train.index)

print("=== 1. One-Hot Encoding Demo (First 5 Rows) ===")
display(df_ohe_demo.head(5))

# 2. Explicit Ordinal Encoding
condition_order = [['Poor', 'Fair', 'Good', 'Very_Good', 'Excellent']]
ord_enc = OrdinalEncoder(categories=condition_order)
ord_train = ord_enc.fit_transform(df_train[['condition']])
df_ord_demo = pd.DataFrame({'condition_raw': df_train['condition'], 'condition_ordinal': ord_train.flatten()})

print("\\n=== 2. Ordinal Encoding Demo (Distribution) ===")
print(df_ord_demo.value_counts(sort=False))

# 3. Frequency / Count Encoding
freq_map = df_train['neighborhood'].value_counts(normalize=True).to_dict()
freq_encoded = df_train['neighborhood'].map(freq_map)

print("\\n=== 3. Frequency Encoding Mapping ===")
for k, v in freq_map.items():
    print(f"Neighborhood '{k}': {v:.4f} ({v*100:.2f}%)")

# 4. Leakage-Free Out-of-Fold Smoothed Target Encoding
def get_oof_target_encoding(train_df, test_df, cat_col, target_col, n_splits=5, m_smoothing=10.0, seed=42):
    \"\"\"Calculates regularized out-of-fold target encoding to guarantee zero target leakage.\"\"\"
    train_encoded = np.zeros(len(train_df))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    global_mean = train_df[target_col].mean()
    
    # K-Fold Out-of-Fold computation for training data
    for tr_idx, val_idx in kf.split(train_df):
        fold_train = train_df.iloc[tr_idx]
        stats = fold_train.groupby(cat_col)[target_col].agg(['count', 'mean'])
        
        # Smoothed empirical Bayes formulation
        smoothed = (stats['count'] * stats['mean'] + m_smoothing * global_mean) / (stats['count'] + m_smoothing)
        mapping = smoothed.to_dict()
        
        train_encoded[val_idx] = train_df.iloc[val_idx][cat_col].map(mapping).fillna(global_mean)
        
    # Fit full mapping on entire train_df for application onto test_df
    full_stats = train_df.groupby(cat_col)[target_col].agg(['count', 'mean'])
    full_smoothed = (full_stats['count'] * full_stats['mean'] + m_smoothing * global_mean) / (full_stats['count'] + m_smoothing)
    full_mapping = full_smoothed.to_dict()
    
    test_encoded = test_df[cat_col].map(full_mapping).fillna(global_mean).values
    return train_encoded, test_encoded

oof_train_hood, oof_test_hood = get_oof_target_encoding(
    df_train, df_test, cat_col='neighborhood', target_col='sale_price', m_smoothing=20.0
)

print("\\n=== 4. Out-of-Fold Smoothed Target Encoding Demo ===")
oof_sample = pd.DataFrame({
    'neighborhood': df_train['neighborhood'].head(5),
    'sale_price': df_train['sale_price'].head(5),
    'oof_target_encoded': oof_train_hood[:5]
})
display(oof_sample.round(2))
"""))

    # -------------------------------------------------------------------------
    # PART 10: Date and Time Feature Engineering
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 10: Date and Time Feature Engineering & Cyclical Harmonics

Raw timestamps (e.g., `2024-07-15 14:32:00`) cannot be ingested directly into regression algorithms. If treated as arbitrary integers (Unix epoch seconds), linear models assume an unbounded linear trend across time, failing to capture seasonal, monthly, weekly, and holiday patterns.

### 1. Calendar Decomposition
* **Year:** Captures macroeconomic cycles, inflation, and multi-year structural market appreciation.
* **Month / Quarter:** Captures real estate seasonality (peak spring/summer buying season vs winter slowdowns).
* **Day of Week:** Captures transaction execution patterns (weekdays vs weekend open houses).
* **Is Month End / Is Quarter End:** Captures institutional corporate closing deadlines.

### 2. Elapsed Duration & Point-in-Time Causality
* **Transaction Elapsed Days:** Number of days between a transaction date and a fixed historical reference anchor ($t_i - t_0$).
* **Effective Age at Sale:** Property age at transaction time: $\text{Age} = \text{sale\_year} - \text{build\_year}$.
* **Causality Enforcement:** Never compute rolling or temporal aggregations using future timestamps! Always enforce $t_{\text{feature}} < t_{\text{prediction}}$.

---

### 3. The Geometry of Cyclical Features: Sine & Cosine Harmonics
A severe pitfall occurs when treating cyclical features like month ($1, 2, \dots, 12$) as standard numerical numbers:
* December ($12$) and January ($1$) are temporally adjacent (separated by only 1 day).
* However, in Euclidean distance: $|12 - 1| = 11$, creating an artificial massive distance jump at the calendar boundary.

To preserve the circular geometry of time, we project periodic variables onto the unit circle using **orthogonal harmonic sine and cosine pairs**:
$$x_{\sin} = \sin\left(\frac{2\pi \cdot t}{T}\right), \quad x_{\cos} = \cos\left(\frac{2\pi \cdot t}{T}\right)$$
where $T$ is the period length ($T = 12$ for months, $T = 7$ for days of the week, $T = 24$ for hours of the day).

On the unit circle:
$$\text{dist}^2 = (\sin(2\pi \cdot 12/12) - \sin(2\pi \cdot 1/12))^2 + (\cos(2\pi \cdot 12/12) - \cos(2\pi \cdot 1/12))^2$$
December ($12/12 \equiv 0$) and January ($1/12$) are directly adjacent in 2D Euclidean space.
"""))

    cells.append(("code", """# Temporal Feature Engineering & Cyclical Harmonic Encoding
print("=== Engineering Temporal & Cyclical Features ===")

# Reference dataset baseline origin
REF_DATE = pd.Timestamp("2023-01-01")

def engineer_temporal_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df_out = df_in.copy()
    dates = pd.to_datetime(df_out['sale_date'])
    
    # 1. Calendar Components
    df_out['sale_year'] = dates.dt.year
    df_out['sale_month'] = dates.dt.month
    df_out['sale_day'] = dates.dt.day
    df_out['sale_dayofweek'] = dates.dt.dayofweek
    df_out['sale_quarter'] = dates.dt.quarter
    df_out['is_weekend'] = dates.dt.dayofweek.isin([5, 6]).astype(int)
    df_out['is_month_end'] = dates.dt.is_month_end.astype(int)
    
    # 2. Elapsed Duration (Days from fixed 2023-01-01 baseline)
    df_out['days_since_ref'] = (dates - REF_DATE).dt.days
    
    # 3. Cyclical Harmonic Sine/Cosine Transformations
    # Month of year (Period T = 12)
    df_out['month_sin'] = np.sin(2.0 * np.pi * df_out['sale_month'] / 12.0)
    df_out['month_cos'] = np.cos(2.0 * np.pi * df_out['sale_month'] / 12.0)
    
    # Day of week (Period T = 7)
    df_out['dow_sin'] = np.sin(2.0 * np.pi * df_out['sale_dayofweek'] / 7.0)
    df_out['dow_cos'] = np.cos(2.0 * np.pi * df_out['sale_dayofweek'] / 7.0)
    
    return df_out

df_train_temporal = engineer_temporal_features(df_train)

temporal_cols = [
    'sale_date', 'sale_year', 'sale_month', 'days_since_ref',
    'month_sin', 'month_cos', 'dow_sin', 'dow_cos'
]

print("--- Temporal & Cyclical Harmonic Features (First 5 Rows) ---")
display(df_train_temporal[temporal_cols].head(5).round(4))

# Verification of Cyclical Closeness: Dec (12) vs Jan (1)
dec_sin, dec_cos = np.sin(2*np.pi*12/12), np.cos(2*np.pi*12/12)
jan_sin, jan_cos = np.sin(2*np.pi*1/12), np.cos(2*np.pi*1/12)
jun_sin, jun_cos = np.sin(2*np.pi*6/12), np.cos(2*np.pi*6/12)

dist_dec_jan = np.sqrt((dec_sin - jan_sin)**2 + (dec_cos - jan_cos)**2)
dist_dec_jun = np.sqrt((dec_sin - jun_sin)**2 + (dec_cos - jun_cos)**2)

print(f"\\nEuclidean Distance (Harmonic Space) Dec vs Jan: {dist_dec_jan:.4f} (Very Close)")
print(f"Euclidean Distance (Harmonic Space) Dec vs Jun: {dist_dec_jun:.4f} (Opposite Poles)")
"""))

    # -------------------------------------------------------------------------
    # PART 11: Text Feature Engineering
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 11: Text Feature Engineering & Preventing Vocabulary Leakage

Tabular business datasets frequently contain unstructured text fields: property listing remarks, customer support notes, product descriptions, or user feedback. Extracting structured numerical representations unlocks rich latent signal.

### 1. Lexical & Surface Statistics
Surface statistics capture listing quality, marketing effort, and listing urgency:
* **Character Length (`char_count`):** Total length of listing description.
* **Word Count (`word_count`):** Total tokens in description.
* **Average Word Length:** Ratio of characters to words.
* **Exclamation Marks (`exclamation_count`):** Indicator of high marketing enthusiasm.
* **Uppercase Characters (`uppercase_count`):** Indicator of emphatic capital letters.

### 2. Domain Keyword Flags
Boolean indicators detecting high-value architectural attributes:
* `has_pool`, `has_renovated`, `has_luxury`, `has_view`, `has_spacious`, `has_garage`.

---

### 3. Bag-of-Words and TF-IDF Representation
* **CountVectorizer:** Counts token occurrences in document $d$: $\text{TF}(t, d)$.
* **TfidfVectorizer:** Scales term frequency by inverse document frequency to downweight common English words:
  $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \cdot \ln\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

### 4. Preventing Vocabulary & Document Frequency Leakage
> **CRITICAL PIPELINE RULE:** Vectorizers must be fitted **EXCLUSIVELY on the training partition**. Fitting on the combined dataset leaks test vocabulary and alters inverse document frequencies, violating strict test set isolation.
"""))

    cells.append(("code", """# Unstructured Text Feature Extraction & TF-IDF Vectorization
from sklearn.feature_extraction.text import TfidfVectorizer

print("=== Extracting Text Features from Property Descriptions ===")

def extract_text_surface_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df_out = df_in.copy()
    desc = df_out['description'].fillna("")
    
    # 1. Lexical Surface Statistics
    df_out['text_char_len'] = desc.str.len()
    df_out['text_word_cnt'] = desc.str.split().str.len()
    df_out['text_avg_word_len'] = df_out['text_char_len'] / (df_out['text_word_cnt'] + 1e-5)
    df_out['text_exclamation_cnt'] = desc.str.count('!')
    df_out['text_upper_cnt'] = desc.apply(lambda s: sum(1 for c in s if c.isupper()))
    
    # 2. Domain Keyword Indicators
    for kw in ['luxury', 'pool', 'renovated', 'view', 'spacious', 'garage']:
        df_out[f'kw_{kw}'] = desc.str.lower().str.contains(kw, regex=False).astype(int)
        
    return df_out

df_train_text = extract_text_surface_features(df_train)
df_test_text = extract_text_surface_features(df_test)

text_surface_cols = [
    'text_char_len', 'text_word_cnt', 'text_exclamation_cnt',
    'kw_luxury', 'kw_pool', 'kw_renovated', 'kw_view'
]

print("--- Text Surface Features (First 5 Training Records) ---")
display(df_train_text[text_surface_cols].head(5))

# 3. TF-IDF Vectorization with Leakage-Free Isolation
tfidf = TfidfVectorizer(max_features=10, stop_words='english', lowercase=True)

# Fit EXCLUSIVELY on training descriptions
X_train_tfidf = tfidf.fit_transform(df_train['description'].fillna(""))
# Transform test descriptions using training vocabulary
X_test_tfidf = tfidf.transform(df_test['description'].fillna(""))

tfidf_feature_names = [f"tfidf_{w}" for w in tfidf.get_feature_names_out()]
df_tfidf_sample = pd.DataFrame(X_train_tfidf.toarray(), columns=tfidf_feature_names, index=df_train.index)

print("\\n--- Learned Top 10 TF-IDF Terms & Sample Vectors ---")
print("Learned Vocabulary:", tfidf.get_feature_names_out().tolist())
display(df_tfidf_sample.head(5).round(3))
"""))

    return cells
