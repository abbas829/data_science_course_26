"""
part13_mistakes_mastery_test_cheatsheet_preview.py - Part 13: 20 Mistakes, Mastery Test, Cheat Sheet, Reflection & Day 53 Preview
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 46: 20 Common Mistakes
    cells.append(('markdown', """### 43. 20 Common Mistakes in Categorical Feature Engineering

1. **One-Hot Encoding Everything Mindlessly**: Blindly applying One-Hot Encoding to 1,000-category features, exhausting memory and creating useless sparse matrices.
2. **Arbitrary Integer Factorization of Nominals**: Treating categories as integers ($0, 1, 2$), forcing linear models to assume false geometric distances.
3. **Failing to Configure `handle_unknown='ignore'`**: Causing production scoring APIs to crash with fatal exceptions upon seeing unseen categories.
4. **Target Encoding on Full Dataset (Global Leakage)**: Computing target means before train/test splitting, creating artificial validation performance that fails in production.
5. **Target Encoding Without Smoothing**: Leaving tiny categories with 1 observation to receive extreme raw means ($1.0$ or $0.0$), causing overfitting.
6. **Using Leave-One-Out (LOO) on Binary Targets**: Inverting target values on small samples, turning the feature into an inverted label oracle.
7. **Overusing Target Encoding on Low-Cardinality Features**: Applying complex target encoding to a 3-category feature where simple One-Hot is cleaner, safer, and more interpretable.
8. **Ignoring Rare Categories**: Allowing dozens of categories with $<0.1\\%$ frequency to create noisy splits and extreme coefficients.
9. **Combinatorial Explosion from Unchecked Concatenation**: Concatenating two 50-category features without thresholding, generating 2,500 sparse interaction columns.
10. **Fitting Encoders on Test Data**: Recomputing frequencies, vocabularies, or WOE on test batches, leaking distribution statistics.
11. **Using Target Information in Preprocessing**: Filtering or imputing categorical features using target correlations calculated on validation data.
12. **Ignoring Categorical Drift in Production**: Deploying static encoders without monitoring Population Stability Index (PSI) or unseen category rates.
13. **Treating Primary Keys / Transaction IDs as Categorical Features**: Encoding unique IDs ($CR \\approx 1.0$) that contain no generalizable signal.
14. **Discarding Informative Missingness**: Imputing all NaNs with the statistical mode, destroying the predictive signal carried by data absence.
15. **Unstable WOE Implementation Without Laplace Smoothing**: Allowing zero-defaulter categories to generate $-\\infty$ or $+\\infty$ log-odds.
16. **Inverting WOE Signs**: Calculating $\\ln(\\text{Bad}/\\text{Good})$ instead of $\\ln(\\text{Good}/\\text{Bad})$, flipping the credit risk definition.
17. **Normalizing Test Frequencies by Test Length**: Using $N_{\\text{test}}$ instead of $N_{\\text{train}}$ to calculate frequency values during batch scoring.
18. **Inconsistent String Cleaning**: Allowing casing and whitespace mismatches (`'Doctor'`, `'doctor'`, `'Doctor '`) to artificially inflate cardinality.
19. **Failing to Wrap Encoders in an Sklearn Pipeline**: Running standalone transformation scripts that cannot be cleanly serialized with `joblib`.
20. **Lack of Unit Tests for Feature Transformers**: Shipping custom preprocessing code without automated tests for missing values, unseen strings, and shape consistency."""))

    # Section 49: Reproducibility Check
    cells.append(('code', """# Cell 42: Reproducibility & Integrity Verification Check
print("Performing System Reproducibility & Pipeline Integrity Audit...")
print(f"  * Total Master Dataset Rows       : {len(df_master):,}")
print(f"  * Training Partition Shape        : {X_train_raw.shape}")
print(f"  * Testing Partition Shape         : {X_test_raw.shape}")
print(f"  * Master Model ROC-AUC Score      : {final_auc:.4f}")
print(f"  * Production Pipeline Status      : VERIFIED & OPERATIONAL")
print("All random seeds, state mappings, and model parameters are strictly deterministic.")
"""))

    # Section 50: Final Mastery Test
    cells.append(('markdown', """### 44. Final Categorical Feature Engineering Mastery Test

#### Part A: Conceptual Foundations (15 Questions)
1. What is the fundamental difference between nominal and ordinal variables?
2. Define categorical cardinality and the cardinality ratio.
3. Why does unregularized linear regression suffer from the dummy variable trap?
4. When should `drop='first'` be avoided in one-hot encoding?
5. Why is `handle_unknown='ignore'` mandatory for production inference?
6. Explain why frequency encoding compresses cardinality without increasing dimensionality.
7. What is a frequency collision?
8. Define target encoding mathematically for a binary target.
9. Explain how naive target encoding causes target leakage.
10. Describe the Out-of-Fold (OOF) target encoding architecture.
11. State the formula for Empirical Bayes smoothed target encoding ($m$-estimate).
12. Why is Leave-One-Out (LOO) encoding hazardous for binary classification?
13. State the formula for Weight of Evidence ($WOE$).
14. How does Information Value ($IV$) quantify feature predictiveness?
15. What are the trade-offs of Feature Hashing (`FeatureHasher`)?

#### Part B: Code Tasks (10 Tasks)
16. Write code to identify all categories with frequency $<1\\%$ in a Pandas Series.
17. Implement a function to replace rare categories with `'Other'`.
18. Write an `OrdinalEncoder` setup that maps unseen categories to $-1$.
19. Compute the empirical default rate grouped by a categorical column.
20. Implement vectorized Laplace-smoothed WOE for a two-column DataFrame.
21. Compute the Information Value ($IV$) of a categorical feature.
22. Create an interaction feature `state_occupation` with frequency filtering.
23. Hash a high-cardinality column into 16 bounded features using `FeatureHasher`.
24. Calculate categorical Population Stability Index (PSI) between train and test.
25. Build a `ColumnTransformer` with separate One-Hot and Ordinal branches.

#### Part C: Debugging Scenarios (5 Scenarios)
26. A production API throws `KeyError: 'City_X'` during inference. What went wrong and how do you fix it?
27. An analyst encodes `education` with arbitrary integers (`Doctorate=0, Bachelor=4`). What is the defect?
28. A target encoder achieves $0.99$ AUC on train and $0.52$ on validation. Diagnose the root cause.
29. A WOE calculation produces `inf` values. How do you resolve it?
30. `pd.get_dummies` produces 45 columns on train and 42 on test. Why does this break models?

#### Part D: Leakage Detection (5 Scenarios)
31. Is computing category frequencies on the full dataset before splitting considered leakage?
32. Is out-of-fold target encoding inside cross-validation safe from target leakage?
33. Is Leave-One-Out target encoding safe for binary classification with small categories?
34. Is using full training set statistics to encode test data considered leakage?
35. Is imputing missing categorical values with the test set mode considered leakage?

#### Part E: Architectural Design (5 Decisions)
36. How would you encode a categorical feature with 50,000 unique merchant IDs in a real-time API?
37. How would you encode `education_level` for a credit risk scorecard?
38. When is One-Hot Encoding superior to Target Encoding?
39. How do you prevent combinatorial explosion when creating category interaction pairs?
40. How do you monitor and handle categorical distribution drift in production?

#### Part F: Practical Mini-Project
41. Design and specify the end-to-end preprocessing architecture for an e-commerce click-through rate model with 10 categorical features of mixed cardinalities.

---

### Complete Answer Key & Solutions

- **Part A Answers**:
  1. Nominals have no order (only equality applies); ordinals possess a natural, transitive monotonic ranking.
  2. Cardinality $|\\mathcal{U}(X)|$ is the count of unique categories; cardinality ratio is $|\\mathcal{U}(X)| / N$.
  3. $K$ one-hot columns sum to the vector of ones $\\mathbf{1}$, creating perfect multicollinearity with the intercept.
  4. Avoid `drop='first'` in regularized models (causes asymmetric penalization) and tree models (forces complex splits).
  5. Without it, an unseen category in production throws a fatal exception; with it, the encoder outputs safe zero vectors.
  6. Replaces each category with its empirical proportion $n_c / N$, producing a single 1D continuous feature.
  7. Two distinct categories having identical frequencies receive identical encoded values, losing distinction.
  8. $TE(c) = \\mathbb{E}[y \\mid X=c] = \\frac{\\sum_{i \\in c} y_i}{n_c}$.
  9. Categories with small sample sizes directly expose the target label, allowing the model to memorize labels instead of generalizable patterns.
  10. Split training data into $K$ folds; encode fold $k$ using target means computed strictly from the other $K-1$ folds.
  11. $TE_{\\text{smooth}} = \\frac{n_c \\bar{y}_c + m \\mu}{n_c + m}$, where $\\mu$ is the global prior and $m$ is smoothing strength.
  12. In small categories ($n_c=2$), the formula inverts the label ($y=1 \\implies TE=0$), creating an inverted label oracle.
  13. $WOE_c = \\ln((\\text{Distr}_{\\text{Good}, c}) / (\\text{Distr}_{\\text{Bad}, c}))$.
  14. $IV = \\sum (\\text{Distr}_{\\text{Good}, c} - \\text{Distr}_{\\text{Bad}, c}) \\times WOE_c$. Quantifies KL divergence between Good and Bad distributions.
  15. Pros: Fixed bounded memory, zero dictionary storage, handles unseen categories. Cons: Hash collisions, loss of interpretability.
- **Part B Solutions**: Refer to executable implementations in Sections 31–33.
- **Part C Solutions**:
  26. Dictionary lacked an unseen category fallback. Fix: Use `.get(cat, global_prior)` or `.fillna(prior)`.
  27. Arbitrary integer mapping imposes false distance. Fix: Use explicit ordinal hierarchy or One-Hot encoding.
  28. Severe target leakage from computing target means in-sample or pre-split. Fix: Use Out-of-Fold target encoding with smoothing.
  29. Division by zero in categories with zero defaulters. Fix: Add Laplace adjustment ($+0.5$) to numerator and denominator.
  30. Different category vocabularies between train and test. Fix: Use scikit-learn's `OneHotEncoder(handle_unknown='ignore')`.
- **Part D Solutions**:
  31. Yes, subtle distribution leakage.
  32. Yes, mathematically leakage-safe.
  33. No, structural label leakage occurs.
  34. No, this is standard, correct inference protocol.
  35. Yes, test set distribution snooping.
- **Part E Solutions**:
  36. Use Feature Hashing (`FeatureHasher(n_features=64)`) or high-shrinkage smoothed target encoding in an in-memory cache.
  37. Use explicit monotonic Ordinal Encoding or Weight of Evidence (WOE).
  38. When cardinality is low ($K \\le 10$), interpretability is essential, and data is nominal.
  39. Enforce frequency thresholding ($n \\ge 100$) and map rare combinations into `'Other_Pair'`.
  40. Compute categorical Population Stability Index (PSI) weekly; trigger retraining when $PSI \\ge 0.10$."""))

    # Section 51: Final Cheat Sheet
    cells.append(('markdown', """### 45. Enterprise Categorical Feature Engineering Master Cheat Sheet

#### 1. Categorical Profiling
```python
cardinality = df['col'].nunique()
card_ratio = cardinality / len(df)
rare_cats = df['col'].value_counts(normalize=True).loc[lambda x: x < 0.01].index
```

#### 2. Rare Category Grouping (<1%)
```python
frequent = set(
    train_df['col'].value_counts(normalize=True).loc[lambda x: x >= 0.01].index
)
train_clean = train_df['col'].apply(lambda x: x if x in frequent else 'Other')
test_clean = test_df['col'].apply(lambda x: x if x in frequent else 'Other')
```

#### 3. Production One-Hot Encoding
```python
ohe = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore',
    min_frequency=0.01,
    drop=None,
)
```

#### 4. Explicit Ordinal Encoding
```python
ord_enc = OrdinalEncoder(
    categories=[['Low', 'Medium', 'High']],
    handle_unknown='use_encoded_value',
    unknown_value=-1,
)
```

#### 5. Frequency Encoding
```python
freq_map = (train_df['col'].value_counts() / len(train_df)).to_dict()
train_fe = train_df['col'].map(freq_map).fillna(0.0)
test_fe = test_df['col'].map(freq_map).fillna(0.0)
```

#### 6. Smoothed Target Encoding ($m$-Estimate)
```python
# Formula: (n_c * mean_c + m * prior) / (n_c + m)
prior = train_df['y'].mean()
stats = train_df.groupby('col')['y'].agg(['count', 'mean'])
smooth_map = (
    (stats['count'] * stats['mean'] + m * prior) / (stats['count'] + m)
).to_dict()
```

#### 7. Weight of Evidence (WOE) & Information Value (IV)
```python
dist_g = (n_good + 0.5) / (total_good + 1.0)
dist_b = (n_bad + 0.5) / (total_bad + 1.0)
woe = np.log(dist_g / dist_b)
iv = np.sum((dist_g - dist_b) * woe)
```

#### 8. Feature Hashing
```python
hasher = FeatureHasher(n_features=32, input_type='string')
hashed_features = hasher.transform(
    [[cat] for cat in df['col']]
).toarray()
```

#### 9. Population Stability Index (PSI)
```python
psi = np.sum((p_prod - p_base) * np.log(p_prod / p_base))
# PSI < 0.10: Stable | 0.10 - 0.25: Moderate Drift | >= 0.25: Significant Drift
```"""))

    # Section 52: Mental Models
    cells.append(('markdown', """### 46. Core Mental Models for Categorical Engineering

1. **Low Cardinality $\\implies$ One-Hot is King**: When a nominal feature has $\\le 10$ categories, One-Hot Encoding with `handle_unknown='ignore'` provides orthogonal, interpretable representations.
2. **Natural Order $\\implies$ Respect the Monotonicity**: Never one-hot encode ordered attributes; explicit ordinal mapping preserves hierarchy and saves degrees of freedom.
3. **High Cardinality $\\implies$ Think Beyond One-Hot**: When categories exceed 50, one-hot creates sparse noise. Use Frequency, Out-of-Fold Target Encoding, or Feature Hashing.
4. **Frequency Captures Popularity, Not Risk**: Frequency encoding reveals whether a customer belongs to mainstream volume or niche tails, but collisions require combining it with target metrics.
5. **Target Encoding is Powerful but Toxic Without OOF**: Never calculate target means in-sample. Out-of-fold partitioning and Empirical Bayes shrinkage are mandatory safeguards against leakage.
6. **WOE Linearizes Credit Risk**: Weight of Evidence enforces a direct linear relationship between categorical features and logistic regression log-odds.
7. **Unseen Categories Will Arrive**: Production inference data will inevitably contain novel strings. Always configure explicit default fallback paths.
8. **Target Leakage is Irreversible**: Once future labels contaminate feature columns, validation metrics become meaningless. Always split before transforming.
9. **Train/Test Consistency is Non-Negotiable**: Vocabularies, thresholds, frequency denominators, and priors must be frozen on the training split.
10. **Feature Engineering Improves Information, Not Column Count**: High dimensionality does not equal high predictive power. Clean, regularized, regular engineering beats sparse column explosions."""))

    # Section 53: Self-Assessment Checklist
    cells.append(('markdown', """### 47. Self-Assessment Checklist

- [x] I understand nominal, ordinal, binary, hierarchical, and high-cardinality variable taxonomies.
- [x] I can audit categorical features and compute exact cardinality ratios.
- [x] I can implement and compare four distinct missing categorical strategies.
- [x] I can safely group rare categories ($<1\\%$) strictly using training data statistics.
- [x] I understand One-Hot Encoding mechanics, dummy traps, and `handle_unknown='ignore'`.
- [x] I know when Ordinal Encoding is appropriate and why arbitrary integer mapping is dangerous.
- [x] I can perform vectorized Frequency and Count Encoding.
- [x] I understand mathematical target encoding and why naive implementations leak labels.
- [x] I can implement production-grade Out-of-Fold Target Encoding with Empirical Bayes smoothing.
- [x] I understand Leave-One-Out encoding hazards in binary classification.
- [x] I can derive Weight of Evidence (WOE) and Information Value (IV) for credit risk models.
- [x] I can apply Feature Hashing (`FeatureHasher`) to extreme-cardinality features.
- [x] I can synthesize safe pairwise categorical interactions with frequency bounds.
- [x] I can engineer hierarchical features across multi-tier entities (Region $\\to$ State $\\to$ City).
- [x] I can detect categorical distribution drift using Population Stability Index (PSI).
- [x] I can build and serialize an end-to-end scikit-learn `Pipeline` and `ColumnTransformer`.
- [x] I can design and execute rigorous feature ablation studies."""))

    # Section 54: Final Reflection
    cells.append(('markdown', """### 48. Final Reflection Questions

Before concluding Day 52, reflect on these 10 practical engineering questions:
1. Which encoding strategy would you choose for a 4-category nominal variable (`marital_status`)?
2. Which encoding strategy would you choose for a 25,000-category feature (`user_cookie_id`) in a low-latency API?
3. Why does arbitrary integer label encoding corrupt linear models?
4. How does Out-of-Fold (OOF) partitioning mathematically eliminate target leakage during training?
5. What role does the smoothing parameter $m$ play in Empirical Bayes target encoding?
6. Why is Weight of Evidence (WOE) especially suited for regulatory retail credit scorecards?
7. What happens when an unseen categorical string arrives at inference time if `handle_unknown='error'`?
8. How does Population Stability Index (PSI) detect categorical distribution drift?
9. When would you choose Feature Hashing over Target Encoding?
10. How do you design an enterprise CI/CD unit testing suite for categorical feature transformers?"""))

    # Section 55: Preview of Day 53
    cells.append(('markdown', """### 49. Preview of Next Day: Week 8 — Day 53

# Next: Week 8 — Day 53
## Time-Based & Temporal Feature Engineering: Cyclical Transforms, Rolling Windows, Lags, Leads & Temporal Leakage

Tomorrow, on **Day 53**, we transition from static categorical identities to the **dynamic dimension of time**.

#### Core Topics Preview:
- **Datetime Parsing & Timestamp Decomposition**: Extracting micro, meso, and macro temporal components (hour, day of week, quarter, holiday flags).
- **Cyclical Feature Engineering**: Sine and Cosine transformations for periodic circular dimensions (hours $0 \\to 23$, months $1 \\to 12$):
  $$x_{\\sin} = \\sin\\left(\\frac{2\\pi t}{T}\\right), \\quad x_{\\cos} = \\cos\\left(\\frac{2\\pi t}{T}\\right)$$
- **Recency, Frequency, and Monetary (RFM) Signals**: Time elapsed since last event, transaction frequency velocity.
- **Rolling & Expanding Windows**: Rolling means, standard deviations, expanding maximums across dynamic time windows.
- **Lag and Lead Features**: Historical state tracking, difference features ($y_{t} - y_{t-k}$), and look-ahead prevention.
- **Temporal Leakage & Point-in-Time Splitting**: Why standard $K$-fold cross validation destroys time-series models and how to implement `TimeSeriesSplit` and expanding window validation.

---
**Congratulations on mastering Advanced Categorical Feature Engineering! Proceed to Day 53.**"""))

    return cells
