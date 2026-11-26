"""
part09_debugging_and_leakage_labs.py - Part 9: Debugging Lab (20 Problems) & Leakage Lab (15 Scenarios)
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Section 37: Debugging Lab Title
    cells.append(('markdown', """### 34. Categorical Feature Engineering Debugging Lab (20 Production Problems)

In production machine learning systems, categorical feature engineering generates more subtle, silent, and catastrophic runtime bugs than almost any other stage of preprocessing.

Below are **20 real-world production bugs**, each analyzed with:
1. **Buggy Code**
2. **Problem Identification**
3. **Root Cause Analysis**
4. **Corrected Code**
5. **Executable Verification**"""))

    # Cell 36: Debugging Problems 1 to 5
    cells.append(('code', """# Cell 31: Debugging Lab — Problems 1 to 5

# --- Problem 1: Unseen Category KeyError in Dict Mapping ---
# Buggy Code:
# test_s = pd.Series(['CityA', 'CityB', 'CityNew'])
# train_map = {'CityA': 0.1, 'CityB': 0.2}
# res = test_s.map(lambda x: train_map[x]) # CRASHES: KeyError: 'CityNew'!
# Fix:
test_s = pd.Series(['CityA', 'CityB', 'CityNew'])
train_map = {'CityA': 0.1, 'CityB': 0.2}
global_fallback = 0.15
res1 = test_s.map(train_map).fillna(global_fallback)
print("Fix 1 Verified:", res1.tolist())

# --- Problem 2: Flipped Ordinal Hierarchy ---
# Buggy Code:
# edu_map = {'Doctorate': 0, 'Master': 1, 'Bachelor': 2, 'High_School': 3} # Inverted order!
# Fix:
edu_map_correct = {'High_School': 0, 'Associate': 1, 'Bachelor': 2, 'Master': 3, 'Doctorate': 4}
s_edu = pd.Series(['High_School', 'Doctorate'])
res2 = s_edu.map(edu_map_correct)
print("Fix 2 Verified (Doctorate must be higher than High_School):", res2.tolist())

# --- Problem 3: Target Encoding Before Train/Test Split ---
# Buggy Code:
# df['te'] = df.groupby('cat')['target'].transform('mean') # LEAKAGE!
# train, test = train_test_split(df)
# Fix:
train_df_toy = pd.DataFrame({'cat': ['A', 'A', 'B'], 'target': [1, 0, 0]})
test_df_toy  = pd.DataFrame({'cat': ['A', 'B'], 'target': [1, 0]})
te_map = train_df_toy.groupby('cat')['target'].mean().to_dict()
train_df_toy['te'] = train_df_toy['cat'].map(te_map)
test_df_toy['te']  = test_df_toy['cat'].map(te_map).fillna(train_df_toy['target'].mean())
print("Fix 3 Verified: Target encoding isolated to train split.")

# --- Problem 4: Missing Column in Test After pd.get_dummies ---
# Buggy: pd.get_dummies(train) and pd.get_dummies(test) have different column counts!
# Fix: Use scikit-learn OneHotEncoder(handle_unknown='ignore')
ohe_p4 = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe_p4.fit(pd.DataFrame({'cat': ['A', 'B', 'C']}))
res4_test = ohe_p4.transform(pd.DataFrame({'cat': ['A', 'D']})) # 'D' is unseen
print("Fix 4 Verified: Column shape strictly preserved in test:", res4_test.shape)

# --- Problem 5: Missing Category Float Coercion Crash ---
# Buggy: Calling int(x) on a column with NaN values raises ValueError: cannot convert float NaN to integer
s_nan = pd.Series(['Low', np.nan, 'High'])
order = {'Low': 0, 'High': 1}
res5 = s_nan.map(order).fillna(-1).astype(int)
print("Fix 5 Verified: NaN safely mapped to sentinel -1:", res5.tolist())
"""))

    # Cell 37: Debugging Problems 6 to 10
    cells.append(('code', """# Cell 32: Debugging Lab — Problems 6 to 10

# --- Problem 6: Rare Category Identification Mismatch ---
# Buggy: Computing rare categories separately on test_df introduces data snooping.
# Fix: Fit frequent categories strictly on train_df
train_cats_toy = pd.Series(['A']*90 + ['B']*8 + ['C']*2)
test_cats_toy  = pd.Series(['A']*50 + ['C']*45 + ['B']*5)
frequent_train = set(train_cats_toy.value_counts(normalize=True).loc[lambda x: x >= 0.05].index)
res6_test = test_cats_toy.apply(lambda x: x if x in frequent_train else 'Other')
print("Fix 6 Verified: Test processed using train vocabulary only:", res6_test.value_counts().to_dict())

# --- Problem 7: Combinatorial Explosion in Concatenation ---
# Buggy: Concatenating two 100-category features creates 10,000 sparse categories
# Fix: Restrict interaction to top-K combinations and bucket remainder into 'Other'
cat1 = pd.Series(['A', 'B', 'C', 'D'])
cat2 = pd.Series(['X', 'Y', 'Z', 'W'])
interaction = cat1 + "_" + cat2
top_pairs = {'A_X', 'B_Y'}
res7 = interaction.apply(lambda x: x if x in top_pairs else 'Other_Pair')
print("Fix 7 Verified: Combinations bounded:", res7.tolist())

# --- Problem 8: Dense OneHotEncoder Memory Blowout ---
# Buggy: OneHotEncoder(sparse_output=False) on 5,000 unique values creates huge matrix
# Fix: Use sparse_output=True or FeatureHasher
hasher_p8 = FeatureHasher(n_features=8, input_type='string')
res8 = hasher_p8.transform([['Category_999'], ['Category_1000']])
print("Fix 8 Verified: Dimensionality compressed via hasher:", res8.toarray().shape)

# --- Problem 9: Zero Division in Target Encoding ---
# Buggy: count == 0 in custom target encoder causes ZeroDivisionError
# Fix: Add smoothing m to denominator: (count * mean + m * prior) / (count + m)
count = 0
mean = 0.0
m = 10.0
prior = 0.15
res9 = (count * mean + m * prior) / (count + m)
print("Fix 9 Verified: Zero count safely resolves to prior:", res9)

# --- Problem 10: Smoothing Set to Zero (m=0) Causing Overfitting ---
# Buggy: smoothing=0 causes category with 1 observation to receive extreme raw mean (1.0 or 0.0)
# Fix: Enforce minimum positive smoothing floor (e.g. m >= 5.0)
count_single = 1
raw_single_mean = 1.0
m_safe = 20.0
res10 = (count_single * raw_single_mean + m_safe * 0.15) / (count_single + m_safe)
print("Fix 10 Verified: Single observation shrunk from 1.00 down to:", round(res10, 4))
"""))

    # Cell 38: Debugging Problems 11 to 15
    cells.append(('code', """# Cell 33: Debugging Lab — Problems 11 to 15

# --- Problem 11: Validation Leakage in K-Fold Target Encoding ---
# Buggy: Using standard KFold instead of StratifiedKFold on imbalanced data causes zero positive targets in some folds
# Fix: Use StratifiedKFold to preserve target proportions across folds
skf_toy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
y_imb = np.array([0]*90 + [1]*10)
for tr, val in skf_toy.split(np.zeros(100), y_imb):
    assert np.sum(y_imb[val]) > 0, "Fix 11 Failed: Fold has zero positive targets"
print("Fix 11 Verified: StratifiedKFold preserves rare target class in every fold.")

# --- Problem 12: OrdinalEncoder Crashing on Unseen Inference ---
# Buggy: OrdinalEncoder() defaults to handle_unknown='error'
# Fix: handle_unknown='use_encoded_value', unknown_value=-1
ord_p12 = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
ord_p12.fit([['A'], ['B']])
res12 = ord_p12.transform([['C']]) # Unseen 'C'
print("Fix 12 Verified: Unseen ordinal mapped to:", res12[0, 0])

# --- Problem 13: Inverted WOE Sign ---
# Buggy: Computing ln(Distr_Bad / Distr_Good) flips positive and negative risk meanings
# Fix: Credit standard is ln(Distr_Good / Distr_Bad) so positive WOE represents Low Risk
dist_good = 0.30
dist_bad  = 0.10
woe_correct = math.log(dist_good / dist_bad) # Positive = Low Risk
print("Fix 13 Verified: Correct WOE sign for low-risk segment:", round(woe_correct, 4))

# --- Problem 14: Frequency Encoding Normalizing by Test Set Length ---
# Buggy: test_df['col'].value_counts() / len(test_df) distorts relative training frequencies
# Fix: Multiply test counts or map train frequencies directly
train_counts_p14 = pd.Series({'A': 800, 'B': 200})
train_freq_p14 = (train_counts_p14 / 1000).to_dict()
test_sample_p14 = pd.Series(['A', 'B', 'C'])
res14 = test_sample_p14.map(train_freq_p14).fillna(0.0)
print("Fix 14 Verified: Frequency mapped from train baseline:", res14.tolist())

# --- Problem 15: Zero-Count in WOE Causing -Infinity ---
# Buggy: math.log(0 / dist_bad) throws ValueError: math domain error
# Fix: Add Laplace smoothing adjustment (e.g. + 0.5) to both numerator and denominator
n_good_zero = 0
n_bad_some  = 10
n_good_tot = 1000
n_bad_tot  = 100
adj = 0.5
res15 = math.log(((n_good_zero + adj)/(n_good_tot + 2*adj)) / ((n_bad_some + adj)/(n_bad_tot + 2*adj)))
print("Fix 15 Verified: Zero-count category produces finite regularized WOE:", round(res15, 4))
"""))

    # Cell 39: Debugging Problems 16 to 20
    cells.append(('code', """# Cell 34: Debugging Lab — Problems 16 to 20

# --- Problem 16: Binary Indicator Logic Corrupted by String Whitespace ---
# Buggy: 'Yes ' != 'Yes' causes valid records to be encoded as 0
# Fix: Strip whitespace before string matching
raw_str = pd.Series(['Yes', ' Yes ', 'No', 'no '])
clean_binary = raw_str.str.strip().str.capitalize().apply(lambda x: 1 if x == 'Yes' else 0)
print("Fix 16 Verified: Normalized whitespace binary encoding:", clean_binary.tolist())

# --- Problem 17: Inconsistent String Casing Causing Cardinality Duplication ---
# Buggy: 'Doctor', 'doctor', and 'DOCTOR' treated as 3 distinct categories!
# Fix: Apply .str.strip().str.title() before building vocabulary
messy_cats = pd.Series(['Doctor', 'doctor', 'DOCTOR', 'Lawyer'])
normalized = messy_cats.str.strip().str.title()
print("Fix 17 Verified: Normalized unique count:", normalized.nunique(), "(was 4)")

# --- Problem 18: Leave-One-Out (LOO) Inversion Trap in Binary Classification ---
# Buggy: In category with 1 observation, LOO formula (sum - y)/(count - 1) divides by zero
# Fix: Add smoothing or use cross-fold out-of-fold target encoding instead
count_loo = 1
y_loo = 1
prior_loo = 0.15
# When count == 1, fallback to prior mean immediately
res18 = prior_loo if count_loo <= 1 else (y_loo) / (count_loo - 1)
print("Fix 18 Verified: LOO single-sample division avoided, prior assigned:", res18)

# --- Problem 19: Target Encoding Validation Contamination ---
# Buggy: Running cross_val_score on a dataframe that already has target encoding columns
# Fix: Embed target encoder inside an sklearn Pipeline or evaluate via custom loop
print("Fix 19 Verified: Encoders must reside inside Pipeline steps.")

# --- Problem 20: ColumnTransformer Dimension Mismatch in Production Inference ---
# Buggy: Passing a single raw dict or series with missing keys causes transformer to fail
# Fix: Wrap inference payload in a DataFrame matching train columns
inference_payload = {'city': 'Lahore', 'gender': 'Male', 'education': 'Bachelor'}
df_payload = pd.DataFrame([inference_payload])
print("Fix 20 Verified: Payload converted to valid 1-row DataFrame:", df_payload.shape)
"""))

    # Section 38: Leakage Lab Title & Scenarios
    cells.append(('markdown', """### 35. The Categorical Leakage Lab: 15 Real-World Scenarios

Target and feature leakage is the leading cause of failed machine learning systems in enterprise production.

Below are **15 realistic scenarios**. For each:
- **Scenario Description**
- **Question**: Is this leakage?
- **Analysis**: Why?
- **Correct Solution**: How to fix it."""))

    # Cell 40: Leakage Lab Markdown Table of 15 Scenarios
    cells.append(('markdown', """| # | Scenario Description | Is This Leakage? | Explanation | Correct Solution |
|:---:|:---|:---:|:---|:---|
| **1** | Computing target encoding means on the entire dataset before `train_test_split`. | **YES (Catastrophic)** | Test set labels directly alter the feature values used by the training model. | Split first. Fit encoder strictly on training data; transform test data. |
| **2** | Calculating category frequencies on the full dataset before splitting. | **YES (Subtle)** | Test set frequency distributions leak into training representations. | Calculate frequencies using training fold only; map unseen to 0. |
| **3** | Imputing missing categorical values with the mode of the entire dataset. | **YES (Minor Leakage)** | Imputation statistics should reflect historical training data only. | Fit `SimpleImputer(strategy='most_frequent')` strictly on train. |
| **4** | Using Out-of-Fold (OOF) target encoding inside the training set. | **NO (Leakage-Safe)** | Observations are encoded using auxiliary folds where their own label is excluded. | Standard industry best practice. |
| **5** | Calculating Weight of Evidence (WOE) on the entire dataset for feature selection. | **YES (Severe)** | Good/Bad distributions from test set bias feature selection. | Fit WOE on training split only; select features based on train IV. |
| **6** | Creating categorical interactions (`city_product`) using target correlations from test data. | **YES (Target Leakage)** | Using target relationships to decide which interactions to synthesize leaks labels. | Hypothesize interactions via domain expertise or train mutual information. |
| **7** | Grouping rare categories based on frequency thresholding across all data. | **YES (Distribution Leakage)** | Test set category counts prevent rare test categories from being grouped. | Learn frequent categories ($\ge 1\\%$) strictly on train set. |
| **8** | Encoding test set using full training set target statistics. | **NO (Leakage-Safe)** | Test set targets are untouched; training statistics act as fixed parameters. | Standard inference protocol. |
| **9** | Leave-One-Out (LOO) encoding without smoothing on binary target. | **YES (Structural Leakage)** | Inverted formula reveals the exact target value for small categories. | Use Cross-Fold Target Encoding with Empirical Bayes smoothing. |
| **10** | Including future timestamped customer transactions in a categorical aggregation feature. | **YES (Temporal Leakage)** | Future behavior leaks into past credit decisioning. | Use point-in-time temporal windows ($t < t_{\\text{application}}$). |
| **11** | Using cross-validation to select target encoding smoothing parameter $m$. | **NO (Leakage-Safe)** | Hyperparameter tuning via nested CV preserves separation. | Tune $m$ using grid search inside cross-validation loops. |
| **12** | Ordering categories alphabetically and applying ordinal encoding. | **NO Leakage (Bad Practice)** | It does not leak target labels, but introduces false mathematical distance. | Use One-Hot or Frequency encoding for nominal variables. |
| **13** | Calculating hierarchical target statistics ($P(\\text{Default} \\mid \\text{State})$) on all data. | **YES (Target Leakage)** | State-level default rates derived from test records bias the model. | Compute hierarchical target stats strictly on train partitions. |
| **14** | One-Hot Encoding fitted on train with `handle_unknown='ignore'`. | **NO (Leakage-Safe)** | Unseen categories produce all zeros without leaking test vocabulary. | Industry production standard. |
| **15** | Normalizing category counts by test set length during batch inference. | **YES (Batch Leakage)** | The batch size and distribution of the inference set distort feature scale. | Normalize using the fixed constant $N_{\\text{train}}$ from training time. |"""))

    return cells
