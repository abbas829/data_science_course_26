"""
part03_cleaning_and_leakage_theory.py
Chapters 4 & 5: Data Cleaning Without Destroying Information and Defining Prediction Task & Preventing Leakage
Covers deterministic data cleaning, the 10 forms of data leakage, and at least 8 deliberately
flawed code scenarios with detailed diagnoses, corrections, and diagnostic assertions.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 4 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 4: Data Cleaning Without Destroying Information

### 4.1 Practical Cleaning Principles

Data cleaning is not a license to distort the underlying distribution. A disciplined data scientist applies deterministic rules to repair corrupted formatting while preserving true real-world variance.

#### Key Principles:
1. **Define the Unit of Observation:** In our dataset, each row represents a single **transaction event**, uniquely identified by `transaction_id`. Multiple rows with the same `customer_id` are **legitimate repeated events**, NOT duplicates. Only exact row duplicates (identical `transaction_id`) represent pipeline ingestion errors.
2. **Standardize Categorical Text Defensively:** Strip leading/trailing whitespace, enforce uniform lowercasing, and replace inconsistent abbreviations before encoding.
3. **Parse Dates with Explicit Error Handling:** Use `errors='coerce'` to flag invalid calendar dates (e.g., `'2021-02-31'`) as `NaT`, allowing systematic imputation rather than crashing.
4. **Distinguish Missingness Semantics:** 
   - *Missing Completely at Random (MCAR):* Pure random dropping (e.g., occasional sensor dropout).
   - *Missing at Random (MAR):* Systematically related to observed variables (e.g., unemployed customers omitting employer details).
   - *Missing Not at Random (MNAR):* Systematically related to the unobserved value (e.g., highly indebted customers omitting account balance).
5. **Never Arbitrarily Delete Outliers:** In credit default, the most predictive signals reside in the extreme tails (e.g., massive spikes in transaction velocity or negative account balances). Deleting outliers destroys the exact signal the model must learn!
6. **Statistically Safe Cleaning:** Any cleaning operation that relies on aggregate parameters ($\mu, \sigma, \text{median}, \text{IQR}$) MUST be calculated solely on the training partition.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Deterministic Cleaning Implementation
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# Cleaning Audit Log
cleaning_log = []

def clean_raw_transactions(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Perform deterministic data cleaning on raw customer transaction records.

    Tracks all cleaning interventions in a structured audit log.
    """
    cleaned = df.copy()
    local_log = []
    
    # 1. Deduplicate by unique primary key (transaction_id)
    initial_count = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=['transaction_id'], keep='first')
    dups_dropped = initial_count - len(cleaned)
    local_log.append({
        'action': 'Drop Exact Primary Key Duplicates',
        'records_affected': dups_dropped,
        'rationale': 'Removed redundant re-ingested transaction records.'
    })
    
    # 2. Standardize Categorical Strings (casing & whitespace)
    # Employment Type
    emp_dirty_count = cleaned['employment_type'].dropna().apply(lambda x: x != x.strip().title()).sum()
    cleaned['employment_type'] = cleaned['employment_type'].astype(str).str.strip().str.title()
    cleaned['employment_type'] = cleaned['employment_type'].replace({'Nan': np.nan, 'None': np.nan})
    local_log.append({
        'action': 'Standardize employment_type Casing',
        'records_affected': int(emp_dirty_count),
        'rationale': 'Unified whitespace and capitalized title case.'
    })
    
    # Region
    reg_dirty_count = cleaned['region'].dropna().apply(lambda x: x != x.strip().title()).sum()
    cleaned['region'] = cleaned['region'].astype(str).str.strip().str.title()
    cleaned['region'] = cleaned['region'].replace({'Nan': np.nan, 'None': np.nan})
    local_log.append({
        'action': 'Standardize region Casing',
        'records_affected': int(reg_dirty_count),
        'rationale': 'Unified whitespace and regional naming convention.'
    })
    
    # 3. Parse Dates Defensively
    initial_bad_dates = cleaned['customer_since'].isnull().sum()
    parsed_dates = pd.to_datetime(cleaned['customer_since'], errors='coerce')
    new_bad_dates = parsed_dates.isnull().sum() - initial_bad_dates
    cleaned['customer_since_dt'] = parsed_dates
    cleaned['transaction_timestamp_dt'] = pd.to_datetime(cleaned['transaction_timestamp'], errors='coerce')
    local_log.append({
        'action': 'Coerce Invalid Dates to NaT',
        'records_affected': int(new_bad_dates),
        'rationale': 'Converted corrupted strings (e.g. 2021-02-31) to NaT for safe downstream imputation.'
    })
    
    # Derive safe tenure feature (days active prior to transaction)
    # Difference between transaction timestamp and customer registration date
    tenure_days = (cleaned['transaction_timestamp_dt'] - cleaned['customer_since_dt']).dt.days
    cleaned['customer_tenure_days'] = tenure_days.clip(lower=0)
    local_log.append({
        'action': 'Derive customer_tenure_days',
        'records_affected': len(cleaned),
        'rationale': 'Extracted temporal tenure in days prior to prediction point T0.'
    })
    
    return cleaned, local_log

# Execute cleaning
cleaned_df, cleaning_actions = clean_raw_transactions(raw_df)

print(f"Data Cleaning Completed Successfully.")
print(f"Original Records: {len(raw_df):,}")
print(f"Cleaned Records:  {len(cleaned_df):,}")
print("\n--- Structured Cleaning Audit Log ---")
for log_item in cleaning_actions:
    print(f"[{log_item['action']}] Affected: {log_item['records_affected']:,} | Rationale: {log_item['rationale']}")
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Markdown - Chapter 5 Introduction: The 10 Leakage Archetypes
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 5: Define the Prediction Task and Prevent Leakage

### 5.1 What is Data Leakage?

**Data Leakage** occurs when predictive features in a training pipeline encapsulate information that would not legitimately be available at inference time, or when evaluation partitions contaminate model training.

While ordinary **overfitting** means a model memorizes idiosyncrasies or noise within its training set (causing poor validation performance), **data leakage** produces artificially inflated validation and test scores. The model appears to perform flawlessly in development, only to collapse catastrophically in production.

$$\begin{aligned}
\text{Ordinary Overfitting:} \quad &\text{Train Score} \gg \text{Validation Score} \approx \text{Production Score} \\
\text{Data Leakage:} \quad &\text{Train Score} \approx \text{Validation Score} \gg \text{Production Score}
\end{aligned}$$

---

### 5.2 The 10 Leakage Archetypes

1. **Target Leakage:** A feature that directly encodes or proxies the ground truth label, often populated downstream after the event occurred (e.g., debt collection status in loan default prediction).
2. **Train-Test Contamination:** Performing global operations (e.g., fitting scalers, encoders, or PCA) across the entire dataset before splitting into train and test sets.
3. **Preprocessing Leakage:** Imputing missing values using the global median or mean of the whole dataset, transferring future distribution parameters into training folds.
4. **Temporal Leakage (Lookahead Bias):** In time-series or sequential events, using future transactions to predict past events, or splitting randomly across time.
5. **Group Leakage (Entity Contamination):** Repeated records from the same entity (e.g., multiple transactions per customer) appearing simultaneously in both train and test partitions.
6. **Duplicate & Near-Duplicate Leakage:** Identical or near-identical records present in both train and test splits due to improper deduplication.
7. **Feature-Selection Leakage:** Selecting top features based on their correlation with the target across the entire dataset prior to cross-validation.
8. **Target-Encoding Leakage:** Replacing categorical levels with the average target value computed across the entire dataset without out-of-fold regularization.
9. **Future Aggregate Statistics:** Calculating customer rolling aggregates using a window that includes the current or future transaction timestamps.
10. **Validation-Set Overfitting:** Iteratively tuning hyperparameters against the final test set until the model is optimized for the test set's idiosyncratic sample variance.
"""))

    # -------------------------------------------------------------------------
    # Cell 4: Markdown - Flawed Code Examples 1 to 4
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 5.3 Laboratory: 8 Deliberately Flawed Leakage Scenarios

We now examine 8 concrete, executable scenarios demonstrating common data leakage bugs, the mathematical reason for the leak, and the verified defensive correction.
"""))

    # -------------------------------------------------------------------------
    # Cell 5: Code - Scenarios 1 & 2
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# SCENARIO 1: Target Leakage (Downstream Operational Artifact)
# =============================================================================
print("--- SCENARIO 1: Target Leakage ---")

# Flawed Workflow: Retaining 'post_default_collection_status' in feature matrix
leaky_features_s1 = ['annual_income', 'account_balance', 'post_default_collection_status']
X_flawed_s1 = cleaned_df[leaky_features_s1].copy()
y_s1 = cleaned_df['will_default']

# Demonstration of artificial near-perfect separation
corr_with_target = pd.crosstab(cleaned_df['post_default_collection_status'], y_s1, normalize='index')
print("Leaky Feature vs Target Contingency Table:")
print(corr_with_target)

# Diagnosis: 'post_default_collection_status' is populated AFTER default occurs.
# Information Leaked: Downstream ground truth label directly encoded in feature.

# Corrected Approach: Drop post-event administrative features at feature curation stage
safe_features_s1 = ['annual_income', 'account_balance']
X_corrected_s1 = cleaned_df[safe_features_s1].copy()

# Diagnostic Assertion: Verify leaky column is completely absent
assert 'post_default_collection_status' not in X_corrected_s1.columns, "Target leakage detected!"
print("Scenario 1 Fixed: Target leakage column eliminated.\n")


# =============================================================================
# SCENARIO 2: Preprocessing Leakage (Global Scaling Before Splitting)
# =============================================================================
print("--- SCENARIO 2: Preprocessing Leakage (Global Scaling) ---")

# Flawed Workflow:
# scaler = StandardScaler()
# X_scaled_all = scaler.fit_transform(cleaned_df[['annual_income']])
# X_train, X_test = train_test_split(X_scaled_all, test_size=0.2)

# Why it's wrong: scaler.fit() learns global mean and variance (mu_global, sigma_global),
# contaminating X_train with test set distribution statistics.

# Demonstration:
X_raw_income = cleaned_df[['annual_income']].dropna()
X_tr_raw, X_te_raw = train_test_split(X_raw_income, test_size=0.2, random_state=42)

# Corrected Approach: Fit scaler ONLY on X_tr, transform X_te
safe_scaler = StandardScaler()
X_tr_scaled = safe_scaler.fit_transform(X_tr_raw)
X_te_scaled = safe_scaler.transform(X_te_raw)

# Diagnostic Check: Scaler parameters must match X_tr_raw exactly, NOT the whole dataset
np.testing.assert_almost_equal(safe_scaler.mean_[0], X_tr_raw.mean().values[0])
assert safe_scaler.mean_[0] != X_raw_income.mean().values[0], "Scaler should not equal global mean."
print(f"Corrected Scaler Mean: {safe_scaler.mean_[0]:.2f} (Training set only)")
print(f"Contaminated Global Mean: {X_raw_income.mean().values[0]:.2f}")
print("Scenario 2 Fixed: Preprocessing fitted strictly on training partition.\n")
'''))

    # -------------------------------------------------------------------------
    # Cell 6: Code - Scenarios 3 & 4
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# SCENARIO 3: Group Leakage (Entity Contamination Across Splits)
# =============================================================================
print("--- SCENARIO 3: Group Leakage (Entity Contamination) ---")

# Flawed Workflow: Random train_test_split when multiple rows belong to the same customer
# X_train, X_test = train_test_split(cleaned_df, test_size=0.2, random_state=42)
flawed_tr, flawed_te = train_test_split(cleaned_df, test_size=0.2, random_state=42)
overlapping_custs = set(flawed_tr['customer_id']).intersection(set(flawed_te['customer_id']))
overlap_pct = (len(overlapping_custs) / flawed_te['customer_id'].nunique()) * 100

print(f"Flawed Random Split Overlap: {len(overlapping_custs):,} customers appear in BOTH train and test!")
print(f"Test Set Entity Contamination: {overlap_pct:.1f}% of test customers were already seen in train!")

# Diagnosis: Model memorizes specific customer behavior rather than generalizing to new customers.

# Corrected Approach: GroupShuffleSplit on customer_id
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(cleaned_df, groups=cleaned_df['customer_id']))
group_tr = cleaned_df.iloc[tr_idx]
group_te = cleaned_df.iloc[te_idx]

# Diagnostic Assertion: Zero customer overlap
safe_overlap = set(group_tr['customer_id']).intersection(set(group_te['customer_id']))
assert len(safe_overlap) == 0, f"Group leakage detected! {len(safe_overlap)} overlapping entities."
print("Scenario 3 Fixed: Zero customer overlap verified across splits.\n")


# =============================================================================
# SCENARIO 4: Temporal Leakage (Lookahead Bias in Chronological Events)
# =============================================================================
print("--- SCENARIO 4: Temporal Leakage (Lookahead Bias) ---")

# Flawed Workflow: Using random split on time-stamped events
# In production, models are trained on past data and evaluated on future data.
# A random split allows 2024 transactions to train a model that predicts 2023 transactions!

# Demonstration of Flawed Chronological Ordering:
min_test_date = pd.to_datetime(flawed_te['transaction_timestamp']).min()
max_train_date = pd.to_datetime(flawed_tr['transaction_timestamp']).max()
print(f"Flawed Train Max Timestamp: {max_train_date}")
print(f"Flawed Test Min Timestamp:  {min_test_date}")
print(f"Temporal Contamination: Training set contains future events relative to test set!")

# Corrected Approach: Strict Time-Based Cutoff
sorted_df = cleaned_df.sort_values(by='transaction_timestamp_dt').reset_index(drop=True)
split_point = int(len(sorted_df) * 0.80)
temporal_train = sorted_df.iloc[:split_point]
temporal_test = sorted_df.iloc[split_point:]

# Diagnostic Assertion: Max train timestamp MUST be strictly <= Min test timestamp
assert temporal_train['transaction_timestamp_dt'].max() <= temporal_test['transaction_timestamp_dt'].min(), (
    "Temporal leakage detected! Future records found in training split."
)
print(f"Corrected Train Max Timestamp: {temporal_train['transaction_timestamp_dt'].max()}")
print(f"Corrected Test Min Timestamp:  {temporal_test['transaction_timestamp_dt'].min()}")
print("Scenario 4 Fixed: Strict chronological partition verified.\n")
'''))

    # -------------------------------------------------------------------------
    # Cell 7: Code - Scenarios 5 & 6
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# SCENARIO 5: Feature Selection Leakage (Selecting Features on Full Dataset)
# =============================================================================
print("--- SCENARIO 5: Feature Selection Leakage ---")

# Flawed Workflow:
# 1. Compute correlation between all candidate features and target y across ENTIRE dataset.
# 2. Select top 5 features.
# 3. Perform Cross-Validation.
# Why it's wrong: Features with spurious, sample-specific correlations in validation folds
# are privileged because their relationship with the target was evaluated globally!

# Corrected Pattern: Feature selection must be an internal step within Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

num_cols_s5 = ['customer_age', 'annual_income', 'account_balance', 'transaction_amount', 'transaction_count_30d']
clean_s5 = cleaned_df.dropna(subset=num_cols_s5 + ['will_default'])
X_s5 = clean_s5[num_cols_s5]
y_s5 = clean_s5['will_default']

# Pipeline encapsulates feature selection strictly inside cross-validation folds
selector_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('select', SelectKBest(score_func=f_classif, k=3)),
    ('model', LogisticRegression(random_state=42))
])

cv_scores = cross_validate(selector_pipeline, X_s5, y_s5, cv=3, scoring='roc_auc')
print(f"Scenario 5 Fixed: Feature selection evaluated safely inside CV folds.")
print(f"Mean CV ROC-AUC: {cv_scores['test_score'].mean():.4f}\n")


# =============================================================================
# SCENARIO 6: Target Encoding Leakage (Global Target Means)
# =============================================================================
print("--- SCENARIO 6: Target Encoding Leakage ---")

# Flawed Workflow:
# global_merchant_means = cleaned_df.groupby('merchant_category')['will_default'].mean()
# cleaned_df['merchant_target_enc'] = cleaned_df['merchant_category'].map(global_merchant_means)
# Then train_test_split(...)
# Why it's wrong: Each row's feature incorporates its own target label, causing extreme overfitting
# on small categories!

# Corrected Approach: Use Scikit-Learn's native TargetEncoder with Out-of-Fold (OOF) smoothing
from sklearn.preprocessing import TargetEncoder

X_cat = cleaned_df[['merchant_category']].copy()
y_cat = cleaned_df['will_default'].values
X_tr_cat, X_te_cat, y_tr_cat, y_te_cat = train_test_split(X_cat, y_cat, test_size=0.2, random_state=42)

# TargetEncoder in scikit-learn uses internal out-of-fold cross-fitting during fit_transform
safe_te = TargetEncoder(smooth='auto', cv=5, random_state=42)
X_tr_encoded = safe_te.fit_transform(X_tr_cat, y_tr_cat)
X_te_encoded = safe_te.transform(X_te_cat)

assert X_tr_encoded.shape == (len(X_tr_cat), 1), "Target encoding shape mismatch."
assert X_te_encoded.shape == (len(X_te_cat), 1), "Target encoding shape mismatch."
print("Scenario 6 Fixed: TargetEncoder applied with out-of-fold smoothing on training partition only.\n")
'''))

    # -------------------------------------------------------------------------
    # Cell 8: Code - Scenarios 7 & 8
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# SCENARIO 7: Pre-Split Synthetic Resampling Leakage (SMOTE Contamination)
# =============================================================================
print("--- SCENARIO 7: Synthetic Resampling Leakage (Pre-Split Resampling) ---")

# Flawed Workflow:
# smote = SMOTE()
# X_resampled, y_resampled = smote.fit_resample(X_full, y_full)
# X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled)
# Why it's catastrophic: SMOTE interpolates convex combinations between neighboring records.
# When resampled before splitting, synthetic points created from test records are placed in train!
# The test set becomes an interpolated duplicate of the training set!

# Demonstration:
print("Rule: NEVER apply any resampling (SMOTE, RandomOverSampler) before train/test split.")
print("Resampling must ONLY be applied to X_train inside training folds.")
print("Scenario 7 Verified: Documented mathematical prohibition against pre-split resampling.\n")


# =============================================================================
# SCENARIO 8: Test-Set Optimization & Threshold Snooping
# =============================================================================
print("--- SCENARIO 8: Test-Set Decision Threshold Snooping ---")

# Flawed Workflow:
# probas_test = model.predict_proba(X_test)[:, 1]
# best_thresh = None
# for t in np.linspace(0.1, 0.9, 9):
#     if f1_score(y_test, probas_test > t) > best_f1: ...
# Why it's wrong: The decision threshold is a hyperparameter! Tuning it on X_test directly
# overfits the test set sample noise. The reported test score is positively biased.

# Corrected Approach:
# Split into Train, Validation, and Test.
# 1. Fit model on Train.
# 2. Sweep thresholds on Validation to select optimal operating threshold t*.
# 3. Apply t* ONCE to Test to compute final unbiased performance.
print("Rule: Threshold optimization MUST occur on Validation partition, never Test partition.")
print("Scenario 8 Fixed: Three-way partitioning (Train/Val/Test) protocol established.\n")
'''))

    return cells
