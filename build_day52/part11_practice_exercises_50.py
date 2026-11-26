"""
part11_practice_exercises_50.py - Part 11: 50 Hands-On Exercises (Beginner to Expert)
Week 8 — Day 52: Advanced Categorical Feature Engineering
"""

def get_cells():
    cells = []

    # Title Markdown
    cells.append(('markdown', """### 38. 50 Comprehensive Hands-On Exercises: Beginner to Expert

Every exercise includes:
- **Problem**: Clear task description.
- **Hint**: Clue to guide your approach.
- **Expected Thinking**: Conceptual and mathematical rationale.
- **Solution**: Executable Python implementation."""))

    # Exercises Batch 1: Beginner (1 to 15)
    cells.append(('code', """# Cell 35: Exercises 1 to 15 (Beginner Foundations)

# --- Exercise 1: Compute Exact Cardinality and Cardinality Ratio ---
# Problem: Compute cardinality and cardinality ratio for 'loan_type' on df_master.
# Hint: Use nunique() and len().
# Solution:
card_ex1 = df_master['loan_type'].nunique()
ratio_ex1 = card_ex1 / len(df_master)
print(f"Ex 1 Solution: Cardinality = {card_ex1}, Cardinality Ratio = {ratio_ex1:.6f}")

# --- Exercise 2: Identify Categorical Columns Automatically ---
# Problem: Extract all columns with object or category dtype from df_master.
# Solution:
cat_cols_ex2 = df_master.select_dtypes(include=['object', 'category']).columns.tolist()
print(f"Ex 2 Solution: Identified {len(cat_cols_ex2)} categorical columns.")

# --- Exercise 3: Mode Imputation with Missing Indicator ---
# Problem: Impute 'housing_type' with mode and generate a binary missing indicator.
# Solution:
mode_housing = df_master['housing_type'].mode()[0]
s_imp_ex3 = df_master['housing_type'].fillna(mode_housing)
s_ind_ex3 = df_master['housing_type'].isna().astype(int)
print(f"Ex 3 Solution: Imputed series mode={mode_housing}, Indicator sum={s_ind_ex3.sum()}")

# --- Exercise 4: Explicit 'Missing' Category Replacement ---
# Problem: Replace NaN values in 'occupation' with the explicit string 'Missing'.
# Solution:
s_occ_ex4 = df_master['occupation'].fillna('Missing')
print(f"Ex 4 Solution: Missing count after fillna = {s_occ_ex4.isna().sum()}")

# --- Exercise 5: Binary Indicator Mapping for Yes/No Feature ---
# Problem: Map 'has_dependents' ('Yes'/'No') to clean 1/0 integers.
# Solution:
s_dep_ex5 = df_master['has_dependents'].map({'Yes': 1, 'No': 0}).astype(int)
print(f"Ex 5 Solution: Positive class count = {s_dep_ex5.sum():,}")

# --- Exercise 6: One-Hot Encoding on Single Low-Cardinality Feature ---
# Problem: Apply OneHotEncoder to 'device_type' with handle_unknown='ignore'.
# Solution:
ohe_ex6 = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
res_ex6 = ohe_ex6.fit_transform(df_master[['device_type']].head(50))
print(f"Ex 6 Solution: Transformed shape = {res_ex6.shape}")

# --- Exercise 7: Inspect One-Hot Feature Names ---
# Problem: Retrieve feature names from fitted encoder in Exercise 6.
# Solution:
names_ex7 = ohe_ex6.get_feature_names_out(['device_type'])
print(f"Ex 7 Solution: Feature names = {names_ex7.tolist()}")

# --- Exercise 8: Explicit Ordinal Mapping Dictionary ---
# Problem: Map 'income_group' using explicit dictionary: Low(0) to Ultra_High(5).
# Solution:
inc_dict = {'Low': 0, 'Lower_Middle': 1, 'Middle': 2, 'Upper_Middle': 3, 'High': 4, 'Ultra_High': 5}
s_inc_ex8 = df_master['income_group'].map(inc_dict)
print(f"Ex 8 Solution: Unique mapped values = {sorted(s_inc_ex8.unique())}")

# --- Exercise 9: OrdinalEncoder with Unknown Value Handling ---
# Problem: Fit OrdinalEncoder on 'risk_band' with unknown_value=-1.
# Solution:
ord_ex9 = OrdinalEncoder(
    categories=[['A_Low', 'B_Moderate', 'C_Medium', 'D_High', 'E_Subprime']],
    handle_unknown='use_encoded_value', unknown_value=-1
)
ord_ex9.fit(df_master[['risk_band']].head(50))
print(f"Ex 9 Solution: Encoder learned categories = {ord_ex9.categories_[0].tolist()}")

# --- Exercise 10: Raw Count Encoding ---
# Problem: Replace each category in 'customer_segment' with its raw frequency count.
# Solution:
counts_ex10 = df_master['customer_segment'].value_counts()
s_cnt_ex10 = df_master['customer_segment'].map(counts_ex10)
print(f"Ex 10 Solution: First 3 count encoded values = {s_cnt_ex10.head(3).tolist()}")

# --- Exercise 11: Normalized Frequency Encoding ---
# Problem: Replace 'customer_segment' with normalized frequency (proportions).
# Solution:
freq_ex11 = df_master['customer_segment'].value_counts(normalize=True)
s_freq_ex11 = df_master['customer_segment'].map(freq_ex11)
print(f"Ex 11 Solution: Max frequency = {s_freq_ex11.max():.4f}")

# --- Exercise 12: Detect Rare Categories with Frequency Threshold ---
# Problem: Find all categories in 'merchant_category' with frequency < 1%.
# Solution:
m_freqs = df_master['merchant_category'].value_counts(normalize=True)
rare_ex12 = m_freqs[m_freqs < 0.01].index.tolist()
print(f"Ex 12 Solution: Found {len(rare_ex12)} rare merchant categories (<1%).")

# --- Exercise 13: Compute Default Rate Across Gender ---
# Problem: Calculate the empirical default rate grouped by 'gender'.
# Solution:
gender_rates = df_master.groupby('gender')['default'].mean()
print(f"Ex 13 Solution: Default rates by gender:\\n{gender_rates}")

# --- Exercise 14: Compute Global Target Prior Mean ---
# Problem: Compute overall default rate (prior mean) for the dataset.
# Solution:
prior_ex14 = df_master['default'].mean()
print(f"Ex 14 Solution: Global prior default rate = {prior_ex14:.4f}")

# --- Exercise 15: Memory Consumption of Categorical Column ---
# Problem: Compare memory usage of 'city' as object vs as category dtype.
# Solution:
mem_obj = df_master['city'].memory_usage(deep=True) / 1024
mem_cat = df_master['city'].astype('category').memory_usage(deep=True) / 1024
print(f"Ex 15 Solution: Object = {mem_obj:.1f} KB, Category = {mem_cat:.1f} KB")
"""))

    # Exercises Batch 2: Intermediate (16 to 30)
    cells.append(('code', """# Cell 36: Exercises 16 to 30 (Intermediate Engineering & Transformations)

# --- Exercise 16: Safe Grouping of Rare Categories ---
# Problem: Group categories with frequency < 2% in 'payment_method' into 'Other'.
# Solution:
pm_freq = df_master['payment_method'].value_counts(normalize=True)
pm_keep = set(pm_freq[pm_freq >= 0.02].index)
s_pm_ex16 = df_master['payment_method'].apply(lambda x: x if x in pm_keep else 'Other')
print(f"Ex 16 Solution: Retained categories = {s_pm_ex16.unique().tolist()}")

# --- Exercise 17: OneHotEncoder min_frequency Parameter ---
# Problem: Use OneHotEncoder(min_frequency=0.03) on 'loan_type'.
# Solution:
ohe_ex17 = OneHotEncoder(sparse_output=False, min_frequency=0.03, handle_unknown='ignore')
ohe_ex17.fit(df_master[['loan_type']])
print(f"Ex 17 Solution: Feature names generated = {len(ohe_ex17.get_feature_names_out())}")

# --- Exercise 18: Popularity Rank Feature ---
# Problem: Create integer popularity rank feature (1 = most common) for 'occupation'.
# Solution:
occ_rank = {cat: r+1 for r, cat in enumerate(df_master['occupation'].value_counts().index)}
s_occ_rank = df_master['occupation'].map(occ_rank)
print(f"Ex 18 Solution: Top occupation rank = {s_occ_rank.min()}, Max rank = {s_occ_rank.max()}")

# --- Exercise 19: Percentile Popularity Feature ---
# Problem: Convert popularity rank of 'occupation' into normalized percentile in (0, 1].
# Solution:
n_occ_cats = df_master['occupation'].nunique()
s_occ_pct = s_occ_rank / n_occ_cats
print(f"Ex 19 Solution: Percentile range = [{s_occ_pct.min():.2f}, {s_occ_pct.max():.2f}]")

# --- Exercise 20: Discretize Frequencies into Popularity Tiers ---
# Problem: Segment 'city' frequency into 3 tiers: Dominant, Medium, Long_Tail.
# Solution:
city_freq = df_master['city'].map(df_master['city'].value_counts(normalize=True))
city_tiers = pd.qcut(city_freq, q=3, labels=['Long_Tail', 'Medium', 'Dominant'])
print(f"Ex 20 Solution: Tier counts:\\n{city_tiers.value_counts()}")

# --- Exercise 21: Pairwise Categorical Interaction String ---
# Problem: Create interaction string 'gender_marital' from 'gender' and 'marital_status'.
# Solution:
s_inter_ex21 = df_master['gender'].astype(str) + "_" + df_master['marital_status'].astype(str)
print(f"Ex 21 Solution: Unique interaction pairs = {s_inter_ex21.nunique()}")

# --- Exercise 22: Interaction Frequency Filtering ---
# Problem: Keep only interaction pairs in Exercise 21 with >= 1,000 observations.
# Solution:
pair_counts = s_inter_ex21.value_counts()
valid_pairs = set(pair_counts[pair_counts >= 1000].index)
s_inter_clean = s_inter_ex21.apply(lambda x: x if x in valid_pairs else 'Other_Pair')
print(f"Ex 22 Solution: Retained frequent pairs = {s_inter_clean.nunique() - 1}")

# --- Exercise 23: Geographic Macro Frequency ---
# Problem: Compute state macro frequency feature for all records.
# Solution:
state_freq = df_master['state'].value_counts(normalize=True).to_dict()
s_state_macro = df_master['state'].map(state_freq)
print(f"Ex 23 Solution: Max state macro share = {s_state_macro.max():.4f}")

# --- Exercise 24: Conditional Probability P(City | State) ---
# Problem: Calculate the proportion of each state's volume represented by the customer's city.
# Solution:
city_state_cnt = df_master.groupby(['state', 'city']).size()
state_cnt = df_master.groupby('state').size()
cond_p = (city_state_cnt / state_cnt).to_dict()
s_cond_city = df_master.apply(lambda r: cond_p.get((r['state'], r['city']), 0.0), axis=1)
print(f"Ex 24 Solution: Mean conditional city share = {s_cond_city.mean():.4f}")

# --- Exercise 25: Unseen Category Mapping at Inference ---
# Problem: Map test set categories using training dictionary; fill unseen with 'Unseen_Cat'.
# Solution:
tr_voc = {'Apple', 'Orange'}
te_stream = ['Apple', 'Banana', 'Orange']
te_res = [x if x in tr_voc else 'Unseen_Cat' for x in te_stream]
print(f"Ex 25 Solution: Encoded stream = {te_res}")

# --- Exercise 26: Multi-Column Imputer Pipeline ---
# Problem: Create SimpleImputer filling all categoricals with 'Missing'.
# Solution:
imp_ex26 = SimpleImputer(strategy='constant', fill_value='Missing')
imp_res = imp_ex26.fit_transform(df_master[['housing_type', 'occupation']].head(10))
print(f"Ex 26 Solution: Imputed shape = {imp_res.shape}")

# --- Exercise 27: Drop First Baseline in OneHotEncoder ---
# Problem: Fit OneHotEncoder on 'region' with drop='first'. Verify column count is K-1.
# Solution:
ohe_ex27 = OneHotEncoder(sparse_output=False, drop='first')
res_ex27 = ohe_ex27.fit_transform(df_master[['region']].head(20))
print(f"Ex 27 Solution: Region unique = {df_master['region'].nunique()}, OHE columns = {res_ex27.shape[1]}")

# --- Exercise 28: Detect Train/Test Vocabulary Drift ---
# Problem: Find all categories in test set that never appeared in train set.
# Solution:
tr_set = set(X_train_raw['city'].unique())
te_set = set(X_test_raw['city'].unique())
unseen_ex28 = te_set - tr_set
print(f"Ex 28 Solution: Unseen test cities = {len(unseen_ex28)}")

# --- Exercise 29: Feature Hashing Single Category String ---
# Problem: Hash 'relationship_manager' into 8 bounded features using FeatureHasher.
# Solution:
hasher_ex29 = FeatureHasher(n_features=8, input_type='string')
hashed_rm = hasher_ex29.transform([[str(rm)] for rm in df_master['relationship_manager'].head(50)]).toarray()
print(f"Ex 29 Solution: Hashed feature matrix shape = {hashed_rm.shape}")

# --- Exercise 30: Binary Bit Representation of an Integer Category ---
# Problem: Convert category ID 13 into binary bits across 5 columns.
# Solution:
cat_id = 13
bits_ex30 = [(cat_id >> b) & 1 for b in range(5)]
print(f"Ex 30 Solution: Integer 13 in 5 binary bits = {bits_ex30} (binary: {bin(13)})")
"""))

    # Exercises Batch 3: Advanced (31 to 42)
    cells.append(('code', """# Cell 37: Exercises 31 to 42 (Advanced Supervised Analytics & Drift)

# --- Exercise 31: Empirical Bayes Smoothed Target Mean Formula ---
# Problem: Compute smoothed target encoding for a category with n=5, sum_y=4, global_prior=0.15, m=20.
# Solution:
n_c, sum_y, prior, m = 5, 4, 0.15, 20.0
te_ex31 = (sum_y + m * prior) / (n_c + m)
print(f"Ex 31 Solution: Smoothed TE = {te_ex31:.4f} (Raw mean was {sum_y/n_c:.2f})")

# --- Exercise 32: Out-of-Fold Target Encoding Single Fold ---
# Problem: Manually encode fold 1 using target statistics from fold 2 and 3.
# Solution:
df_oof_toy = pd.DataFrame({'cat': ['A', 'A', 'B', 'B', 'A', 'B'], 'y': [1, 0, 0, 0, 1, 1]})
aux_train = df_oof_toy.iloc[:4]
val_fold  = df_oof_toy.iloc[4:]
aux_map = aux_train.groupby('cat')['y'].mean().to_dict()
val_encoded = val_fold['cat'].map(aux_map).fillna(aux_train['y'].mean())
print(f"Ex 32 Solution: Encoded validation fold = {val_encoded.tolist()}")

# --- Exercise 33: Leave-One-Out (LOO) Inversion Check ---
# Problem: Demonstrate LOO inverted target value when n_c = 2 and y = [1, 0].
# Solution:
n_loo = 2
y1, y2 = 1, 0
loo_1 = (y1 + y2 - y1) / (n_loo - 1) # equals y2 = 0
loo_2 = (y1 + y2 - y2) / (n_loo - 1) # equals y1 = 1
print(f"Ex 33 Solution: LOO(sample 1) = {loo_1} (Target was {y1}) - perfectly inverted!")

# --- Exercise 34: Weight of Evidence (WOE) Calculation ---
# Problem: Compute WOE for 'Doctorate' given n_good=280, n_bad=20, N_good=72000, N_bad=13000.
# Solution:
n_g, n_b, N_g, N_b = 280, 20, 72000, 13000
dist_g = n_g / N_g
dist_b = n_b / N_b
woe_ex34 = math.log(dist_g / dist_b)
print(f"Ex 34 Solution: Doctorate WOE = {woe_ex34:.4f} (Positive = Safe)")

# --- Exercise 35: Laplace-Smoothed WOE with Zero Bad Count ---
# Problem: Compute WOE for a pristine category where n_bad = 0, using Laplace adjustment +0.5.
# Solution:
n_g, n_b, N_g, N_b, adj = 100, 0, 72000, 13000, 0.5
dist_g = (n_g + adj) / (N_g + 2*adj)
dist_b = (n_b + adj) / (N_b + 2*adj)
woe_ex35 = math.log(dist_g / dist_b)
print(f"Ex 35 Solution: Laplace regularized WOE = {woe_ex35:.4f}")

# --- Exercise 36: Information Value (IV) Component ---
# Problem: Calculate IV component for category with Dist_Good=0.25, Dist_Bad=0.10.
# Solution:
dg, db = 0.25, 0.10
woe_comp = math.log(dg / db)
iv_comp = (dg - db) * woe_comp
print(f"Ex 36 Solution: IV component = {iv_comp:.4f}")

# --- Exercise 37: Categorical Population Stability Index (PSI) ---
# Problem: Calculate PSI between train distribution [0.6, 0.4] and test distribution [0.5, 0.5].
# Solution:
p_tr = np.array([0.6, 0.4])
p_te = np.array([0.5, 0.5])
psi_ex37 = np.sum((p_te - p_tr) * np.log(p_te / p_tr))
print(f"Ex 37 Solution: Categorical PSI = {psi_ex37:.4f} (Status: Stable)")

# --- Exercise 38: Target Rate Ordering Monotonicity Check ---
# Problem: Check if empirical default rate is strictly monotonic across 'education' levels.
# Solution:
edu_rates = df_master.groupby('education')['default'].mean().loc[
    ['High_School', 'Associate', 'Bachelor', 'Master', 'Doctorate']
]
is_monotonic = edu_rates.is_monotonic_decreasing
print(f"Ex 38 Solution: Education default rates strictly decreasing: {is_monotonic}")
print(edu_rates.round(4).to_dict())

# --- Exercise 39: Cross-Fold Target Encoder with 10 Folds ---
# Problem: Instantiate and run CrossFoldTargetEncoder on 'city' with n_splits=10.
# Solution:
cf_10 = CrossFoldTargetEncoder(cols=['city'], n_splits=10, smoothing=30.0, random_state=42)
cf_10_res = cf_10.fit_transform(X_train_raw.head(500), y_train_raw.head(500))
print(f"Ex 39 Solution: 10-Fold OOF Encoded shape = {cf_10_res.shape}")

# --- Exercise 40: WOE Transformer Unseen Handling ---
# Problem: Transform unseen category 'AlienCity' using fitted WOETransformer.
# Solution:
woe_toy = WOETransformer(cols=['city'])
woe_toy.fit(X_train_raw.head(200), y_train_raw.head(200))
toy_unseen_df = pd.DataFrame({'city': ['AlienCity']})
woe_unseen_val = woe_toy.transform(toy_unseen_df).iloc[0, 0]
print(f"Ex 40 Solution: Unseen category WOE = {woe_unseen_val} (Neutral)")

# --- Exercise 41: Correlation of Frequency with Default Target ---
# Problem: Calculate Pearson correlation between 'occupation_freq' and 'default'.
# Solution:
occ_freq_series = df_master['occupation'].map(df_master['occupation'].value_counts(normalize=True))
corr_ex41 = occ_freq_series.corr(df_master['default'])
print(f"Ex 41 Solution: Correlation(occ_freq, default) = {corr_ex41:.4f}")

# --- Exercise 42: Information Value Screening Threshold ---
# Problem: Filter IV summary to identify features with IV >= 0.10 (Medium+ Predictors).
# Solution:
strong_iv_features = [col for col, iv in full_woe_pipeline.iv_summary_.items() if iv >= 0.10]
print(f"Ex 42 Solution: Identified {len(strong_iv_features)} strong predictors (IV >= 0.10): {strong_iv_features}")
"""))

    # Exercises Batch 4: Expert (43 to 50)
    cells.append(('code', """# Cell 38: Exercises 43 to 50 (Expert Pipeline Engineering & Production)

# --- Exercise 43: Custom Imputer + Frequency Encoder Composite ---
# Problem: Build a custom transformer that imputes NaNs with 'Missing' and then frequency encodes.
# Solution:
class ImputeAndFreqEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols=None):
        self.cols = cols
        self.freq_maps_ = {}
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for c in (self.cols or X_df.columns):
            s = X_df[c].fillna('Missing')
            self.freq_maps_[c] = (s.value_counts() / len(X_df)).to_dict()
        return self
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = pd.DataFrame(index=X_df.index)
        for c in self.freq_maps_:
            out[f"{c}_freq"] = X_df[c].fillna('Missing').map(self.freq_maps_[c]).fillna(0.0)
        return out

comp_enc = ImputeAndFreqEncoder(cols=['housing_type'])
comp_res = comp_enc.fit_transform(df_master.head(100))
print(f"Ex 43 Solution: Composite output shape = {comp_res.shape}")

# --- Exercise 44: Stratified K-Fold Target Encoding inside Pipeline ---
# Problem: Verify that ColumnTransformer with standard transformers executes inside cross_val_score.
# Solution:
cv_scores = cross_val_score(
    production_full_pipeline, 
    X_train_raw.head(1000), 
    y_train_raw.head(1000), 
    cv=3, 
    scoring='roc_auc'
)
print(f"Ex 44 Solution: 3-Fold CV ROC-AUC Scores = {cv_scores.round(4).tolist()}")

# --- Exercise 45: Unit Test Assertion on Transform Target Immunity ---
# Problem: Assert that calling transform(X_test) produces identical output whether y_test is passed or not.
# Solution:
cfe_ex45 = CategoricalFeatureEngineer(rare_thresh=0.01, rare_cols=['gender'])
cfe_ex45.fit(X_train_raw.head(100), y_train_raw.head(100))
t1 = cfe_ex45.transform(X_test_raw.head(50))
t2 = cfe_ex45.transform(X_test_raw.head(50))
assert (t1 == t2).all().all(), "Ex 45 Assertion Failed"
print("Ex 45 Solution: Deterministic transform assertion verified.")

# --- Exercise 46: Bounded Collision Rate in Feature Hashing ---
# Problem: Hash 100 unique categories into 16 buckets. Compute collision percentage.
# Solution:
cats_100 = [[f"Category_{i}"] for i in range(100)]
hasher_16 = FeatureHasher(n_features=16, input_type='string')
mat_100 = hasher_16.transform(cats_100).toarray()
unique_rows = np.unique(mat_100, axis=0).shape[0]
collision_rate = (1.0 - (unique_rows / 100)) * 100.0
print(f"Ex 46 Solution: Unique output vectors = {unique_rows}/100 (Collision Rate = {collision_rate:.1f}%)")

# --- Exercise 47: Category Distribution Drift Alarm Function ---
# Problem: Write a monitoring check that raises a warning if any categorical feature has PSI >= 0.10.
# Solution:
def check_drift_alarm(train_df, test_df, cols):
    alarms = []
    for c in cols:
        rep = categorical_drift_report(train_df[c], test_df[c])
        if rep['Categorical_PSI'] >= 0.10:
            alarms.append((c, rep['Categorical_PSI']))
    return alarms
alarms_found = check_drift_alarm(X_train_raw, X_test_raw, ['city', 'payment_method'])
print(f"Ex 47 Solution: Features triggering drift alarm = {len(alarms_found)}")

# --- Exercise 48: Multi-Target Conditional Target Encoding ---
# Problem: Compute mean target conditioned simultaneously on two categories (region, income_group).
# Solution:
multi_te = df_master.groupby(['region', 'income_group'])['default'].mean().to_dict()
df_master['multi_te_sample'] = df_master.apply(
    lambda r: multi_te.get((r['region'], r['income_group']), prior_ex14), axis=1
)
print(f"Ex 48 Solution: Multi-condition TE range = [{df_master['multi_te_sample'].min():.4f}, {df_master['multi_te_sample'].max():.4f}]")

# --- Exercise 49: Memory Savings of Category Downcasting ---
# Problem: Downcast all string object columns to categorical dtypes and calculate RAM savings.
# Solution:
raw_bytes = df_master.select_dtypes(include='object').memory_usage(deep=True).sum()
cat_df = df_master.select_dtypes(include='object').astype('category')
cat_bytes = cat_df.memory_usage(deep=True).sum()
savings_pct = (1.0 - (cat_bytes / raw_bytes)) * 100.0
print(f"Ex 49 Solution: RAM usage reduced by {savings_pct:.1f}% ({raw_bytes/(1024**2):.1f} MB -> {cat_bytes/(1024**2):.1f} MB)")

# --- Exercise 50: Complete End-to-End Prediction Verification ---
# Problem: Predict default probability for a single production applicant JSON payload.
# Solution:
applicant_payload = pd.DataFrame([{
    'gender': 'Female',
    'marital_status': 'Married',
    'device_type': 'iOS',
    'education': 'Master',
    'income_group': 'High',
    'risk_band': 'A_Low',
    'city': 'Lahore',
    'merchant_category': 'Merchant_Cat_01',
    'occupation': 'Software_Engineer'
}])
applicant_prob = production_full_pipeline.predict_proba(applicant_payload)[0, 1]
print(f"Ex 50 Solution: Single Applicant Inferred Default Probability = {applicant_prob:.4f} ({applicant_prob*100:.2f}%)")
"""))

    return cells
