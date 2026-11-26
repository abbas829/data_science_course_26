"""
part12_exam_mastery_capstone.py
Week 8 Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
Sections 50 to 55:
- Sec 50: Feature Engineering Practical Exam (Unguided B2B SaaS Churn Challenge & Full Reference Implementation)
- Sec 51: Expert Feature Engineering 25-Point Pre-Flight Audit Checklist
- Sec 52: 10 Foundational Mental Models of Feature Engineering
- Sec 53: Day 50 Mastery Test (50 Questions Across 5 Disciplines with Detailed Answer Keys)
- Sec 54: Phase 6 Curriculum Progression Roadmap (Days 50 to 56)
- Sec 55: Final Learning Outcome & Executive Summary
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 1: Markdown — Section 50 Practical Exam Challenge
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 50. Feature Engineering Practical Exam: B2B Enterprise SaaS Churn

### Objective & Rules:
In this practical exam, you are presented with a brand new, raw **B2B SaaS Subscription Dataset** ($N = 10,000$ enterprise customer accounts). You must independently:
1. Audit the raw business attributes.
2. Formulate domain-driven hypotheses.
3. Engineer mathematical ratios, behavioral velocities, temporal recency metrics, and interactions.
4. Build a leakage-safe scikit-learn `Pipeline`.
5. Prove that your engineered features deliver a statistically significant performance lift over a baseline model.

### Evaluation Criteria:
* **Leakage Prevention (Pass/Fail)**: Zero lookahead bias or target contamination.
* **Mathematical Robustness (25%)**: Safe division, non-negative durations, bounded outliers.
* **Domain Relevance (25%)**: Appropriate SaaS metrics (ARPU, Seat Utilization, Ticket Escalation Rate).
* **Pipeline Integration (25%)**: Unified transformer integration with zero manual scoring steps.
* **Empirical Lift (25%)**: Lift in Test ROC-AUC $> +0.10$ over raw baseline.
"""))

    # -------------------------------------------------------------------------
    # CELL 2: Code — Exam Dataset Generation & Baseline
    # -------------------------------------------------------------------------
    code_exam_data = r"""# =============================================================================
# EXAM DATASET SYNTHESIS: B2B ENTERPRISE SAAS PLATFORM (N = 10,000)
# =============================================================================
def generate_saas_exam_dataset(n_samples=10000, random_state=42):
    rng = np.random.default_rng(random_state)
    ref_date = datetime(2026, 9, 30)
    
    account_ids = [f"ACCT_{i:05d}" for i in range(1, n_samples + 1)]
    company_size = rng.choice(['Startup', 'SMB', 'Mid-Market', 'Enterprise'], size=n_samples, p=[0.30, 0.40, 0.20, 0.10])
    plan_tier = rng.choice(['Basic', 'Pro', 'Enterprise_Plus'], size=n_samples, p=[0.45, 0.40, 0.15])
    
    tenure_months = rng.integers(1, 48, size=n_samples)
    contract_dates = [ref_date - timedelta(days=int(m * 30.5)) for m in tenure_months]
    
    licensed_seats = rng.choice([5, 15, 50, 200, 1000], size=n_samples, p=[0.35, 0.30, 0.20, 0.10, 0.05])
    # Active seats typically lower than licensed
    active_seats = np.clip(licensed_seats * rng.uniform(0.10, 1.10, size=n_samples), 1, licensed_seats * 2).astype(int)
    
    monthly_recurring_revenue = np.clip(licensed_seats * rng.uniform(25, 45, size=n_samples), 100, 50000).round(2)
    api_calls_last_30d = np.clip(active_seats * rng.poisson(lam=1200, size=n_samples), 0, 5000000)
    support_tickets_raised = rng.poisson(lam=3.5, size=n_samples)
    unresolved_tickets = np.clip(support_tickets_raised - rng.poisson(lam=2.5, size=n_samples), 0, support_tickets_raised)
    
    recency_last_login_days = rng.geometric(p=0.08, size=n_samples) - 1
    last_login_dates = [ref_date - timedelta(days=int(d)) for d in recency_last_login_days]
    
    nps_score = np.clip(rng.normal(7.5, 2.2, size=n_samples), 0, 10).round(1)
    past_due_invoices = rng.poisson(lam=0.3, size=n_samples)
    
    # Ground Truth Churn Probability driven by engineered domain dynamics:
    # - Low seat utilization (paying for unused seats)
    # - High unresolved support ticket ratio
    # - Inactivity recency
    # - Past due invoices
    seat_util = active_seats / (licensed_seats + 1e-5)
    ticket_burden = unresolved_tickets / (support_tickets_raised + 1.0)
    
    log_odds = (
        -2.50
        - 2.80 * (seat_util - 0.70)             # Under-utilized accounts churn heavily
        + 2.20 * ticket_burden                  # Frustration with support leads to churn
        + 0.05 * recency_last_login_days        # Disengagement recency
        + 1.80 * (past_due_invoices > 0).astype(float) # Billing friction
        - 0.25 * (nps_score - 7.0)              # Promoter satisfaction mitigates churn
        + rng.normal(0, 0.35, size=n_samples)
    )
    prob_churn = 1.0 / (1.0 + np.exp(-log_odds))
    churned = (rng.uniform(0, 1, size=n_samples) < prob_churn).astype(int)
    
    return pd.DataFrame({
        'account_id': account_ids,
        'company_size': company_size,
        'plan_tier': plan_tier,
        'contract_start_date': pd.to_datetime(contract_dates),
        'last_login_date': pd.to_datetime(last_login_dates),
        'tenure_months': tenure_months,
        'licensed_seats': licensed_seats,
        'active_seats': active_seats,
        'monthly_recurring_revenue': monthly_recurring_revenue,
        'api_calls_last_30d': api_calls_last_30d,
        'support_tickets_raised': support_tickets_raised,
        'unresolved_tickets': unresolved_tickets,
        'nps_score': nps_score,
        'past_due_invoices': past_due_invoices,
        'churned': churned
    })

df_saas_exam = generate_saas_exam_dataset(n_samples=10000, random_state=42)
print(f"Exam Dataset Shape: {df_saas_exam.shape}")
print(f"SaaS Churn Rate   : {df_saas_exam['churned'].mean():.4f}")
df_saas_exam.head(3)
"""
    cells.append(('code', code_exam_data))

    # -------------------------------------------------------------------------
    # CELL 3: Markdown — Exam Hints
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""### Practical Exam Hints (Review Before Looking at Reference Solution)
* **Hint 1 (SaaS Domain)**: Look at `active_seats / licensed_seats`. When companies pay for 100 seats but only 12 employees log in, the CFO cuts the software contract upon renewal.
* **Hint 2 (Support Health)**: Compare `unresolved_tickets` to `support_tickets_raised`. Unresolved ratios $> 0.50$ indicate severe customer pain points.
* **Hint 3 (Activity Velocity)**: Calculate API calls per active user: `api_calls_last_30d / active_seats`.
* **Hint 4 (Temporal Inactivity)**: Compute days since last login relative to `2026-09-30`.
"""))

    # -------------------------------------------------------------------------
    # CELL 4: Code — Complete Exam Reference Implementation & Lift Verification
    # -------------------------------------------------------------------------
    code_exam_solution = r"""# =============================================================================
# EXAM COMPLETE REFERENCE SOLUTION: SAAS CHURN FEATURE SYSTEM
# =============================================================================
# 1. Train / Test Partition
X_saas = df_saas_exam.drop(columns=['churned'])
y_saas = df_saas_exam['churned']

X_saas_tr, X_saas_te, y_saas_tr, y_saas_te = train_test_split(
    X_saas, y_saas, test_size=0.20, random_state=42, stratify=y_saas
)

# 2. Build Minimal Raw Baseline
raw_saas_num = ['tenure_months', 'licensed_seats', 'active_seats', 'monthly_recurring_revenue',
                'api_calls_last_30d', 'support_tickets_raised', 'unresolved_tickets', 'nps_score', 'past_due_invoices']
raw_saas_cat = ['company_size', 'plan_tier']

saas_baseline_pipe = Pipeline([
    ('prep', ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), raw_saas_num),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), raw_saas_cat)
    ])),
    ('clf', LogisticRegression(max_iter=400, random_state=42))
])

saas_baseline_pipe.fit(X_saas_tr, y_saas_tr)
base_saas_auc = roc_auc_score(y_saas_te, saas_baseline_pipe.predict_proba(X_saas_te)[:, 1])
base_saas_f1 = f1_score(y_saas_te, saas_baseline_pipe.predict(X_saas_te))

# 3. Architect Custom SaaS Feature Engineer
class SaaSFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, ref_date='2026-09-30'):
        self.ref_date = pd.to_datetime(ref_date)
        self.feature_names_ = None

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        
        # Domain Ratios
        df['seat_utilization_ratio'] = safe_ratio(df['active_seats'], df['licensed_seats'], clip_bounds=(0.0, 2.0))
        df['unresolved_ticket_ratio'] = safe_ratio(df['unresolved_tickets'], df['support_tickets_raised'], clip_bounds=(0.0, 1.0))
        df['mrr_per_active_seat'] = safe_ratio(df['monthly_recurring_revenue'], df['active_seats'], clip_bounds=(0.0, 5000.0))
        df['api_calls_per_seat'] = safe_ratio(df['api_calls_last_30d'], df['active_seats'], clip_bounds=(0.0, 100000.0))
        
        # Temporal & Recency
        last_log = pd.to_datetime(df['last_login_date'], errors='coerce')
        df['days_since_last_login'] = (self.ref_date - last_log).dt.days.clip(lower=0)
        
        # Risk Flags
        df['severe_underutilization_flag'] = (df['seat_utilization_ratio'] < 0.40).astype(int)
        df['has_past_due_billing'] = (df['past_due_invoices'] > 0).astype(int)
        df['promoter_account_flag'] = (df['nps_score'] >= 8.5).astype(int)
        
        # Synergy Interactions
        df['inactive_x_unresolved'] = df['days_since_last_login'] * df['unresolved_ticket_ratio']
        
        drop_cols = ['account_id', 'contract_start_date', 'last_login_date']
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
        
        self.feature_names_ = np.array(df.columns, dtype=object)
        return df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_

# 4. End-to-End Exam Pipeline
saas_fe = SaaSFeatureEngineer(ref_date='2026-09-30')
saas_sample = saas_fe.fit_transform(X_saas_tr.head(50))
saas_num_eng = saas_sample.select_dtypes(include=[np.number]).columns.tolist()
saas_cat_eng = saas_sample.select_dtypes(include=['object', 'category']).columns.tolist()

saas_engineered_pipe = Pipeline([
    ('fe', SaaSFeatureEngineer(ref_date='2026-09-30')),
    ('prep', ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), saas_num_eng),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), saas_cat_eng)
    ])),
    ('clf', LogisticRegression(max_iter=400, random_state=42))
])

saas_engineered_pipe.fit(X_saas_tr, y_saas_tr)
eng_saas_auc = roc_auc_score(y_saas_te, saas_engineered_pipe.predict_proba(X_saas_te)[:, 1])
eng_saas_f1 = f1_score(y_saas_te, saas_engineered_pipe.predict(X_saas_te))

print("=" * 80)
print("EXAM BENCHMARK: RAW SAAS FEATURES VS. ENGINEERED SAAS DOMAIN PIPELINE")
print("=" * 80)
print(f"Raw Baseline Model   -> ROC-AUC: {base_saas_auc:.4f} | F1-Score: {base_saas_f1:.4f}")
print(f"Engineered Pipeline  -> ROC-AUC: {eng_saas_auc:.4f} | F1-Score: {eng_saas_f1:.4f}")
print(f"Empirical AUC Lift   : +{eng_saas_auc - base_saas_auc:.4f} (+{(eng_saas_auc - base_saas_auc)/base_saas_auc * 100:.2f}%)")
print("=" * 80)
"""
    cells.append(('code', code_exam_solution))

    # -------------------------------------------------------------------------
    # CELL 5: Markdown — Section 51 Expert Checklist
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 51. The Expert Feature Engineering 25-Point Pre-Flight Checklist

Before deploying any feature engineering pipeline to staging or production, verify every single checkpoint:

```text
========================================================================================================
                      ENTERPRISE FEATURE ENGINEERING PRE-FLIGHT CHECKLIST
========================================================================================================
[ ] 1.  Target variable representation and business objective thoroughly understood.
[ ] 2.  Exact millisecond of prediction time defined (Observation vs Outcome Horizon).
[ ] 3.  Every input feature verified to be available at prediction time (Zero Lookahead Bias).
[ ] 4.  Raw variables audited for measurement units, currencies, and localized conventions.
[ ] 5.  Domain-informed relationships, ratios, and rates identified from business stakeholders.
[ ] 6.  Dimensionless ratios constructed to normalize for scale (e.g. DTI, LTI, AOV).
[ ] 7.  Cumulative counts normalized by customer tenure to yield true behavioral rates.
[ ] 8.  Zero-inflated counts converted to companion binary indicators where non-linear steps exist.
[ ] 9.  Division operations wrapped in `safe_ratio` with explicit zero-handling and clipping.
[ ] 10. Continuous variables checked for extreme heavy tails; `log1p` applied where justified.
[ ] 11. Date variables decomposed into calendar components and elapsed durations.
[ ] 12. Recency metrics calculated relative to fixed prediction snapshot timestamps.
[ ] 13. Event-level logs aggregated with robust statistics (sum, mean, median, max, min, std).
[ ] 14. Time-aware rolling lookback windows (7d, 30d, 90d) constructed to measure velocity.
[ ] 15. Interaction terms created selectively on domain-justified pairs (Curse of Dimensionality avoided).
[ ] 16. Categorical frequency encoding computed strictly on training data folds.
[ ] 17. Group-based statistics mapped from training lookups with global fallback imputation.
[ ] 18. Feature names adhere to snake_case standards with descriptive semantic prefixes/suffixes.
[ ] 19. All features comprehensively documented in a centralized Feature Store Catalog.
[ ] 20. Automated unit tests written and passing for all custom feature functions.
[ ] 21. Collinear feature pairs (|r| > 0.95) audited and pruned to avoid structural redundancy.
[ ] 22. Controlled feature ablation study executed to justify the inclusion of each feature block.
[ ] 23. Feature importance analyzed across both tree impurity and permutation metrics.
[ ] 24. Feature engineering logic encapsulated into a scikit-learn custom transformer.
[ ] 25. Complete pipeline verified to produce identical output on training and cold-start test records.
========================================================================================================
```
"""))

    # -------------------------------------------------------------------------
    # CELL 6: Markdown — Section 52 Expert Mental Models
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 52. The 10 Foundational Mental Models of Feature Engineering

1. **Principle 1: Representation Engineering**
   > *Feature engineering is not data cleaning; it is representation engineering. The goal is to reshape the coordinate space so that complex non-linear decision manifolds become linear and monotonic.*

2. **Principle 2: The Prediction-Time Horizon**
   > *A feature has zero value if it cannot be retrieved at the exact millisecond inference executes in production. Always design from the prediction point backward.*

3. **Principle 3: Signal vs. Dimensionality**
   > *More features do not automatically mean more information. Unvetted features dilute gradient updates, fragment decision trees, increase memory footprint, and induce overfitting.*

4. **Principle 4: Codified Domain Knowledge**
   > *The most profound features come from converting human industry expertise into mathematical formulas. An algorithm cannot easily discover what an underwriter has refined over 40 years.*

5. **Principle 5: Ratios Trump Raw Magnitudes**
   > *Raw numbers hide relative capacity; ratios express leverage, burn rate, and efficiency in scale-invariant proportions.*

6. **Principle 6: Entity-Level Rollups**
   > *True competitive advantage lives in relational databases. Aggregation transforms disparate event-level logs into rich, multi-dimensional entity intelligence.*

7. **Principle 7: Temporal Strictness**
   > *Time is an irreversible arrow. Any feature that peeks past the observation cutoff is toxic lookahead bias that will destroy production reliability.*

8. **Principle 8: Leakage-Safe Statefulness**
   > *Every parameter learned from data (means, medians, quantiles, frequencies) belongs strictly to the training fold. Never compute global statistics before splitting.*

9. **Principle 9: Empirical Justification (Ablation)**
   > *Never assume an engineered feature helps. Validate every addition through rigorous cross-validation and feature ablation.*

10. **Principle 10: Simplifying the Learning Problem**
    > *Good feature engineering relieves the learning algorithm of discovering complex physics from scratch, allowing simpler, faster, and more interpretable models to achieve state-of-the-art accuracy.*
"""))

    # -------------------------------------------------------------------------
    # CELL 7: Markdown — Section 53 Day 50 Mastery Test
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 53. Day 50 Mastery Test: 50 Questions & Detailed Answer Keys

---

### Part 1: Conceptual Mastery (Questions 1–15)

1. **Q**: What is the primary difference between data scaling and feature transformation?
   * **Answer**: Scaling changes the range of values (e.g. $[0, 1]$ or $\mu=0, \sigma=1$) without altering the relative shape of the distribution. Feature transformation (e.g. Box-Cox, log1p) alters the distribution shape itself to reduce skewness and stabilize variance.
2. **Q**: Why are domain ratios scale-invariant?
   * **Answer**: Because multiplying both numerator and denominator by a constant (e.g. currency inflation factor $k$) leaves the ratio unchanged: $(k \cdot A) / (k \cdot B) = A / B$.
3. **Q**: What causes division by zero in production feature stores?
   * **Answer**: Inactive accounts, cold-start records, or zero values in valid numerical fields (e.g. zero transactions, zero income, zero debt).
4. **Q**: When is a binary flag preferred over a continuous count?
   * **Answer**: When the underlying phenomenon exhibits a non-linear step-function response where going from 0 to 1 carries massive semantic impact, while subsequent increments carry diminishing returns (e.g. bankruptcies, felony convictions).
5. **Q**: What is the risk of quantile binning with high duplicate values?
   * **Answer**: If more than $1/q$ of the records share the exact same value (e.g. zero spend), `pd.qcut` throws a `ValueError: Bin edges must be unique` unless `duplicates='drop'` is specified.
6. **Q**: How does `np.log1p(x)` differ mathematically from `np.log(x)`?
   * **Answer**: `np.log1p(x)` computes $\ln(1 + x)$. For $x = 0$, $\ln(1 + 0) = 0$, preventing fatal $-\infty$ errors.
7. **Q**: Why are raw calendar dates unusable in generalized linear models?
   * **Answer**: Raw dates are non-numeric strings or datetime objects with no natural linear coefficient; they must be converted into elapsed durations, cyclical components, or categorical seasons.
8. **Q**: What is the Recency Ratio?
   * **Answer**: $\text{Recency Ratio} = \text{days\_since\_last\_activity} / \text{customer\_tenure\_days}$. It measures proportional lifetime dormancy.
9. **Q**: Why should frequency encoding not be computed on the full dataset before splitting?
   * **Answer**: It causes train-test contamination by incorporating validation set category frequencies into training features.
10. **Q**: What is the difference between stateless and stateful transformers?
    * **Answer**: Stateless transformers (e.g. `np.log1p`, `A + B`) require no learned parameters from data; their `fit` method does nothing. Stateful transformers (e.g. `StandardScaler`, frequency mappers) learn parameters from training data during `fit` and apply them during `transform`.
11. **Q**: What is the Curse of Dimensionality in polynomial feature generation?
    * **Answer**: The exponential combinatorial expansion of features ($O(p^d)$), which exhausts memory and causes severe overfitting.
12. **Q**: Why does a decision tree benefit from an explicit ratio feature if it can theoretically split on $A$ and $B$?
    * **Answer**: Approximating a diagonal or hyperbolic boundary requires many orthogonal step splits, which fragments training data into tiny leaves and increases sample complexity.
13. **Q**: What is temporal leakage?
    * **Answer**: Including event records that occurred *after* the prediction timestamp in historical aggregations.
14. **Q**: What is an Ablation Study in machine learning?
    * **Answer**: Systematically removing or adding feature blocks one by one to measure each block's marginal impact on evaluation metrics.
15. **Q**: Why does collinearity hurt linear model coefficients?
    * **Answer**: When features are highly collinear, the $(X^T X)$ matrix is nearly singular, causing coefficient estimates to have massive variance and unstable signs.

---

### Part 2: Code Interpretation (Questions 16–25)

16. **Q**: What does `df['A'].map(train_map).fillna(global_val)` do?
    * **Answer**: Maps categories to values learned on training data, and imputes any unseen categories in the current split with the safe global default.
17. **Q**: What happens if `clip_bounds=(0.0, 10.0)` is used in `safe_ratio`?
    * **Answer**: It caps the output so no value drops below 0.0 or exceeds 10.0, suppressing extreme outlier leverage.
18. **Q**: In `np.select(conditions, choices, default)`, what happens if two conditions are both `True`?
    * **Answer**: The first condition in the list takes precedence; the second is ignored for that record.
19. **Q**: Why use `s.dt.dayofweek` instead of parsing strings with `strptime` in a loop?
    * **Answer**: `dt.dayofweek` is vectorized in compiled C, running orders of magnitude faster.
20. **Q**: What does `df.duplicated().sum()` check after a relational merge?
    * **Answer**: It verifies that a many-to-many Cartesian explosion did not duplicate parent entity rows.
21. **Q**: Why is `FunctionTransformer(np.log1p, validate=True)` useful in a pipeline?
    * **Answer**: It wraps a stateless NumPy function into a scikit-learn transformer compatible with `Pipeline` and `cross_val_score`.
22. **Q**: In `safe_ratio`, why check `np.abs(den) > eps`?
    * **Answer**: To prevent division by zero or extremely tiny floats that produce catastrophic numeric overflow.
23. **Q**: What does `PolynomialFeatures(degree=2, interaction_only=True)` generate?
    * **Answer**: All linear terms and pairwise cross-products ($x_1 x_2$), but excludes quadratic squared terms ($x_1^2$).
24. **Q**: What is the danger of `df['diff'] = df['signup_date'] - df['last_activity_date']`?
    * **Answer**: Signup occurs *before* last activity, so this subtraction yields a negative timedelta.
25. **Q**: What does `joblib.dump(pipeline, 'model.joblib')` persist?
    * **Answer**: The entire computational graph, including custom transformer parameters, preprocessors, and trained model weights.

---

### Part 3: Feature Design Scenarios (Questions 26–35)

26. **Q**: Design a feature for hospital readmission risk using discharge date and previous admissions.
    * **Answer**: `days_since_prior_discharge` and `admissions_count_last_180d`.
27. **Q**: Design a feature for e-commerce return propensity.
    * **Answer**: `historical_return_rate = returned_items_count / total_items_purchased`.
28. **Q**: Design a feature to capture sudden credit card spending acceleration.
    * **Answer**: `spend_velocity = spend_past_7d / ((spend_past_30d / 4) + 1.0)`.
29. **Q**: Design an employee flight risk feature using promotion date and market salary.
    * **Answer**: `tenure_since_last_promotion_months` and `salary_to_market_benchmark_ratio`.
30. **Q**: Design a feature for ride-sharing driver reliability.
    * **Answer**: `ride_completion_rate = completed_trips / (accepted_trips + eps)`.
31. **Q**: Design a feature for real estate valuation capturing lot utilization.
    * **Answer**: `building_to_lot_ratio = living_area_sqft / lot_size_sqft`.
32. **Q**: Design a feature for fraud detection measuring geographical displacement.
    * **Answer**: `transaction_speed_kmh = haversine_distance(loc1, loc2) / (time_delta_hours + eps)`.
33. **Q**: Design a feature for student academic risk.
    * **Answer**: `assignment_submission_delay_hours` and `lms_login_frequency_per_week`.
34. **Q**: Design a feature for predictive maintenance on heavy machinery.
    * **Answer**: `operating_hours_since_last_overhaul` and `thermal_gradient = current_temp / ambient_temp`.
35. **Q**: Design a feature for advertising click-through rate capturing creative wear-out.
    * **Answer**: `ad_frequency_per_user = total_impressions_served / unique_users_reached`.

---

### Part 4: Leakage & Debugging (Questions 36–45)

36. **Q**: A feature `is_account_closed` is used to predict 90-day delinquency. Is this leakage?
    * **Answer**: Yes. Account closure happens *as a consequence* of severe delinquency; it leaks the target.
37. **Q**: You calculate `mean_income_by_zip` using the entire dataset before `train_test_split`. How do you fix it?
    * **Answer**: Split first. Calculate the mean income by zip on `X_train` only. Map to `X_test` with `.map()` and fill missing zips with the global `X_train` mean.
38. **Q**: A junior engineer computes `tenure_days = (datetime.now() - df['signup']).dt.days`. Why is this problematic?
    * **Answer**: `datetime.now()` changes every time the script runs! It creates non-reproducible training data and drift relative to historical snapshots. Use a fixed reference cutoff date.
39. **Q**: You notice 50,000 rows became 120,000 rows after merging transaction aggregations. Why?
    * **Answer**: The transaction table was not grouped by customer ID before merging, creating a one-to-many Cartesian explosion.
40. **Q**: Your custom transformer works during `fit_transform` but fails during `predict` on a single-row dict. Why?
    * **Answer**: It likely assumed a 2D array or specific DataFrame column order that wasn't enforced in `transform`.
41. **Q**: Why does calculating `df['spend'] / df['income']` produce `ValueError` in scikit-learn?
    * **Answer**: Any customer with zero income generates `np.inf`, which scikit-learn rejects.
42. **Q**: A feature has 100% correlation with the target. What is the most likely cause?
    * **Answer**: Target leakage (e.g. an ID, status code, or downstream audit log encoding the label).
43. **Q**: How do you detect if a feature leaked future information?
    * **Answer**: Verify the timestamp of the raw event log: `event_timestamp < prediction_cutoff_timestamp`.
44. **Q**: An engineered feature has 99.9% missing values in production. Why?
    * **Answer**: Column name mismatch, case sensitivity differences (`City` vs `city`), or upstream schema change.
45. **Q**: Why did permutation importance return negative values for 5 engineered features?
    * **Answer**: Shuffling those features *improved* holdout performance, proving they were pure random noise degrading the model.

---

### Part 5: Enterprise Architecture (Questions 46–50)

46. **Q**: What is the purpose of a centralized Feature Store (e.g. Feast, Hopsworks)?
    * **Answer**: To maintain a single source of truth for feature logic, ensuring identical feature values are served in offline batch training and low-latency online inference.
47. **Q**: How do you prevent data skew between training features and production serving features?
    * **Answer**: Encapsulate feature logic into shared, versioned artifacts (e.g. serialized scikit-learn pipelines or containerized feature transformers) executed in both environments.
48. **Q**: When should feature calculations be pushed to SQL/Spark vs Python?
    * **Answer**: Heavy multi-table joins and raw event aggregations on terabyte-scale data should be computed upstream in SQL/Spark/Snowflake; inference-time feature transforms on single payloads should run in Python or C++.
49. **Q**: What is feature lineage?
    * **Answer**: The complete audit trail tracking the raw source tables, SQL queries, code commits, and mathematical transformations that generated a feature.
50. **Q**: How do you monitor engineered features for production drift?
    * **Answer**: Compute Population Stability Index (PSI) or Kolmogorov-Smirnov (KS) tests between inference feature distributions and training baseline distributions on a daily or weekly schedule.
"""))

    # -------------------------------------------------------------------------
    # CELL 8: Markdown — Section 54 & 55 Progression & Final Outcome
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 54. Phase 6 Curriculum Progression Roadmap

Now that you have mastered the fundamentals of feature engineering, domain feature creation, and leakage-safe pipelines, here is your path forward through **Phase 6**:

```text
========================================================================================================
                                 PHASE 6: FEATURE ENGINEERING ROADMAP
========================================================================================================
 Day 50 (TODAY) ───> Feature Engineering Fundamentals, Mathematical Ratios & Domain Creation
         │
         ▼
 Day 51         ───> Advanced Numerical Feature Engineering (Splines, Quantiles, Power Transforms)
         │
         ▼
 Day 52         ───> Categorical Feature Engineering (Target Encoding, CatBoost, Weight of Evidence)
         │
         ▼
 Day 53         ───> Time-Based & Temporal Feature Engineering (Lags, Rolling Windows, Seasonality)
         │
         ▼
 Day 54         ───> Multi-Table Aggregation & Automated Group-Based Features
         │
         ▼
 Day 55         ───> Interaction, Polynomial & Automated Feature Synthesis (AutoFE)
         │
         ▼
 Day 56         ───> Feature Selection Architectures & Phase 6 Feature Engineering Capstone
========================================================================================================
```

---

## 55. Final Learning Outcome: The Senior Practitioner's Decision Framework

You have completed **Day 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features**. 

Whenever you encounter a new raw dataset in your career, execute this mental loop:

```text
                        THE SENIOR FEATURE SCIENTIST'S DECISION LOOP
                        ────────────────────────────────────────────
                               ┌───────────────────────────┐
                               │     Raw Business Data     │
                               └─────────────┬─────────────┘
                                             │
                                             ▼
                             What does the target represent?
                                             │
                                             ▼
                     What information is available at prediction time?
                                             │
                                             ▼
                          What domain relationships exist?
                                             │
                                             ▼
                         Can we express them as safe ratios/rates?
                                             │
                                             ▼
                            Could any feature leak the label?
                                             │
                                             ▼
                        Can it be packaged into a Pipeline?
                                             │
                                             ▼
                           Does it empirically improve CV AUC?
                                             │
                                             ▼
                           [ SHIP TO PRODUCTION FEATURE STORE ]
```

> **Remember**: *Feature engineering is not about generating the maximum number of columns. It is about discovering the right representation of the underlying business reality—safely, robustly, and reproducibly.*
"""))

    return cells
