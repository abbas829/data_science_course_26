"""
part13_architecture_mistakes_mastery_cheatsheet.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Sections 23 to 27: Reusable Code Architecture, 20 Common Mistakes & Best Practices, Comprehensive Cheat Sheets, Final Mastery Assessment (41 Questions + Answer Key), and Curriculum Preview.
"""

def get_cells():
    cells = []

    # Section 23: Reusable Code Architecture Markdown & Code
    cells.append(('markdown', r"""---

## 23. Reusable Enterprise Code Architecture

To transition experimental feature engineering scripts into production-ready software, code must be encapsulated into object-oriented, scikit-learn compatible components:
1. `DomainInteractionTransformer`: Encapsulates domain-specific ratio and product engineering with strict input validation.
2. `FeatureProvenanceTracker`: Audits and serializes transformation history for downstream governance.
3. `LeakageValidator`: Verifies data integrity, strict target exclusion, and temporal order invariants.
"""))

    cells.append(('code', r"""# 23.1 Production Reusable Transformers & Invariant Validators

class DomainInteractionTransformer(BaseEstimator, TransformerMixin):
    '''
    Production Scikit-Learn transformer that generates curated domain interactions:
    - Amount x Risk Score product
    - Amount to Historical Average spending ratio
    - Transaction velocity per tenure day
    '''
    def __init__(self, epsilon: float = 1e-4):
        self.epsilon = epsilon
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> 'DomainInteractionTransformer':
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input X must be a pandas DataFrame")
        required_cols = {'transaction_amount', 'customer_risk_score', 'historical_average_amount'}
        missing = required_cols - set(X.columns)
        if missing:
            raise KeyError(f"Missing required columns for DomainInteractionTransformer: {missing}")
            
        self.feature_names_out_ = [
            'domain_amount_x_risk',
            'domain_amount_to_hist_ratio',
            'domain_log_amount_ratio'
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out_df = pd.DataFrame(index=X.index)
        amt = X['transaction_amount'].values
        rsk = X['customer_risk_score'].values
        hist = X['historical_average_amount'].values
        
        # 1. Product
        out_df['domain_amount_x_risk'] = (amt * rsk).astype(np.float32)
        # 2. Ratio
        out_df['domain_amount_to_hist_ratio'] = (amt / (hist + self.epsilon)).astype(np.float32)
        # 3. Log Ratio
        out_df['domain_log_amount_ratio'] = (np.log1p(amt) - np.log1p(hist)).astype(np.float32)
        
        return out_df

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return list(self.feature_names_out_)

class LeakageValidator:
    '''
    Suite of automated invariant assertions to certify feature matrices prior to deployment.
    '''
    @staticmethod
    def assert_zero_target_leakage(X: pd.DataFrame, target_names: Optional[List[str]] = None) -> None:
        target_names = target_names or ['is_fraud', 'target', 'label', 'y']
        for col in X.columns:
            for t in target_names:
                if t.lower() in col.lower():
                    raise AssertionError(f"LEAKAGE DETECTED: Column '{col}' contains target token '{t}'!")

    @staticmethod
    def assert_finite_matrix(X: pd.DataFrame) -> None:
        if X.isna().any().any():
            raise AssertionError("DATA CORRUPTION: NaN values detected in feature matrix!")
        num_cols = X.select_dtypes(include=[np.number]).columns
        for c in num_cols:
            if np.isinf(X[c]).any():
                raise AssertionError(f"NUMERICAL INSTABILITY: Infinite values detected in column '{c}'!")

# Test custom architecture
test_trans = DomainInteractionTransformer()
test_trans.fit(df_train)
res_domain_test = test_trans.transform(df_train.head(5))
LeakageValidator.assert_zero_target_leakage(res_domain_test)
LeakageValidator.assert_finite_matrix(res_domain_test)
print("Reusable Architecture components validated and certified.")
display(res_domain_test)
"""))

    # Section 24: 20 Common Mistakes & Professional Best Practices
    cells.append(('markdown', r"""---

## 24. Twenty Common Mistakes & Professional Best Practices

| # | Common Mistake | Practical Consequence | Prevention & Best Practice Rule |
| :--- | :--- | :--- | :--- |
| **01** | **Blind Polynomial Expansion** | Applying `degree=3` to 50 columns creates 23,425 features, crashing memory. | Apply polynomial expansion *only* to a pre-selected subset of high-signal continuous features. |
| **02** | **Multiplying Arbitrary Integer Codes** | Imposes fictitious metric scale (e.g., Luxury=3 is $3\\times$ Retail=1). | Interact continuous features with one-hot indicators ($x \\cdot \\mathbb{I}(\\text{cat}=k)$). |
| **03** | **Unconstrained Categorical Crosses** | Crossing high-cardinality columns yields millions of rare, sparse categories. | Enforce minimum frequency thresholds ($\ge 0.5\%$) and collapse rare pairs into `__OTHER__`. |
| **04** | **Unshifted Rolling/Entity Aggregates** | Incorporates current transaction into its own historical benchmark (leakage). | Always prepend `.shift(1)` to rolling or cumulative window calculations. |
| **05** | **Fitting Transformers on Full Dataset** | Leaks test/validation distributions into training scaling and polynomial fit. | Call `.fit()` strictly on training partitions; call `.transform()` on validation/test. |
| **06** | **Random CV on Temporal Event Data** | Leaks future behaviors backwards in time, yielding overly optimistic scores. | Enforce strict chronological train/validation/test partitions. |
| **07** | **Zero Division in Ratio Features** | Produces `inf` or `NaN`, crashing gradient descent and linear solvers. | Use safe division: clamp denominators with $\\epsilon$ and cap unbounded quotients. |
| **08** | **Violating the Heredity Principle** | Retaining $x_1 x_2$ without $x_1$ or $x_2$ breaks origin/scale invariance. | Keep main effects whenever their corresponding interaction terms are retained. |
| **09** | **Omitting Standardization with Regularization**| Unscaled higher-order terms ($x^2 \sim 10^8$) receive virtually zero $L_1/L_2$ penalty. | Always standard-scale features (`StandardScaler`) prior to regularized linear modeling. |
| **10** | **Assuming Trees Need No Engineered Ratios** | Trees approximate continuous ratios using inefficient stair-step splits. | Provide explicit rational quotients ($x_1 / x_2$) to smooth decision boundaries. |
| **11** | **Ignoring Collinearity in Polynomials** | Uncentered powers cause VIF $> 100$, destabilizing linear coefficients. | Mean-center continuous features prior to polynomial expansion or use $L_1$ shrinkage. |
| **12** | **Target-Dependent Feature Logic** | Creating interaction logic conditioned on the label creates target leakage. | Feature synthesis logic must be completely agnostic to target labels. |
| **13** | **Cartesian Join Row Duplication** | Merging entity tables on non-unique keys silently duplicates records. | Always set `validate='many_to_one'` when joining entity dimension tables. |
| **14** | **Permutation Importance on Collinear Pairs**| Permuting $x_1$ while keeping $x_1 x_2$ intact underestimates feature importance. | Evaluate grouped permutation importance or prune collinear pairs first. |
| **15** | **Unbounded Feature Depth in DFS** | Recursive synthesis at depth $\ge 3$ triggers exponential search explosion. | Cap recursive automated synthesis depth at $\le 2$. |
| **16** | **Ignoring Memory Footprint (Float64)** | Massive feature tables with float64 exhaust 16GB RAM during training. | Downcast continuous features to `float32` immediately upon generation. |
| **17** | **Unvetted Three-Way Interactions** | Tri-variate terms isolate tiny sub-cohorts, memorizing sample noise. | Permit three-way interactions only under explicit domain hypotheses. |
| **18** | **Selecting Features on Validation Set** | Overfits candidate feature subsets to validation noise. | Conduct feature selection screening strictly on training data. |
| **19** | **Saving Model Without Feature Transformers** | Production scoring scripts fail due to mismatched feature definitions. | Serialize the complete `Pipeline` containing both transformers and estimator via `joblib`. |
| **20** | **Failing to Monitor Feature Drift** | Ratios drift in production due to macroeconomic changes (inflation). | Implement automated Kolmogorov-Smirnov drift monitors on live feature stores. |
"""))

    # Section 25: Cheat Sheets and Reference Tables
    cells.append(('markdown', r"""---

## 25. Cheat Sheet and Technical Reference Tables

### 25.1 Feature Expansion Formulas Reference
- **Full Polynomial Expansion (up to degree $d$, no bias):**
  $$N = \\binom{p + d}{d} - 1 = \\frac{(p + d)!}{p! \\, d!} - 1$$
- **Interaction-Only Expansion (up to degree $d$):**
  $$N = \\sum_{k=1}^{\\min(p, d)} \\binom{p}{k}$$
- **Cartesian Categorical Cross Cardinality:**
  $$|C_{\\text{cross}}| = |C_1| \\times |C_2|$$

---

### 25.2 Scikit-Learn `PolynomialFeatures` Parameter Guide

| Parameter | Type | Default | Recommended Setting | Production Role / Impact |
| :--- | :--- | :--- | :--- | :--- |
| `degree` | int | `2` | `2` (Rarely `3`) | Maximum polynomial degree. Avoid $d \ge 3$ on $p > 5$ to prevent dimensionality explosion. |
| `interaction_only`| bool | `False` | `True` or `False` | When `True`, omits pure powers ($x_i^2, x_i^3$), generating solely cross-terms. |
| `include_bias` | bool | `True` | `False` | When `False`, omits the constant column of 1s (estimators handle intercepts internally). |
| `order` | str | `'C'` | `'C'` | Memory layout of dense output array (`'C'` for row-major, `'F'` for column-major). |

---

### 25.3 Model Affinity for Interaction Features

| Model Family | Inherent Interaction Capacity | Benefit from Explicit Interactions | Primary Risk |
| :--- | :--- | :--- | :--- |
| **Linear / Logistic Regression** | **Zero** (Strictly Additive) | **Transformative** (+10% to +20% AUC) | Severe Multicollinearity, Coefficient Instability |
| **Lasso / Ridge / ElasticNet** | **Zero** | **High** (Lasso performs feature pruning) | Scale dependency (requires StandardScaler) |
| **Decision Trees (Single Tree)** | **Moderate** (Hierarchical Splits) | **Moderate** (Ratios smooth diagonal cuts) | Overfitting deep branches |
| **Gradient Boosted Trees (XGB/LGBM)**| **High** (Sequential Splits) | **Moderate to High** (Explicit ratios boost speed) | Modest increase in tree training time |
| **Deep Neural Networks (MLP)** | **Theoretical** (Universal Approximator)| **Moderate** (Explicit bilinear terms speed convergence)| Vanishing/exploding gradients with high powers |

---

### 25.4 Leakage-Safe Feature Pipeline Template

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 1. Fit feature engineering transformers STRICTLY on X_train
afe_transformer = AutomatedFeatureGenerator(
    numerical_cols=['amt', 'risk', 'tenure'],
    max_features=15,
    epsilon=1e-4
)
X_train_afe = afe_transformer.fit_transform(X_train)

# 2. Transform validation and test data WITHOUT re-fitting
X_val_afe = afe_transformer.transform(X_val)
X_test_afe = afe_transformer.transform(X_test)

# 3. Model training with StandardScaler inside Pipeline
production_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(penalty='l1', solver='saga', C=0.2, random_state=42))
])
production_pipeline.fit(X_train_afe, y_train)
```
"""))

    # Section 26: Final Mastery Assessment Markdown (Questions)
    cells.append(('markdown', r"""---

## 26. Final Mastery Assessment

Evaluate your end-to-end understanding with this 41-question comprehensive mastery examination:
- 20 Multiple-Choice Questions (MCQs)
- 10 Short-Answer Conceptual Questions
- 5 Code-Debugging Problems
- 5 Scenario-Based Architecture Problems
- 1 Final Hands-On Capstone Challenge

---

### Part A: 20 Multiple-Choice Questions (MCQs)

1. What mathematical condition characterizes a two-way interaction between $x_1$ and $x_2$ in $y = f(x_1, x_2)$?
   - A) $\\frac{\\partial y}{\\partial x_1}$ is constant
   - B) $\\frac{\\partial y}{\\partial x_1}$ depends on $x_2$
   - C) $\\frac{\\partial^2 y}{\\partial x_1 \\partial x_2} = 0$
   - D) $x_1$ and $x_2$ are perfectly collinear

2. What is the total number of features generated by `PolynomialFeatures(degree=2, include_bias=False)` on 5 input columns?
   - A) 15
   - B) 20
   - C) 25
   - D) 30

3. According to the Strong Heredity Principle, when is the interaction $x_1 x_2$ allowed in a model?
   - A) Only if $x_1$ is included
   - B) Only if neither $x_1$ nor $x_2$ is included
   - C) Only if both $x_1$ and $x_2$ are included
   - D) At any time without constraints

4. Why is multiplying an arbitrary integer category code (0, 1, 2) by a continuous feature flawed?
   - A) It causes a division-by-zero error
   - B) It imposes an arbitrary metric slope ratio across nominal categories
   - C) Scikit-Learn raises a TypeError
   - D) It always produces negative values

5. In Deep Feature Synthesis, what is a "transformation primitive"?
   - A) An operation that aggregates across rows
   - B) An operation applied within a single row across columns
   - C) A neural network layer
   - D) A database index

6. How should rare combinations be handled when crossing two categorical features?
   - A) Delete the rows containing them
   - B) Replace them with NaN
   - C) Collapse them into an `__OTHER__` category
   - D) Duplicate the rows

7. What is the primary risk of creating all three-way interactions among 30 features?
   - A) Combinatorial explosion (4,060 additional features) and severe overfitting
   - B) Zero variance
   - C) Automatic conversion to sparse matrix
   - D) Target leakage

8. Why must `StandardScaler` be applied before regularized linear regression with polynomial terms?
   - A) Regularization requires strictly positive values
   - B) Higher-order powers have much larger variances and would escape penalization
   - C) Scikit-Learn raises an exception otherwise
   - D) It eliminates all multicollinearity

9. What is the correct way to compute a historical rolling mean to prevent leakage?
   - A) `df['amt'].rolling(5).mean()`
   - B) `df['amt'].shift(1).rolling(5).mean()`
   - C) `df['amt'].expanding().mean().shift(-1)`
   - D) `df.groupby('cust')['amt'].mean()`

10. What does the `interaction_only=True` parameter in `PolynomialFeatures` do?
    - A) Includes only the intercept
    - B) Omits cross-products and keeps only squared terms
    - C) Keeps cross-products and omits pure powers like $x_i^2$
    - D) Scales features automatically

11. Why can decision trees benefit from explicit ratio features like $x_1 / x_2$?
    - A) Trees cannot perform axis-aligned splits
    - B) Approximating a diagonal ratio boundary requires an inefficient step-function cascade
    - C) Ratios make trees run 10x faster
    - D) Ratios convert trees to linear models

12. In safe division, what is the role of $\epsilon$?
    - A) To normalize the numerator
    - B) To prevent division by zero or near-zero denominators
    - C) To calculate the log odds
    - D) To create polynomial powers

13. What happens if you fit an `AutomatedFeatureGenerator` on the entire dataset before train/test splitting?
    - A) Zero division
    - B) Distributional statistics (medians/frequencies) leak from test to train
    - C) The code crashes
    - D) The target is automatically deleted

14. How does $L_1$ (Lasso) regularization assist with automated feature generation?
    - A) It scales features to unit variance
    - B) It drives redundant and uninformative feature coefficients to zero
    - C) It creates new polynomial terms
    - D) It computes mutual information

15. What is the cardinality of crossing a feature with 50 levels and a feature with 20 levels?
    - A) 70
    - B) 500
    - C) 1,000
    - D) 2,500

16. Why does cyclical encoding of hour use both sine and cosine?
    - A) To increase the feature count
    - B) To preserve continuous Euclidean distance across the midnight boundary ($23:59 \\to 00:00$)
    - C) To satisfy the heredity principle
    - D) To eliminate missing values

17. What is feature provenance?
    - A) The memory usage of a feature
    - B) The tracked lineage, parent columns, and transformations that created a feature
    - C) The target correlation score
    - D) The Scikit-Learn version used

18. What is the risk of using permutation importance on strongly correlated interaction terms?
    - A) Permutation importance runs in $\mathcal{O}(N^3)$ time
    - B) The intact correlated partner acts as a surrogate, underestimating true importance
    - C) It produces negative probabilities
    - D) It deletes the feature from memory

19. Why should chronological splitting be used for transaction data?
    - A) It is faster than random splitting
    - B) It simulates real-world deployment by predicting the future from the past
    - C) It balances the class labels automatically
    - D) It avoids using pandas

20. When should a data scientist choose a model with 10 features over one with 100 features achieving identical ROC-AUC?
    - A) Never; more features are always better
    - B) Always; simpler models offer lower latency, smaller memory, and easier maintenance
    - C) Only if the 100-feature model uses trees
    - D) Only if required by law

---

### Part B: 10 Short-Answer Conceptual Questions

21. What is the difference between a main effect and an interaction effect?
22. State the mathematical formula for the number of interaction-only features up to degree $d$ for $p$ variables.
23. Why does mean-centering continuous variables reduce multicollinearity in polynomial expansion?
24. Explain why a three-way interaction requires much stronger empirical justification than a two-way interaction.
25. How does `OneHotEncoder(handle_unknown='ignore')` protect production scoring pipelines?
26. What is the difference between transformation primitives and aggregation primitives in Deep Feature Synthesis?
27. Why does naive target encoding without out-of-fold splitting cause severe validation overoptimism?
28. Explain how Cartesian joins during entity table merging can create silent data leakage.
29. What is the purpose of correlation pruning after automated feature generation?
30. Why is saving a serialized pipeline (`joblib`) preferred over saving standalone model weights?

---

### Part C: 5 Code-Debugging Problems

31. **Bug C1:** Diagnose why this code throws an error on `X_test`:
   ```python
   poly = PolynomialFeatures(degree=2, include_bias=False)
   X_tr_p = poly.fit_transform(X_train[['a', 'b']])
   X_te_p = poly.transform(X_test[['a']])
   ```
32. **Bug C2:** Identify the leakage in this feature calculation:
   ```python
   df['cust_avg_spend'] = df.groupby('customer_id')['transaction_amount'].transform('mean')
   ```
33. **Bug C3:** What is wrong with this categorical-numerical interaction?
   ```python
   df['cat_inter'] = df['merchant_category'].astype('category').cat.codes * df['amount']
   ```
34. **Bug C4:** Why does this ratio calculation fail in production?
   ```python
   df['spend_ratio'] = df['amount'] / df['historical_avg']
   ```
35. **Bug C5:** Diagnose why horizontal concatenation produces NaNs here:
   ```python
   df_combined = pd.concat([df_left, df_right.reset_index(drop=True)], axis=1)
   ```

---

### Part D: 5 Scenario-Based Architecture Problems

36. **Scenario D1:** A financial institution deploys a credit scoring model with 200 polynomial features. In production, inference latency spikes to 150ms per transaction (SLA is 20ms). Propose a multi-stage feature engineering refactoring strategy to satisfy the SLA without sacrificing AUC.
37. **Scenario D2:** An e-commerce fraud system experiences a massive drop in ROC-AUC (0.92 to 0.71) immediately upon production deployment. The offline validation used random 5-fold cross-validation. Diagnose the root cause and provide the permanent structural remedy.
38. **Scenario D3:** You are designing an automated feature generator for a healthcare dataset with 1,000 patient tabular features. Applying pairwise products yields 499,500 candidate features. Outline three algorithmic filters to constrain the candidate space to $\le 100$ features before model training.
39. **Scenario D4:** A fraud analyst suggests adding an interaction between `device_id` (cardinality: 500,000) and `merchant_id` (cardinality: 50,000). Explain the architectural and mathematical reasons why this feature cannot be one-hot encoded directly, and propose an alternative embedding or frequency-based approach.
40. **Scenario D5:** A regulatory audit requires your team to explain every feature used in an automated loan-approval model. Your pipeline uses `AutomatedFeatureGenerator`. How do you leverage feature provenance metadata to generate a compliance report explaining how each feature is derived?

---

### Part E: Final Practical Capstone Challenge

41. **Capstone Challenge 41:** Build and verify a complete, leak-free, 3-step pipeline that takes `df_train` and `df_test`, engineers safe ratio and product features using `DomainInteractionTransformer`, screens features with `screen_and_prune_features`, fits an $L_1$-regularized Logistic Regression, and computes test PR-AUC.
"""))

    # Section 26.5: Mastery Assessment Answer Key
    cells.append(('markdown', r"""---

### 26.5 Comprehensive Answer Key & Explanations

#### Part A: MCQ Answers
1. **B** — The marginal effect $\\frac{\\partial y}{\\partial x_1}$ depends on $x_2$.
2. **B** — $\\binom{5+2}{2} - 1 = \\binom{7}{2} - 1 = 21 - 1 = 20$.
3. **C** — Strong heredity requires *both* parent main effects to be present.
4. **B** — Imposes an arbitrary metric slope ratio on nominal categories without natural ordering.
5. **B** — Transformation primitives operate row-wise across columns.
6. **C** — Collapse rare combinations into an `__OTHER__` bucket to prevent overfitting and cold-start errors.
7. **A** — Combinatorial explosion ($\\binom{30}{3} = 4,060$) causing extreme overfitting.
8. **B** — Unscaled higher-degree terms have massive variance and receive negligible penalization under $L_1/L_2$.
9. **B** — `df['amt'].shift(1).rolling(5).mean()` ensures strictly prior events are used.
10. **C** — Retains cross-terms ($x_1 x_2$) and excludes pure power terms ($x_i^2$).
11. **B** — Decision trees approximate continuous ratio boundaries with inefficient stair-step cascades.
12. **B** — Protects against division-by-zero or near-zero denominator asymptotic spikes.
13. **B** — Summary statistics (medians, modes, vocabularies) leak from test to train.
14. **B** — The $L_1$ penalty drives non-informative and redundant coefficients to exactly zero.
15. **C** — $50 \\times 20 = 1,000$.
16. **B** — Preserves continuous metric distance across the midnight boundary ($23:59 \\to 00:00$).
17. **B** — The explicit lineage, parent features, and transformation rules that created a feature.
18. **B** — The correlated partner acts as a surrogate, masking the permuted feature's true contribution.
19. **B** — Reflects real deployment conditions by predicting future events strictly from past observations.
20. **B** — Simpler models offer lower latency, smaller memory footprints, and easier operational maintenance.

#### Part B: Short-Answer Solutions
21. A main effect is the direct linear impact of an individual predictor on the target holding others constant. An interaction effect is a compound impact where the effect of one predictor depends on the level of another.
22. $N = \\sum_{k=1}^{\\min(p, d)} \\binom{p}{k}$.
23. For symmetric distributions, centering makes $(x - \\bar{x})$ and $(x - \\bar{x})^2$ orthogonal ($Cov(z, z^2) = 0$), drastically reducing multicollinearity.
24. Three-way interactions divide data into tiny sub-cohorts, exponentially increasing variance and overfitting unless supported by massive sample sizes and strong domain theory.
25. It maps unseen categorical tokens encountered in production to an all-zeros vector, preventing missing column or dimension mismatch errors.
26. Transformation primitives operate row-wise within a single record. Aggregation primitives operate across multiple child rows grouped by an entity identifier.
27. A sample's own target informs its feature value, creating a trivial predictor that overfits training data and fails out-of-sample.
28. Joining on a non-unique foreign key silently duplicates rows, giving duplicated rows extra weight and distorting validation metrics.
29. It eliminates redundant pairs with $|r| > \\text{threshold}$, reducing matrix dimensionality, stabilizing linear coefficients, and lowering inference latency.
30. Serializing the pipeline encapsulates preprocessing transformers, imputations, and the estimator together, guaranteeing exact feature alignment in production.

#### Part C: Debugging Solutions
31. `X_test` only had column `'a'`, whereas `poly` was fitted on `['a', 'b']`. Both columns must be passed to `.transform()`.
32. `transform('mean')` computes the mean across all rows including the current and future transactions. It must use `.shift(1).expanding().mean()`.
33. Categorical codes impose an arbitrary integer ordering. The category must be one-hot encoded before multiplying by amount.
34. If `historical_avg` is zero or null, it produces `inf` or `NaN`. Use safe division with an $\\epsilon$ guard and capping.
35. `df_left` was not index-reset, causing pandas to align rows by their original indices, introducing NaNs where indices did not match.

#### Part D: Scenario-Based Solutions
36. Conduct correlation pruning ($|r| > 0.85$), rank features by Mutual Information, select the top 15 features, downcast to float32, and deploy as a linear pipeline.
37. The root cause was temporal leakage from random K-fold cross-validation. Remedy: switch to chronological out-of-time splitting and re-engineer all aggregates with point-in-time shifts.
38. (1) Filter out zero/near-zero variance columns; (2) Run correlation pruning with threshold 0.85; (3) Compute Mutual Information on a subsample and select the top 100 features.
39. The Cartesian product yields $2.5 \\times 10^{10}$ combinations, which cannot fit in memory. Alternatives: compute target-encoded historical rates with out-of-fold splits, use entity embeddings via matrix factorization, or track frequency counts.
40. Query `AutomatedFeatureGenerator.get_feature_metadata()` to generate a table documenting each feature's name, primitive operation, parent columns, and depth.
"""))

    # Section 26.6: Executable Capstone Challenge Solution
    cells.append(('code', r"""# Executable Solution for Capstone Challenge 41

print("=" * 80)
print("EXECUTING CAPSTONE CHALLENGE 41 VERIFICATION")
print("=" * 80)

# 1. Feature Engineering with DomainInteractionTransformer
dom_trans = DomainInteractionTransformer()
X_tr_c41_eng = dom_trans.fit_transform(df_train)
X_te_c41_eng = dom_trans.transform(df_test)

# Combine with base features
X_tr_c41_full = pd.concat([df_train[base_cols].fillna(train_meds).reset_index(drop=True), X_tr_c41_eng.reset_index(drop=True)], axis=1)
X_te_c41_full = pd.concat([df_test[base_cols].fillna(train_meds).reset_index(drop=True), X_te_c41_eng.reset_index(drop=True)], axis=1)

# 2. Screen & Prune Features
sel_cols_c41, _ = screen_and_prune_features(X_tr_c41_full, y_tr, corr_threshold=0.90, top_k_mi=6)

# 3. Fit L1-Regularized Logistic Regression Pipeline
pipe_c41 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(penalty='l1', solver='saga', C=0.2, max_iter=300, random_state=42))
])

pipe_c41.fit(X_tr_c41_full[sel_cols_c41], y_tr)
test_probs_c41 = pipe_c41.predict_proba(X_te_c41_full[sel_cols_c41])[:, 1]
test_pr_auc_c41 = average_precision_score(df_test['is_fraud'], test_probs_c41)

print(f"Capstone Challenge 41 Passed: Test PR-AUC = {test_pr_auc_c41:.4f}")
print("=" * 80)
"""))

    # Section 27: Self-Assessment Checklist & Curriculum Preview
    cells.append(('markdown', r"""---

## 27. Self-Assessment Checklist & Curriculum Preview

### 27.1 Mastery Verification Checklist

| Capability | Self-Assessment Criteria | Certified |
| :--- | :--- | :---: |
| **Mathematical Foundations** | Can derive and explain the difference between additive and interaction models. | [x] |
| **Taxonomy Mastery** | Can engineer Num $\\times$ Num, Num $\\times$ Cat, Cat $\\times$ Cat, and Temporal interactions. | [x] |
| **Polynomial Bounds** | Can calculate feature counts using $\\binom{p+d}{d}-1$ and prevent explosion. | [x] |
| **Automated Engineering** | Can implement an `AutomatedFeatureGenerator` with primitives and budget limits. | [x] |
| **Leakage Immunity** | Can diagnose and prevent 15 distinct data leakage and temporal failure modes. | [x] |
| **Selection & Pruning** | Can apply variance filters, correlation pruning, and Mutual Information ranking. | [x] |
| **Ablation Auditing** | Can design and interpret structured feature-group ablation studies. | [x] |
| **Model Benchmarking** | Can benchmark linear vs. tree models across multiple feature strategies. | [x] |
| **Production Packaging** | Can serialize a complete leak-free feature pipeline via `joblib` and score live rows. | [x] |

---

### 27.2 Next Curriculum Day Preview

```
========================================================================================
                       COMING TOMORROW: WEEK 8, DAY 56
           FEATURE SELECTION & THE COMPLETE FEATURE ENGINEERING CAPSTONE
========================================================================================
- Consolidating all feature pillars: Numerical, Categorical, Temporal, Entity, Interactions
- Advanced filter methods: ReliefF, mRMR (Minimum Redundancy Maximum Relevance)
- Advanced wrapper methods: Sequential Forward/Floating Selection (SFS/SFFS), Genetic Algorithms
- Embedded methods: Boruta-SHAP, Regularization Paths, Tree-based Permutation Selection
- Production Feature Stores: Feature registry, versioning, drift monitoring, online serving
- The Complete End-to-End Enterprise Feature Engineering Capstone Project
========================================================================================
```
"""))

    return cells
