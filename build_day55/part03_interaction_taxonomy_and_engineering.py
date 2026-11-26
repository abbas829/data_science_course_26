"""
part03_interaction_taxonomy_and_engineering.py
Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering
Section 6: Interaction Feature Taxonomy (Numerical x Numerical, Numerical x Categorical, Categorical x Categorical, Temporal x Behavioral, Entity x Transaction, Ratios vs. Products, 2-Way vs. 3-Way).
"""

def get_cells():
    cells = []

    # Section Header & 5.1 Numerical x Numerical Markdown
    cells.append(('markdown', r"""---

## 6. Interaction Feature Taxonomy

Feature interactions are not homogeneous. Depending on the underlying measurement scales, data distributions, and semantic domain roles, feature combinations must be engineered using distinct mathematical operators and guardrails.

---

### 6.1 Numerical $\times$ Numerical Interactions

When combining two continuous variables $x_1$ and $x_2$, several mathematical formulations exist:

| Operation | Mathematical Formula | Statistical Interpretation | Primary Failure Mode |
| :--- | :--- | :--- | :--- |
| **Multiplicative Product** | $x_1 \cdot x_2$ | Joint compounding effect; marginal effect of $x_1$ scales linearly with $x_2$. | Unbounded variance growth if both variables are large; extreme skewness. |
| **Normalized Product** | $\tilde{x}_1 \cdot \tilde{x}_2 = \left(\frac{x_1 - \mu_1}{\sigma_1}\right)\left(\frac{x_2 - \mu_2}{\sigma_2}\right)$ | Synergy above/below population baselines; centered at 0. | Requires saving train means/stds to prevent data leakage. |
| **Linear Difference** | $x_1 - x_2$ | Direct surplus/deficit on identical units. | Nonsensical if units/scales differ (e.g., Age - Income). |
| **Relative Ratio** | $\frac{x_1}{x_2 + \epsilon}$ | Proportional intensity or rate of consumption. | Division by zero, asymptotic explosion, infinite values. |
| **Logarithmic Ratio** | $\log\left(\frac{x_1 + 1}{x_2 + 1}\right) = \log(x_1 + 1) - \log(x_2 + 1)$ | Multiplicative symmetry; maps ratios $(0, \infty)$ to $(-\infty, \infty)$. | Invalid on negative values without shifting. |

#### Signal vs. Noise in Numerical Interactions:
An interaction produces **genuine signal** when the real-world utility of one variable fundamentally depends on the magnitude of the other (e.g., `transaction_amount * customer_risk_score`: a $1,000 transaction for a low-risk user is routine, but for a high-risk user, it is an acute fraud alert). Conversely, an interaction introduces **pure noise** when variables represent unrelated physical orthogonal quantities (e.g., `customer_age * transaction_id_numeric`).

Let us compute and inspect concrete numerical interactions on our training cohort.
"""))

    cells.append(('code', r"""# 6.1 Numerical x Numerical Interactions Demonstration

def compute_numerical_interactions(df: pd.DataFrame, stats_dict: Optional[Dict[str, float]] = None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    '''
    Computes curated, domain-driven numerical interactions with safe scaling and zero-division guards.
    '''
    out_df = pd.DataFrame(index=df.index)
    
    # Extract training statistics if not provided (to prevent data leakage)
    if stats_dict is None:
        stats_dict = {
            'amount_mean': float(df['transaction_amount'].mean()),
            'amount_std': float(df['transaction_amount'].std()),
            'risk_mean': float(df['customer_risk_score'].mean()),
            'risk_std': float(df['customer_risk_score'].std())
        }
    
    # 1. Multiplicative Product: Amount x Risk Score
    out_df['amount_x_risk'] = df['transaction_amount'] * df['customer_risk_score']
    
    # 2. Normalized Product: Standardized Amount x Standardized Risk
    z_amount = (df['transaction_amount'] - stats_dict['amount_mean']) / (stats_dict['amount_std'] + 1e-6)
    z_risk = (df['customer_risk_score'] - stats_dict['risk_mean']) / (stats_dict['risk_std'] + 1e-6)
    out_df['z_amount_x_z_risk'] = z_amount * z_risk
    
    # 3. Safe Ratio: Transaction Amount / Historical Average
    eps = 1e-4
    out_df['amount_to_hist_avg_ratio'] = df['transaction_amount'] / (df['historical_average_amount'] + eps)
    
    # 4. Log Ratio: Symmetrized Relative Spending Deviation
    out_df['log_amount_to_hist_ratio'] = np.log1p(df['transaction_amount']) - np.log1p(df['historical_average_amount'])
    
    # 5. Activity Intensity: Previous Transactions per Day of Tenure
    out_df['txn_velocity_per_tenure_day'] = df['previous_transactions'] / (df['account_tenure_days'] + 1.0)
    
    return out_df, stats_dict

df_num_inter, train_num_stats = compute_numerical_interactions(df_train)
print("Computed 5 Numerical x Numerical interactions. First 5 rows:")
display(df_num_inter.head())
"""))

    # 6.2 Numerical x Categorical Markdown & Code
    cells.append(('markdown', r"""---

### 6.2 Numerical $\times$ Categorical Interactions

#### The Pitfall of Raw Categorical Multiplication:
A catastrophic beginner mistake is assigning arbitrary integer codes to nominal categories (e.g., `retail=0, travel=1, electronics=2, luxury=3`) and multiplying that integer code directly by a continuous feature:
$$\\text{Wrong Feature} = \\text{transaction\\_amount} \\times \\text{merchant\\_category\\_code}$$
This forces an artificial, nonsensical linear constraint: a luxury transaction is forced to have exactly $3\\times$ the slope of travel, and retail transactions are completely zeroed out regardless of their amount!

#### The Principled Approach: Category-Specific Slopes via One-Hot Conditioning
To allow a machine learning model to estimate a distinct, unconstrained marginal slope for each categorical tier, we interact the continuous feature with each one-hot indicator:
$$x_{\\text{inter}, k} = x_{\\text{continuous}} \\cdot \\mathbb{I}(\\text{Category} = k)$$

In a linear model, this enables category-specific response curves:
$$y = \\beta_0 + \\sum_{k=1}^K \\gamma_k \\mathbb{I}(\\text{Category} = k) + \\sum_{k=1}^K \\beta_k \\left( x_{\\text{continuous}} \\cdot \\mathbb{I}(\\text{Category} = k) \\right)$$
For instance, an extra $100 spent at a retail merchant may carry a near-zero fraud risk coefficient, whereas an extra $100 spent at an electronics or luxury merchant carries a steep positive fraud coefficient.
"""))

    cells.append(('code', r"""# 6.2 Numerical x Categorical Pipeline-Safe Interaction Transformer

class NumericalCategoricalInteractionTransformer(BaseEstimator, TransformerMixin):
    '''
    Scikit-learn compatible transformer that interacts selected numerical columns
    with one-hot encoded categorical columns safely, preserving feature names.
    '''
    def __init__(self, num_cols: List[str], cat_cols: List[str], max_categories: int = 6):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.max_categories = max_categories
        self.ohe_: Optional[OneHotEncoder] = None
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> 'NumericalCategoricalInteractionTransformer':
        self.ohe_ = OneHotEncoder(
            sparse_output=False,
            handle_unknown='ignore',
            max_categories=self.max_categories
        )
        self.ohe_.fit(X[self.cat_cols])
        ohe_names = self.ohe_.get_feature_names_out(self.cat_cols)
        
        # Build interaction feature names
        self.feature_names_ = []
        for n_col in self.num_cols:
            for cat_name in ohe_names:
                clean_name = f"{n_col}_x_{cat_name}"
                self.feature_names_.append(clean_name)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.ohe_ is None:
            raise RuntimeError("Transformer has not been fitted yet!")
        
        ohe_matrix = self.ohe_.transform(X[self.cat_cols])
        ohe_names = self.ohe_.get_feature_names_out(self.cat_cols)
        
        inter_cols = {}
        for n_col in self.num_cols:
            n_vals = X[n_col].values
            for idx, cat_name in enumerate(ohe_names):
                col_name = f"{n_col}_x_{cat_name}"
                inter_cols[col_name] = (n_vals * ohe_matrix[:, idx]).astype(np.float32)
                
        return pd.DataFrame(inter_cols, index=X.index)

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return self.feature_names_

# Instantiate and verify on df_train
num_cat_trans = NumericalCategoricalInteractionTransformer(
    num_cols=['transaction_amount'],
    cat_cols=['merchant_category', 'payment_method']
)
num_cat_trans.fit(df_train)
df_num_cat_sample = num_cat_trans.transform(df_train.head(5))
print(f"Generated {len(num_cat_trans.get_feature_names_out())} Numerical x Categorical interaction columns:")
display(df_num_cat_sample.iloc[:, :6])
"""))

    # 6.3 Categorical x Categorical Markdown & Code
    cells.append(('markdown', r"""---

### 6.3 Categorical $\times$ Categorical Interactions (Crossed Categories)

#### Combinatorial Explosion & Cardinality Inflation:
When crossing two categorical features $C_1$ (with $|C_1|$ unique levels) and $C_2$ (with $|C_2|$ levels), the Cartesian product generates $|C_1| \times |C_2|$ potential combinations:
$$|C_1 \times C_2| = |C_1| \cdot |C_2|$$

If crossing Merchant ID (10,000 levels) with Zip Code (40,000 levels), the resulting crossed feature contains up to **400,000,000 possible categories**! This induces:
1. **Severe Memory Exhaustion:** Sparse or dense representations explode.
2. **Extreme Sparsity & High Variance:** The vast majority of crossed pairs will have only 1 or 2 historical observations, leading to catastrophic overfitting.
3. **Out-of-Vocabulary Cold Start:** Unseen combinations in the test or production environment default to unknown or null, breaking unregularized models.

#### Safe Crossed Feature Strategy:
1. **Domain-Driven Selection:** Cross only low-to-medium cardinality columns with strong operational synergy (e.g., `merchant_category` $\times$ `payment_method`).
2. **Frequency Pruning / Rare Category Grouping:** Retain only crosses that meet a minimum support threshold (e.g., at least $0.1\%$ of training volume). All infrequent pairs are collapsed into an `__OTHER__` bucket.
3. **Handle Unknowns:** Any unseen combination in validation or test data is safely mapped to `__OTHER__`.
"""))

    cells.append(('code', r"""# 6.3 Safe Categorical Crossed Feature Transformer

class SafeCategoricalCrossTransformer(BaseEstimator, TransformerMixin):
    '''
    Combines pairs of categorical columns into crossed strings,
    enforcing a minimum support threshold and mapping rare/unseen pairs to '__OTHER__'.
    '''
    def __init__(self, col_pairs: List[Tuple[str, str]], min_frequency: float = 0.005):
        self.col_pairs = col_pairs
        self.min_frequency = min_frequency
        self.approved_vocab_: Dict[str, set] = {}

    def fit(self, X: pd.DataFrame, y=None) -> 'SafeCategoricalCrossTransformer':
        n_rows = len(X)
        self.approved_vocab_ = {}
        for c1, c2 in self.col_pairs:
            pair_name = f"{c1}__X__{c2}"
            crossed_series = X[c1].astype(str) + "_x_" + X[c2].astype(str)
            freqs = crossed_series.value_counts() / n_rows
            approved = set(freqs[freqs >= self.min_frequency].index)
            self.approved_vocab_[pair_name] = approved
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out_df = pd.DataFrame(index=X.index)
        for c1, c2 in self.col_pairs:
            pair_name = f"{c1}__X__{c2}"
            approved = self.approved_vocab_[pair_name]
            raw_crossed = X[c1].astype(str) + "_x_" + X[c2].astype(str)
            out_df[pair_name] = raw_crossed.apply(lambda v: v if v in approved else "__OTHER__")
        return out_df

# Fit and inspect crossed categories
cross_trans = SafeCategoricalCrossTransformer(
    col_pairs=[('merchant_category', 'payment_method'), ('customer_segment', 'device_type')],
    min_frequency=0.01
)
cross_trans.fit(df_train)
df_crossed = cross_trans.transform(df_train)

print("Categorical Cross Cardinality Summary:")
for col in df_crossed.columns:
    print(f"  * {col:<40}: {df_crossed[col].nunique()} retained levels (including __OTHER__)")
display(df_crossed.head())
"""))

    # 6.4 Temporal x Behavioral Markdown & Code
    cells.append(('markdown', r"""---

### 6.4 Temporal $\times$ Behavioral Interactions

Temporal features alone (such as `hour_of_day = 3` or `is_weekend = 1`) often carry modest linear correlation with fraud. However, when interacted with behavioral intensities, they become potent anomaly indicators:
1. **Hour $\times$ Amount:** High-value transactions occurring during biological sleep hours ($2\text{ AM} - 4\text{ AM}$) exhibit significantly higher fraud likelihood than daylight purchases.
2. **Cyclical Representation:** Time of day is inherently cyclical ($23:59 \to 00:00$). To prevent artificial discontinuity at midnight, we map hour of day into sine and cosine orthogonal projections:
   $$\text{hour\_sin} = \sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \text{hour\_cos} = \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$$
   Interacting `transaction_amount` with `hour_sin` and `hour_cos` allows linear models to capture smooth, continuous diurnal risk fluctuations.
3. **Weekend $\times$ Merchant Category:** Alcohol/dining transactions on weekends are benign; luxury electronics purchases on weekend nights are high-risk.
"""))

    cells.append(('code', r"""# 6.4 Temporal x Behavioral Interaction Engineering

def compute_temporal_behavioral_interactions(df: pd.DataFrame) -> pd.DataFrame:
    '''
    Engineers cyclical hour projections and interacts them with transaction magnitude.
    '''
    out_df = pd.DataFrame(index=df.index)
    
    # 1. Continuous Cyclical Encoding of Hour of Day
    hour_rad = 2.0 * np.pi * df['hour_of_day'] / 24.0
    hour_sin = np.sin(hour_rad)
    hour_cos = np.cos(hour_rad)
    out_df['hour_sin'] = hour_sin.astype(np.float32)
    out_df['hour_cos'] = hour_cos.astype(np.float32)
    
    # 2. Amount interacted with Cyclical Time
    out_df['amount_x_hour_sin'] = (df['transaction_amount'] * hour_sin).astype(np.float32)
    out_df['amount_x_hour_cos'] = (df['transaction_amount'] * hour_cos).astype(np.float32)
    
    # 3. Night-Owl High-Value Indicator (Binary Interaction)
    is_late_night = (df['hour_of_day'] >= 1) & (df['hour_of_day'] <= 4)
    out_df['late_night_high_amount'] = (is_late_night & (df['transaction_amount'] > 300.0)).astype(np.int8)
    
    # 4. Weekend Luxury Spend Indicator
    out_df['weekend_luxury'] = ((df['is_weekend'] == 1) & (df['merchant_category'] == 'luxury')).astype(np.int8)
    
    return out_df

df_temporal_inter = compute_temporal_behavioral_interactions(df_train)
print("Engineered 6 Temporal x Behavioral interaction features. Sample:")
display(df_temporal_inter.head())
"""))

    # 6.5 Entity x Transaction, 6.6 Ratios vs Interactions, 6.7 Two-Way vs Three-Way
    cells.append(('markdown', r"""---

### 6.5 Entity $\times$ Transaction Interactions

In enterprise settings, an event is only anomalous **relative to the entity executing it**. As mastered on Day 54, entity aggregates form historical reference baselines:
- **Relative Spending Deviation:** Current transaction amount divided by historical customer mean:
  $$\\text{rel\\_amount} = \\frac{\\text{transaction\\_amount}}{\\text{historical\\_average\\_amount} + \\epsilon}$$
- **Velocity Acceleration:** Current transaction frequency interacted with recency:
  $$\\text{velocity\\_recency\\_inter} = \\frac{\\text{historical\\_transaction\\_count}}{\\text{days\\_since\\_last\\_transaction} + 0.1}$$

---

### 6.6 Ratios Versus Multiplicative Interactions: Mathematical Comparison

| Dimension | Multiplicative Product ($x_1 \cdot x_2$) | Rational Quotient ($x_1 / x_2$) | Log Ratio ($\log x_1 - \log x_2$) |
| :--- | :--- | :--- | :--- |
| **Symmetry** | Symmetric: $x_1 x_2 = x_2 x_1$ | Asymmetric: $x_1/x_2 \ne x_2/x_1$ | Anti-symmetric: $\log(x_1/x_2) = -\log(x_2/x_1)$ |
| **Scale Impact** | Expands orders of magnitude ($\mathcal{O}(M^2)$) | Dimensionless relative factor ($\mathcal{O}(1)$) | Symmetrized around zero ($\log 1 = 0$) |
| **Zero Behavior** | $0 \cdot x_2 = 0$ (Benign) | $x_1 / 0 = \\infty$ (**Catastrophic**) | Requires strictly positive arguments ($\log(x+1)$) |
| **Model Affinity**| Natural for linear/logistic models | Powerful for rule-based & trees | Superior for linear regularized models |

---

### 6.7 Two-Way Versus Three-Way Interactions & The Curse of Dimensionality

While two-way interactions ($x_i \cdot x_j$) model pairwise synergy, a three-way interaction ($x_i \cdot x_j \cdot x_k$) captures a condition where **the pairwise interaction itself depends on a third variable**:
$$\\Delta \\left(\\frac{\\partial y}{\\partial x_i}\\right) / \\Delta x_j \\quad \\text{varies with } x_k$$

#### The Risks of Three-Way Interactions:
1. **Combinatorial Explosion:** For $p$ predictors, there are $\\binom{p}{2} = \\frac{p(p-1)}{2}$ two-way interactions, but $\\binom{p}{3} = \\frac{p(p-1)(p-2)}{6}$ three-way interactions! For $p = 50$, that is **19,600 additional columns**.
2. **Extreme Overfitting:** Three-way interaction columns isolate tiny subsets of data, effectively memorizing idiosyncratic noise in the training set.
3. **Severe Multicollinearity:** $x_1 x_2 x_3$ is intensely collinear with $x_1 x_2, x_1 x_3, x_2 x_3, x_1, x_2, x_3$.
4. **Mandatory Rule:** *Three-way interactions should ONLY be created under explicit, hypothesis-driven domain rationale (e.g., Luxury $\times$ Magnetic Stripe $\times$ Unrecognized Device).*
"""))

    return cells
