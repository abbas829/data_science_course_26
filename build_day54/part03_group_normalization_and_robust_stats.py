"""
part03_group_normalization_and_robust_stats.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 13, 14, 18, 19, 20: Group Normalization, Robust Moments, Entity Diversity, Hierarchy & Multi-Key.
"""

def get_cells():
    cells = []

    # Section 13
    cells.append(('markdown', """---

## 13. Group Normalization: Z-Scores, Percentiles & Within-Group Ranks

### Concept
While global standardization scales all features against the entire population, **group normalization** standardizes each observation relative to its own group's internal probability distribution:

1. **Group Z-Score:**
   $$Z_i = \\frac{x_i - \\mu_{\\text{group}}}{\\sigma_{\\text{group}} + \\epsilon}$$
   Quantifies how many group standard deviations an event deviates from that entity's historical mean.

2. **Group Percentile:**
   $$\\text{Pct}_i = \\frac{\\text{Rank}_i - 1}{N_{\\text{group}} - 1}$$
   Maps each event to $[0, 1]$, representing its quantile standing within that entity's history.

3. **Group Rank:**
   $$\\text{Rank}_i = \\text{Rank of } x_i \\text{ within group}$$

### Edge Case Engineering: Guarding Against Degenerate Groups
In real-world data, group statistics fail in three common edge cases:
- **Singleton Groups ($N=1$):** Standard deviation is mathematically undefined ($\sigma = \\text{NaN}$) due to zero degrees of freedom ($N-1=0$).
- **Zero Variance ($\sigma = 0$):** When an entity transacts identical amounts every time (e.g., fixed subscription fees), division by zero occurs.
- **Micro-Groups ($N < 5$):** Standard deviation estimates have immense sample variance.

**Safe Resolution Strategy:** We apply an explicit zero-variance guard and impute $Z_i = 0.0$ whenever $\sigma \\le \\epsilon$ or $N=1$.
"""))

    cells.append(('code', """# Safe Group Normalization Implementation
def compute_group_normalization(
    df: pd.DataFrame,
    group_col: str,
    val_col: str,
    prefix: str = 'grp'
) -> pd.DataFrame:
    \"\"\"Computes safe group z-score, percentile rank, and absolute rank.\"\"\"
    grouped = df.groupby(group_col)[val_col]
    
    # 1. Group Moments
    grp_mean = grouped.transform('mean')
    grp_std = grouped.transform('std').fillna(0.0)
    grp_count = grouped.transform('count')

    # 2. Safe Z-Score (Guard zero std or singleton groups)
    zero_variance_mask = (grp_std < 1e-6) | (grp_count <= 1)
    z_score = (df[val_col] - grp_mean) / grp_std.replace(0.0, np.nan)
    z_score = z_score.mask(zero_variance_mask, 0.0).fillna(0.0).astype(np.float32)

    # 3. Within-group Percentile Rank (0.0 to 1.0)
    # Using method='average' to handle ties gracefully
    pct_rank = grouped.rank(pct=True, method='average').astype(np.float32)

    # 4. Dense Chronological / Value Rank
    int_rank = grouped.rank(method='dense', ascending=True).astype(np.int32)

    out_df = pd.DataFrame({
        f'{prefix}_{val_col}_mean': grp_mean.astype(np.float32),
        f'{prefix}_{val_col}_std': grp_std.astype(np.float32),
        f'{prefix}_{val_col}_zscore': z_score,
        f'{prefix}_{val_col}_pct_rank': pct_rank,
        f'{prefix}_{val_col}_rank': int_rank
    }, index=df.index)

    return out_df

# Demonstration on Customer Spending
df_norm_features = compute_group_normalization(
    df_transactions,
    group_col='customer_id',
    val_col='transaction_amount',
    prefix='cust'
)

df_norm_demo = pd.concat([
    df_transactions[['customer_id', 'transaction_amount']],
    df_norm_features
], axis=1)

print("Sample Normalized Group Features across Diverse Customers:")
display(df_norm_demo.head(6))
"""))

    # Section 14
    cells.append(('markdown', """---

## 14. Robust Group Statistics: Resisting Heavy-Tailed Outliers

### Concept
Financial amounts (prices, transaction volumes, credit limits) routinely exhibit heavy-tailed Pareto or log-normal distributions. In such regimes:
- The sample mean $\\bar{x}$ is easily pulled upward by a single extreme outlier.
- The sample standard deviation $\\sigma$ is inflated quadratically, artificially depressing standard z-scores for legitimate anomalies.

### Robust Mathematical Moments
To engineer resilient features, we employ non-parametric robust statistics:

1. **Group Median (50th Quantile):**
   $$\\tilde{x} = \\text{Median}(X)$$
2. **Median Absolute Deviation (MAD):**
   $$\\text{MAD} = \\text{Median}(|X - \\text{Median}(X)|)$$
   To align with the standard normal scale, we apply the consistency multiplier $1.4826$:
   $$\\hat{\\sigma}_{\\text{MAD}} = 1.4826 \\times \\text{MAD}$$
3. **Interquartile Range (IQR):**
   $$\\text{IQR} = Q_{75} - Q_{25}$$
   $$\\hat{\\sigma}_{\\text{IQR}} = \\frac{\\text{IQR}}{1.349}$$
4. **Robust Group Z-Score:**
   $$Z_{\\text{robust}} = \\frac{x_i - \\tilde{x}}{\\hat{\\sigma}_{\\text{MAD}} + \\epsilon}$$

---

### Implementation: Conventional vs. Robust Moments Comparison
Below, we implement vectorized group robust statistics and contrast them with conventional moments on skewed transaction amounts.
"""))

    cells.append(('code', """# Robust Group Statistics Engine
def compute_robust_group_stats(
    df: pd.DataFrame,
    group_col: str,
    val_col: str
) -> pd.DataFrame:
    \"\"\"Calculates group median, IQR, MAD, and robust z-score.\"\"\"
    grouped = df.groupby(group_col)[val_col]

    # Medians and Quantiles
    grp_median = grouped.transform('median')
    grp_q25 = grouped.transform(lambda x: x.quantile(0.25))
    grp_q75 = grouped.transform(lambda x: x.quantile(0.75))
    grp_iqr = (grp_q75 - grp_q25).clip(lower=0.0)

    # Vectorized MAD calculation
    # Step a: absolute deviation from group median
    abs_dev = (df[val_col] - grp_median).abs()
    # Step b: median of absolute deviations within group
    grp_mad = abs_dev.groupby(df[group_col]).transform('median')
    grp_mad_normal = (1.4826 * grp_mad).clip(lower=0.0)

    # Robust Z-Score
    safe_scale = grp_mad_normal.replace(0.0, np.nan).fillna(grp_iqr / 1.349 + 1e-5)
    robust_z = ((df[val_col] - grp_median) / safe_scale).fillna(0.0).astype(np.float32)

    return pd.DataFrame({
        f'{group_col}_{val_col}_median': grp_median.astype(np.float32),
        f'{group_col}_{val_col}_iqr': grp_iqr.astype(np.float32),
        f'{group_col}_{val_col}_mad': grp_mad.astype(np.float32),
        f'{group_col}_{val_col}_robust_z': robust_z
    }, index=df.index)

# Compute on a subset for clean inspection
robust_stats_df = compute_robust_group_stats(
    df_transactions.head(5000),
    group_col='merchant_id',
    val_col='transaction_amount'
)

# Contrast conventional vs robust on sample rows
sample_compare = pd.DataFrame({
    'amount': df_transactions['transaction_amount'].head(5),
    'merch_mean': df_transactions.head(5000).groupby('merchant_id')['transaction_amount'].transform('mean').head(5).round(2),
    'merch_median': robust_stats_df['merchant_id_transaction_amount_median'].head(5).round(2),
    'merch_std': df_transactions.head(5000).groupby('merchant_id')['transaction_amount'].transform('std').head(5).round(2),
    'merch_mad': robust_stats_df['merchant_id_transaction_amount_mad'].head(5).round(2),
    'robust_z': robust_stats_df['merchant_id_transaction_amount_robust_z'].head(5).round(3)
})

print("Comparison: Conventional vs. Robust Group Moments:")
display(sample_compare)
"""))

    # Section 18
    cells.append(('markdown', """---

## 18. Group Counts, Behavioral Diversity & Shannon Entropy

### Concept
In predictive modeling, entity activity manifests along three distinct behavioral axes:
1. **Activity Frequency:** How often does the entity act? (Total transaction count)
2. **Cardinality / Breadth:** How many distinct counterparties does the entity engage with? (Unique merchants, unique products)
3. **Behavioral Diversity / Entropy:** Is the entity's activity concentrated in one niche, or evenly dispersed across categories?

### Shannon Diversity Entropy
To quantify behavioral dispersion mathematically, we compute the **Shannon Information Entropy** of an entity's category distribution:
$$H(E) = -\\sum_{k=1}^{K} p_k \\log_2(p_k)$$
where $p_k$ is the proportion of entity $E$'s transactions occurring in category $k$.
- $H=0$: Perfectly focused entity (100% of transactions in a single category).
- High $H$: Highly diverse entity (broadly distributed across multiple categories). In cybercrime and account takeover, a sudden jump in entropy signals compromised credentials.

---

### Implementation: Entity Interaction Counts & Category Entropy
"""))

    cells.append(('code', """# Entity Diversity & Shannon Entropy Engine
def compute_entity_diversity(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Computes transaction count, unique counterparty counts, and category diversity.\"\"\"
    
    # 1. Counterparty Unique Counts
    diversity_profile = df.groupby('customer_id').agg(
        total_tx_count=('transaction_id', 'count'),
        unique_merchants=('merchant_id', 'nunique'),
        unique_products=('product_id', 'nunique'),
        unique_payment_methods=('payment_method', 'nunique'),
        unique_channels=('channel', 'nunique')
    )

    # 2. Ratio metrics: Merchant exploration ratio
    diversity_profile['merchant_exploration_rate'] = (
        diversity_profile['unique_merchants'] / diversity_profile['total_tx_count']
    ).round(4)

    # 3. Shannon Entropy of Channels per customer
    def shannon_entropy(series: pd.Series) -> float:
        val_counts = series.value_counts(normalize=True)
        # H = -sum(p * log2(p))
        return -np.sum(val_counts * np.log2(val_counts + 1e-12))

    entropy_series = df.groupby('customer_id')['channel'].agg(shannon_entropy).round(4)
    diversity_profile['channel_entropy'] = entropy_series

    return diversity_profile

df_customer_diversity = compute_entity_diversity(df_transactions)
print("Customer Behavioral Diversity Profile (First 6 Customers):")
display(df_customer_diversity.head(6))
"""))

    # Section 19
    cells.append(('markdown', """---

## 19. Hierarchical & Multi-Level Cascading Aggregations

### Concept & Architectural Intuition
Real-world entities rarely exist in isolation; they are nested inside hierarchical organizational structures:

```text
========================================================================
                      HIERARCHICAL BENCHMARK CASCADE
========================================================================
 [ Transaction Level ]
  Amount: $850.00
       │
       ▼ Deviation: $850 - $420 = +$430 (vs Customer Baseline)
 [ Customer Level ]
  Mean Spending: $420.00
       │
       ▼ Deviation: $420 - $260 = +$160 (vs Customer Segment Baseline)
 [ Customer Segment Level (e.g., Commercial_Platinum) ]
  Mean Spending: $260.00
       │
       ▼ Deviation: $260 - $185 = +$75 (vs Macro-Regional Baseline)
 [ Regional Level (e.g., North America) ]
  Mean Spending: $185.00
========================================================================
```

### Why Hierarchical Cascades Matter
If we only compare a transaction to the macro-regional mean, we conflate wealth disparity across customer segments. If we only compare to the individual customer mean, we lose the peer-group context (e.g., is this customer high-spending compared to other Platinum members?).

By engineering features that measure **deviations across hierarchical tiers**, models learn both individual anomalies and structural peer divergence.
"""))

    cells.append(('code', """# Hierarchical Aggregation Pipeline
def build_hierarchical_features(
    transactions: pd.DataFrame,
    customers: pd.DataFrame
) -> pd.DataFrame:
    \"\"\"Cascades aggregations across Transaction -> Customer -> Segment -> Region tiers.\"\"\"
    
    # Step 1: Merge customer dimension metadata onto transactions
    tx_enriched = transactions[['transaction_id', 'customer_id', 'transaction_amount']].merge(
        customers[['customer_id', 'customer_segment', 'customer_region']],
        on='customer_id',
        how='left'
    )

    # Step 2: Compute hierarchical means via transform
    # Level 1: Customer mean
    cust_mean = tx_enriched.groupby('customer_id')['transaction_amount'].transform('mean')
    # Level 2: Segment mean
    seg_mean = tx_enriched.groupby('customer_segment')['transaction_amount'].transform('mean')
    # Level 3: Regional mean
    reg_mean = tx_enriched.groupby('customer_region')['transaction_amount'].transform('mean')

    # Step 3: Cascading Deviations
    # Deviation of transaction from customer baseline
    dev_tx_from_cust = tx_enriched['transaction_amount'] - cust_mean
    # Deviation of customer from their peer segment baseline
    dev_cust_from_seg = cust_mean - seg_mean
    # Deviation of segment from the macro-regional baseline
    dev_seg_from_reg = seg_mean - reg_mean

    # Step 4: Assemble feature frame
    df_hierarchical = pd.DataFrame({
        'transaction_id': tx_enriched['transaction_id'],
        'amount': tx_enriched['transaction_amount'],
        'hier_cust_mean': cust_mean.round(2),
        'hier_seg_mean': seg_mean.round(2),
        'hier_reg_mean': reg_mean.round(2),
        'dev_tx_from_cust': dev_tx_from_cust.round(2),
        'dev_cust_from_seg': dev_cust_from_seg.round(2),
        'dev_seg_from_reg': dev_seg_from_reg.round(2),
        'ratio_cust_to_seg': (cust_mean / seg_mean).round(3)
    })

    return df_hierarchical

df_hierarchical_features = build_hierarchical_features(df_transactions, df_customers)
print("Hierarchical Cascading Features (First 6 Rows):")
display(df_hierarchical_features.head(6))
"""))

    # Section 20
    cells.append(('markdown', """---

## 20. Multi-Key Grouping: Uncovering Interaction Baselines

### Concept
Single-key groupings (e.g., `groupby('customer_id')`) summarize broad behavioral tendencies. However, true behavioral anomalies often emerge only when conditioned on **multiple intersecting keys**:
- A customer's spending on `Electronics` vs. their spending on `Grocery`.
- Regional transaction volume conditioned on `Product_Category`.
- Merchant transaction counts conditioned on `Payment_Method`.

### Handling High-Cardinality & Sparse Multi-Key Combinations
If Customer $A$ has 10,000 potential product categories, the Cartesian space of $(Customer, Category)$ grows quadratically ($|C| \\times |K|$), leading to thousands of sparse, micro-sized groups.

**Engineering Best Practices:**
1. Group on moderate-cardinality intersections (e.g., `['customer_id', 'product_category']` or `['sales_region', 'product_category']`).
2. Impute missing/unseen intersections with single-key parent fallbacks.
"""))

    cells.append(('code', """# Multi-Key Grouping Implementations
# Example A: Region x Product Category interaction benchmarks
multi_region_category = df_transactions.groupby(['sales_region', 'payment_method']).agg(
    tx_count=('transaction_id', 'count'),
    total_sales=('transaction_amount', 'sum'),
    mean_tx_amt=('transaction_amount', 'mean'),
    fraud_rate=('is_fraud', 'mean')
).round(3)

print("Multi-Key Group: [Sales Region x Payment Method] (Top 10 Combinations):")
display(multi_region_category.head(10))

# Example B: Multi-Key Transform on Transaction Rows
# Comparing transaction amount to the specific [Merchant Category x Payment Method] benchmark
tx_with_merch = df_transactions[['transaction_id', 'merchant_id', 'payment_method', 'transaction_amount']].merge(
    df_merchants[['merchant_id', 'merchant_category']],
    on='merchant_id',
    how='left'
)

merch_cat_pay_mean = tx_with_merch.groupby(['merchant_category', 'payment_method'])['transaction_amount'].transform('mean')
tx_with_merch['cat_payment_benchmark'] = merch_cat_pay_mean.round(2)
tx_with_merch['ratio_to_cat_payment_benchmark'] = (
    tx_with_merch['transaction_amount'] / merch_cat_pay_mean
).round(4)

print("\\nSample Rows with Multi-Key Benchmark Ratios:")
display(tx_with_merch[['transaction_id', 'merchant_category', 'payment_method', 'transaction_amount', 'cat_payment_benchmark', 'ratio_to_cat_payment_benchmark']].head(6))
"""))

    return cells
