"""
part02_groupby_fundamentals_and_aggregations.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 8 to 12: Groupby Mechanics, Named Aggregations, Transform vs Merge & Relative Features.
"""

def get_cells():
    cells = []

    # Section 8
    cells.append(('markdown', """---

## 8. Pandas Groupby Fundamentals: The Split-Apply-Combine Engine

At the heart of entity and group-based feature engineering lies the **Split-Apply-Combine** paradigm (formalized by Hadley Wickham). Understanding how Pandas executes this internally is essential for building scalable, bug-free pipelines.

```text
========================================================================
                 THE SPLIT - APPLY - COMBINE ARCHITECTURE
========================================================================
 Input DataFrame
 ┌─────┬────────────┬────────┐
 │ Idx │ Customer   │ Amount │
 ├─────┼────────────┼────────┤
 │ 0   │ CUST_A     │ 100    │
 │ 1   │ CUST_B     │ 50     │
 │ 2   │ CUST_A     │ 300    │
 │ 3   │ CUST_B     │ 150    │
 └─────┴────────────┴────────┘
               │
               ▼  1. SPLIT (Partition rows into group hash-tables)
 ┌──────────────────────┐    ┌──────────────────────┐
 │ Group: CUST_A        │    │ Group: CUST_B        │
 │ Rows: [0, 2]         │    │ Rows: [1, 3]         │
 │ Amounts: [100, 300]  │    │ Amounts: [50, 150]   │
 └──────────────────────┘    └──────────────────────┘
               │                          │
               ▼  2. APPLY                ▼
       agg(mean) -> 200            agg(mean) -> 100
       transform -> [200, 200]     transform -> [100, 100]
               │                          │
               ▼  3. COMBINE              ▼
 ┌────────────────────────────────────────────────────────┐
 │ agg() Result       -> 1 row per group (Dim reduced)   │
 │ CUST_A: 200                                            │
 │ CUST_B: 100                                            │
 ├────────────────────────────────────────────────────────┤
 │ transform() Result -> Exact shape of input (Broadcast)│
 │ [200, 100, 200, 100]                                   │
 └────────────────────────────────────────────────────────┘
========================================================================
```

### Critical Operational Distinctions

| Method | Output Shape | Behavior on Missing Values | Primary Use Case |
|---|---|---|---|
| `groupby().agg()` | $N_{\\text{unique groups}} \\times K$ | Aggregates non-null values by default | Creating summary entity dimension tables |
| `groupby().transform()` | $N_{\\text{original rows}} \\times K$ | Broadcasts scalar back to matching row indices | Engineering row-level relative & z-score features |
| `groupby().apply()` | Flexible (Any shape) | Highly flexible Python function execution | Complex multi-column logic (Avoid if vectorized) |
| `groupby().size()` | Series of length $N_{\\text{groups}}$ | **Counts total rows**, including `NaN` | Group frequency and sample size validation |
| `groupby().count()` | DataFrame / Series | **Counts non-null entries** only | Auditing column-specific data completeness |

---

### Tiny Reproducible Example: Demonstrating Core Mechanics
Let us inspect these differences on a minimal, controlled DataFrame with missing values.
"""))

    cells.append(('code', """# Tiny Example: Verifying groupby mechanics and size vs count
df_tiny = pd.DataFrame({
    'customer_id': ['CUST_1', 'CUST_1', 'CUST_1', 'CUST_2', 'CUST_2'],
    'transaction_amount': [100.0, np.nan, 300.0, 50.0, 150.0],
    'status': ['Completed', 'Completed', 'Cancelled', 'Completed', 'Completed']
})

print("Original Tiny DataFrame:")
display(df_tiny)

# Comparing size() vs count()
print("\\n--- size() vs count() comparison ---")
res_size = df_tiny.groupby('customer_id').size()
res_count = df_tiny.groupby('customer_id')['transaction_amount'].count()
df_compare_counts = pd.DataFrame({
    'size (all rows)': res_size,
    'count (non-null amount)': res_count
})
display(df_compare_counts)

# Comparing agg() vs transform()
print("\\n--- agg(mean) vs transform(mean) ---")
res_agg = df_tiny.groupby('customer_id')['transaction_amount'].agg('mean')
res_transform = df_tiny.groupby('customer_id')['transaction_amount'].transform('mean')

print("agg('mean') [Reduces to 1 row per group]:")
display(res_agg.to_frame('group_mean_amount'))

print("transform('mean') [Aligned with original row index]:")
df_tiny_with_transform = df_tiny.copy()
df_tiny_with_transform['customer_mean_amount'] = res_transform
display(df_tiny_with_transform)
"""))

    # Section 9
    cells.append(('markdown', """---

## 9. Basic Aggregation Features: The Customer Profile Table

### Concept
Aggregations summarize a distribution of values into scalar statistical moments. When applied over an entity identifier, aggregations transform an event stream into a persistent entity profile.

### Intuition: Why Do Different Moments Capture Different Realities?
- **Count ($N$):** Measures engagement frequency. A customer with 50 transactions has a fundamentally different risk and value profile than a customer with 1 transaction.
- **Sum ($\sum x$):** Quantifies total volume and lifetime monetary footprint.
- **Central Tendency (Mean vs. Median):** 
  - Mean ($\bar{x}$) captures total financial scale.
  - Median ($\tilde{x}$) captures the customer's *typical* behavior, immune to extreme outliers.
- **Dispersion (Min, Max, Standard Deviation $\sigma$):** Captures behavioral stability versus volatility. A high $\sigma$ relative to $\bar{x}$ indicates sporadic, unpredictable spending—a classic risk indicator.
- **Conditional Counts (Completed vs. Cancelled):** Quantifies transactional friction and operational reliability.

---

### Implementation: Customer Aggregation Profile
Below, we construct an aggregated customer profile table from our enterprise transaction dataset.
"""))

    cells.append(('code', """# Basic Customer-Level Aggregation Profile
def build_basic_customer_features(transactions: pd.DataFrame) -> pd.DataFrame:
    \"\"\"Constructs basic customer-level statistical aggregations from transaction history.\"\"\"
    # Helper binary flags for conditional aggregation
    tx_copy = transactions.copy()
    tx_copy['is_completed'] = (tx_copy['transaction_status'] == 'Completed').astype(int)
    tx_copy['is_cancelled'] = (tx_copy['transaction_status'] == 'Cancelled').astype(int)

    customer_profile = tx_copy.groupby('customer_id').agg(
        tx_count=('transaction_id', 'count'),
        total_spending=('transaction_amount', 'sum'),
        mean_spending=('transaction_amount', 'mean'),
        median_spending=('transaction_amount', 'median'),
        min_spending=('transaction_amount', 'min'),
        max_spending=('transaction_amount', 'max'),
        std_spending=('transaction_amount', 'std'),
        total_quantity=('quantity', 'sum'),
        mean_discount=('discount', 'mean'),
        completed_tx_count=('is_completed', 'sum'),
        cancelled_tx_count=('is_cancelled', 'sum')
    )

    # Clean degrees-of-freedom edge case: customers with 1 transaction have std = NaN
    customer_profile['std_spending'] = customer_profile['std_spending'].fillna(0.0)

    # Derived operational ratios
    customer_profile['cancellation_rate'] = (
        customer_profile['cancelled_tx_count'] / customer_profile['tx_count']
    ).round(4)
    customer_profile['completed_rate'] = (
        customer_profile['completed_tx_count'] / customer_profile['tx_count']
    ).round(4)

    return customer_profile

df_customer_profile = build_basic_customer_features(df_transactions)
print(f"Customer Feature Table Built: {df_customer_profile.shape[0]:,d} unique customers, {df_customer_profile.shape[1]} features.")
display(df_customer_profile.head(8))
"""))

    # Section 10
    cells.append(('markdown', """---

## 10. Multi-Aggregation & Named Aggregation Syntax

### Concept & Best Practice
Historically, Pandas aggregations using dictionaries on multiple columns produced multi-level hierarchical column indexes (e.g., `('transaction_amount', 'mean')`). This required messy flattening code (`df.columns = ['_'.join(c) for c in df.columns]`) and caused silent bugs.

Since Pandas 0.25+, **Named Aggregation** (`pd.NamedAgg` or tuple syntax `new_col_name=('source_col', 'agg_func')`) is the enterprise gold standard:
- It produces flat, explicit column headers in a single pass.
- It enables assigning multiple distinct aggregations to the same source column with custom descriptive names.
- It guarantees deterministic downstream schema contracts.

Below, we engineer a robust named aggregation suite delivering **12 distinct entity features** across financial, physical, and behavioral dimensions.
"""))

    cells.append(('code', """# Multi-Aggregation with 12 Named Features
named_customer_aggregations = (
    df_transactions.groupby('customer_id')
    .agg(
        # Monetary dimensions
        lifetime_spend_sum=('transaction_amount', 'sum'),
        tx_amount_mean=('transaction_amount', 'mean'),
        tx_amount_median=('transaction_amount', 'median'),
        tx_amount_std=('transaction_amount', 'std'),
        tx_amount_min=('transaction_amount', 'min'),
        tx_amount_max=('transaction_amount', 'max'),
        tx_amount_range=(
            'transaction_amount',
            lambda x: np.ptp(x) if len(x) > 1 else 0.0
        ),
        # Quantity & Basket dimensions
        units_purchased_total=('quantity', 'sum'),
        basket_size_mean=('quantity', 'mean'),
        # Promotion sensitivity
        discount_rate_mean=('discount', 'mean'),
        # Frequency dimension
        total_tx_events=('transaction_id', 'count'),
        # Entity Diversity
        unique_merchants_visited=('merchant_id', 'nunique')
    )
)

# Replace degrees-of-freedom NaNs for single-event entities
named_customer_aggregations['tx_amount_std'] = named_customer_aggregations['tx_amount_std'].fillna(0.0)

print(f"Named Aggregation Output Shape: {named_customer_aggregations.shape}")
display(named_customer_aggregations.head(5))
"""))

    # Section 11
    cells.append(('markdown', """---

## 11. Transform-Based Features vs. Summary Merging

When developing machine learning models on event-level fact tables, we often need entity-level statistics **broadcast directly onto the transaction row**. For instance:
$$\\text{Customer Mean Amount on Transaction Row } i = \\bar{x}_{\\text{customer}(i)}$$

There are two primary paradigms in Pandas to achieve this:
1. **Approach A (`transform()`):** Direct broadcasting aligned to the original index.
2. **Approach B (Summary Table + `merge()`):** Aggregate to a smaller DataFrame, then join back on the entity foreign key.

```text
========================================================================
            TRANSFORM() VS. AGGREGATE + MERGE EXECUTION PATHS
========================================================================
 Approach A: transform('mean')
 df['cust_mean'] = df.groupby('customer_id')['amount'].transform('mean')
 ────────────────────────────────────────────────────────────────────────
 [Input Table] ───► Internal Group Hash ───► Broadcast Direct to Rows
 (No intermediate merge key alignment, preserves exact row ordering)

 Approach B: agg('mean') + merge()
 summary = df.groupby('customer_id')['amount'].agg('mean').reset_index()
 df = df.merge(summary, on='customer_id', how='left')
 ────────────────────────────────────────────────────────────────────────
 [Input Table] ───► Create Summary DF ───► Hash Join / Sort Merge ───► Realigned Table
 (Requires allocating intermediate DF, executing join algorithm, memory overhead)
========================================================================
```

### Memory & Performance Comparison
Below, we benchmark both methods on our 120,000-record dataset.
"""))

    cells.append(('code', """# Benchmark: transform() vs agg() + merge()
def benchmark_transform_vs_merge(df: pd.DataFrame) -> None:
    \"\"\"Compares execution speed and correctness between transform and agg+merge.\"\"\"
    
    # Method A: groupby().transform()
    t0 = time.perf_counter()
    res_transform = df.groupby('customer_id')['transaction_amount'].transform('mean')
    t_transform = time.perf_counter() - t0

    # Method B: agg() + merge()
    t0 = time.perf_counter()
    summary_df = df.groupby('customer_id')['transaction_amount'].agg('mean').reset_index()
    summary_df.columns = ['customer_id', 'cust_mean_merged']
    res_merged = df[['customer_id']].merge(summary_df, on='customer_id', how='left')['cust_mean_merged']
    t_merge = time.perf_counter() - t0

    # Verification of numerical parity
    diff = np.abs(res_transform.values - res_merged.values).max()
    assert diff < 1e-6, f"Mismatch between transform and merge! Max diff: {diff}"

    print(f"Performance Benchmark on {len(df):,d} Rows:")
    print(f"  * groupby().transform() : {t_transform:.4f} seconds")
    print(f"  * groupby().agg() + merge: {t_merge:.4f} seconds")
    print(f"  * Numerical Maximum Diff: {diff:.2e} (Strict Parity Confirmed)")
    if t_transform < t_merge:
        print(f"  -> transform() is {t_merge / t_transform:.2f}x FASTER with zero join overhead!")
    else:
        print(f"  -> Both methods performed comparably.")

benchmark_transform_vs_merge(df_transactions)
"""))

    cells.append(('markdown', """### Engineering Guidance: When to Use Which?
- **Use `transform()` when:**
  - Engineering 1–3 simple row-aligned features (e.g., entity mean, group sum, group rank).
  - You need to strictly preserve original DataFrame index order without join sorting side-effects.
- **Use `agg()` + `merge()` when:**
  - Engineering a comprehensive feature set (10+ columns). Computing 15 individual `transform()` operations repeats the groupby splitting overhead 15 times, whereas a single `agg()` computes all 15 moments in one traversal of the hash table, and one single `merge()` attaches them.
"""))

    # Section 12
    cells.append(('markdown', """---

## 12. Relative-to-Group Features: Ratios, Deviations & Baselines

### Concept
Raw absolute numbers frequently lack contextual signal. A \$500 transaction is completely ordinary for a corporate procurement customer, but highly suspicious for a college student who typically spends \$15.

**Relative-to-group features** normalize an individual observation against the central tendency of its governing entity or peer cohort:

1. **Relative Amount (Group Ratio):**
   $$\\text{RelativeAmount}_i = \\frac{x_i}{\\bar{x}_{\\text{group}} + \\epsilon}$$
   - Value $> 1.0$: Transaction is larger than the entity's typical baseline.
   - Value $= 1.0$: Exactly at baseline.
   - Value $< 1.0$: Below typical baseline.

2. **Absolute Group Deviation:**
   $$\\text{Deviation}_i = x_i - \\bar{x}_{\\text{group}}$$
   - Measures dollar-for-dollar surplus or deficit relative to group average.

3. **Relative Percentage Deviation:**
   $$\\text{RelativeDeviation}_i = \\frac{x_i - \\bar{x}_{\\text{group}}}{\\bar{x}_{\\text{group}} + \\epsilon}$$

### Safe Division Formula
To prevent catastrophic `ZeroDivisionError` or infinite values (`np.inf`) when an entity baseline is zero (e.g., zero discount or zero return rate), we enforce:
$$\\text{safe\\_divide}(a, b, \\epsilon=10^{-6}) = \\frac{a}{b + \\epsilon}$$

---

### Implementation: Building Multi-Entity Relative Features
Below, we compute relative features across multiple entity dimensions simultaneously:
- Customer baseline
- Merchant baseline
- Product price baseline
"""))

    cells.append(('code', """# Safe Division Utility Function
def safe_divide(
    numerator: Union[pd.Series, np.ndarray],
    denominator: Union[pd.Series, np.ndarray],
    epsilon: float = 1e-6,
    fill_value: float = 1.0
) -> pd.Series:
    \"\"\"Performs division with zero/NaN guards, returning fill_value if denominator is near zero.\"\"\"
    num = pd.Series(numerator) if not isinstance(numerator, pd.Series) else numerator
    den = pd.Series(denominator) if not isinstance(denominator, pd.Series) else denominator
    
    # Denominator mask where absolute value is below epsilon or NaN
    invalid_mask = den.isna() | (den.abs() < epsilon)
    result = num / den.replace(0.0, np.nan)
    result = result.mask(invalid_mask, fill_value)
    return result.astype(np.float32)

# Engineering Relative-to-Group Features
df_feat_demo = df_transactions[['transaction_id', 'customer_id', 'merchant_id', 'product_id', 'transaction_amount']].copy()

# Step 1: Compute group means using transform
cust_mean_amt = df_feat_demo.groupby('customer_id')['transaction_amount'].transform('mean')
merch_mean_amt = df_feat_demo.groupby('merchant_id')['transaction_amount'].transform('mean')

# Step 2: Formulate relative metrics
df_feat_demo['cust_mean_amount'] = cust_mean_amt.round(2)
df_feat_demo['merch_mean_amount'] = merch_mean_amt.round(2)

# Relative Ratios
df_feat_demo['amt_ratio_to_cust_mean'] = safe_divide(
    df_feat_demo['transaction_amount'], cust_mean_amt
).round(4)

df_feat_demo['amt_ratio_to_merch_mean'] = safe_divide(
    df_feat_demo['transaction_amount'], merch_mean_amt
).round(4)

# Deviations
df_feat_demo['amt_diff_from_cust_mean'] = (
    df_feat_demo['transaction_amount'] - cust_mean_amt
).round(2)

df_feat_demo['amt_rel_diff_from_cust_mean'] = safe_divide(
    df_feat_demo['amt_diff_from_cust_mean'], cust_mean_amt
).round(4)

print("Sample Transactions with Relative-to-Group Features:")
display(df_feat_demo.head(6))
"""))

    cells.append(('markdown', """### Interpretation & Professional Decision
- Look at row 0 vs row 2: A transaction with `amt_ratio_to_cust_mean = 3.45` indicates that the customer spent nearly **3.5x their historical average**. In fraud analytics, sudden spending surges relative to personal norms represent top-ranked feature importances.
- **Descriptive vs. Point-in-Time Warning:** Note that computing `transform('mean')` across the *entire* historical dataset calculates the mean including transactions that occurred in the future! Later in this notebook (Section 27), we will demonstrate how to construct **point-in-time historical relative features** to prevent lookahead data leakage.
"""))

    return cells
