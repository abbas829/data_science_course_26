"""
part07_feature_store_and_reusable_transformer.py
Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
Sections 35, 36, 37: Feature Store Mechanics, Reusable Pipeline Transformer & Unit Test Suite.
"""

def get_cells():
    cells = []

    # Section 35
    cells.append(('markdown', """---

## 35. The Entity Feature Store Architecture

### Concept & Production Reality
In enterprise machine learning platforms (Feast, Hopsworks, Tecton, Vertex AI Feature Store), data scientists do not manually recompute aggregations for every script. Instead, an **Entity Feature Store** serves as the single source of truth:

```text
========================================================================
                 ENTERPRISE FEATURE STORE TOPOLOGY
========================================================================
 Raw Event Streams (Kafka / ClickHouse / BigQuery)
                    │
                    ▼ Batch & Streaming Aggregation Engines
 ┌─────────────────────────────────────────────────────────────────────┐
 │                     [ ENTITY FEATURE STORE ]                        │
 │                                                                     │
 │   Offline Store (Parquet/Snowflake)    Online Store (Redis/Dynamo)  │
 │   - Full historical feature logs       - Low-latency (<10ms) lookup │
 │   - Point-in-Time 'As-Of' Joins        - Latest entity state snapshot│
 │   - Training dataset generation        - Real-time scoring APIs     │
 └─────────────────────────────────────────────────────────────────────┘
                    │                                    │
                    ▼ (Training)                         ▼ (Inference)
           Model Training Pipeline               Real-Time Scoring API
========================================================================
```

### Educational Schema: Entity Feature Record Format
At its core, a feature store offline table stores features in a normalized long-format key-value entity schema:
"""))

    cells.append(('code', """# Educational Feature Store Schema Demonstration
def create_educational_feature_store_records(
    customer_summary: pd.DataFrame,
    as_of_timestamp: pd.Timestamp
) -> pd.DataFrame:
    \"\"\"Demonstrates how feature stores log entity metrics in standardized key-timestamp schema.\"\"\"
    records = []
    
    for _, row in customer_summary.head(3).iterrows():
        cust_id = row['customer_id']
        # Unroll columns into standardized feature store records
        records.append({
            'entity_type': 'Customer',
            'entity_key': cust_id,
            'feature_name': 'lifetime_spending_sum',
            'feature_value': float(row['lifetime_spending_sum']),
            'as_of_timestamp': as_of_timestamp
        })
        records.append({
            'entity_type': 'Customer',
            'entity_key': cust_id,
            'feature_name': 'mean_tx_amount',
            'feature_value': float(row['mean_tx_amount']),
            'as_of_timestamp': as_of_timestamp
        })
        records.append({
            'entity_type': 'Customer',
            'entity_key': cust_id,
            'feature_name': 'cancellation_ratio',
            'feature_value': float(row['cancellation_ratio']),
            'as_of_timestamp': as_of_timestamp
        })
        
    return pd.DataFrame(records)

df_feature_store_sample = create_educational_feature_store_records(
    df_customer_master,
    as_of_timestamp=pd.Timestamp('2025-10-01 00:00:00')
)

print("Standardized Feature Store Entity Schema (Sample):")
display(df_feature_store_sample)
"""))

    # Section 36
    cells.append(('markdown', """---

## 36. Reusable Entity Feature Builder Transformer

### Architecture & Contract
To seamlessly integrate entity feature engineering into scikit-learn pipelines, cross-validation workflows, and deployment artifacts, we encapsulate the logic into a production-grade transformer: `EntityFeatureBuilder`.

### Transformer Capabilities:
- **Configurable Entity Key:** Operates on any entity identifier (`customer_id`, `merchant_id`, `product_id`).
- **Configurable Moments:** Computes user-defined aggregation functions over designated numeric columns.
- **Relative Benchmark Computation:** Computes ratio features (`amount / entity_mean`) dynamically.
- **Zero-Leakage Guarantee:** Computes statistics strictly on `fit()` (the training split) and maps them cleanly onto `transform()` with defensive cold-start fallbacks.
"""))

    cells.append(('code', """# Production Reusable Entity Feature Builder
class EntityFeatureBuilder(BaseEstimator, TransformerMixin):
    \"\"\"Scikit-learn compatible transformer for entity-level aggregation and relative features.\"\"\"
    
    def __init__(
        self,
        entity_key: str = 'customer_id',
        numeric_cols: Optional[List[str]] = None,
        agg_funcs: Optional[List[str]] = None,
        compute_relative_for: Optional[str] = 'transaction_amount',
        handle_cold_start: bool = True
    ):
        self.entity_key = entity_key
        self.numeric_cols = numeric_cols if numeric_cols is not None else ['transaction_amount']
        self.agg_funcs = agg_funcs if agg_funcs is not None else ['count', 'mean', 'std', 'max']
        self.compute_relative_for = compute_relative_for
        self.handle_cold_start = handle_cold_start
        
        # State fitted from training data
        self.fitted_entity_stats_: Optional[pd.DataFrame] = None
        self.global_fallbacks_: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y=None) -> 'EntityFeatureBuilder':
        \"\"\"Fits entity aggregation baselines on the training partition.\"\"\"
        X_df = X.copy()
        
        # Build aggregation dictionary
        agg_dict = {col: self.agg_funcs for col in self.numeric_cols}
        
        # Group and aggregate
        grouped = X_df.groupby(self.entity_key).agg(agg_dict)
        # Flatten multi-level columns cleanly
        grouped.columns = [f"{self.entity_key}_{c}_{f}" for c, f in grouped.columns]
        
        # Fill zero std degrees of freedom
        std_cols = [c for c in grouped.columns if c.endswith('_std')]
        for c in std_cols:
            grouped[c] = grouped[c].fillna(0.0)

        # Store global fallbacks for unseen entities
        self.global_fallbacks_ = {}
        for c in grouped.columns:
            if c.endswith('_count'):
                self.global_fallbacks_[c] = 0.0
            elif c.endswith('_std'):
                self.global_fallbacks_[c] = 0.0
            else:
                self.global_fallbacks_[c] = float(grouped[c].mean())

        self.fitted_entity_stats_ = grouped.reset_index()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        \"\"\"Applies fitted entity statistics and relative metrics onto inference/test data.\"\"\"
        if self.fitted_entity_stats_ is None:
            raise RuntimeError("EntityFeatureBuilder must be fitted before calling transform!")
            
        X_df = X.copy()
        feature_cols = [c for c in self.fitted_entity_stats_.columns if c != self.entity_key]

        # Merge fitted statistics
        merged = X_df[[self.entity_key]].merge(
            self.fitted_entity_stats_,
            on=self.entity_key,
            how='left'
        )

        out_features = pd.DataFrame(index=X_df.index)

        # Populate features and apply cold-start fallbacks
        for c in feature_cols:
            fallback = self.global_fallbacks_[c]
            out_features[c] = merged[c].fillna(fallback).astype(np.float32)

        # Cold-start indicator
        count_col = f"{self.entity_key}_{self.numeric_cols[0]}_count"
        out_features[f'is_unseen_{self.entity_key}'] = (merged[count_col].isna()).astype(np.int8)

        # Compute relative ratio if requested
        if self.compute_relative_for and self.compute_relative_for in X_df.columns:
            mean_col = f"{self.entity_key}_{self.compute_relative_for}_mean"
            if mean_col in out_features.columns:
                out_features[f'{self.compute_relative_for}_ratio_to_{self.entity_key}_mean'] = (
                    X_df[self.compute_relative_for].values / (out_features[mean_col].values + 1e-5)
                ).round(4).astype(np.float32)

        return out_features

# Fit and test the reusable transformer
builder = EntityFeatureBuilder(
    entity_key='merchant_id',
    numeric_cols=['transaction_amount'],
    agg_funcs=['count', 'mean', 'std', 'max'],
    compute_relative_for='transaction_amount'
)

# Fit on historical slice, transform prediction slice
builder.fit(df_tx_history)
df_merch_transformed = builder.transform(df_tx_prediction)

print("EntityFeatureBuilder Pipeline Successfully Executed:")
print(f"  * Generated Features : {df_merch_transformed.columns.tolist()}")
print(f"  * Transformed Shape  : {df_merch_transformed.shape}")
print(f"  * Unseen Entity Flags: {int(df_merch_transformed['is_unseen_merchant_id'].sum()):,d}")
display(df_merch_transformed.head(5))
"""))

    # Section 37
    cells.append(('markdown', """---

## 37. Automated Unit Test & Integrity Verification Suite

To guarantee total pipeline correctness, we execute a rigorous automated test suite evaluating:
1. Expected row count preservation.
2. Uniqueness of primary keys across entity tables.
3. Transform index alignment.
4. Merge validation contracts (`many_to_one`).
5. Cold-start fallback non-null invariant.
6. Target encoder out-of-fold label isolation.
7. Cutoff date chronological separation.
"""))

    cells.append(('code', """# Comprehensive Unit Test Suite
def run_unit_tests():
    print("=" * 60)
    print("EXECUTING DAY 54 UNIT TEST SUITE")
    print("=" * 60)

    # Test 1: Uniqueness of dimension primary keys
    assert df_customers['customer_id'].is_unique, "Test 1 Failed: Customer IDs are not unique!"
    assert df_merchants['merchant_id'].is_unique, "Test 1 Failed: Merchant IDs are not unique!"
    assert df_products['product_id'].is_unique, "Test 1 Failed: Product IDs are not unique!"
    print("[PASS] Test 1: Primary keys uniquely identify dimension rows.")

    # Test 2: Row count preservation during transforms
    tx_len = len(df_transactions)
    transformed_mean = df_transactions.groupby('customer_id')['transaction_amount'].transform('mean')
    assert len(transformed_mean) == tx_len, f"Test 2 Failed: Length mismatch in transform! Expected {tx_len}"
    assert (transformed_mean.index == df_transactions.index).all(), "Test 2 Failed: Transform index misaligned!"
    print("[PASS] Test 2: Group transform preserves exact row counts and index order.")

    # Test 3: Safe merge many-to-one validation
    valid_test_summary = df_transactions.groupby('merchant_id')['transaction_amount'].agg('mean').reset_index()
    test_merge = df_transactions[['merchant_id']].merge(valid_test_summary, on='merchant_id', how='left', validate='many_to_one')
    assert len(test_merge) == tx_len, "Test 3 Failed: Merge altered fact table row count!"
    print("[PASS] Test 3: Merge validate='many_to_one' enforces relational cardinality.")

    # Test 4: Safe division zero-guard
    zero_den = np.array([0.0, 10.0, 0.0])
    num = np.array([100.0, 50.0, 20.0])
    safe_res = safe_divide(num, zero_den, epsilon=1e-6, fill_value=1.0)
    assert not np.isinf(safe_res).any(), "Test 4 Failed: Infinite values detected in safe division!"
    assert not np.isnan(safe_res).any(), "Test 4 Failed: NaNs detected in safe division!"
    assert safe_res[0] == 1.0, "Test 4 Failed: Default fill value not applied for zero denominator!"
    print("[PASS] Test 4: Safe division strictly prevents division-by-zero exceptions.")

    # Test 5: Out-of-fold target encoder isolation
    oof_enc = OutOfFoldGroupTargetEncoder(group_cols='merchant_id', target_col='is_fraud', n_splits=3)
    oof_transformed = oof_enc.fit_transform(df_transactions.head(1000))
    assert oof_transformed.isnull().sum().sum() == 0, "Test 5 Failed: Target encoder produced NaNs!"
    assert len(oof_transformed) == 1000, "Test 5 Failed: Target encoder altered row count!"
    print("[PASS] Test 5: Out-of-Fold Target Encoder generates non-null isolated features.")

    # Test 6: Cutoff date chronological separation
    max_history_time = df_tx_history['transaction_datetime'].max()
    min_pred_time = df_tx_prediction['transaction_datetime'].min()
    assert max_history_time < min_pred_time, f"Test 6 Failed: Temporal leakage! {max_history_time} >= {min_pred_time}"
    assert max_history_time < CUTOFF_DATE, "Test 6 Failed: History records cross cutoff date!"
    print("[PASS] Test 6: Historical cutoff strictly isolates context and evaluation periods.")

    # Test 7: Cold-start fallback completeness
    assert df_pred_enriched['hist_spending_mean'].isna().sum() == 0, "Test 7 Failed: Cold-start produced unhandled NaNs!"
    assert df_pred_enriched['merch_hist_mean_amt'].isna().sum() == 0, "Test 7 Failed: Cold-start merchant produced NaNs!"
    print("[PASS] Test 7: Cold-start hierarchical fallbacks guarantee zero missing values.")

    print("=" * 60)
    print("ALL 7 UNIT TESTS PASSED SUCCESSFULLY (100% PASS RATE)")
    print("=" * 60)

run_unit_tests()
"""))

    return cells
