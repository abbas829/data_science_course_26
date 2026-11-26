"""part04_feature_stores_and_skew.py
Week 11 Day 73 - Part 04:
Section 5: Feature Stores and Feature Management:
5.1 Architecture of Enterprise Feature Stores
5.2 Offline Analytical Lakes vs. Online Key-Value Serving
5.3 Point-in-Time Correctness & The AS-OF Join Fallacy
5.4 Implementing an Educational Local Feature Store
5.5 Feature Registry, Lineage & Metadata Documentation
5.6 Training-Serving Skew: Demonstration, Root Cause & Unified Code Solution
5.7 Automated Feature Schema & Quality Validation
Code Cell 07: Educational Local Feature Store Implementation & Point-in-Time Join
Code Cell 08: Training-Serving Skew Demonstration, Audit & Unified Resolution
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 5 Theory & Architecture
    md_sec5 = r"""# Section 5 — Feature Stores and Feature Management

In academic exercises, feature engineering is a one-off script transforming an in-memory Pandas DataFrame. In enterprise production systems, **features must be computed consistently across two conflicting operational environments**:
1. **The Offline Training Environment:** High-throughput batch queries over petabytes of historical data spanning years, requiring exact **point-in-time historical consistency**.
2. **The Online Serving Environment:** Millisecond-latency key-value lookups (`< 5ms`) responding to live user requests with the latest up-to-the-second feature state.

```
+----------------------------------------------------------------------------------------------------+
|                                  ENTERPRISE FEATURE STORE TOPOLOGY                                 |
+----------------------------------------------------------------------------------------------------+
| Raw Event Streams / Data Lakes (Kafka, Snowflake, Parquet)                                         |
|       │                                                                                            |
|       ▼                                                                                            |
| [Feature Engineering Logic] ──> SINGLE SOURCE OF TRUTH PIPELINE (Unified Transformation Code)      |
|       │                                                                                            |
|       ├───> Offline Store (S3 / Parquet / Delta Lake) ──> Point-in-Time AS-OF Joins ──> Model Train|
|       └───> Online Store (Redis / DynamoDB Key-Value) ──> Low-Latency Entity Lookup ──> Live Inference
+----------------------------------------------------------------------------------------------------+
```

---

## 5.1 Point-in-Time Correctness: The AS-OF Join Fallacy

When generating training data from historical event logs (e.g. credit transactions, support tickets), every observation possesses an **observation cutoff timestamp** $T_{\text{cutoff}}$.
- **The AS-OF Join Principle:** A feature for customer $C$ at prediction timestamp $T_{\text{cutoff}}$ must be computed **strictly from transactions occurring at $t \le T_{\text{cutoff}}$**:
  $$
  \text{TotalSpend}_{\le T_{\text{cutoff}}}(C) = \sum_{i: c_i = C, \, t_i \le T_{\text{cutoff}}} \text{amount}_i
  $$
- **The Fatal Flaw (Look-Ahead Leakage):** Computing `df.groupby('customer_id')['amount'].sum()` over the entire table aggregates future transactions occurring after $T_{\text{cutoff}}$. The model learns to predict whether a customer will churn by looking at whether they made transactions during the churn observation window!

---

## 5.2 Training-Serving Skew: Mechanisms of Production Failure

**Training-Serving Skew** occurs when the mathematical definition of a feature in offline model training diverges from the code calculating that feature in the live production microservice:
1. **Divergent Implementation Languages:** Feature defined in PySpark/SQL during training, but reimplemented in Java/Go in the production API. A subtle difference in null handling, rounding, or time zones corrupts inputs.
2. **Data Freshness / Lag Discrepancies:** Training data computed daily at midnight; online serving computed every 5 minutes, shifting the distribution.
3. **The Solution:** A **shared, version-controlled feature transformation library** imported by both offline backfills and online inference workers.
"""
    cells.append(("markdown", md_sec5))

    # Code Cell 7: Local Educational Feature Store Implementation
    code_feature_store = """# Code Cell 07: Educational Local Feature Store Implementation & Point-in-Time Join
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

print("=" * 85)
print("BUILDING AN EDUCATIONAL LOCAL FEATURE STORE (Point-in-Time Correctness)")
print("=" * 85)

class LocalFeatureStore:
    '''Educational in-memory feature store supporting registration, point-in-time joins, and online serving.'''
    def __init__(self):
        self.registry_: Dict[str, Dict[str, Any]] = {}
        self.offline_tables_: Dict[str, pd.DataFrame] = {}
        self.entity_keys_: Dict[str, str] = {}
        self.timestamp_cols_: Dict[str, str] = {}
        
    def register_feature_view(self, view_name: str, entity_key: str, timestamp_col: str, 
                              features_meta: Dict[str, str], version: str = "1.0.0") -> None:
        '''Registers metadata, entity keys, and schema definitions.'''
        self.registry_[view_name] = {
            'entity_key': entity_key,
            'timestamp_col': timestamp_col,
            'features': features_meta,
            'version': version
        }
        self.entity_keys_[view_name] = entity_key
        self.timestamp_cols_[view_name] = timestamp_col
        print(f"[STORE REGISTERED] View '{view_name}' (Entity: '{entity_key}', Version: {version})")
        
    def ingest_offline_data(self, view_name: str, df: pd.DataFrame) -> None:
        '''Stores historical batch event log sorted by timestamp.'''
        ts_col = self.timestamp_cols_[view_name]
        df_sorted = df.copy()
        df_sorted[ts_col] = pd.to_datetime(df_sorted[ts_col])
        self.offline_tables_[view_name] = df_sorted.sort_values(by=ts_col).reset_index(drop=True)
        print(f"[STORE INGESTED] Ingested {len(df):,} events into offline view '{view_name}'.")

    def get_historical_features(self, entity_df: pd.DataFrame, view_name: str, 
                                as_of_col: str, feature_fns: Dict[str, Any]) -> pd.DataFrame:
        '''Executes a strict point-in-time AS-OF aggregation: only events where t <= T_as_of are aggregated.'''
        entity_key = self.entity_keys_[view_name]
        event_ts_col = self.timestamp_cols_[view_name]
        events = self.offline_tables_[view_name]
        
        result_rows = []
        for _, row in entity_df.iterrows():
            eid = row[entity_key]
            cutoff_ts = pd.to_datetime(row[as_of_col])
            
            # CRITICAL POINT-IN-TIME FILTER: Strict historical inequality
            historical_slice = events[(events[entity_key] == eid) & (events[event_ts_col] <= cutoff_ts)]
            
            row_dict = dict(row)
            for feat_name, fn in feature_fns.items():
                row_dict[feat_name] = fn(historical_slice)
            result_rows.append(row_dict)
            
        return pd.DataFrame(result_rows)

    def get_online_features(self, view_name: str, entity_ids: List[str], 
                            feature_fns: Dict[str, Any]) -> pd.DataFrame:
        '''Simulates low-latency online serving: aggregates all events up to current wall-clock time.'''
        events = self.offline_tables_[view_name]
        entity_key = self.entity_keys_[view_name]
        
        online_rows = []
        for eid in entity_ids:
            all_entity_events = events[events[entity_key] == eid]
            row_dict = {entity_key: eid}
            for feat_name, fn in feature_fns.items():
                row_dict[feat_name] = fn(all_entity_events)
            online_rows.append(row_dict)
            
        return pd.DataFrame(online_rows)

# Instantiate Feature Store and Register Customer Transactions View
fs = LocalFeatureStore()
fs.register_feature_view(
    view_name="customer_spending_view",
    entity_key="customer_id",
    timestamp_col="transaction_date",
    features_meta={
        'total_spend_30d': 'Sum of spending in the 30 days prior to as-of timestamp',
        'trans_count_30d': 'Count of transactions in the 30 days prior to as-of timestamp',
        'lifetime_spend': 'Cumulative total spend up to as-of timestamp'
    }
)

# Ingest Dataset C Transactions
fs.ingest_offline_data("customer_spending_view", df_transactions)

# Define Feature Aggregation Functions
def calc_spend_30d(df_slice: pd.DataFrame) -> float:
    if len(df_slice) == 0: return 0.0
    latest_ts = df_slice['transaction_date'].max()
    window_start = latest_ts - pd.Timedelta(days=30)
    return round(float(df_slice[df_slice['transaction_date'] >= window_start]['amount'].sum()), 2)

def calc_trans_count_30d(df_slice: pd.DataFrame) -> int:
    if len(df_slice) == 0: return 0
    latest_ts = df_slice['transaction_date'].max()
    window_start = latest_ts - pd.Timedelta(days=30)
    return int((df_slice['transaction_date'] >= window_start).sum())

def calc_lifetime_spend(df_slice: pd.DataFrame) -> float:
    return round(float(df_slice['amount'].sum()), 2)

feature_fns = {
    'total_spend_30d': calc_spend_30d,
    'trans_count_30d': calc_trans_count_30d,
    'lifetime_spend': calc_lifetime_spend
}

# Generate Historical Training Set at Prediction Cutoff Date (2024-06-01)
training_entities = df_cust_churn[['customer_id', 'churn_next_60d']].copy().head(5)
training_entities['as_of_date'] = pd.to_datetime('2024-06-01')

df_pit_features = fs.get_historical_features(training_entities, "customer_spending_view", "as_of_date", feature_fns)
print("-" * 85)
print("Point-in-Time Historical Training Table (As-of 2024-06-01):")
print(df_pit_features.to_string(index=False))
print("-" * 85)

# Simulate Online Serving for Real-Time Inference
online_sample = fs.get_online_features("customer_spending_view", ['CUST_0001', 'CUST_0002'], feature_fns)
print("Online Low-Latency Entity Lookup (Latest Available State):")
print(online_sample.to_string(index=False))
print("=" * 85)
"""
    cells.append(("code", code_feature_store))

    # Code Cell 8: Training-Serving Skew Demonstration & Resolution
    code_skew_demo = """# Code Code 08: Training-Serving Skew Demonstration, Audit & Unified Resolution
import numpy as np
import pandas as pd

print("=" * 85)
print("TRAINING-SERVING SKEW: DEMONSTRATION, DIAGNOSIS & UNIFIED CODE FIX")
print("=" * 85)

# 1. The Anti-Pattern: Divergent Codebases for Training and Production Serving
# Scenario: In offline training, an analyst calculates spending ratio with specific null-handling and rounding
def offline_training_feature_logic(df_raw: pd.DataFrame) -> pd.Series:
    # Offline: Uses 0.0 fillna and rounds to integer
    ratio = (df_raw['amount'] / np.maximum(df_raw['income'], 100.0)).fillna(0.0)
    return np.round(ratio, 2)

# In production serving, a software engineer implements the feature in an API service with different logic:
def buggy_online_serving_feature_logic(amount_val: float, income_val: float) -> float:
    # Online API: Forgets minimum income cap! Divides by raw income or returns None
    if income_val <= 0:
        return 0.0
    return float(amount_val / income_val) # SKEW: Uncapped denominator and raw floating precision!

# Simulate Incoming Customer Payloads
mock_customers = pd.DataFrame({
    'customer_id': ['CUST_A', 'CUST_B', 'CUST_C'],
    'amount': [500.0, 150.0, 320.0],
    'income': [50.0, 3500.0, 0.0]  # CUST_A has low income (<100), CUST_C has zero income
})

# Compare Outputs
mock_customers['offline_feature'] = offline_training_feature_logic(mock_customers)
mock_customers['buggy_online_feature'] = [
    buggy_online_serving_feature_logic(r['amount'], r['income']) for _, r in mock_customers.iterrows()
]
mock_customers['skew_discrepancy'] = (mock_customers['offline_feature'] - mock_customers['buggy_online_feature']).abs()

print("Mismatched Feature Outputs (Training vs. Buggy Online Serving):")
print(mock_customers[['customer_id', 'amount', 'income', 'offline_feature', 'buggy_online_feature', 'skew_discrepancy']].to_string(index=False))
print("-" * 85)
print(f"CRITICAL DEFECT DETECTED: Discrepancy up to {mock_customers['skew_discrepancy'].max():.2f}!")
print("CUST_A offline capped income at 100.0 (Ratio = 5.0), but online API divided by 50.0 (Ratio = 10.0)!")
print("-" * 85)

# =============================================================================
# 2. THE PRODUCTION SOLUTION: SINGLE SOURCE OF TRUTH TRANSFORMER
# =============================================================================
class UnifiedFeatureTransformer:
    '''Single shared feature calculation module imported by BOTH offline ETL and online API.'''
    MIN_INCOME_FLOOR = 100.0
    
    @classmethod
    def calculate_spend_ratio(cls, amount: float, income: float) -> float:
        '''Standardized mathematical calculation across all environments.'''
        if pd.isna(amount) or amount < 0:
            return 0.0
        safe_income = max(float(income) if pd.notna(income) else cls.MIN_INCOME_FLOOR, cls.MIN_INCOME_FLOOR)
        return round(float(amount) / safe_income, 2)
        
    @classmethod
    def batch_transform(cls, df: pd.DataFrame) -> pd.Series:
        '''Vectorized batch method for offline training datasets.'''
        return df.apply(lambda r: cls.calculate_spend_ratio(r['amount'], r['income']), axis=1)

# Verify Unified Transformer Eliminates Skew Completely
mock_customers['unified_offline'] = UnifiedFeatureTransformer.batch_transform(mock_customers)
mock_customers['unified_online'] = [
    UnifiedFeatureTransformer.calculate_spend_ratio(r['amount'], r['income']) for _, r in mock_customers.iterrows()
]
mock_customers['resolved_skew'] = (mock_customers['unified_offline'] - mock_customers['unified_online']).abs()

print("Resolved Feature Outputs Using Unified Transformer:")
print(mock_customers[['customer_id', 'unified_offline', 'unified_online', 'resolved_skew']].to_string(index=False))
print("-" * 85)
assert (mock_customers['resolved_skew'] == 0.0).all(), "Skew resolution verification failed!"
print("STATUS: TRAINING-SERVING SKEW MATHEMATICALLY ELIMINATED (Delta = 0.000 across all entities).")
print("=" * 85)
"""
    cells.append(("code", code_skew_demo))

    return cells
