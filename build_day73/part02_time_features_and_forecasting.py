"""part02_time_features_and_forecasting.py
Week 11 Day 73 - Part 02:
Section 3: Advanced Time-Based Feature Engineering:
3.1 Foundations of Temporal Information & Look-Ahead Pitfalls
3.2 Datetime Conversion, Sorting & Regularity Validation
3.3 Static Calendar Feature Extraction
3.4 Cyclical Trigonometric Encodings (Sin/Cos)
3.5 Time-Since-Event & Recency Mechanics
3.6 Grouped Leakage-Safe Lag Features (Pandas shift())
3.7 Leakage-Safe Rolling-Window Statistics (shift(1).rolling())
3.8 Expanding Windows & Exponentially Weighted Moving Averages (EWMA)
3.9 Customer Behavioral Trajectory Features
3.10 Chronological Splitting vs. TimeSeriesSplit
3.11 Time-Series Forecasting Capstone (Naive Baseline vs. Ridge vs. HistGB)
Code Cell 03: Feature Engineering Demonstration (Calendar, Cyclical, Lags & Rolling)
Code Cell 04: Retail Sales Forecasting Capstone Execution & Visualizations
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 3 Theory & Mathematical Foundations
    md_sec3 = r"""# Section 3 — Advanced Time-Based Feature Engineering

Time is fundamentally directional. Unlike static tabular datasets where row order can be shuffled without loss of information, time-series, sequential events, and longitudinal records possess a strict **causal arrow of time**: events at time $t$ can be influenced only by events occurring at $t' < t$.

---

## 3.1 The Three Core Categories of Temporal Features

```
+----------------------------------------------------------------------------------------------------+
|                                    TEMPORAL FEATURE TAXONOMY                                       |
+----------------------------------------------------------------------------------------------------+
| Category            Description                               Examples                             |
+----------------------------------------------------------------------------------------------------+
| 1. Calendar/Static  Deterministic astronomical/business dates Month, DayOfWeek, Quarter, Holiday   |
| 2. Cyclical (Trig)  Continuous smooth periodic coordinates    sin(2*pi*month/12), cos(2*pi*dow/7)  |
| 3. Dynamic History  Past observations & state trajectories    Lag_7d, Rolling_14d_Mean, DaysSince  |
+----------------------------------------------------------------------------------------------------+
```

---

## 3.2 Datetime Conversion and Validation Checklist

Before extracting temporal signals, data integrity must be strictly audited:
1. **Datetime Parsing:** Parse strings via `pd.to_datetime(df['date'], errors='coerce')`. Flag unparseable dates.
2. **Chronological Sorting:** Always sort by entity and timestamp: `df.sort_values(by=['store_id', 'product_id', 'date'])`. Calculating lag or rolling operations on unsorted data creates garbage features.
3. **Duplicate Detection:** Ensure timestamps are unique per entity: `df.duplicated(subset=['store_id', 'product_id', 'date']).sum() == 0`.
4. **Regularity & Gap Imputation:** Check if daily data contains missing calendar dates. Lags on irregular grids shift by row count, not physical time!

---

## 3.3 Cyclical Trigonometric Encodings

Calendar variables like `month` ($1, \dots, 12$) or `dayofweek` ($0, \dots, 6$) are cyclical: **December (12) is adjacent to January (1)**, and **Sunday (6) is adjacent to Monday (0)**.
- **The Integer Encoding Flaw:** An integer mapping treats the distance between December (12) and January (1) as $|12 - 1| = 11$, when the true temporal distance is only $1\text{ month}$!
- **Trigonometric Solution:** Project the periodic variable $x \in [0, P-1]$ onto a 2D unit circle with period $P$:
  $$
  x_{\sin} = \sin\left(\frac{2\pi x}{P}\right), \quad x_{\cos} = \cos\left(\frac{2\pi x}{P}\right)
  $$
  For month ($P=12$):
  - January ($x=0$): $(\sin(0), \cos(0)) = (0.0, 1.0)$
  - December ($x=11$): $(\sin(22\pi/12), \cos(22\pi/12)) = (-0.50, 0.866)$
  - The Euclidean distance between December and January in $(\sin, \cos)$ space is smoothly minimal!

---

## 3.4 Grouped Lag Features (Pandas `shift()`)

A lag feature $L_k(t) = y(t - k)$ captures autoregressive temporal momentum.
- **Entity Boundary Isolation:** When multiple stores or products exist in one DataFrame, **never execute a simple global `.shift()`**! A global shift allows the sales of `Store_A` on its last day to leak as the "yesterday sales" of `Store_B` on its first day!
- **Correct Grouped Formulation:**
  ```python
  df['lag_1'] = df.groupby(['store_id', 'product_id'])['units_sold'].shift(1)
  df['lag_7'] = df.groupby(['store_id', 'product_id'])['units_sold'].shift(7)
  ```

---

## 3.5 Leakage-Safe Rolling-Window Statistics

Rolling windows compute moving statistical aggregates (mean, standard deviation, min, max) over historical intervals.
- **The Target Leakage Trap:** In Pandas, `df['units_sold'].rolling(window=7).mean()` computes the mean including the **current row's target $y(t)$**! If this column is passed to predict $y(t)$, the model directly memorizes the target.
- **The Mandatory Pre-Shift Rule:** To forecast target $y(t)$ at prediction time, the rolling window must be evaluated strictly on historical observations $t-1, t-2, \dots$:
  $$
  \text{RollingMean}_W(t) = \frac{1}{W} \sum_{i=1}^W y(t - i)
  $$
  **Pandas Implementation:**
  ```python
  df['rolling_mean_7d'] = df.groupby(['store_id', 'product_id'])['units_sold'].transform(
      lambda s: s.shift(1).rolling(window=7, min_periods=3).mean()
  )
  ```

---

## 3.6 Chronological Splitting vs. `TimeSeriesSplit`

> [!CAUTION]
> **Random Shuffling Leakage:**
> Calling `train_test_split(shuffle=True)` or standard `KFold` on time-series data distributes future dates into training and past dates into validation. The model learns future market patterns and uses them to "predict" history, generating disastrously optimistic validation scores that collapse in production.

- **Chronological Cutoff:** Train on historical window $t \in [0, T_{\text{split}}]$; evaluate on future test window $t \in (T_{\text{split}}, T_{\text{end}}]$.
- **Expanding-Window Walk-Forward (`TimeSeriesSplit`):** Cross-validation where each fold $k$ trains on all data up to $t_k$ and evaluates on held-out interval $[t_k + 1, t_k + h]$.
"""
    cells.append(("markdown", md_sec3))

    # Code Cell 3: Time-Based Feature Construction & Verification
    code_time_features = """# Code Cell 03: Time-Based Feature Construction & Verification
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Work with a deep copy of Dataset A
df_sales_feat = df_sales.copy()

print("=" * 85)
print("CONSTRUCTING LEAKAGE-SAFE TIME-BASED FEATURES")
print("=" * 85)

# 1. Static Calendar Feature Extraction
df_sales_feat['year'] = df_sales_feat['date'].dt.year
df_sales_feat['month'] = df_sales_feat['date'].dt.month
df_sales_feat['day'] = df_sales_feat['date'].dt.day
df_sales_feat['dayofweek'] = df_sales_feat['date'].dt.dayofweek
df_sales_feat['dayofyear'] = df_sales_feat['date'].dt.dayofyear
df_sales_feat['is_weekend'] = df_sales_feat['dayofweek'].isin([5, 6]).astype(int)
df_sales_feat['is_month_end'] = df_sales_feat['date'].dt.is_month_end.astype(int)

# 2. Cyclical Trigonometric Encodings (Month & Day of Week)
df_sales_feat['month_sin'] = np.sin(2 * np.pi * (df_sales_feat['month'] - 1) / 12.0)
df_sales_feat['month_cos'] = np.cos(2 * np.pi * (df_sales_feat['month'] - 1) / 12.0)
df_sales_feat['dow_sin'] = np.sin(2 * np.pi * df_sales_feat['dayofweek'] / 7.0)
df_sales_feat['dow_cos'] = np.cos(2 * np.pi * df_sales_feat['dayofweek'] / 7.0)

# 3. Grouped Leakage-Safe Lag Features (shift strictly within store & product)
group_keys = ['store_id', 'product_id']
for lag in [1, 7, 14, 28]:
    df_sales_feat[f'sales_lag_{lag}'] = df_sales_feat.groupby(group_keys)['units_sold'].shift(lag)

# 4. Grouped Pre-Shifted Rolling Window Features (shift(1) precedes rolling)
for window in [7, 14, 28]:
    df_sales_feat[f'sales_roll_mean_{window}d'] = df_sales_feat.groupby(group_keys)['units_sold'].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=max(2, window // 2)).mean()
    )
    df_sales_feat[f'sales_roll_std_{window}d'] = df_sales_feat.groupby(group_keys)['units_sold'].transform(
        lambda s: s.shift(1).rolling(window=window, min_periods=max(2, window // 2)).std()
    )

# 5. Exponentially Weighted Moving Average (EWMA span=7d, pre-shifted)
df_sales_feat['sales_ewma_7d'] = df_sales_feat.groupby(group_keys)['units_sold'].transform(
    lambda s: s.shift(1).ewm(span=7).mean()
)

# 6. Promotion and Price Ratio Features
df_sales_feat['effective_price'] = df_sales_feat['unit_price'] * (1.0 - df_sales_feat['discount_pct'])
df_sales_feat['ad_spend_to_price'] = df_sales_feat['ad_spend'] / np.maximum(df_sales_feat['effective_price'], 1.0)

print(f"Original Dataset A Width:    {df_sales.shape[1]} columns")
print(f"Feature-Engineered Width:    {df_sales_feat.shape[1]} columns (+{df_sales_feat.shape[1] - df_sales.shape[1]} temporal features)")
print("-" * 85)
print("Sample Inspection of Grouped Lag & Rolling Features (First 5 valid rows):")
sample_cols = ['date', 'store_id', 'product_id', 'units_sold', 'sales_lag_1', 'sales_lag_7', 'sales_roll_mean_7d', 'sales_ewma_7d']
print(df_sales_feat.dropna(subset=['sales_lag_28'])[sample_cols].head(5).to_string(index=False))
print("-" * 85)

# Visualizing Cyclical Mapping (One chart per figure)
fig_cyc, ax_cyc = plt.subplots(figsize=(6, 6))
days = np.arange(7)
sin_vals = np.sin(2 * np.pi * days / 7.0)
cos_vals = np.cos(2 * np.pi * days / 7.0)
day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

ax_cyc.scatter(sin_vals, cos_vals, s=120, edgecolors='black')
for i, name in enumerate(day_names):
    ax_cyc.annotate(name, (sin_vals[i] + 0.05, cos_vals[i] + 0.05), fontsize=11, fontweight='bold')
circle = plt.Circle((0, 0), 1.0, color='gray', fill=False, linestyle='--', alpha=0.5)
ax_cyc.add_artist(circle)
ax_cyc.set_title("Cyclical Day-of-Week Encoding (Unit Circle)")
ax_cyc.set_xlabel("sin(2*pi*dow / 7)")
ax_cyc.set_ylabel("cos(2*pi*dow / 7)")
ax_cyc.set_xlim(-1.25, 1.25)
ax_cyc.set_ylim(-1.25, 1.25)
ax_cyc.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_time_features))

    # Code Cell 4: Time-Series Forecasting Capstone
    code_forecasting_capstone = """# Code Cell 04: Retail Sales Forecasting Capstone Execution & Visualizations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

print("=" * 85)
print("TIME-SERIES FORECASTING CAPSTONE: RETAIL SALES DEMAND")
print("=" * 85)

# 1. Drop rows with NaN caused by maximum lag (28 days)
df_clean_sales = df_sales_feat.dropna().copy().reset_index(drop=True)

# 2. Chronological Train-Test Split (Last 60 Days as Untouched Future Holdout)
cutoff_test = df_clean_sales['date'].max() - pd.Timedelta(days=60)
train_mask = df_clean_sales['date'] <= cutoff_test
test_mask = df_clean_sales['date'] > cutoff_test

df_train_sales = df_clean_sales[train_mask]
df_test_sales = df_clean_sales[test_mask]

print(f"Total Usable Records: {len(df_clean_sales):,} daily observations")
print(f"Training Period:      {df_train_sales['date'].min().strftime('%Y-%m-%d')} to {df_train_sales['date'].max().strftime('%Y-%m-%d')} ({len(df_train_sales):,} rows)")
print(f"Future Test Period:   {df_test_sales['date'].min().strftime('%Y-%m-%d')} to {df_test_sales['date'].max().strftime('%Y-%m-%d')} ({len(df_test_sales):,} rows, FROZEN)")
print("-" * 85)

# Feature Sets
feature_cols_all = [
    'discount_pct', 'ad_spend', 'is_holiday', 'is_weekend', 'is_month_end',
    'month_sin', 'month_cos', 'dow_sin', 'dow_cos',
    'sales_lag_1', 'sales_lag_7', 'sales_lag_14', 'sales_lag_28',
    'sales_roll_mean_7d', 'sales_roll_std_7d', 'sales_roll_mean_14d',
    'sales_roll_mean_28d', 'sales_ewma_7d', 'effective_price', 'ad_spend_to_price'
]

X_train_ts = df_train_sales[feature_cols_all]
y_train_ts = df_train_sales['units_sold'].values

X_test_ts = df_test_sales[feature_cols_all]
y_test_ts = df_test_sales['units_sold'].values

# =============================================================================
# 3. BENCHMARK A: NAIVE BASELINE (Persistence: Predict y(t) = y(t-1))
# =============================================================================
naive_preds = df_test_sales['sales_lag_1'].values
mae_naive = mean_absolute_error(y_test_ts, naive_preds)
rmse_naive = root_mean_squared_error(y_test_ts, naive_preds)
r2_naive = r2_score(y_test_ts, naive_preds)

# =============================================================================
# 4. BENCHMARK B: REGULARIZED RIDGE REGRESSION
# =============================================================================
pipe_ridge = Pipeline([
    ('scaler', StandardScaler()),
    ('reg', Ridge(alpha=10.0))
])
pipe_ridge.fit(X_train_ts, y_train_ts)
ridge_preds = pipe_ridge.predict(X_test_ts)
mae_ridge = mean_absolute_error(y_test_ts, ridge_preds)
rmse_ridge = root_mean_squared_error(y_test_ts, ridge_preds)
r2_ridge = r2_score(y_test_ts, ridge_preds)

# =============================================================================
# 5. BENCHMARK C: HIST-GRADIENT BOOSTING REGRESSOR
# =============================================================================
hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=5, learning_rate=0.08, random_state=GLOBAL_SEED)
hgb.fit(X_train_ts, y_train_ts)
hgb_preds = hgb.predict(X_test_ts)
mae_hgb = mean_absolute_error(y_test_ts, hgb_preds)
rmse_hgb = root_mean_squared_error(y_test_ts, hgb_preds)
r2_hgb = r2_score(y_test_ts, hgb_preds)

# Compile Performance Comparison Table
forecast_benchmark = pd.DataFrame([
    {'Model Architecture': '1. Naive Persistence Baseline (Lag 1)', 'Holdout MAE': f"{mae_naive:.2f}", 'Holdout RMSE': f"{rmse_naive:.2f}", 'Holdout R^2': f"{r2_naive:.4f}", 'Notes': 'Simple Benchmark'},
    {'Model Architecture': '2. Ridge Linear Regressor (Engineered)', 'Holdout MAE': f"{mae_ridge:.2f}", 'Holdout RMSE': f"{rmse_ridge:.2f}", 'Holdout R^2': f"{r2_ridge:.4f}", 'Notes': 'Linear Autoregressive'},
    {'Model Architecture': '3. HistGradientBoosting (Engineered)', 'Holdout MAE': f"{mae_hgb:.2f}", 'Holdout RMSE': f"{rmse_hgb:.2f}", 'Holdout R^2': f"{r2_hgb:.4f}", 'Notes': 'Non-linear Tree Boosting'}
])

print("FORECASTING BENCHMARK RESULTS (60-Day Future Holdout Period):")
print(forecast_benchmark.to_string(index=False))
print("-" * 85)
print(f"Error Reduction: HistGradientBoosting reduced RMSE from {rmse_naive:.2f} (Naive) to {rmse_hgb:.2f} (-{(1 - rmse_hgb/rmse_naive)*100:.1f}%)")
print("=" * 85)

# Visualizing Actual vs Forecasted Series for Store East - Product Alpha (One chart per figure)
subset_test = df_test_sales[(df_test_sales['store_id'] == 'Store_East') & (df_test_sales['product_id'] == 'Product_Alpha')]
subset_indices = subset_test.index - df_test_sales.index[0]

fig_fc, ax_fc = plt.subplots(figsize=(8.5, 4.5))
ax_fc.plot(subset_test['date'], subset_test['units_sold'], 'k-', label='Actual Units Sold', linewidth=2)
ax_fc.plot(subset_test['date'], hgb_preds[subset_indices], 'b--', label='HistGradientBoosting Forecast', linewidth=2)
ax_fc.plot(subset_test['date'], naive_preds[subset_indices], 'r:', label='Naive Baseline (Lag 1)', alpha=0.7)
ax_fc.set_title("Store East - Product Alpha: 60-Day Future Holdout Demand Forecast")
ax_fc.set_xlabel("Date")
ax_fc.set_ylabel("Units Sold")
ax_fc.legend(loc='upper right')
ax_fc.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Visualizing Forecast Residual Distribution (One chart per figure)
residuals_hgb = y_test_ts - hgb_preds
fig_res, ax_res = plt.subplots(figsize=(7, 4.5))
ax_res.hist(residuals_hgb, bins=35, edgecolor='black', alpha=0.75)
ax_res.axvline(0, color='r', linestyle='--', linewidth=2)
ax_res.set_title(f"Forecast Residual Distribution (Mean = {np.mean(residuals_hgb):+.2f}, Std = {np.std(residuals_hgb):.2f})")
ax_res.set_xlabel("Residual Error (Actual - Predicted)")
ax_res.set_ylabel("Frequency")
ax_res.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_forecasting_capstone))

    return cells
