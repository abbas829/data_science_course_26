"""
part04_rolling_expanding_and_trends.py - Part 4: Cumulative, Expanding, Rolling, Trend & Volatility Features
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 21 & 22: Cumulative and Expanding Features
    cells.append(('markdown', """## Part 4: Cumulative, Expanding, Rolling, Trend & Volatility Features

---

### 18. Cumulative & Expanding Features: Full History vs. Point-in-Time

#### 1. Concept: Expanding Windows
An **expanding window** aggregates every observation an entity has generated from their very first appearance in the dataset up to time $t$. Unlike rolling windows, expanding windows have a fixed origin ($t_0$) and a moving boundary ($t$).

#### 2. Mathematical Formulation
For customer $i$ at event $t$:

$$\\text{ExpandingMean}_{i, t} = \\frac{1}{t} \\sum_{j=1}^{t} x_{i, j}$$

$$\\text{ExpandingSum}_{i, t} = \\sum_{j=1}^{t} x_{i, j}$$

$$\\text{ExpandingStd}_{i, t} = \\sqrt{\\frac{1}{t-1} \\sum_{j=1}^{t} (x_{i, j} - \\bar{x}_{i, t})^2} \\quad (t \\ge 2)$$

#### 3. The Dangerous Lifetime Aggregation Trap (Catastrophic Leakage)
A common novice mistake in industry is writing:
```python
# CATASTROPHIC LEAKAGE: Injects future transactions into early events!
df['customer_lifetime_spend'] = df.groupby('customer_id')['transaction_amount'].transform('sum')
```
If a customer spends \\$10,000 across 3 years, this line assigns \\$10,000 to their very first transaction in 2022! A model evaluating fraud or churn in 2022 immediately learns that the customer is a guaranteed VIP who will spend thousands more in the future.

The **leakage-safe, point-in-time correct** implementation is:
```python
# CORRECT & LEAKAGE-SAFE: Only sums transactions observed up to time t!
df['point_in_time_lifetime_spend'] = df.groupby('customer_id')['transaction_amount'].cumsum()
```
"""))

    # Cell: Cumulative & Expanding features code
    cells.append(('code', """# Cell 15: Point-in-Time Cumulative and Expanding Feature Engineering
def calculate_cumulative_and_expanding_features(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Computes strictly point-in-time cumulative counts, sums, expanding means, and running std.
    \"\"\"
    sorted_df = df.sort_values(['customer_id', 'transaction_datetime'])
    grouped = sorted_df.groupby('customer_id')
    
    # 1. Cumulative transaction count (1, 2, 3...)
    cum_count = grouped.cumcount() + 1
    
    # 2. Cumulative spend up to current transaction
    cum_spend = grouped['transaction_amount'].cumsum()
    
    # 3. Cumulative quantity
    cum_quantity = grouped['quantity'].cumsum()
    
    # 4. Point-in-time expanding average transaction amount
    expanding_avg_spend = np.round(cum_spend / cum_count, 2)
    
    # 5. Expanding standard deviation (vectorized via pandas expanding)
    # Using shift(1) to avoid including current transaction if calculating baseline prior to order
    expanding_std = grouped['transaction_amount'].apply(lambda s: s.expanding().std()).reset_index(level=0, drop=True).fillna(0.0).round(2)
    
    cum_df = pd.DataFrame({
        'cumulative_order_count': cum_count.astype(np.int32),
        'cumulative_spend_to_date': np.round(cum_spend, 2).astype(np.float32),
        'cumulative_quantity_to_date': cum_quantity.astype(np.int32),
        'expanding_mean_order_amount': expanding_avg_spend.astype(np.float32),
        'expanding_std_order_amount': expanding_std.astype(np.float32)
    }, index=sorted_df.index)
    
    return cum_df.reindex(df.index)

cum_features = calculate_cumulative_and_expanding_features(raw_df)
print("Point-in-Time Cumulative Features (First 5 records):")
display(cum_features.head())
"""))

    # Section 23, 24, 25: Rolling Windows & The Shift-1 Invariant
    cells.append(('markdown', """### 19. Rolling Windows: Observation-Based vs. Time-Based (`rolling('30D')`)

#### 1. Concept: Observation Window vs. Time-Based Window
- **Observation-based window** (`rolling(5)`): Calculates the statistic over the last $N$ transactions.
- **Time-based window** (`rolling('30D')`): Calculates the statistic over all transactions occurring within the preceding $W$ calendar days.

#### 2. Why Observation Windows Can Distort Behavioral Signals
Consider two customers, each evaluated on their 5th transaction:
- **Customer A** (High Frequency): Placed 5 orders over the last **3 days**.
- **Customer B** (Low Frequency): Placed 5 orders over the last **2.5 years**.

An observation-based window (`rolling(5).mean()`) treats both customers identically! A time-based window (`rolling('30D')`), however, captures that Customer A has 5 transactions in the window, while Customer B has only 1 transaction in the window.

#### 3. The Golden Rule of Rolling Windows: The Shift-1 Invariant
> **To prevent target or current-event leakage, ALWAYS apply `.shift(1)` BEFORE computing rolling aggregates whenever the target is evaluated on the current transaction.**

$$\\text{Leakage-Safe Rolling}_{w}(x_{i, t}) = \\text{Rolling}_{w}\\left(x_{i, t-1}, x_{i, t-2}, \\dots\\right)$$

If an order at 14:00 is being classified for real-time fraud risk, its own purchase amount and items cannot be used to calculate what the customer's "recent average transaction" was prior to this transaction!
"""))

    # Cell: Rolling behavioral features implementation
    cells.append(('code', """# Cell 16: Leakage-Safe Multi-Horizon Rolling Behavioral Feature Generator
def generate_customer_rolling_behavior(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Computes leakage-safe multi-scale rolling statistics across 7D, 30D, and 90D horizons.
    Applies shift(1) per customer group to guarantee point-in-time correctness.
    \"\"\"
    sorted_df = df.sort_values(['customer_id', 'transaction_datetime']).copy()
    
    # Pre-shift historical values to ensure the CURRENT transaction is excluded from history
    sorted_df['prev_amount'] = sorted_df.groupby('customer_id')['transaction_amount'].shift(1)
    
    # We construct rolling statistics using customer-level resampled / indexed time windows
    # For high performance across 100k records, we use efficient customer-group rolling:
    def compute_cust_rolling(group):
        g = group.set_index('transaction_datetime')
        # 7-day window on pre-shifted amount
        r7 = g['prev_amount'].rolling('7D')
        r30 = g['prev_amount'].rolling('30D')
        r90 = g['prev_amount'].rolling('90D')
        
        res = pd.DataFrame(index=g.index)
        res['spend_7d'] = r7.sum().fillna(0.0)
        res['tx_count_7d'] = r7.count().fillna(0)
        res['avg_amount_7d'] = r7.mean().fillna(0.0)
        
        res['spend_30d'] = r30.sum().fillna(0.0)
        res['tx_count_30d'] = r30.count().fillna(0)
        res['avg_amount_30d'] = r30.mean().fillna(0.0)
        res['std_amount_30d'] = r30.std().fillna(0.0)
        
        res['spend_90d'] = r90.sum().fillna(0.0)
        res['tx_count_90d'] = r90.count().fillna(0)
        res['avg_amount_90d'] = r90.mean().fillna(0.0)
        return res

    print("Computing multi-horizon rolling statistics across customer groups...")
    t0 = time.time()
    # Group and apply rolling
    rolling_results = sorted_df.groupby('customer_id', group_keys=False).apply(compute_cust_rolling)
    t_roll = time.time() - t0
    print(f"Computed rolling statistics for {len(rolling_results):,} transactions in {t_roll:.2f}s.")
    
    # Restore original index
    rolling_results.index = sorted_df.index
    return rolling_results.reindex(df.index).astype(np.float32)

rolling_feats = generate_customer_rolling_behavior(raw_df)
print("Rolling Behavioral Features Preview:")
display(rolling_feats.head())
"""))

    # Section 27 & 28: Trend & Volatility Features
    cells.append(('markdown', """### 20. Trend & Volatility Features

#### 1. Concept: Temporal Velocity and Trend Ratios
Customer churn rarely happens instantly. Customers exhibit a **glide path of disengagement**: their short-term spending (7-day or 30-day) begins to collapse relative to their long-term historical baseline (90-day).

#### 2. Mathematical Formulation

$$\\text{VelocityRatio}_{7/30} = \\frac{\\text{Spend}_{7\\text{d}}}{\\left(\\frac{7}{30} \\cdot \\text{Spend}_{30\\text{d}}\\right) + \\epsilon}$$

$$\\text{GrowthRatio}_{30/90} = \\frac{\\text{AvgAmount}_{30\\text{d}} - \\text{AvgAmount}_{90\\text{d}}}{\\text{AvgAmount}_{90\\text{d}} + \\epsilon}$$

Where $\\epsilon = 1.0$ (or $10^{-5}$) prevents numerical division by zero.

#### 3. Concept: Volatility & Coefficient of Variation
Volatility captures the predictability vs. erratic nature of customer ordering:

$$\\text{CoefficientOfVariation}_{30\\text{d}} = \\frac{\\sigma_{30\\text{d}}}{\\mu_{30\\text{d}} + \\epsilon}$$

In financial credit risk and fraud detection, a sudden surge in $CV$ flags high behavioral entropy or account takeover.
"""))

    # Cell: Trend and Volatility features code
    cells.append(('code', """# Cell 17: Trend Ratios, Relative Growth, and Volatility (CV)
def calculate_trend_and_volatility(rolling_df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Derives velocity ratios, growth metrics, and volatility coefficients from rolling statistics.
    \"\"\"
    eps = 1e-4
    trend_df = pd.DataFrame(index=rolling_df.index)
    
    # 1. Short-term to medium-term spend velocity (normalized for window length: 7/30)
    expected_7d_spend = (7.0 / 30.0) * rolling_df['spend_30d']
    trend_df['spend_velocity_7_vs_30'] = np.round(rolling_df['spend_7d'] / (expected_7d_spend + eps), 4)
    
    # 2. Medium-term to long-term ticket size growth (30d vs 90d)
    trend_df['ticket_growth_30_vs_90'] = np.round(
        (rolling_df['avg_amount_30d'] - rolling_df['avg_amount_90d']) / (rolling_df['avg_amount_90d'] + eps), 4
    )
    
    # 3. Frequency acceleration: tx count 7d vs 30d
    expected_7d_count = (7.0 / 30.0) * rolling_df['tx_count_30d']
    trend_df['frequency_acceleration_7_vs_30'] = np.round(rolling_df['tx_count_7d'] / (expected_7d_count + eps), 4)
    
    # 4. Volatility: Coefficient of Variation over 30d window
    trend_df['spending_volatility_cv_30d'] = np.round(
        rolling_df['std_amount_30d'] / (rolling_df['avg_amount_30d'] + eps), 4
    )
    
    return trend_df.astype(np.float32)

trend_feats = calculate_trend_and_volatility(rolling_feats)
print("Trend and Volatility Metrics Preview:")
display(trend_feats.describe().T)

# Visualization 4: Trend Ratio vs Spending Volatility Scatter Distribution
fig = plt.figure(figsize=(9, 5))
ax = fig.add_subplot(111)
sample_idx = np.random.choice(len(trend_feats), size=5000, replace=False)
ax.scatter(
    trend_feats['spend_velocity_7_vs_30'].iloc[sample_idx].clip(0, 5),
    trend_feats['spending_volatility_cv_30d'].iloc[sample_idx].clip(0, 5),
    alpha=0.35, s=25
)
ax.set_title("Customer Behavioral Geometry: Spending Velocity vs. Volatility", fontsize=13, pad=12)
ax.set_xlabel("Spend Velocity (7-Day Spend / Expected 30-Day Rate)", fontsize=11)
ax.set_ylabel("Spending Volatility (Coefficient of Variation, 30-Day)", fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    return cells
