"""
part06b_practice_exercises_31_to_60.py - Week 7 Day 43
Section 64 Continued: Exercises 31 to 60
Categories:
- Transform: 10 Exercises (31-40)
- Ranking: 8 Exercises (41-48)
- Group Filter: 5 Exercises (49-53)
- Statistical Feature Engineering: 7 Exercises (54-60)
"""

def get_cells():
    cells = []

    # CATEGORY 4: TRANSFORM (31-40)
    cells.append(('markdown', """### ⚡ Category 4: The Transform Engine (Exercises 31–40)"""))

    # Ex 31
    cells.append(('markdown', """#### Exercise 31: Broadcasting Group Mean with `transform()`
* **Objective**: Compute cohort means and broadcast directly back to original rows without joining.
* **Problem**: Add column `dept_mean_budget` matching each employee's department mean budget.
* **Dataset**:
```python
df_ex31 = pd.DataFrame({
    'dept': ['Eng', 'Eng', 'Eng', 'Mkt', 'Mkt'],
    'budget': [5000, 7000, 6000, 3000, 4000]
})
```
* **Starter Code**:
```python
# df_ex31['dept_mean_budget'] = ...
```
* **Hint**: `df.groupby('dept')['budget'].transform('mean')`.
* **Expected Output**: A Series of 5 values aligned with parent rows."""))
    cells.append(('code', r"""# Exercise 31 Solution
df_ex31 = pd.DataFrame({
    'dept': ['Eng', 'Eng', 'Eng', 'Mkt', 'Mkt'],
    'budget': [5000, 7000, 6000, 3000, 4000]
})

df_ex31['dept_mean_budget'] = df_ex31.groupby('dept')['budget'].transform('mean')
print("Ex 31 - Broadcast Group Mean:")
display(df_ex31)
assert df_ex31.loc[0, 'dept_mean_budget'] == 6000.0
assert df_ex31.loc[3, 'dept_mean_budget'] == 3500.0"""))
    cells.append(('markdown', """* **Explanation**: `transform` preserves the original row count and aligns the computed group value directly to each row's index.
* **Common Mistake**: Doing `merge(df.groupby('dept')['budget'].mean())`, which requires unnecessary relational join overhead.
* **Professional Insight**: `transform()` is up to 5x faster than a groupby-merge pipeline in Pandas."""))

    # Ex 32
    cells.append(('markdown', """#### Exercise 32: Broadcasting Group Median
* **Objective**: Provide an outlier-resistant group baseline using `transform('median')`.
* **Problem**: Compute `store_median_revenue` for stores containing extreme peak transactions.
* **Dataset**:
```python
df_ex32 = pd.DataFrame({
    'store': ['S1', 'S1', 'S1', 'S2', 'S2', 'S2'],
    'revenue': [100, 110, 5000, 200, 210, 220]
})
```
* **Starter Code**:
```python
# df_ex32['store_median'] = ...
```
* **Hint**: `groupby('store')['revenue'].transform('median')`.
* **Expected Output**: S1 median = 110, S2 median = 210."""))
    cells.append(('code', r"""# Exercise 32 Solution
df_ex32 = pd.DataFrame({
    'store': ['S1', 'S1', 'S1', 'S2', 'S2', 'S2'],
    'revenue': [100, 110, 5000, 200, 210, 220]
})

df_ex32['store_median_revenue'] = df_ex32.groupby('store')['revenue'].transform('median')
print("Ex 32 - Broadcast Group Median Baseline:")
display(df_ex32)
assert df_ex32.loc[0, 'store_median_revenue'] == 110
assert df_ex32.loc[3, 'store_median_revenue'] == 210"""))
    cells.append(('markdown', """* **Explanation**: The outlier in S1 ($5,000) distorts the mean (~$1,736), but the median remains rock-solid at $110.
* **Common Mistake**: Using group mean in fraud scoring systems, which desensitizes detection after large fraudulent spikes.
* **Professional Insight**: Production anomaly detection systems always benchmark against group medians or MAD."""))

    # Ex 33
    cells.append(('markdown', """#### Exercise 33: Residual Deviation from Group Mean
* **Objective**: Measure individual overperformance or underperformance relative to cohort mean.
* **Problem**: Calculate `perf_diff = score - team_mean_score`.
* **Dataset**:
```python
df_ex33 = pd.DataFrame({
    'team': ['Red', 'Red', 'Blue', 'Blue'],
    'score': [85, 95, 70, 90]
})
```
* **Starter Code**:
```python
# score - transform('mean')
```
* **Hint**: Directly subtract the transformed column from `score`.
* **Expected Output**: Red diffs: [-5, +5], Blue diffs: [-10, +10]."""))
    cells.append(('code', r"""# Exercise 33 Solution
df_ex33 = pd.DataFrame({
    'team': ['Red', 'Red', 'Blue', 'Blue'],
    'score': [85, 95, 70, 90]
})

team_means = df_ex33.groupby('team')['score'].transform('mean')
df_ex33['perf_diff'] = df_ex33['score'] - team_means

print("Ex 33 - Residual Deviations from Team Means:")
display(df_ex33)
assert (df_ex33['perf_diff'].values == [-5.0, 5.0, -10.0, 10.0]).all()"""))
    cells.append(('markdown', """* **Explanation**: Residual deviations isolate idiosyncratic variance from group fixed effects.
* **Common Mistake**: Calculating deviations without validating that the group mean vector aligned properly.
* **Professional Insight**: Demeaning (subtracting group mean) is the foundation of fixed-effects panel econometric modeling."""))

    # Ex 34
    cells.append(('markdown', """#### Exercise 34: Safe Percentage Outperformance
* **Objective**: Standardize group deviations as percentage differences while preventing division-by-zero errors.
* **Problem**: Compute `(val - group_mean) / group_mean * 100` safely.
* **Dataset**:
```python
df_ex34 = pd.DataFrame({
    'grp': ['A', 'A', 'B', 'B'],
    'sales': [120, 80, 0, 0] # Group B mean is 0
})
```
* **Starter Code**:
```python
# Safe percentage diff function
```
* **Hint**: Use `np.where(grp_mean > 0, ..., np.nan)`.
* **Expected Output**: Group A: [+20%, -20%], Group B: `NaN`."""))
    cells.append(('code', r"""# Exercise 34 Solution
df_ex34 = pd.DataFrame({
    'grp': ['A', 'A', 'B', 'B'],
    'sales': [120, 80, 0, 0]
})

g_means = df_ex34.groupby('grp')['sales'].transform('mean')
df_ex34['pct_diff'] = np.where(
    g_means > 1e-6,
    ((df_ex34['sales'] - g_means) / g_means) * 100,
    np.nan
)

print("Ex 34 - Safe Percentage Outperformance:")
display(df_ex34)
assert df_ex34.loc[0, 'pct_diff'] == 20.0
assert np.isnan(df_ex34.loc[2, 'pct_diff'])"""))
    cells.append(('markdown', """* **Explanation**: Guarding against zero group means ensures pipelines do not emit infinite (`inf`) values.
* **Common Mistake**: Letting `inf` into feature tables, causing gradient boosting models to throw errors.
* **Professional Insight**: Zero-safe guards are required in automated machine learning feature stores."""))

    # Ex 35
    cells.append(('markdown', """#### Exercise 35: Group-Wise Z-Score Calculation
* **Objective**: Standardize observations within each cohort into local standard deviation units.
* **Problem**: Compute localized z-scores for transaction values partitioned by product type.
* **Dataset**:
```python
df_ex35 = pd.DataFrame({
    'type': ['Digital', 'Digital', 'Digital', 'Physical', 'Physical', 'Physical'],
    'amt': [10.0, 12.0, 14.0, 100.0, 200.0, 300.0]
})
```
* **Starter Code**:
```python
# (amt - group_mean) / group_std
```
* **Hint**: Use `transform('mean')` and `transform('std')`.
* **Expected Output**: Both groups will have identical z-scores: [-1.0, 0.0, 1.0]."""))
    cells.append(('code', r"""# Exercise 35 Solution
df_ex35 = pd.DataFrame({
    'type': ['Digital', 'Digital', 'Digital', 'Physical', 'Physical', 'Physical'],
    'amt': [10.0, 12.0, 14.0, 100.0, 200.0, 300.0]
})

g_m = df_ex35.groupby('type')['amt'].transform('mean')
g_s = df_ex35.groupby('type')['amt'].transform('std')

df_ex35['local_zscore'] = (df_ex35['amt'] - g_m) / g_s
print("Ex 35 - Group-Wise Z-Scores:")
display(df_ex35)
assert np.isclose(df_ex35.loc[0, 'local_zscore'], -1.0)
assert np.isclose(df_ex35.loc[3, 'local_zscore'], -1.0)"""))
    cells.append(('markdown', """* **Explanation**: Despite Physical goods having 20x larger dollar values, both categories possess identical standardized internal distributions.
* **Common Mistake**: Using global standard deviation, which obscures internal variation in low-value groups.
* **Professional Insight**: Group z-scores enable unified anomaly thresholds across heterogeneous departments."""))

    # Ex 36
    cells.append(('markdown', """#### Exercise 36: Within-Group Min-Max Normalization
* **Objective**: Scale values to the $[0, 1]$ interval independently within each partition.
* **Problem**: Map customer engagement scores to $[0, 1]$ for each tier.
* **Dataset**:
```python
df_ex36 = pd.DataFrame({
    'tier': ['Bronze', 'Bronze', 'Gold', 'Gold'],
    'score': [10, 50, 500, 1000]
})
```
* **Starter Code**:
```python
# (score - group_min) / (group_max - group_min)
```
* **Hint**: `transform('min')` and `transform('max')`.
* **Expected Output**: Bronze: [0.0, 1.0], Gold: [0.0, 1.0]."""))
    cells.append(('code', r"""# Exercise 36 Solution
df_ex36 = pd.DataFrame({
    'tier': ['Bronze', 'Bronze', 'Gold', 'Gold'],
    'score': [10, 50, 500, 1000]
})

g_min = df_ex36.groupby('tier')['score'].transform('min')
g_max = df_ex36.groupby('tier')['score'].transform('max')

df_ex36['tier_normalized'] = (df_ex36['score'] - g_min) / (g_max - g_min)
print("Ex 36 - Within-Group Min-Max Normalization:")
display(df_ex36)
assert df_ex36.loc[0, 'tier_normalized'] == 0.0
assert df_ex36.loc[1, 'tier_normalized'] == 1.0"""))
    cells.append(('markdown', """* **Explanation**: Local min-max scaling levels the playing field across cohorts with different baseline capabilities.
* **Common Mistake**: Forgetting to handle cases where group min == group max (zero variance division by zero).
* **Professional Insight**: When building multi-tenant SaaS dashboards, users prefer seeing their rank normalized within their industry tier."""))

    # Ex 37
    cells.append(('markdown', """#### Exercise 37: Group Percentile Ranks via Transform
* **Objective**: Assign each observation its percentile standing within its peer cohort.
* **Problem**: Calculate `cohort_percentile` for student exam scores across schools.
* **Dataset**:
```python
df_ex37 = pd.DataFrame({
    'school': ['North', 'North', 'North', 'South', 'South'],
    'gpa': [3.2, 3.8, 4.0, 2.5, 3.5]
})
```
* **Starter Code**:
```python
# df.groupby('school')['gpa'].rank(pct=True)
```
* **Hint**: `.rank(pct=True)` inside a grouped transform.
* **Expected Output**: North percentiles ~ [0.33, 0.67, 1.0], South ~ [0.50, 1.0]."""))
    cells.append(('code', r"""# Exercise 37 Solution
df_ex37 = pd.DataFrame({
    'school': ['North', 'North', 'North', 'South', 'South'],
    'gpa': [3.2, 3.8, 4.0, 2.5, 3.5]
})

df_ex37['cohort_percentile'] = df_ex37.groupby('school')['gpa'].rank(pct=True)
print("Ex 37 - Group Percentile Standings:")
display(df_ex37)
assert df_ex37.loc[2, 'cohort_percentile'] == 1.0
assert df_ex37.loc[4, 'cohort_percentile'] == 1.0"""))
    cells.append(('markdown', """* **Explanation**: Percentile ranking provides an invariant uniform metric in $(0, 1]$ suitable for equity comparisons.
* **Common Mistake**: Calculating global percentiles and penalizing students from competitive schools.
* **Professional Insight**: Percentile ranks are immune to monotonic non-linear distortions in grading scales."""))

    # Ex 38
    cells.append(('markdown', """#### Exercise 38: Group Size Broadcast with `transform('size')`
* **Objective**: Enrich row-level records with the total size of their group partition.
* **Problem**: Add column `market_order_count` to every transaction.
* **Dataset**:
```python
df_ex38 = pd.DataFrame({
    'market': ['US', 'US', 'US', 'UK', 'UK'],
    'order_id': [101, 102, 103, 201, 202]
})
```
* **Starter Code**:
```python
# df.groupby('market')['order_id'].transform('size')
```
* **Hint**: `transform('size')` counts total rows in the group.
* **Expected Output**: US rows = 3, UK rows = 2."""))
    cells.append(('code', r"""# Exercise 38 Solution
df_ex38 = pd.DataFrame({
    'market': ['US', 'US', 'US', 'UK', 'UK'],
    'order_id': [101, 102, 103, 201, 202]
})

df_ex38['market_order_count'] = df_ex38.groupby('market')['order_id'].transform('size')
print("Ex 38 - Broadcast Group Frequency Feature:")
display(df_ex38)
assert (df_ex38.loc[0:2, 'market_order_count'] == 3).all()
assert (df_ex38.loc[3:4, 'market_order_count'] == 2).all()"""))
    cells.append(('markdown', """* **Explanation**: Group size informs downstream estimators of statistical support and confidence.
* **Common Mistake**: Using `transform('count')` and accidentally miscounting if the key column has nulls.
* **Professional Insight**: Frequency encoding (target or group count) is a proven technique in tabular Kaggle competitions."""))

    # Ex 39
    cells.append(('markdown', """#### Exercise 39: Group Cumulative Share Calculation
* **Objective**: Determine each transaction's fractional contribution to its group's total revenue.
* **Problem**: Compute `revenue_share = order_rev / group_total_rev`.
* **Dataset**:
```python
df_ex39 = pd.DataFrame({
    'channel': ['Web', 'Web', 'Retail', 'Retail'],
    'rev': [200, 800, 300, 700]
})
```
* **Starter Code**:
```python
# rev / transform('sum')
```
* **Hint**: Divide `rev` by `df.groupby('channel')['rev'].transform('sum')`.
* **Expected Output**: Web: [0.20, 0.80], Retail: [0.30, 0.70]."""))
    cells.append(('code', r"""# Exercise 39 Solution
df_ex39 = pd.DataFrame({
    'channel': ['Web', 'Web', 'Retail', 'Retail'],
    'rev': [200, 800, 300, 700]
})

ch_totals = df_ex39.groupby('channel')['rev'].transform('sum')
df_ex39['rev_share'] = df_ex39['rev'] / ch_totals

print("Ex 39 - Group Revenue Share:")
display(df_ex39)
assert df_ex39.loc[0, 'rev_share'] == 0.20
assert df_ex39.loc[1, 'rev_share'] == 0.80"""))
    cells.append(('markdown', """* **Explanation**: Computing intra-group share identifies deal concentration and customer dependency risk.
* **Common Mistake**: Dividing by global `rev.sum()`, which answers a different question.
* **Professional Insight**: An account generating > 30% of a channel's revenue represents a material operational concentration risk."""))

    # Ex 40
    cells.append(('markdown', """#### Exercise 40: Dual-Level Nested Transforms
* **Objective**: Compute statistical baselines at both sub-segment and macro-segment levels simultaneously.
* **Problem**: Compute both `city_mean_price` and `country_mean_price` on real estate listings.
* **Dataset**:
```python
df_ex40 = pd.DataFrame({
    'country': ['US', 'US', 'US', 'FR', 'FR'],
    'city': ['Austin', 'Austin', 'Dallas', 'Paris', 'Lyon'],
    'price': [400, 600, 500, 900, 300]
})
```
* **Starter Code**:
```python
# Compute city transform and country transform
```
* **Hint**: Two separate `groupby().transform('mean')` operations.
* **Expected Output**: City means [500, 500, 500, 900, 300], Country means [500, 500, 500, 600, 600]."""))
    cells.append(('code', r"""# Exercise 40 Solution
df_ex40 = pd.DataFrame({
    'country': ['US', 'US', 'US', 'FR', 'FR'],
    'city': ['Austin', 'Austin', 'Dallas', 'Paris', 'Lyon'],
    'price': [400, 600, 500, 900, 300]
})

df_ex40['city_mean_price'] = df_ex40.groupby(['country', 'city'])['price'].transform('mean')
df_ex40['country_mean_price'] = df_ex40.groupby('country')['price'].transform('mean')

print("Ex 40 - Dual-Level Hierarchical Transforms:")
display(df_ex40)
assert df_ex40.loc[0, 'city_mean_price'] == 500.0
assert df_ex40.loc[3, 'country_mean_price'] == 600.0"""))
    cells.append(('markdown', """* **Explanation**: Multi-level baselines capture local geographical nuance alongside national trends.
* **Common Mistake**: Grouping by `city` alone and accidentally merging cities with the same name across countries.
* **Professional Insight**: Nested spatial hierarchical features improve housing price regression models significantly."""))

    # CATEGORY 5: RANKING DYNAMICS (41-48)
    cells.append(('markdown', """### 🏆 Category 5: Ranking Dynamics (Exercises 41–48)"""))

    # Ex 41
    cells.append(('markdown', """#### Exercise 41: Tie-Breaking Ranking Strategies
* **Objective**: Evaluate `min`, `dense`, and `average` ranking methods on tied game scores.
* **Problem**: Rank tied scores in descending order under all three strategies.
* **Dataset**: `scores = pd.Series([100, 90, 90, 80])`
* **Starter Code**:
```python
# scores.rank(ascending=False, method=...)
```
* **Hint**: `dense` leaves no gaps; `min` skips ranks after ties.
* **Expected Output**: Dense ranks: [1, 2, 2, 3], Min ranks: [1, 2, 2, 4], Average ranks: [1, 2.5, 2.5, 4]."""))
    cells.append(('code', r"""# Exercise 41 Solution
scores = pd.Series([100, 90, 90, 80])
rank_comp = pd.DataFrame({
    'score': scores,
    'dense': scores.rank(ascending=False, method='dense'),
    'min': scores.rank(ascending=False, method='min'),
    'average': scores.rank(ascending=False, method='average')
})

print("Ex 41 - Tie-Breaking Ranking Comparison:")
display(rank_comp)
assert rank_comp.loc[3, 'dense'] == 3
assert rank_comp.loc[3, 'min'] == 4
assert rank_comp.loc[1, 'average'] == 2.5"""))
    cells.append(('markdown', """* **Explanation**: `dense` maintains unbroken integer tiers, while `min` accounts for the count of preceding competitors.
* **Common Mistake**: Assuming `rank()` defaults to `min` when it actually defaults to `average`.
* **Professional Insight**: When building customer tier leaderboards, `method='dense'` prevents missing tier numbers."""))

    # Ex 42
    cells.append(('markdown', """#### Exercise 42: Group-Wise Sales Rep Ranking
* **Objective**: Rank sales reps within their assigned regions.
* **Problem**: Assign `rep_regional_rank` in descending order by deals closed.
* **Dataset**:
```python
df_ex42 = pd.DataFrame({
    'region': ['East', 'East', 'West', 'West', 'West'],
    'rep': ['Alice', 'Bob', 'Charlie', 'Dana', 'Evan'],
    'deals': [12, 18, 5, 22, 14]
})
```
* **Starter Code**:
```python
# df.groupby('region')['deals'].rank(...)
```
* **Hint**: `rank(ascending=False, method='dense')`.
* **Expected Output**: East ranks: Alice=2, Bob=1; West ranks: Dana=1, Evan=2, Charlie=3."""))
    cells.append(('code', r"""# Exercise 42 Solution
df_ex42 = pd.DataFrame({
    'region': ['East', 'East', 'West', 'West', 'West'],
    'rep': ['Alice', 'Bob', 'Charlie', 'Dana', 'Evan'],
    'deals': [12, 18, 5, 22, 14]
})

df_ex42['rep_regional_rank'] = df_ex42.groupby('region')['deals'].rank(ascending=False, method='dense').astype(int)
print("Ex 42 - Regional Sales Rep Leaderboard:")
display(df_ex42.sort_values(by=['region', 'rep_regional_rank']))
assert df_ex42.loc[1, 'rep_regional_rank'] == 1
assert df_ex42.loc[3, 'rep_regional_rank'] == 1"""))
    cells.append(('markdown', """* **Explanation**: Grouped ranking partitions competitors by territory, creating fair localized leaderboards.
* **Common Mistake**: Sorting the DataFrame and assigning `cumcount() + 1`, which mishandles ties.
* **Professional Insight**: Sales commission bonus pools often reward the top 10% within each regional operating theater."""))

    # Ex 43
    cells.append(('markdown', """#### Exercise 43: Vectorized Top-2 Products per Category
* **Objective**: Extract the top 2 products by sales for each category without loops.
* **Problem**: Rank products within category and filter for `rank <= 2`.
* **Dataset**:
```python
df_ex43 = pd.DataFrame({
    'cat': ['Tech', 'Tech', 'Tech', 'Home', 'Home', 'Home'],
    'product': ['Laptop', 'Phone', 'Tablet', 'Blender', 'Sofa', 'Lamp'],
    'sales': [1200, 800, 400, 150, 600, 80]
})
```
* **Starter Code**:
```python
# Assign rank and filter <= 2
```
* **Hint**: Combine `.assign(r=...)` and `.query('r <= 2')`.
* **Expected Output**: Exactly 4 rows (Top 2 from Tech: Laptop, Phone; Top 2 from Home: Sofa, Blender)."""))
    cells.append(('code', r"""# Exercise 43 Solution
df_ex43 = pd.DataFrame({
    'cat': ['Tech', 'Tech', 'Tech', 'Home', 'Home', 'Home'],
    'product': ['Laptop', 'Phone', 'Tablet', 'Blender', 'Sofa', 'Lamp'],
    'sales': [1200, 800, 400, 150, 600, 80]
})

top2_products = (
    df_ex43
    .assign(r=df_ex43.groupby('cat')['sales'].rank(ascending=False, method='dense'))
    .query('r <= 2')
    .sort_values(by=['cat', 'r'])
)

print("Ex 43 - Top 2 Products per Category:")
display(top2_products)
assert len(top2_products) == 4
assert set(top2_products['product']) == {'Laptop', 'Phone', 'Sofa', 'Blender'}"""))
    cells.append(('markdown', """* **Explanation**: Vectorized ranking and query execution runs orders of magnitude faster than iterating with Python for loops.
* **Common Mistake**: Iterating over `df['cat'].unique()` with a list comprehension.
* **Professional Insight**: In production catalogs with 50,000 SKUs, vectorized ranking executes in milliseconds."""))

    # Ex 44
    cells.append(('markdown', """#### Exercise 44: Vectorized Bottom-1 Asset Identification
* **Objective**: Identify the lowest performing asset in each division for operational triage.
* **Problem**: Find the asset with rank 1 when ranking ascending by profit margin.
* **Dataset**:
```python
df_ex44 = pd.DataFrame({
    'div': ['D1', 'D1', 'D2', 'D2'],
    'asset': ['A1', 'A2', 'B1', 'B2'],
    'margin': [0.12, 0.04, 0.25, -0.05]
})
```
* **Starter Code**:
```python
# Ascending rank == 1
```
* **Hint**: `rank(ascending=True, method='first')`.
* **Expected Output**: A2 for D1, B2 for D2."""))
    cells.append(('code', r"""# Exercise 44 Solution
df_ex44 = pd.DataFrame({
    'div': ['D1', 'D1', 'D2', 'D2'],
    'asset': ['A1', 'A2', 'B1', 'B2'],
    'margin': [0.12, 0.04, 0.25, -0.05]
})

worst_assets = (
    df_ex44
    .assign(worst_rank=df_ex44.groupby('div')['margin'].rank(ascending=True, method='first'))
    .query('worst_rank == 1')
)

print("Ex 44 - Lowest Margin Assets by Division:")
display(worst_assets)
assert set(worst_assets['asset']) == {'A2', 'B2'}"""))
    cells.append(('markdown', """* **Explanation**: Ascending ranking assigns rank 1 to the worst margin, simplifying triage queries.
* **Common Mistake**: Sorting descending and taking `tail(1)`, which fails when grouping across multiple keys.
* **Professional Insight**: Bottom-N screening automates portfolio divestment workflows."""))

    # Ex 45
    cells.append(('markdown', """#### Exercise 45: Fractional Percentile Standing (`pct=True`)
* **Objective**: Compute continuous percentile rankings for order processing times.
* **Problem**: Calculate `pct_rank` such that the longest time is 1.0.
* **Dataset**: `durations = pd.Series([1.2, 2.5, 3.1, 4.8, 8.5])`
* **Starter Code**:
```python
# durations.rank(pct=True)
```
* **Hint**: `pct=True` divides rank by $N$.
* **Expected Output**: [0.2, 0.4, 0.6, 0.8, 1.0]."""))
    cells.append(('code', r"""# Exercise 45 Solution
durations = pd.Series([1.2, 2.5, 3.1, 4.8, 8.5])
pct_ranks = durations.rank(pct=True)

df_p = pd.DataFrame({'duration': durations, 'percentile_rank': pct_ranks})
print("Ex 45 - Fractional Percentile Standing:")
display(df_p)
assert df_p.loc[4, 'percentile_rank'] == 1.0"""))
    cells.append(('markdown', """* **Explanation**: Fractional percentiles convert continuous variables to a standard uniform distribution on $(0, 1]$.
* **Common Mistake**: Expecting percentiles to range from 0 to 100 instead of 0.0 to 1.0.
* **Professional Insight**: Uniform fractional ranks are resistant to outliers and ideal for non-parametric rank correlation tests."""))

    # Ex 46
    cells.append(('markdown', """#### Exercise 46: Ascending vs. Descending Ticket Resolution Ranking
* **Objective**: Choose correct ranking direction for operational KPIs where lower is better.
* **Problem**: Rank customer service agents where fewest minutes to resolve ticket earns rank #1.
* **Dataset**:
```python
df_ex46 = pd.DataFrame({
    'agent': ['Sam', 'Taylor', 'Jordan'],
    'resolution_mins': [45, 12, 28]
})
```
* **Starter Code**:
```python
# rank(ascending=True)
```
* **Hint**: Lower is better $\\rightarrow$ `ascending=True`.
* **Expected Output**: Taylor=1, Jordan=2, Sam=3."""))
    cells.append(('code', r"""# Exercise 46 Solution
df_ex46 = pd.DataFrame({
    'agent': ['Sam', 'Taylor', 'Jordan'],
    'resolution_mins': [45, 12, 28]
})

df_ex46['rank'] = df_ex46['resolution_mins'].rank(ascending=True, method='dense').astype(int)
print("Ex 46 - Ticket Resolution Speed Leaderboard:")
display(df_ex46.sort_values(by='rank'))
assert df_ex46.loc[1, 'rank'] == 1 # Taylor"""))
    cells.append(('markdown', """* **Explanation**: For latency, defect rates, and golf scores, ascending ranking aligns rank 1 with superior performance.
* **Common Mistake**: Hardcoding `ascending=False` for all operational KPIs.
* **Professional Insight**: Always document whether rank 1 represents minimum or maximum in the metadata."""))

    # Ex 47
    cells.append(('markdown', """#### Exercise 47: Rank-Based Robust Trimming
* **Objective**: Discard top and bottom ranks within each cohort to remove extreme edges.
* **Problem**: Keep only observations whose within-group dense rank is strictly between 1 and max_rank.
* **Dataset**:
```python
df_ex47 = pd.DataFrame({
    'lab': ['L1', 'L1', 'L1', 'L1', 'L2', 'L2', 'L2', 'L2'],
    'reading': [1.0, 5.2, 5.4, 20.0, 0.5, 3.1, 3.3, 15.0]
})
```
* **Starter Code**:
```python
# Filter out rank 1 (min) and rank 4 (max)
```
* **Hint**: Compute ascending rank `r` and group size `n`, keep `1 < r < n`.
* **Expected Output**: Exactly 4 central rows retained (readings: [5.2, 5.4, 3.1, 3.3])."""))
    cells.append(('code', r"""# Exercise 47 Solution
df_ex47 = pd.DataFrame({
    'lab': ['L1', 'L1', 'L1', 'L1', 'L2', 'L2', 'L2', 'L2'],
    'reading': [1.0, 5.2, 5.4, 20.0, 0.5, 3.1, 3.3, 15.0]
})

df_ex47['r'] = df_ex47.groupby('lab')['reading'].rank(ascending=True, method='dense')
df_ex47['n'] = df_ex47.groupby('lab')['reading'].transform('size')

trimmed_df = df_ex47.query('r > 1 and r < n').drop(columns=['r', 'n'])
print("Ex 47 - Rank-Trimmed Laboratory Readings:")
display(trimmed_df)
assert len(trimmed_df) == 4
assert set(trimmed_df['reading']) == {5.2, 5.4, 3.1, 3.3}"""))
    cells.append(('markdown', """* **Explanation**: Rank-based trimming removes the extreme bounds of small samples without computing moments.
* **Common Mistake**: Trimming on fixed absolute thresholds that do not adapt to different laboratories.
* **Professional Insight**: Olympic judging panels discard high and low scores using this exact rank-trimming algorithm."""))

    # Ex 48
    cells.append(('markdown', """#### Exercise 48: Leaderboard Tier Assignment via Rank Cutoffs
* **Objective**: Assign Gold, Silver, and Bronze tiers using dense rank cutoffs.
* **Problem**: Rank #1 is Gold, Rank #2 is Silver, Rank #3 is Bronze, all others are Participant.
* **Dataset**:
```python
df_ex48 = pd.DataFrame({
    'player': ['P1', 'P2', 'P3', 'P4', 'P5'],
    'points': [500, 450, 450, 300, 200]
})
```
* **Starter Code**:
```python
# Assign tier based on dense rank
```
* **Hint**: Use `np.select` on dense ranks.
* **Expected Output**: P1: Gold, P2 & P3: Silver, P4: Bronze, P5: Participant."""))
    cells.append(('code', r"""# Exercise 48 Solution
df_ex48 = pd.DataFrame({
    'player': ['P1', 'P2', 'P3', 'P4', 'P5'],
    'points': [500, 450, 450, 300, 200]
})

df_ex48['r'] = df_ex48['points'].rank(ascending=False, method='dense')

conds = [
    df_ex48['r'] == 1,
    df_ex48['r'] == 2,
    df_ex48['r'] == 3
]
tiers = ['Gold', 'Silver', 'Bronze']
df_ex48['tier'] = np.select(conds, tiers, default='Participant')

print("Ex 48 - Tournament Tier Assignment:")
display(df_ex48[['player', 'points', 'r', 'tier']])
assert df_ex48.loc[1, 'tier'] == 'Silver'
assert df_ex48.loc[2, 'tier'] == 'Silver'
assert df_ex48.loc[3, 'tier'] == 'Bronze'"""))
    cells.append(('markdown', """* **Explanation**: Dense ranking assigns both tied players rank 2, and cleanly preserves the Bronze tier for rank 3.
* **Common Mistake**: Using `min` ranking which would skip rank 3 and award no Bronze medal!
* **Professional Insight**: Leaderboards with tied contestants require dense ranking to ensure all prize tiers are awarded."""))

    # CATEGORY 6: GROUP FILTER (49-53)
    cells.append(('markdown', """### 🧹 Category 6: Group Filtering with `filter()` (Exercises 49–53)"""))

    # Ex 49
    cells.append(('markdown', """#### Exercise 49: Filtering Groups by Minimum Transaction Count
* **Objective**: Remove entire cohorts that lack sufficient statistical sample size.
* **Problem**: Filter DataFrame to retain only regions that have at least 3 recorded transactions.
* **Dataset**:
```python
df_ex49 = pd.DataFrame({
    'region': ['US', 'US', 'US', 'US', 'LATAM', 'LATAM', 'APAC'],
    'sales': [100, 200, 150, 180, 50, 60, 400]
})
```
* **Starter Code**:
```python
# df_ex49.groupby('region').filter(...)
```
* **Hint**: `lambda grp: len(grp) >= 3`.
* **Expected Output**: Only US rows remain (4 rows); LATAM and APAC are dropped."""))
    cells.append(('code', r"""# Exercise 49 Solution
df_ex49 = pd.DataFrame({
    'region': ['US', 'US', 'US', 'US', 'LATAM', 'LATAM', 'APAC'],
    'sales': [100, 200, 150, 180, 50, 60, 400]
})

filtered_ex49 = df_ex49.groupby('region').filter(lambda g: len(g) >= 3)
print("Ex 49 - Filtered by Minimum Transaction Volume (>=3):")
display(filtered_ex49)
assert set(filtered_ex49['region']) == {'US'}
assert len(filtered_ex49) == 4"""))
    cells.append(('markdown', """* **Explanation**: `.filter()` evaluates the entire group as a unit and drops all rows for groups failing the predicate.
* **Common Mistake**: Thinking `.filter()` filters columns. On a GroupBy object, it filters groups of rows!
* **Professional Insight**: Pruning underpowered groups prevents noisy estimates from contaminating machine learning training sets."""))

    # Ex 50
    cells.append(('markdown', """#### Exercise 50: Group Performance Filter (Average Profit > Benchmark)
* **Objective**: Keep only business divisions whose mean profit exceeds $100.
* **Problem**: Apply `.filter()` to drop underperforming divisions.
* **Dataset**:
```python
df_ex50 = pd.DataFrame({
    'div': ['D1', 'D1', 'D2', 'D2'],
    'profit': [120, 140, 80, 90] # D1 mean = 130, D2 mean = 85
})
```
* **Starter Code**:
```python
# df_ex50.groupby('div').filter(lambda g: g['profit'].mean() > 100)
```
* **Hint**: `grp['profit'].mean() > 100`.
* **Expected Output**: Only D1 rows retained (2 rows)."""))
    cells.append(('code', r"""# Exercise 50 Solution
df_ex50 = pd.DataFrame({
    'div': ['D1', 'D1', 'D2', 'D2'],
    'profit': [120, 140, 80, 90]
})

filtered_ex50 = df_ex50.groupby('div').filter(lambda g: g['profit'].mean() > 100)
print("Ex 50 - High-Margin Divisions Only:")
display(filtered_ex50)
assert set(filtered_ex50['div']) == {'D1'}
assert len(filtered_ex50) == 2"""))
    cells.append(('markdown', """* **Explanation**: Filtering on group aggregate statistics retains all individual transactions belonging to qualifying groups.
* **Common Mistake**: Filtering individual rows with `df[df['profit'] > 100]`, which evaluates rows rather than group performance.
* **Professional Insight**: Group filtering allows business analysts to study entire customer accounts that meet an aggregate spend threshold."""))

    # Ex 51
    cells.append(('markdown', """#### Exercise 51: Row Filter vs. Group Filter Comparison
* **Objective**: Demonstrate the mathematical difference between row-level filtering and group filtering.
* **Problem**: Apply both `df[df['score'] > 75]` and `df.groupby('cls').filter(lambda g: g['score'].mean() > 75)` to the same dataset.
* **Dataset**:
```python
df_ex51 = pd.DataFrame({
    'cls': ['A', 'A', 'B', 'B'],
    'score': [90, 60, 80, 80] # Class A mean=75, Class B mean=80
})
```
* **Starter Code**:
```python
# Compare row filter vs group filter
```
* **Hint**: Row filter keeps individual scores > 75; group filter evaluates class mean > 75.
* **Expected Output**: Row filter drops row 1 (score 60); group filter drops all Class A rows (mean is not > 75) and keeps both Class B rows."""))
    cells.append(('code', r"""# Exercise 51 Solution
df_ex51 = pd.DataFrame({
    'cls': ['A', 'A', 'B', 'B'],
    'score': [90, 60, 80, 80]
})

row_res = df_ex51[df_ex51['score'] > 75]
grp_res = df_ex51.groupby('cls').filter(lambda g: g['score'].mean() > 75)

print("Ex 51 - Row-Level Filter Output:")
display(row_res)
print("\nEx 51 - Group-Level Filter Output:")
display(grp_res)

assert len(row_res) == 3
assert len(grp_res) == 2
assert set(grp_res['cls']) == {'B'}"""))
    cells.append(('markdown', """* **Explanation**: Row filtering alters group composition. Group filtering preserves intra-group distributions while dropping unqualified cohorts.
* **Common Mistake**: Confusing cohort selection with observation selection.
* **Professional Insight**: Never compute group statistics on a row-filtered dataset if your goal was to select high-performing cohorts!"""))

    # Ex 52
    cells.append(('markdown', """#### Exercise 52: Filtering Out High-Variance Groups
* **Objective**: Filter out experimental cohorts whose internal variance is unstable ($s > 10$).
* **Problem**: Keep only groups with standard deviation $\\le 10.0$.
* **Dataset**:
```python
df_ex52 = pd.DataFrame({
    'batch': ['B1', 'B1', 'B1', 'B2', 'B2', 'B2'],
    'val': [100, 102, 101, 50, 150, 200]
})
```
* **Starter Code**:
```python
# filter(lambda g: g['val'].std() <= 10)
```
* **Hint**: `grp['val'].std() <= 10`.
* **Expected Output**: Retains Batch B1 (3 rows); B2 is dropped."""))
    cells.append(('code', r"""# Exercise 52 Solution
df_ex52 = pd.DataFrame({
    'batch': ['B1', 'B1', 'B1', 'B2', 'B2', 'B2'],
    'val': [100, 102, 101, 50, 150, 200]
})

stable_batches = df_ex52.groupby('batch').filter(lambda g: g['val'].std() <= 10)
print("Ex 52 - Low-Variance Batches Retained:")
display(stable_batches)
assert set(stable_batches['batch']) == {'B1'}"""))
    cells.append(('markdown', """* **Explanation**: Quality control pipelines prune manufacturing runs where sensor variance indicates process instability.
* **Common Mistake**: Forgetting that groups with $N < 2$ produce `NaN` standard deviation, causing `.filter()` to drop them.
* **Professional Insight**: Adding a check `len(g) >= 2 and g['val'].std() <= threshold` makes group filters robust."""))

    # Ex 53
    cells.append(('markdown', """#### Exercise 53: Multi-Condition Group Filtering
* **Objective**: Apply compound boolean logic (`AND`) inside a group filter predicate.
* **Problem**: Keep regions where transaction count $\\ge 3$ AND total revenue $> \\$500$.
* **Dataset**:
```python
df_ex53 = pd.DataFrame({
    'reg': ['R1', 'R1', 'R1', 'R2', 'R2', 'R3', 'R3', 'R3'],
    'rev': [200, 200, 200, 400, 400, 50, 50, 50]
})
```
* **Starter Code**:
```python
# filter(lambda g: len(g) >= 3 and g['rev'].sum() > 500)
```
* **Hint**: Use Python `and` between the scalar group conditions.
* **Expected Output**: Only R1 retained (3 rows; count=3, total=600). R2 fails count; R3 fails revenue."""))
    cells.append(('code', r"""# Exercise 53 Solution
df_ex53 = pd.DataFrame({
    'reg': ['R1', 'R1', 'R1', 'R2', 'R2', 'R3', 'R3', 'R3'],
    'rev': [200, 200, 200, 400, 400, 50, 50, 50]
})

qualified_regs = df_ex53.groupby('reg').filter(
    lambda g: len(g) >= 3 and g['rev'].sum() > 500
)

print("Ex 53 - Multi-Condition Qualified Regions:")
display(qualified_regs)
assert set(qualified_regs['reg']) == {'R1'}
assert len(qualified_regs) == 3"""))
    cells.append(('markdown', """* **Explanation**: Lambda predicates accept arbitrary compound Python expressions returning a single boolean.
* **Common Mistake**: Using bitwise `&` instead of Python `and` on scalar group summary booleans.
* **Professional Insight**: Complex group gating ensures datasets meet sample size and commercial viability standards simultaneously."""))

    # CATEGORY 7: STATISTICAL FEATURE ENGINEERING (54-60)
    cells.append(('markdown', """### 🛠️ Category 7: Statistical Feature Engineering (Exercises 54–60)"""))

    # Ex 54
    cells.append(('markdown', """#### Exercise 54: Customer Historical Spend Volatility
* **Objective**: Engineer customer-level historical standard deviation and broadcast it to transaction rows.
* **Problem**: Add `cust_spend_volatility` to each transaction. For customers with 1 order, fill with 0.0.
* **Dataset**:
```python
df_ex54 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C1', 'C2'],
    'amount': [100.0, 150.0, 200.0, 500.0]
})
```
* **Starter Code**:
```python
# df.groupby('cust')['amount'].transform('std').fillna(0.0)
```
* **Hint**: Single-order groups produce `NaN` std; chain `.fillna(0.0)`.
* **Expected Output**: C1 volatility = 50.0, C2 volatility = 0.0."""))
    cells.append(('code', r"""# Exercise 54 Solution
df_ex54 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C1', 'C2'],
    'amount': [100.0, 150.0, 200.0, 500.0]
})

df_ex54['cust_spend_volatility'] = (
    df_ex54.groupby('cust')['amount']
           .transform('std')
           .fillna(0.0)
)

print("Ex 54 - Customer Spend Volatility Feature:")
display(df_ex54)
assert df_ex54.loc[0, 'cust_spend_volatility'] == 50.0
assert df_ex54.loc[3, 'cust_spend_volatility'] == 0.0"""))
    cells.append(('markdown', """* **Explanation**: Volatility indicates whether a customer makes steady recurring orders or erratic sporadic purchases.
* **Common Mistake**: Leaving `NaN` in standard deviation features, causing downstream model ingestion failures.
* **Professional Insight**: Spend volatility is a primary risk input in credit limit extension models."""))

    # Ex 55
    cells.append(('markdown', """#### Exercise 55: Relative Customer Ticket Ratio
* **Objective**: Measure how much an individual order deviates as a multiple of the customer's typical order size.
* **Problem**: Compute `ticket_ratio = amount / cust_mean_amount`.
* **Dataset**:
```python
df_ex55 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C2', 'C2'],
    'amount': [50, 150, 1000, 1000] # C1 mean = 100, C2 mean = 1000
})
```
* **Starter Code**:
```python
# amount / transform('mean')
```
* **Hint**: Divide amount by `df.groupby('cust')['amount'].transform('mean')`.
* **Expected Output**: C1: [0.5, 1.5], C2: [1.0, 1.0]."""))
    cells.append(('code', r"""# Exercise 55 Solution
df_ex55 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C2', 'C2'],
    'amount': [50, 150, 1000, 1000]
})

c_means = df_ex55.groupby('cust')['amount'].transform('mean')
df_ex55['ticket_ratio'] = df_ex55['amount'] / c_means

print("Ex 55 - Relative Customer Ticket Ratio:")
display(df_ex55)
assert df_ex55.loc[0, 'ticket_ratio'] == 0.5
assert df_ex55.loc[1, 'ticket_ratio'] == 1.5"""))
    cells.append(('markdown', """* **Explanation**: Ratios > 3.0 indicate sudden account takeovers or uncharacteristic enterprise purchases.
* **Common Mistake**: Relying on absolute dollar amount rather than user-relative ratios for fraud screening.
* **Professional Insight**: Fraud models place heavy weight on sudden spikes relative to user historical means."""))

    # Ex 56
    cells.append(('markdown', """#### Exercise 56: Standardized Distance from Cohort Median (Robust Z-Score)
* **Objective**: Compute a robust anomaly score using Median and IQR instead of Mean and Std.
* **Formula**: $\\text{Robust } z = \\frac{x - \\text{Median}}{\\text{IQR} / 1.349}$
* **Problem**: Compute robust z-scores within category.
* **Dataset**:
```python
df_ex56 = pd.DataFrame({
    'cat': ['A', 'A', 'A', 'A', 'A'],
    'val': [10, 11, 12, 13, 100] # Median=12, Q1=11, Q3=13, IQR=2
})
```
* **Starter Code**:
```python
# (val - median) / (iqr / 1.349)
```
* **Hint**: $1.349$ scales IQR to standard deviation under a Gaussian distribution.
* **Expected Output**: Anomaly value 100 receives robust z-score > 50.0!"""))
    cells.append(('code', r"""# Exercise 56 Solution
df_ex56 = pd.DataFrame({
    'cat': ['A', 'A', 'A', 'A', 'A'],
    'val': [10, 11, 12, 13, 100]
})

def calc_robust_z(s):
    med = s.median()
    iqr = s.quantile(0.75) - s.quantile(0.25)
    scale = iqr / 1.349 if iqr > 1e-6 else 1.0
    return (s - med) / scale

df_ex56['robust_z'] = df_ex56.groupby('cat')['val'].transform(calc_robust_z)
print("Ex 56 - Robust Z-Score Feature:")
display(df_ex56)
assert df_ex56.loc[4, 'robust_z'] > 50.0"""))
    cells.append(('markdown', """* **Explanation**: Standard z-score gets corrupted by 100 pulling the mean to 29. Robust z-score keeps the center at 12.
* **Common Mistake**: Using standard mean/std z-scores in the presence of severe outliers.
* **Professional Insight**: Robust z-scores prevent masking (where one extreme outlier hides other anomalies)."""))

    # Ex 57
    cells.append(('markdown', """#### Exercise 57: Automated Small-Group Reliability Flag
* **Objective**: Create a binary reliability flag indicating whether an observation belongs to a well-sampled cohort ($N \\ge 5$).
* **Problem**: Add `is_statistically_reliable` boolean feature.
* **Dataset**:
```python
df_ex57 = pd.DataFrame({
    'segment': ['S1', 'S1', 'S1', 'S1', 'S1', 'S2', 'S2'],
    'metric': [10, 12, 11, 14, 13, 50, 52]
})
```
* **Starter Code**:
```python
# transform('size') >= 5
```
* **Hint**: `df.groupby('segment')['metric'].transform('size') >= 5`.
* **Expected Output**: S1 rows are True, S2 rows are False."""))
    cells.append(('code', r"""# Exercise 57 Solution
df_ex57 = pd.DataFrame({
    'segment': ['S1', 'S1', 'S1', 'S1', 'S1', 'S2', 'S2'],
    'metric': [10, 12, 11, 14, 13, 50, 52]
})

grp_sizes = df_ex57.groupby('segment')['metric'].transform('size')
df_ex57['is_statistically_reliable'] = grp_sizes >= 5

print("Ex 57 - Small-Group Reliability Flags:")
display(df_ex57)
assert df_ex57.loc[0, 'is_statistically_reliable'] == True
assert df_ex57.loc[5, 'is_statistically_reliable'] == False"""))
    cells.append(('markdown', """* **Explanation**: Downstream tree-based models can use this boolean split to discount predictions from fragile groups.
* **Common Mistake**: Treating statistics from groups with $N=2$ with equal confidence as groups with $N=2000$.
* **Professional Insight**: Modern ML feature stores always append confidence or sample-size features alongside group aggregates."""))

    # Ex 58
    cells.append(('markdown', """#### Exercise 58: Quintile Feature Binning with Categorical Encoding
* **Objective**: Generate ordinal quintile bin features and convert to efficient categorical dtype.
* **Problem**: Bin transaction sizes into 5 equal-frequency buckets with categorical ordering.
* **Dataset**: `amounts = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])`
* **Starter Code**:
```python
# pd.qcut with 5 bins and ordered categories
```
* **Hint**: `pd.qcut(..., q=5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])`.
* **Expected Output**: An ordered Categorical Series."""))
    cells.append(('code', r"""# Exercise 58 Solution
amounts = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
binned_cat = pd.qcut(amounts, q=5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])

df_q = pd.DataFrame({'amount': amounts, 'quintile_bin': binned_cat})
print("Ex 58 - Quintile Categorical Bins:")
display(df_q.head(6))
assert df_q['quintile_bin'].dtype.name == 'category'
assert df_q.loc[0, 'quintile_bin'] == 'Q1'"""))
    cells.append(('markdown', """* **Explanation**: Categorical bins take minimal memory and encode non-linear bucket relationships directly for LightGBM/XGBoost.
* **Common Mistake**: Leaving bin labels as strings, losing their natural ordinal relationship.
* **Professional Insight**: Ordered categorical bins allow tree models to perform optimal monotonic splits."""))

    # Ex 59
    cells.append(('markdown', """#### Exercise 59: Multi-Key Cross-Entity Statistical Feature
* **Objective**: Engineer features across a two-key interaction (Customer $\\times$ Product Category).
* **Problem**: Compute customer's average spend specifically on 'Software' vs 'Hardware'.
* **Dataset**:
```python
df_ex59 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C1', 'C2', 'C2'],
    'cat': ['Soft', 'Soft', 'Hard', 'Soft', 'Hard'],
    'spend': [100, 200, 50, 300, 400]
})
```
* **Starter Code**:
```python
# df.groupby(['cust', 'cat'])['spend'].transform('mean')
```
* **Hint**: Pass a list of keys `['cust', 'cat']` to `groupby()`.
* **Expected Output**: C1-Soft mean = 150, C1-Hard mean = 50."""))
    cells.append(('code', r"""# Exercise 59 Solution
df_ex59 = pd.DataFrame({
    'cust': ['C1', 'C1', 'C1', 'C2', 'C2'],
    'cat': ['Soft', 'Soft', 'Hard', 'Soft', 'Hard'],
    'spend': [100, 200, 50, 300, 400]
})

df_ex59['cust_cat_mean_spend'] = (
    df_ex59.groupby(['cust', 'cat'])['spend']
           .transform('mean')
)

print("Ex 59 - Multi-Key Interaction Statistical Feature:")
display(df_ex59)
assert df_ex59.loc[0, 'cust_cat_mean_spend'] == 150.0
assert df_ex59.loc[2, 'cust_cat_mean_spend'] == 50.0"""))
    cells.append(('markdown', """* **Explanation**: Interaction baselines reveal domain-specific preferences (e.g. customer C1 spends heavily on software but conservatively on hardware).
* **Common Mistake**: Calculating only the single-entity customer mean and missing category affinity.
* **Professional Insight**: Interaction statistical features are among the highest feature-importance drivers in recommendation systems."""))

    # Ex 60
    cells.append(('markdown', """#### Exercise 60: End-to-End Leak-Free Feature Store Pipeline
* **Objective**: Build and validate an end-to-end function that engineers 5 statistical features simultaneously without data leakage.
* **Problem**: For any DataFrame, group key, and target column, return an augmented feature matrix with zero NaNs.
* **Dataset**:
```python
df_ex60 = pd.DataFrame({
    'store': ['S1', 'S1', 'S2', 'S2', 'S2'],
    'sales': [100.0, 150.0, 200.0, 250.0, 300.0]
})
```
* **Starter Code**:
```python
def make_feature_store(df, grp, col): ...
```
* **Hint**: Chain `transform('mean')`, `transform('std')`, `transform('size')`, `rank(pct=True)`.
* **Expected Output**: A clean 5-column feature matrix with 0 nulls."""))
    cells.append(('code', r"""# Exercise 60 Solution
def make_feature_store(df, grp_col, target_col):
    grp = df.groupby(grp_col)[target_col]
    mean_v = grp.transform('mean')
    std_v = grp.transform('std').fillna(0.0)
    size_v = grp.transform('size')
    
    safe_std = np.where(std_v > 1e-6, std_v, 1.0)
    zscore_v = (df[target_col] - mean_v) / safe_std
    pct_v = grp.rank(pct=True)
    
    return pd.DataFrame({
        f'{grp_col}_mean': mean_v,
        f'{grp_col}_std': std_v,
        f'{grp_col}_size': size_v,
        f'{grp_col}_zscore': zscore_v,
        f'{grp_col}_pct_rank': pct_v
    }, index=df.index)

df_ex60 = pd.DataFrame({
    'store': ['S1', 'S1', 'S2', 'S2', 'S2'],
    'sales': [100.0, 150.0, 200.0, 250.0, 300.0]
})

feat_store = make_feature_store(df_ex60, 'store', 'sales')
print("Ex 60 - End-to-End Production Feature Store Output:")
display(feat_store)
assert feat_store.isna().sum().sum() == 0
assert len(feat_store) == len(df_ex60)"""))
    cells.append(('markdown', """* **Explanation**: Encapsulating group-relative transformations into a reusable factory guarantees leak-free feature consistency.
* **Common Mistake**: Calculating statistics on the test set mixed with the train set (temporal or cohort leakage).
* **Professional Insight**: In production machine learning, statistical group features must be calculated strictly on historical reference windows."""))

    return cells
