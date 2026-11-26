"""
part08_interview_and_mistakes.py - Week 7 Day 43
Sections 74 & 75: 100 Interview Questions with In-Depth Answers
and 50 Common Statistical and Pandas Aggregation Mistakes.
"""

def get_cells():
    cells = []

    # Section 74 Header
    cells.append(('markdown', """---

## 💼 74. 100 Interview Questions with In-Depth Answers

This section delivers **100 senior-level data science and engineering interview questions** spanning every facet of statistical analysis, aggregation, transformations, ranking, and feature engineering.

Categories:
* **Descriptive Statistics**: Questions 1–15
* **GroupBy & Aggregation**: Questions 16–30
* **`agg()` Mechanics**: Questions 31–40
* **`transform()` Dynamics**: Questions 41–55
* **`filter()` & Group Selection**: Questions 56–65
* **Ranking & Percentiles**: Questions 66–75
* **Quantiles & `qcut`**: Questions 76–85
* **Statistical Feature Engineering**: Questions 86–95
* **Real-World Business Scenarios**: Questions 96–100"""))

    # Q 1-15: Descriptive Statistics
    cells.append(('markdown', """### 📊 Category 1: Descriptive Statistics (Questions 1–15)

1. **Why does `.describe()` default to excluding categorical columns, and what happens when you pass `include='all'`?**
   * *Answer*: Numeric calculations (means, variances, quantiles) require an interval or ratio scale. For categorical columns, these are undefined (`NaN`), and Pandas instead reports `unique`, `top` (empirical mode), and `freq`. Passing `include='all'` produces a mixed DataFrame with extensive `NaN` values, which complicates programmatic parsing.
2. **What is Bessel's correction, and why does Pandas default to `ddof=1` for variance and standard deviation while NumPy defaults to `ddof=0`?**
   * *Answer*: Bessel's correction divides the sum of squared deviations by $N - 1$ instead of $N$. When estimating population variance from a sample, deviations from the sample mean $\\bar{x}$ are systematically smaller than deviations from the true population mean $\\mu$. Dividing by $N - 1$ removes this downward bias. Pandas targets sample statistical inference (`ddof=1`), whereas NumPy targets mathematical array definitions (`ddof=0`).
3. **Under what conditions is the median strictly preferred over the arithmetic mean?**
   * *Answer*: The median is preferred when: (a) the distribution is heavily skewed (e.g., income, house prices, web request latency), (b) data contains unverified extreme outliers, or (c) data is measured on an ordinal scale. The median minimizes the $L_1$ norm (sum of absolute errors) and has a 50% breakdown point.
4. **How do you calculate the breakdown point of an estimator, and why is the mean's breakdown point 0%?**
   * *Answer*: The breakdown point is the smallest fraction of arbitrarily contaminated observations an estimator can tolerate before yielding an arbitrarily large or incorrect result. A single infinite observation ($x_i \\rightarrow \\infty$) pulls the mean to infinity, meaning its breakdown point is $1/N \\rightarrow 0\\%$.
5. **What is the difference between Mean Absolute Deviation (MAD) and Median Absolute Deviation?**
   * *Answer*: Historically, Pandas computed Mean Absolute Deviation: $\\frac{1}{N}\\sum |x_i - \\bar{x}|$. Modern robust statistics prefers Median Absolute Deviation: $\\text{Median}(|X - \\text{Median}(X)|)$. Multiplying Median Absolute Deviation by $1.4826$ yields an asymptotically unbiased estimator of standard deviation for normal distributions with a 50% breakdown point.
6. **When is the Coefficient of Variation (CV) undefined or mathematically meaningless?**
   * *Answer*: CV ($s / |\\bar{x}|$) is undefined when $\\bar{x} = 0$, and mathematically meaningless on interval scales without an absolute zero (e.g., Celsius or Fahrenheit temperature). It is also unstable when the mean is very close to zero, causing asymptotic inflation.
7. **Explain the difference between Fisher's Excess Kurtosis and Pearson's Kurtosis.**
   * *Answer*: Pearson's kurtosis ($a_4 = E[(X-\\mu)^4]/\\sigma^4$) equals $3.0$ for a standard Gaussian distribution. Fisher's Excess Kurtosis subtracts $3.0$ ($K_{\\text{excess}} = a_4 - 3$), centering the normal benchmark at $0.0$. Pandas computes Fisher's excess kurtosis.
8. **Why is it incorrect to interpret kurtosis solely as "peakedness"?**
   * *Answer*: Mathematical proofs (Westfall, 2014) demonstrate that kurtosis measures tail heaviness and outlier propensity, not the shape of the central peak. In fact, dramatic changes in the distribution peak have virtually zero effect on kurtosis compared to movements in the extreme tails ($> 3\\sigma$).
9. **How does positive skewness affect the relative ordering of mean, median, and mode in unimodal continuous distributions?**
   * *Answer*: In a classic unimodal right-skewed distribution, the long right tail pulls the mean furthest right, followed by the median, with the mode at the highest frequency point: $\\text{Mode} < \\text{Median} < \\text{Mean}$.
10. **What is Bowley's Skewness, and why is it considered robust?**
    * *Answer*: Bowley's Skewness is defined as $\\frac{(Q_3 - Q_2) - (Q_2 - Q_1)}{Q_3 - Q_1}$. Because it is computed entirely from quartiles rather than third moments, it has a 25% breakdown point and is immune to extreme outliers in the tails.
11. **Why does statistical range increase monotonically with sample size?**
    * *Answer*: As sample size $N$ increases, the probability of sampling values from the extreme tails of the distribution approaches 1.0. Consequently, $E[X_{\\max} - X_{\\min}]$ expands as a function of $N$, making range invalid for comparing dispersion across different sample sizes.
12. **What does a trimmed mean achieve that neither the arithmetic mean nor the median can achieve alone?**
    * *Answer*: A trimmed mean discards a fixed percentage $\\alpha$ of observations from each tail, removing extreme outliers while retaining statistical efficiency and utilizing all central observations (unlike the median, which ignores all observations except the central one or two).
13. **How does floating-point precision affect variance calculation in single-pass algorithms?**
    * *Answer*: Naive single-pass variance algorithms ($\\sum x^2 - (\\sum x)^2 / N$) suffer from catastrophic cancellation when $\\sum x^2 \\approx (\\sum x)^2 / N$. Pandas and NumPy utilize numerically stable two-pass algorithms or Welford's algorithm to maintain precision.
14. **How do missing values (`NaN`) impact Pandas descriptive methods compared to NumPy?**
    * *Answer*: Pandas methods (`.mean()`, `.std()`, `.median()`) default to `skipna=True`, silently dropping missing values. NumPy functions (`np.mean()`, `np.std()`) default to propagating `NaN`, returning `NaN` if any missing values exist unless `np.nanmean()` is explicitly called.
15. **What is the interquartile range (IQR), and what proportion of a standard normal distribution lies within $1.5 \\times \\text{IQR}$ of the quartiles?**
    * *Answer*: $\\text{IQR} = Q_3 - Q_1$. For a standard normal distribution, $Q_1 \\approx -0.6745\\sigma$ and $Q_3 \\approx +0.6745\\sigma$, so $\\text{IQR} \\approx 1.349\\sigma$. The Tukey fences $Q_{1,3} \\pm 1.5 \\times \\text{IQR}$ correspond to approximately $\\pm 2.698\\sigma$, capturing $99.3\\%$ of a normal distribution (flagging $0.7\\%$ as outliers)."""))

    # Q 16-30: GroupBy & Aggregation
    cells.append(('markdown', """### 👥 Category 2: GroupBy & Aggregation (Questions 16–30)

16. **Explain the Split-Apply-Combine strategy in Pandas.**
    * *Answer*: Split partitions a DataFrame into independent groups based on keys. Apply evaluates a function (aggregation, transformation, or filtering) independently on each partition. Combine merges the individual results back into a consolidated data structure.
17. **What is the difference between `as_index=True` and `as_index=False` in `groupby()`?**
    * *Answer*: When `as_index=True` (default), the grouping columns become the index (or MultiIndex) of the output DataFrame. When `as_index=False`, the grouping columns are preserved as regular DataFrame columns (equivalent to chaining `.reset_index()`), matching SQL `GROUP BY` output.
18. **Why is `df.groupby('dept')['sales'].sum()` much faster than `df.groupby('dept').apply(lambda g: g['sales'].sum())`?**
    * *Answer*: Chaining `['sales'].sum()` invokes Cython-optimized, vectorized C routines specifically implemented for GroupBy operations. Using `.apply()` with a Python lambda forces Python bytecode execution in a loop across every group, creating massive interpreter overhead.
19. **What does the `observed` parameter in `groupby()` do when grouping by Categorical variables?**
    * *Answer*: If a column is a `pd.Categorical`, it may contain levels defined in its categories that do not appear in the current data. `observed=True` groups only by categories that actually appear in the data; `observed=False` includes all possible category combinations, emitting rows with zeros or NaNs for empty groups.
20. **How does `sort=False` in `groupby()` improve execution performance?**
    * *Answer*: By default, `groupby()` sorts group keys alphabetically. Setting `sort=False` avoids the internal sorting pass, grouping elements in first-appearance order, which can significantly accelerate execution on large datasets with many unique keys.
21. **What is the exact mechanical difference between `df.groupby('cat').size()` and `df.groupby('cat')['val'].count()`?**
    * *Answer*: `.size()` returns total row count per group, including rows where values or keys are `NaN`. In contrast, `['val'].count()` counts only non-null values in the specified column.
22. **When should you pass a dictionary to `.agg()` versus keyword arguments?**
    * *Answer*: Passing keyword arguments (Named Aggregation: `agg(col_name=('source', 'func'))`) is preferred when you want clean, flat column names. Dictionary mapping (`agg({'sales': ['sum', 'mean']})`) is concise for prototyping but produces hierarchical MultiIndex columns that require post-processing.
23. **How does Pandas handle grouping when the grouping column contains `NaN` values?**
    * *Answer*: By default (`dropna=True`), Pandas silently discards rows where the grouping key is `NaN`. Setting `dropna=False` in `groupby()` retains `NaN` as a distinct grouping category.
24. **Can you group by a function or a Python dictionary?**
    * *Answer*: Yes. If passed a function, Pandas calls it on each value of the DataFrame index. If passed a dictionary, Pandas maps index values to group names using the dictionary keys.
25. **How does memory layout affect GroupBy performance?**
    * *Answer*: Contiguous, C-ordered arrays execute faster because of CPU cache locality. Grouping on high-cardinality string object columns causes severe memory fragmentation; converting strings to integer categorical codes or dictionary-encoded pyarrow strings drastically accelerates GroupBy operations.
26. **What is the difference between `.agg()` and `.apply()` on a GroupBy object?**
    * *Answer*: `.agg()` must reduce each group column to a single scalar value. `.apply()` is flexible and can return a scalar, a Series (multiple rows per group), or a DataFrame of arbitrary shape.
27. **What is aggregation bias, and how does it manifest in averages of averages?**
    * *Answer*: Aggregation bias occurs when group-level averages are averaged without weighting by group size: $\\frac{1}{K}\\sum \\bar{x}_k \\neq \\frac{\\sum x}{N}$. If group sizes vary, unweighted averages over-represent small groups.
28. **How do you calculate a weighted average within a GroupBy aggregation?**
    * *Answer*: Create a pre-multiplied column (`df['weighted_val'] = df['val'] * df['weight']`), aggregate sums for both `weighted_val` and `weight`, and divide: `sum(weighted_val) / sum(weight)`.
29. **What happens when you group by multiple columns with `as_index=True`?**
    * *Answer*: Pandas constructs a hierarchical `MultiIndex` on the rows, with one level for each grouping column.
30. **How can you compute aggregations across multiple columns without repeating function names?**
    * *Answer*: Use dictionary comprehension: `df.groupby('group').agg({col: ['mean', 'std'] for col in numeric_cols})` or pass a list of functions directly."""))

    # Q 31-40: agg() Mechanics
    cells.append(('markdown', """### 🏷️ Category 3: Named Aggregation & `agg()` (Questions 31–40)

31. **What syntax defines Named Aggregation in Pandas 0.25+?**
    * *Answer*: `df.groupby('key').agg(new_column_name=('source_column', 'aggregation_function'))` or using `pd.NamedAgg(column='source_column', aggfunc='aggregation_function')`.
32. **Can you mix custom Python functions with string aliases in named aggregation?**
    * *Answer*: Yes. For example: `df.groupby('k').agg(avg=('v', 'mean'), p90=('v', lambda s: np.percentile(s, 90)))`.
33. **What is the primary architectural advantage of named aggregation over dictionary aggregation?**
    * *Answer*: Named aggregation guarantees a flat, single-level `Index` on the output columns, preventing MultiIndex tuples that break downstream export to SQL, CSV, or parquet tables.
34. **Why does passing a string like `'mean'` execute faster than passing `np.mean` or `pd.Series.mean` to `agg()`?**
    * *Answer*: String aliases (`'mean'`, `'sum'`, `'std'`) trigger specialized Cython "fast-path" dispatchers inside Pandas that bypass Python function call overhead and evaluate directly on contiguous memory buffers.
35. **How does `.agg()` handle multiple custom functions with the same function name?**
    * *Answer*: In dictionary aggregation, passing multiple anonymous lambdas results in column naming collisions (`<lambda>`, `<lambda>`). Named aggregation resolves this by allowing explicit unique alias keys.
36. **Can you aggregate the same column into multiple metrics using named aggregation?**
    * *Answer*: Yes: `df.groupby('k').agg(min_s=('sales', 'min'), max_s=('sales', 'max'), avg_s=('sales', 'mean'))`.
37. **How do you flatten a MultiIndex column resulting from `agg()`?**
    * *Answer*: Using list comprehension: `df.columns = ['_'.join(col).strip() for col in df.columns.values]` or `[f"{c}_{f}" for c, f in df.columns]`.
38. **What happens if a custom aggregator returns a Series instead of a scalar?**
    * *Answer*: Pandas attempts to unpack the Series into multiple rows or columns, which can trigger an unexpected MultiIndex structure or a shape mismatch exception.
39. **Can named aggregation operate on an un-grouped DataFrame?**
    * *Answer*: Yes. `df.agg(total_sales=('sales', 'sum'), avg_profit=('profit', 'mean'))` evaluates across the entire dataset without grouping.
40. **How do you pass arguments to a custom aggregation function inside `agg()`?**
    * *Answer*: Wrap the function in a closure, use `functools.partial`, or pass a lambda: `agg(custom_metric=('val', lambda s: my_func(s, threshold=10)))`."""))

    # Q 41-55: transform() Dynamics
    cells.append(('markdown', """### ⚡ Category 4: The Transform Engine (Questions 41–55)

41. **What is the core distinction between `agg()` and `transform()`?**
    * *Answer*: `agg()` reduces the number of rows from $N$ to the number of unique groups $K$. `transform()` returns an object with the exact same number of rows ($N$) and identical index alignment as the input DataFrame.
42. **Why does `transform()` eliminate the need for relational joins?**
    * *Answer*: Because `transform()` broadcasts group-level calculations back to every original row, you can assign the result directly as a new column (`df['group_mean'] = df.groupby('g')['v'].transform('mean')`) without calling `pd.merge()`.
43. **What types of functions can be passed to `transform()`?**
    * *Answer*: Two types: (1) Aggregation functions that reduce a group to a scalar (e.g., `'mean'`, `'sum'`), which Pandas automatically broadcasts across all group rows; and (2) Transformation functions that accept a Series and return an equal-length Series (e.g., `lambda s: (s - s.mean()) / s.std()`).
44. **What happens if a function passed to `transform()` returns an object of different length?**
    * *Answer*: Pandas raises a `ValueError: transform function must return a Series or scalar with the same size as the input`.
45. **How does `df.groupby('cat')['val'].transform(lambda s: s.rank())` differ from `df['val'].rank()`?**
    * *Answer*: The transformed rank computes rankings locally within each category, whereas `df['val'].rank()` ranks all observations globally across the entire dataset.
46. **How do you calculate a within-group z-score in a single line using `transform()`?**
    * *Answer*: `df['z'] = df.groupby('grp')['val'].transform(lambda s: (s - s.mean()) / s.std())`.
47. **Why is broadcasting via built-in string `'mean'` faster than using a lambda in `transform()`?**
    * *Answer*: String aliases in `transform()` utilize vectorized Cython broadcasting routines, avoiding Python interpreter loops over individual groups.
48. **How does `transform()` handle missing values in the target column?**
    * *Answer*: Built-in aggregations like `transform('mean')` ignore `NaN` values when computing the group mean, but preserve the `NaN` in its original row position if applying an element-wise transform.
49. **Can `transform()` operate across multiple columns simultaneously?**
    * *Answer*: Yes: `df[['s_mean', 'p_mean']] = df.groupby('cat')[['sales', 'profit']].transform('mean')`.
50. **What is the difference between `transform()` and `expanding()` within groups?**
    * *Answer*: `transform()` applies a single calculation using all group rows. `expanding()` computes cumulative historical metrics row-by-row within each group.
51. **How can you compute group revenue share using `transform()`?**
    * *Answer*: `df['share'] = df['sales'] / df.groupby('category')['sales'].transform('sum')`.
52. **Why does `df.groupby('dept')['salary'].transform('median')` provide a more robust baseline than `'mean'`?**
    * *Answer*: Extreme salaries (e.g., executives) distort the group mean, biasing residual deviations. The median provides an uncorrupted benchmark for typical compensation.
53. **What happens when `transform('std')` is called on a group with only one row?**
    * *Answer*: Sample standard deviation has $N-1 = 0$ degrees of freedom ($0/0$), returning `NaN` for that row.
54. **How do you prevent data leakage when calculating `transform()` features for machine learning?**
    * *Answer*: Group statistics must be computed strictly on the training partition and broadcast/mapped to validation and test partitions. Applying `transform()` across the whole dataset leaks future information.
55. **Can `transform()` be used to impute missing values by group?**
    * *Answer*: Yes: `df['val'] = df['val'].fillna(df.groupby('group')['val'].transform('median'))`."""))

    # Q 56-65: filter() & Group Selection
    cells.append(('markdown', """### 🧹 Category 5: Group Filtering & Predicates (Questions 56–65)

56. **What is the purpose of `groupby().filter()` in Pandas?**
    * *Answer*: `.filter()` evaluates a boolean predicate on each group as a whole. If the predicate returns `True`, all rows of the group are retained; if `False`, all rows are discarded.
57. **How does `df.groupby('g').filter(predicate)` differ from `df.filter()`?**
    * *Answer*: `df.filter()` subsets DataFrame rows or columns by label names (regex, items). On a GroupBy object, `.filter()` evaluates group contents and filters rows based on aggregate group properties.
58. **What must the function passed to `groupby().filter()` return?**
    * *Answer*: It must return a single scalar boolean (`True` or `False`). Returning a boolean Series raises a `TypeError`.
59. **How do you keep only groups with at least 50 transactions?**
    * *Answer*: `df.groupby('cust_id').filter(lambda grp: len(grp) >= 50)`.
60. **Why does `filter()` preserve the original DataFrame index?**
    * *Answer*: `filter()` performs row selection without aggregating or reshaping. The retained rows keep their original indices and schema.
61. **How does `filter()` compare to boolean indexing with `transform()`?**
    * *Answer*: They are logically equivalent: `df.groupby('g').filter(lambda g: g['v'].mean() > 10)` achieves the same result as `df[df.groupby('g')['v'].transform('mean') > 10]`. The `transform()` approach is often faster.
62. **What happens if every group fails the predicate in `filter()`?**
    * *Answer*: Pandas returns an empty DataFrame preserving the original column schema and data types.
63. **Can you filter groups based on conditions across multiple columns?**
    * *Answer*: Yes: `df.groupby('reg').filter(lambda g: (g['sales'].sum() > 10000) and (g['margin'].mean() > 0.15))`.
64. **Why is `len(grp)` preferred over `grp['col'].count()` inside a filter lambda when checking row count?**
    * *Answer*: `len(grp)` measures total row cardinality, whereas `grp['col'].count()` excludes missing values in that specific column.
65. **How does filtering underpowered groups improve statistical modeling?**
    * *Answer*: Small groups have high sampling variance and produce unreliable estimates. Dropping groups below a minimum sample size stabilizes model training."""))

    # Q 66-75: Ranking & Percentiles
    cells.append(('markdown', """### 🏆 Category 6: Ranking & Percentiles (Questions 66–75)

66. **What are the five tie-breaking methods supported by `Series.rank()`?**
    * *Answer*: `'average'` (mean of tied positions), `'min'` (lowest position), `'max'` (highest position), `'first'` (order of appearance), and `'dense'` (like min, but no rank numbers are skipped).
67. **How does SQL `DENSE_RANK()` map to Pandas?**
    * *Answer*: `Series.rank(method='dense')`.
68. **What does `pct=True` do in `Series.rank()`?**
    * *Answer*: It computes the empirical percentile rank by dividing the assigned rank by the total number of non-null observations: $\\text{rank} / N \\in (0, 1]$.
69. **How do you extract the Top 3 items per group in a vectorized manner?**
    * *Answer*: `df[df.groupby('category')['sales'].rank(ascending=False, method='dense') <= 3]`.
70. **Why should you avoid sorting followed by `cumcount()` for Top-N filtering?**
    * *Answer*: `cumcount()` does not handle ties properly, arbitrarily breaking ties based on sort stability. `rank(method='dense')` correctly assigns identical ranks to tied records.
71. **What is the difference between percentile rank (`rank(pct=True)`) and quantiles (`quantile()`)?**
    * *Answer*: `quantile(p)` is the inverse of percentile rank. `quantile(p)` takes a probability $p$ and returns the data value $x$; `rank(pct=True)` takes a data value $x$ and returns its relative cumulative standing $p$.
72. **How does `na_option` affect ranking?**
    * *Answer*: `na_option='keep'` leaves `NaN` values as `NaN`; `'top'` assigns them the highest ranks (1st); `'bottom'` assigns them the lowest ranks ($N\\text{th}$).
73. **When ranking customer support ticket times, should you rank ascending or descending?**
    * *Answer*: Ascending (`ascending=True`), because shorter resolution times represent superior performance and should receive rank #1.
74. **Why do empirical percentile ranks start at $1/N$ rather than $0.0$?**
    * *Answer*: Percentile rank measures the proportion of observations less than or equal to $x_i$: $\\le x_i$. The minimum observation is always $\\le$ itself, yielding $1/N$.
75. **How can you compute a rank-based trimmed mean?**
    * *Answer*: Rank observations within each group, filter to keep rows where $\\text{rank} > k$ and $\\text{rank} \\le N - k$, and compute the mean of the remaining rows."""))

    # Q 76-85: Quantiles & qcut
    cells.append(('markdown', """### 📦 Category 7: Quantiles & `qcut` (Questions 76–85)

76. **What is the fundamental difference between `pd.cut()` and `pd.qcut()`?**
    * *Answer*: `pd.cut()` creates bins with equal *width* (interval length), which leads to unequal observation counts in skewed distributions. `pd.qcut()` creates bins based on sample quantiles, ensuring each bin contains approximately the same number of observations.
77. **Why does `pd.qcut()` raise `ValueError: Bin edges must be unique` on zero-inflated data?**
    * *Answer*: When identical values (e.g. zeros) span across multiple quantile thresholds, the calculated quantile boundaries collide.
78. **How do you resolve the duplicate bin edges error in `pd.qcut()`?**
    * *Answer*: Pass `duplicates='drop'`, which collapses identical bin edges into a single broader bin.
79. **What does the `q` parameter in `pd.qcut()` accept?**
    * *Answer*: An integer representing the number of equal-frequency quantiles (e.g., `q=4` for quartiles, `q=10` for deciles), or an explicit list of quantile bounds (e.g., `[0, 0.25, 0.5, 0.75, 1.0]`).
80. **What is the return type of `pd.qcut()`?**
    * *Answer*: A categorical Series containing intervals (`pd.Interval`) or user-specified string labels with an ordered categorical dtype.
81. **How do you convert quantile bin categories into numerical scores for machine learning?**
    * *Answer*: Use `.cat.codes` on the categorical Series to obtain clean integer representations ($0, 1, \\dots, q-1$).
82. **Explain the difference between deciles, quintiles, and quartiles.**
    * *Answer*: Quartiles divide data into 4 bins ($25\\%$ each); Quintiles divide data into 5 bins ($20\\%$ each); Deciles divide data into 10 bins ($10\\%$ each).
83. **How does `pd.qcut()` handle missing values (`NaN`)?**
    * *Answer*: Missing values are excluded from quantile boundary calculations and are assigned `NaN` in the resulting binned Series.
84. **Can you apply `pd.qcut()` inside a GroupBy transformation?**
    * *Answer*: Yes: `df.groupby('reg')['sales'].transform(lambda s: pd.qcut(s, q=4, labels=False, duplicates='drop'))`.
85. **Why is quantile binning useful for non-linear regression features?**
    * *Answer*: It transforms continuous variables into discrete monotonic step-functions, allowing linear models to capture non-linear threshold effects without complex polynomial terms."""))

    # Q 86-95: Statistical Feature Engineering
    cells.append(('markdown', """### 🛠️ Category 8: Statistical Feature Engineering (Questions 86–95)

86. **What is a group-relative feature, and why does it improve gradient boosted trees?**
    * *Answer*: A group-relative feature compares an observation to its localized cohort baseline (e.g. $x - \\bar{x}_{\\text{group}}$). Tree models require many splits to learn group interactions; providing localized deviations directly makes these relationships immediately accessible in the first tree split.
87. **How do localized group z-scores prevent false positives in fraud detection?**
    * *Answer*: A \\$2,000 transaction might look suspicious on a company-wide scale, but completely normal for an enterprise wholesale customer. Group z-scores flag only transactions that deviate from the entity's historical behavior.
88. **What is target encoding, and how does it relate to `transform('mean')`?**
    * *Answer*: Target encoding replaces categorical levels with the mean of the target variable for that category (`df.groupby('cat')['target'].transform('mean')`).
89. **What is target leakage, and how do you prevent it in grouped statistical feature engineering?**
    * *Answer*: Target leakage occurs when an observation's own target value influences the group statistic used to predict it. It is prevented through out-of-fold target encoding or leave-one-out calculations: $(\\sum y - y_i) / (N - 1)$.
90. **Why should you add a group sample size feature alongside group mean features?**
    * *Answer*: Group means from small cohorts ($N=2$) have high variance, while means from large cohorts ($N=5000$) are reliable. The group size feature allows downstream models to weigh prediction confidence appropriately.
91. **What is the advantage of using `(val - median) / IQR` over standard z-score?**
    * *Answer*: It provides a robust z-score. Outliers cannot inflate the median or IQR, so anomalous observations produce large standardized distances without distorting the scale.
92. **How do you engineer customer spend acceleration?**
    * *Answer*: Compute the ratio of recent short-term rolling spend (e.g. 7-day mean) to long-term baseline spend (e.g. 90-day mean via transform).
93. **Why is within-group min-max normalization useful for neural network embeddings?**
    * *Answer*: It bounds features strictly within $[0, 1]$ relative to localized peer baselines, preventing large-scale departments from dominating smaller ones during gradient updates.
94. **How do you compute the percentage distance from group maximum?**
    * *Answer*: `(df['sales'] - df.groupby('cat')['sales'].transform('max')) / df.groupby('cat')['sales'].transform('max')`.
95. **What is customer order cadence volatility, and how is it engineered?**
    * *Answer*: Calculate the day interval between consecutive purchases using `diff()`, then compute the standard deviation of these intervals per customer using `transform('std')`."""))

    # Q 96-100: Real-World Business Scenarios
    cells.append(('markdown', """### 💼 Category 9: Real-World Business Scenarios (Questions 96–100)

96. **Scenario: A CEO sees that overall company gross margin dropped from 40% to 32%, but every individual regional office improved its margin. How do you explain this?**
    * *Answer*: This is a classic real-world manifestation of Simpson's Paradox. Low-margin product lines or regions expanded their share of total sales volume, dragging down the aggregate weighted average even though every unit improved its individual performance.
97. **Scenario: Two regional directors report identical average order values of \\$500. One claims their business is stable; the other claims it is high-risk. How do you arbitrate?**
    * *Answer*: Inspect dispersion metrics: standard deviation, IQR, and the Coefficient of Variation (CV). The stable region likely has a CV $< 0.15$ with tight quartiles, while the risky region has a CV $> 1.5$ driven by volatile whale deals masking low recurring order volumes.
98. **Scenario: In an e-commerce catalog, some products have 50,000 reviews while others have 2. How do you rank products fairly by rating?**
    * *Answer*: Do not rank by simple mean rating (a product with one 5-star rating ranks #1). Use an empirical Bayes shrinkage estimator or IMDB-style weighted rating formula that shrinks ratings toward the global mean based on review count.
99. **Scenario: A machine learning model predicting churn starts failing after deployment. Group-level aggregations reveal the mean of a key financial feature doubled, but the median stayed constant. What happened?**
    * *Answer*: Extreme outliers or corrupted high-value records entered the production data stream. Because the median remained unchanged, typical customer behavior is stable, but a data pipeline error or currency conversion failure created extreme right-tail records.
100. **Scenario: Marketing asks for customer lifetime value (LTV) deciles, but the bottom 40% of customers have zero repeat purchases. How do you handle binning?**
     * *Answer*: Standard `pd.qcut(q=10)` will crash due to duplicate bin edges. Use `duplicates='drop'`, or manually partition customers into a discrete zero-spend group and apply quantiles strictly to the positive-spend cohort."""))

    # Section 75 Header: 50 Common Mistakes
    cells.append(('markdown', """---

## 🚫 75. 50 Common Statistical and Pandas Aggregation Mistakes

Below is the definitive catalog of **50 common traps, subtle errors, and anti-patterns** in statistical analysis and Pandas feature engineering, accompanied by senior diagnostic guidance.

```text
========================================================================================
                          50 MISTAKES AT A GLANCE
========================================================================================
 1. Relying exclusively on arithmetic mean for skewed distributions.
 2. Ignoring degrees of freedom (`ddof=1` vs `ddof=0`) when scaling data.
 3. Calculating the unweighted average of rates or conversion percentages.
 4. Averaging group medians instead of computing the pooled median.
 5. Confusing `.agg()` (row reduction) with `.transform()` (row preservation).
 6. Using `.apply()` for simple operations where `.transform()` is vectorized.
 7. Misinterpreting `Series.rank()` default tie-breaker (`average` vs `dense`).
 8. Calling `.filter()` expecting column filtering rather than group row pruning.
 9. Letting `pd.qcut()` crash on zero-inflated data by omitting `duplicates='drop'`.
10. Dividing by zero in Coefficient of Variation when mean is near zero.
11. Confusing sample size (`.size()`) with non-null count (`.count()`).
12. Automatically deleting all Tukey outliers without operational investigation.
13. Creating `SettingWithCopyWarning` during statistical feature assignment.
14. Letting `NaN` propagate in standard deviation features for single-row groups.
15. Calculating global z-scores when looking for localized cohort anomalies.
16. Forgetting that Pandas methods default to `skipna=True` while NumPy defaults to `False`.
17. Interpreting kurtosis as peakedness instead of tail heaviness.
18. Hardcoding rank order (`ascending=False`) on latency or error rate KPIs.
19. Assuming empirical percentile ranks span $[0.0, 1.0]$ instead of $(0, 1.0]$.
20. Sorting a DataFrame manually to compute Top-N instead of using `rank(method='dense')`.
21. Mutating DataFrame state inside a custom GroupBy function.
22. Passing a non-scalar return function to `groupby().filter()`.
23. Inadvertently creating MultiIndex columns with dictionary aggregation.
24. Overwriting grouping keys during in-place method chaining.
25. Comparing standard deviations across different units or currencies without CV.
26. Applying Box-Cox transformations to non-positive revenue or profit values.
27. Relying on Pearson correlation for monotonic non-linear relationships.
28. Computing group min-max scaling without guarding against zero variance.
29. Ignoring sample size imbalances when comparing regional conversion rates.
30. Calculating Bowley's skewness with a `+` instead of a `-` in the denominator.
31. Grouping by high-cardinality float columns without rounding or binning.
32. Aggregating across customer cohorts without accounting for tenure length.
33. Using `pd.cut()` when balanced group sample sizes are required for modeling.
34. Calculating interquartile range across empty or single-observation groups.
35. Omitting `observed=True` on categorical GroupBy in modern Pandas.
36. Allowing data leakage by computing group features across train and test sets combined.
37. Assuming a normal distribution when building $3\\sigma$ anomaly thresholds on lognormal data.
38. Averaging customer lifetime values across different acquisition vintage lengths.
39. Misunderstanding Simpson's Paradox and making strategic decisions on pooled data.
40. Using range as a measure of dispersion across uneven sample sizes.
41. Calculating ratios inside `.agg()` instead of aggregating components and dividing.
42. Forgetting to handle negative Tukey lower fences on non-negative variables.
43. Using `cumcount()` for ranking and breaking ties non-deterministically.
44. Confusing excess kurtosis ($K - 3$) with Pearson kurtosis ($K$).
45. Relying on `.describe()` as complete EDA without checking multimodality.
46. Dividing by group mean when the mean can take negative values.
47. Dropping groups with missing values by failing to specify `dropna=False` in `groupby()`.
48. Failing to vectorize custom aggregators with NumPy functions.
49. Using integer percentile indices (`quantile(50)`) instead of fractional floats (`0.50`).
50. Misinterpreting statistical outliers as data entry errors instead of VIP customers.
========================================================================================
```"""))

    return cells
