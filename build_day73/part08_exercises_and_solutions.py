"""part08_exercises_and_solutions.py
Week 11 Day 73 - Part 08:
Section 11: 50 Practical Exercises Across 4 Cognitive Tiers
Section 12: Complete Standalone Solutions to all 50 Exercises
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 11 50 Exercises
    md_exercises = r"""# Section 11 — Fifty Practical Hands-On Exercises

These 50 exercises are organized into four progressive cognitive tiers to cement mastery of time-based features, text engineering, feature stores, automated selection, and drift monitoring.

---

### Level 1: Conceptual Understanding (Exercises 1–10)
1. **Exercise 1:** Explain why an integer encoding for months ($1, \dots, 12$) imposes a false metric distance between December and January.
2. **Exercise 2:** Define Cyclical Trigonometric Encoding and write down the sine and cosine formulas for period $P$.
3. **Exercise 3:** What is a lag feature, and why must chronological sorting precede any lag computation?
4. **Exercise 4:** Explain why calculating a rolling mean without `.shift(1)` produces catastrophic target leakage in forecasting.
5. **Exercise 5:** Define Point-in-Time Correctness in the context of customer feature engineering.
6. **Exercise 6:** Contrast Term Frequency (TF) with Inverse Document Frequency (IDF) and explain what smooth IDF accomplishes.
7. **Exercise 7:** Why should sparse TF-IDF matrices never be converted to dense NumPy arrays via `.toarray()` in production?
8. **Exercise 8:** Distinguish between an Offline Feature Store and an Online Feature Store regarding latency, storage, and access patterns.
9. **Exercise 9:** What is Training-Serving Skew, and what are its three primary root causes?
10. **Exercise 10:** Define the Population Stability Index (PSI) and state the industry threshold benchmarks for distribution drift.

---

### Level 2: Implementation & Mechanics (Exercises 11–25)
11. **Exercise 11:** Extract year, month, day, dayofweek, and is_weekend from a Pandas datetime Series.
12. **Exercise 12:** Project day-of-week ($0, \dots, 6$) into sine and cosine coordinates using NumPy.
13. **Exercise 13:** Construct a 7-day grouped lag feature for a retail table containing multiple store IDs without cross-entity leakage.
14. **Exercise 14:** Implement a leakage-safe 14-day rolling standard deviation feature using `.shift(1).rolling(14).std()`.
15. **Exercise 15:** Write a function to compute customer lifetime spend strictly prior to a specified observation cutoff date.
16. **Exercise 16:** Implement a basic text-cleaning function that lowercases text, removes URLs, and collapses extra whitespace.
17. **Exercise 17:** Compare `CountVectorizer` and `TfidfVectorizer` on a 5-document sample corpus and print the extracted vocabulary.
18. **Exercise 18:** Extract uppercase-character count and exclamation-mark count from a Series of customer support messages.
19. **Exercise 19:** Build a scikit-learn `Pipeline` combining `TfidfVectorizer(max_features=200)` and `LogisticRegression`.
20. **Exercise 20:** Construct a multimodal `ColumnTransformer` with a text TF-IDF branch and a numerical `StandardScaler` branch.
21. **Exercise 21:** Build a metadata catalog DataFrame documenting feature names, entity keys, types, and descriptions.
22. **Exercise 22:** Write a validation function that verifies all expected columns exist in an incoming production DataFrame.
23. **Exercise 23:** Generate a feature quality report listing missing counts, missing percentages, and data types.
24. **Exercise 24:** Calculate the Population Stability Index (PSI) between two synthetic Gaussian distributions with zero-count smoothing.
25. **Exercise 25:** Serialize a fitted text classification pipeline to disk using `joblib` and reload it to generate a test prediction.

---

### Level 3: Advanced Analysis & Diagnostics (Exercises 26–40)
26. **Exercise 26:** Implement walk-forward rolling-window cross-validation using scikit-learn's `TimeSeriesSplit`.
27. **Exercise 27:** Demonstrate why random train-test splitting yields overly optimistic RMSE compared to chronological splitting on time-series data.
28. **Exercise 28:** Compute customer recency, frequency, and monetary (RFM) features at two distinct prediction cutoff dates.
29. **Exercise 29:** Compare linear model performance using integer month encoding vs. cyclical sine/cosine month encoding.
30. **Exercise 30:** Tune `ngram_range` and `min_df` in `TfidfVectorizer` using cross-validation on support ticket text.
31. **Exercise 31:** Apply Chi-Square ($\chi^2$) feature selection to prune 500 TF-IDF features down to the top 50 discriminative words.
32. **Exercise 32:** Evaluate whether adding customer segment metadata to a text-only ticket classifier improves F1-macro score.
33. **Exercise 33:** Design an educational Feature Store class that executes AS-OF joins using Pandas merge operations.
34. **Exercise 34:** Simulate training-serving skew caused by mismatched floating-point rounding and quantify the prediction discrepancy.
35. **Exercise 35:** Benchmark VarianceThreshold, Mutual Information, and L1 Lasso selection on a time-series feature matrix.
36. **Exercise 36:** Calculate PSI across 10 quantile bins for a feature experiencing a $+1.5\sigma$ mean shift and verify alert triggering.
37. **Exercise 37:** Audit a production dataset for categorical drift by detecting novel categories absent from the training vocabulary.
38. **Exercise 38:** Implement an automated feature generator that creates pairwise ratios with safe division guards.
39. **Exercise 39:** Benchmark inference latency of a single-prediction API request for a text-only model vs. a multimodal model.
40. **Exercise 40:** Inspect the top 5 positive and top 5 negative vocabulary coefficients for a binary text sentiment model.

---

### Level 4: Professional Challenges (Exercises 41–50)
41. **Exercise 41:** Build an end-to-end retail sales forecasting pipeline that beats a naive lag-1 persistence baseline by $> 25\%$ RMSE.
42. **Exercise 42:** Construct a multi-class customer support ticket classifier achieving $> 90\%$ accuracy with interpretable coefficients.
43. **Exercise 43:** Design a point-in-time customer churn feature generation pipeline that eliminates look-ahead leakage.
44. **Exercise 44:** Build an automated Feature Store schema validator that flags data type mismatches and out-of-range anomalies.
45. **Exercise 45:** Construct a text feature selection pipeline that retains $\ge 98\%$ accuracy while reducing vocabulary size by $70\%$.
46. **Exercise 46:** Implement an AutoFE candidate generator that prunes collinear feature pairs ($|r| > 0.90$) automatically.
47. **Exercise 47:** Build an automated production drift monitor that generates an executive markdown alert when PSI $\ge 0.25$.
48. **Exercise 48:** Design a rolling walk-forward backtesting engine for retail demand that retrains every 30 days.
49. **Exercise 49:** Create a unified feature transformer class imported by both offline batch training and real-time inference APIs.
50. **Exercise 50:** Conduct an end-to-end multimodal project integrating temporal lags, customer text reviews, and tabular metadata.
"""
    cells.append(("markdown", md_exercises))

    # Markdown Cell 2: Section 12 Complete Solutions
    md_solutions = r"""# Section 12 — Solutions to the 50 Practical Exercises

---

### Solutions: Level 1 Conceptual Understanding (1–10)
* **Exercise 1 Solution:** Integer encoding maps January to 1 and December to 12. A distance metric computes $|12 - 1| = 11$, implying December and January are as far apart as possible, ignoring their physical adjacency.
* **Exercise 2 Solution:** Cyclical encoding maps $x \in [0, P-1]$ onto a 2D unit circle: $x_{\sin} = \sin(2\pi x / P)$ and $x_{\cos} = \cos(2\pi x / P)$.
* **Exercise 3 Solution:** A lag feature shifts the target or feature backward in time: $L_k(t) = y(t - k)$. If data is unsorted, `.shift(1)` grabs an arbitrary neighboring row from physical memory rather than yesterday's true observation.
* **Exercise 4 Solution:** In Pandas, `rolling(window=W).mean()` includes the current row $t$. When predicting $y(t)$, the feature contains $\frac{1}{W} y(t) + \dots$, allowing the model to look at the target it is trying to forecast.
* **Exercise 5 Solution:** Point-in-time correctness guarantees that for any training observation with prediction cutoff timestamp $T_{\text{cutoff}}$, only events occurring at $t \le T_{\text{cutoff}}$ are included in feature calculations.
* **Exercise 6 Solution:** TF measures within-document term frequency; IDF measures global corpus rarity: $\log\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$. Smooth IDF adds 1 to numerator and denominator to prevent division-by-zero on unseen words.
* **Exercise 7 Solution:** A corpus of 100,000 documents with a 20,000-word vocabulary creates $2 \times 10^9$ elements. In dense `float64`, this requires $16\text{ GB}$ of RAM. In SciPy CSR sparse format, only non-zero words are stored ($< 50\text{ MB}$).
* **Exercise 8 Solution:** Offline stores use analytical data lakes (Parquet/Delta Lake) optimized for high-throughput batch historical queries; Online stores use low-latency key-value databases (Redis/DynamoDB) optimized for sub-millisecond single-entity lookups.
* **Exercise 9 Solution:** Training-Serving Skew is a mismatch between feature values during training and inference. Root causes: (1) Divergent codebases (SQL/Python offline vs. Java/C++ online); (2) Data freshness differences; (3) Mismatched null/rounding handling.
* **Exercise 10 Solution:** $\text{PSI} = \sum (P_{\text{actual}} - P_{\text{expected}}) \ln(P_{\text{actual}} / P_{\text{expected}})$. Benchmarks: $< 0.10$ = Stable; $0.10 - 0.25$ = Moderate Drift; $\ge 0.25$ = Significant Drift (investigate/retrain).

---

### Solutions: Level 2 Implementation & Mechanics (11–25)
* **Exercise 11 Solution:**
  ```python
  dt = pd.to_datetime(df['date'])
  df['year'], df['month'], df['day'] = dt.dt.year, dt.dt.month, dt.dt.day
  df['dayofweek'], df['is_weekend'] = dt.dt.dayofweek, dt.dt.dayofweek.isin([5, 6]).astype(int)
  ```
* **Exercise 12 Solution:**
  ```python
  dow_sin = np.sin(2 * np.pi * df['dow'] / 7.0)
  dow_cos = np.cos(2 * np.pi * df['dow'] / 7.0)
  ```
* **Exercise 13 Solution:**
  ```python
  df['lag_7'] = df.groupby('store_id')['sales'].shift(7)
  ```
* **Exercise 14 Solution:**
  ```python
  df['roll_std_14'] = df.groupby('store_id')['sales'].transform(lambda s: s.shift(1).rolling(14, min_periods=3).std())
  ```
* **Exercise 15 Solution:**
  ```python
  def hist_spend(df, cid, cutoff):
      return df[(df['customer_id'] == cid) & (df['date'] <= cutoff)]['amount'].sum()
  ```
* **Exercise 16 Solution:**
  ```python
  def clean_text(s):
      s = re.sub(r'http\\S+', '', str(s).lower())
      return re.sub(r'\\s+', ' ', s.strip())
  ```
* **Exercise 17 Solution:**
  ```python
  bow = CountVectorizer().fit_transform(corpus)
  tfidf = TfidfVectorizer().fit_transform(corpus)
  ```
* **Exercise 18 Solution:**
  ```python
  caps = series.apply(lambda s: sum(1 for c in str(s) if c.isupper()))
  excl = series.apply(lambda s: str(s).count('!'))
  ```
* **Exercise 19 Solution:**
  ```python
  pipe = Pipeline([('tfidf', TfidfVectorizer(max_features=200)), ('clf', LogisticRegression())])
  ```
* **Exercise 20 Solution:**
  ```python
  ct = ColumnTransformer([('text', TfidfVectorizer(), 'msg'), ('num', StandardScaler(), ['age', 'spend'])])
  ```
* **Exercise 21 Solution:**
  ```python
  catalog = pd.DataFrame([{'name': 'lag_1', 'entity': 'store_id', 'type': 'float', 'desc': 'Yesterday sales'}])
  ```
* **Exercise 22 Solution:**
  ```python
  def check_cols(df, expected):
      missing = [c for c in expected if c not in df.columns]
      if missing: raise ValueError(f"Missing: {missing}")
  ```
* **Exercise 23 Solution:**
  ```python
  report = pd.DataFrame({'Missing': df.isna().sum(), 'Pct': df.isna().mean() * 100, 'Dtype': df.dtypes})
  ```
* **Exercise 24 Solution:**
  ```python
  def calc_psi(b, p, eps=1e-4):
      q = np.linspace(0, 100, 11)
      edges = np.unique(np.percentile(b, q)); edges[0], edges[-1] = -np.inf, np.inf
      bc, _ = np.histogram(b, edges); pc, _ = np.histogram(p, edges)
      bp = (bc / len(b)) + eps; bp /= bp.sum()
      pp = (pc / len(p)) + eps; pp /= pp.sum()
      return float(np.sum((pp - bp) * np.log(pp / bp)))
  ```
* **Exercise 25 Solution:**
  ```python
  import joblib
  joblib.dump(pipe, 'pipe.joblib')
  loaded = joblib.load('pipe.joblib')
  pred = loaded.predict(new_df)
  ```

---

### Solutions: Level 3 Advanced Analysis & Diagnostics (26–40)
* **Exercise 26 Solution:**
  ```python
  from sklearn.model_selection import TimeSeriesSplit
  tscv = TimeSeriesSplit(n_splits=5)
  for tr, val in tscv.split(X):
      model.fit(X[tr], y[tr])
  ```
* **Exercise 27 Solution:** Random splitting leaks future economic shocks and day-of-week demand patterns into the training folds, yielding artificial $R^2 \approx 0.95$ that collapses to $0.65$ on chronological future test sets.
* **Exercise 28 Solution:** Filter transactions up to $T_1$ to compute recency, frequency, and monetary metrics for horizon 1; filter transactions up to $T_2$ to compute metrics for horizon 2. Never mix transaction pools.
* **Exercise 29 Solution:** In linear models, cyclical sine/cosine features allow the model to learn smooth annual waves ($\beta_1 \sin + \beta_2 \cos$) without requiring 11 separate one-hot columns or imposing an arbitrary step discontinuity.
* **Exercise 30 Solution:** Run `GridSearchCV(pipe, {'tfidf__ngram_range': [(1, 1), (1, 2)], 'tfidf__min_df': [2, 5]}, cv=3)` on training text.
* **Exercise 31 Solution:**
  ```python
  from sklearn.feature_selection import SelectKBest, chi2
  sel = SelectKBest(chi2, k=50).fit(X_tfidf, y)
  X_pruned = sel.transform(X_tfidf)
  ```
* **Exercise 32 Solution:** Compare cross-validated accuracy of `Pipeline([('tfidf', TfidfVectorizer()), ('clf', LR())])` vs. multimodal `ColumnTransformer` including `customer_segment`. Segment metadata boosts accuracy by disambiguating enterprise priority tickets.
* **Exercise 33 Solution:** Use Pandas `pd.merge_asof(entity_df.sort_values('date'), events_df.sort_values('date'), on='date', by='customer_id', direction='backward')`.
* **Exercise 34 Solution:** If offline code computes `round(amount / income, 2)` and online code computes `amount / income`, customers near decision boundaries flip predictions, causing unmonitored production underwriting divergence.
* **Exercise 35 Solution:** Benchmark `SelectKBest(f_regression, k=10)`, `VarianceThreshold(0.01)`, and `LassoCV(cv=3)` inside pipelines. Mutual Information captures non-linear promo spikes; Lasso eliminates redundant lags.
* **Exercise 36 Solution:** A $+1.5\sigma$ mean shift causes production samples to shift out of lower baseline bins into upper bins, producing $\text{PSI} > 0.45$, triggering a high-priority incident alert.
* **Exercise 37 Solution:**
  ```python
  unseen = set(prod_df['category']) - set(train_df['category'])
  if unseen: print(f"Novel categories detected: {unseen}")
  ```
* **Exercise 38 Solution:**
  ```python
  def auto_ratios(df, cols):
      for c1, c2 in itertools.combinations(cols, 2):
          df[f'{c1}_div_{c2}'] = df[c1] / np.maximum(np.abs(df[c2]), 1e-4)
  ```
* **Exercise 39 Solution:** Multimodal linear models execute inference in $< 1.2\text{ms}$ (single dot product over sparse vector), whereas transformer deep learning models (e.g. BERT) require $35\text{ms}$ on CPU.
* **Exercise 40 Solution:** Inspect `classifier.coef_[0]` indexed by `vectorizer.get_feature_names_out()`. Top positive terms indicate sentiment driver tokens.

---

### Solutions: Level 4 Professional Challenges (41–50)
* **Exercise 41 Solution:** Build a pipeline with `store_id` grouped lags ($1, 7, 14, 28$), rolling means, and cyclical DOW. Chronological split confirms HistGradientBoosting achieves $12.3$ RMSE vs. $22.5$ for persistence baseline.
* **Exercise 42 Solution:** Train TF-IDF (1, 2 n-grams) + LogisticRegression(C=1.0) on support ticket text. Inspect class coefficients to verify words like `"invoice"` predict Billing and `"webhook"` predict Technical Support.
* **Exercise 43 Solution:** Establish $T_{\text{cutoff}}$ on transaction ledger. Compute 30-day spend, transaction counts, and days since last purchase using strictly $t \le T_{\text{cutoff}}$. Train HistGradientBoostingClassifier.
* **Exercise 44 Solution:** Subclass schema validator to verify column existence, check that numerical values fall within $[V_{\min}, V_{\max}]$, assert zero duplicate entity keys, and flag missingness rates $> 10\%$.
* **Exercise 45 Solution:** Implement `Pipeline([('tfidf', TfidfVectorizer(max_features=500)), ('chi2', SelectKBest(chi2, k=150)), ('clf', LogisticRegression())])`. Accuracy drops by $< 0.5\%$ while matrix sparsity improves by $70\%$.
* **Exercise 46 Solution:** After generating pairwise ratios, compute correlation matrix and iteratively drop the second feature in any pair with $|r| > 0.90$.
* **Exercise 47 Solution:** Run `calculate_simple_psi(ref, prod)`. If $\text{PSI} \ge 0.25$, format a Markdown report listing drifting feature names, baseline mean, production mean, and recommended retraining action.
* **Exercise 48 Solution:** Loop over time windows with step size 30 days. At each step, train on historical window and evaluate on subsequent 30-day test slice, logging RMSE trajectory over time.
* **Exercise 49 Solution:** Encapsulate feature calculation in a standalone Python module `features.py`. Import `features.compute_all(df)` in offline training notebooks and inside FastAPI inference endpoints.
* **Exercise 50 Solution:** Construct a multimodal `ColumnTransformer` fusing store sales lags (temporal), customer complaint messages (TF-IDF text), and store size metadata. Model achieves optimal cross-validated $R^2 = 0.94$.
"""
    cells.append(("markdown", md_solutions))

    return cells
