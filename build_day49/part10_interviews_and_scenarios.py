"""
part10_interviews_and_scenarios.py
Sections 52 & 53:
- Section 52: 30 Advanced Technical Interview Questions with Detailed Answers
- Section 53: 20 Production Scenario & Case-Based Interview Questions with Solutions
"""

def get_cells():
    cells = []

    # Markdown: Section 52 - Advanced Technical Interview Questions Header
    cells.append(('markdown', """---

## 52. 30 Advanced Technical Interview Questions & Answers

These 30 questions represent the core technical knowledge expected of Senior Machine Learning Engineers and Data Scientists during technical interviews at leading technology companies.

---

### **Q1: Why is wrapping preprocessing inside a `Pipeline` mandatory during cross-validation?**
**Answer**:
If preprocessing (such as scaling, imputation, or target encoding) is performed before calling `cross_val_score()`, information from the entire dataset—including future validation folds—is used to compute sample statistics (e.g. mean, standard deviation, median). This is **data leakage**. Wrapping preprocessing inside a `Pipeline` guarantees that for every fold $k$, the preprocessor is fitted strictly on the $K-1$ training folds, and transforms the $k$-th validation fold out-of-sample.

---

### **Q2: What is the mathematical difference between data transformation and feature scaling?**
**Answer**:
- **Feature Scaling** changes the numerical range or unit variance of a distribution without altering its underlying shape or relative probability density. A standard linear affine transformation $z = \\frac{x - \\mu}{\\sigma}$ preserves skewness and kurtosis ($S(z) = S(x)$).
- **Data Transformation** (such as $\\log(1+x)$, Box-Cox, or Yeo-Johnson) is a **non-linear mapping** that changes the relative distances between percentiles, actively altering the shape of the probability density function (reducing skewness, stabilizing heteroscedastic variance, and compressing heavy tails).

---

### **Q3: What is Target Leakage, and how do you diagnose it when a model achieves near-perfect metrics?**
**Answer**:
Target leakage occurs when an input feature includes information that is causally or temporally downstream of the target outcome, or information that would be unavailable at the exact moment a prediction is required in production (e.g., using `post_default_collection_status` to predict `default_risk`).
**Diagnosis**:
1. Check if the model achieves an implausibly high metric (e.g. ROC-AUC $> 0.98$ on noisy human behavioral data).
2. Inspect feature importances; target leakage features typically account for $> 80\\%$ of the model's split gains or coefficients.
3. Review data pipeline lineage with data engineers to determine the exact timestamp each column is populated.

---

### **Q4: How does `ColumnTransformer` handle feature names when mixing multiple transformers?**
**Answer**:
In Scikit-Learn 1.2+, `ColumnTransformer.get_feature_names_out()` concatenates the output feature names from each sub-transformer. Setting `verbose_feature_names_out=False` suppresses the transformer prefix (e.g. `num_skew__annual_income` becomes `annual_income`). If a custom transformer is used, it must implement `get_feature_names_out(input_features=None)` returning an array of string column names.

---

### **Q5: Why should `handle_unknown='ignore'` be configured on `OneHotEncoder` in production?**
**Answer**:
In real-world production serving, incoming customer payloads will inevitably contain categorical levels not observed in historical training data (e.g. a newly launched city). The default `handle_unknown='error'` raises a fatal `ValueError` that crashes the API. Setting `handle_unknown='ignore'` causes the encoder to represent the unseen category as an all-zero vector, allowing the model to make predictions using its remaining features and bias term.

---

### **Q6: What is Temporal Leakage, and why does random train/test splitting cause it?**
**Answer**:
Temporal leakage occurs when models train on data from the future to predict outcomes in the past. In time-ordered domains (e.g. credit, fraud, stock prices), a random shuffle distributes samples from 2024 into the training set and samples from 2022 into the test set. The model memorizes future macroeconomic trends or seasonal patterns, leading to inflated test metrics that collapse in production. The fix is a **temporal cutoff split** (e.g. train on 2021–2023, test on 2024).

---

### **Q7: What is Duplicate Leakage, and how does it happen?**
**Answer**:
When database replays or tracking anomalies produce duplicate rows in raw data, random train/test splitting places one copy in `X_train` and an identical copy in `X_test`. The model memorizes the training instance and achieves high test accuracy simply by retrieving its memorized answer. Deduplication must occur during Data Cleaning **before** splitting.

---

### **Q8: When should you use `RobustScaler` instead of `StandardScaler`?**
**Answer**:
`StandardScaler` uses the empirical mean $\\mu$ and standard deviation $\\sigma$, both of which are sensitive to outliers. A few extreme outliers inflate $\\sigma$, shrinking normal inliers into a narrow band near zero. `RobustScaler` scales features using the **median** and **interquartile range** (IQR = $Q_3 - Q_1$), which are resistant to outliers. It should be used for heavy-tailed features like transaction amounts and account balances.

---

### **Q9: Why does `np.log1p` exist, and when should you use it over `np.log`?**
**Answer**:
The natural logarithm $\\ln(x)$ is undefined at $x=0$ (approaching $-\\infty$) and for negative numbers. Many real-world positive features contain exact zeroes (e.g. zero debt, zero spending). The transformation $\\log(1+x)$ maps $0 \\mapsto 0$ since $\\ln(1) = 0$, is continuous and strictly monotonic for $x \\ge 0$, and handles zero-inflated continuous distributions gracefully.

---

### **Q10: Why must high-cardinality categorical features be grouped before One-Hot Encoding?**
**Answer**:
If a feature like `city` has 5,000 unique levels, naive One-Hot Encoding appends 5,000 sparse binary columns. This causes:
1. **Curse of Dimensionality**: Sample density decreases exponentially in high-dimensional space.
2. **Variance Explosion**: Linear model coefficients for rare categories (1-2 samples) have high variance.
3. **Memory Bloat**: Dense matrix representations consume gigabytes of RAM.
Pooling levels below a threshold (e.g. $< 1\\%$) into an `'Other'` category controls dimensionality while preserving dominant category signals.

---

### **Q11: Why is saving a complete `Pipeline` safer than saving preprocessors and models separately?**
**Answer**:
Persisting preprocessors and estimators as separate pickle files (`scaler.pkl`, `ohe.pkl`, `model.pkl`) creates risk of:
1. Feature ordering divergence between training and inference.
2. Accidental mismatch of preprocessing steps during refactoring.
3. Version drift between serialized objects.
Persisting the unified `Pipeline` via `joblib.dump(pipeline, 'model.joblib')` creates an atomic deployment artifact that guarantees the exact same preprocessing logic executes during training and inference.

---

### **Q12: How do tree-based models and linear models differ in their sensitivity to feature scaling?**
**Answer**:
- **Tree-based models** (Random Forest, XGBoost, LightGBM) make orthogonal splits based on feature ordering (rank-based thresholds). Monotonic scaling preserves order ($x_1 < x_2 \\iff f(x_1) < f(x_2)$), having zero mathematical effect on tree structure or predictions.
- **Linear models** (Logistic Regression, Ridge, Lasso) minimize an objective function that combines loss and parameter regularization ($L_2 = \\lambda \\sum w_j^2$). If features have different scales, the regularization penalty penalizes unscaled features unfairly, distorting model weights.

---

### **Q13: Why is Accuracy misleading on imbalanced datasets, and what metrics should be used instead?**
**Answer**:
If the positive class accounts for only $5\\%$ of samples, a naive classifier that predicts negative for every instance achieves $95\\%$ accuracy while having $0\\%$ recall. Better metrics include:
- **Precision**: Fraction of positive predictions that were correct ($TP / (TP + FP)$).
- **Recall**: Fraction of actual positives identified ($TP / (TP + FN)$).
- **F1-Score**: Harmonic mean of Precision and Recall.
- **ROC-AUC**: Trade-off between True Positive Rate and False Positive Rate across all thresholds.
- **PR-AUC (Average Precision)**: Focuses directly on minority class performance, making it the preferred metric for severe imbalance.

---

### **Q14: What is the difference between `StratifiedKFold` and standard `KFold`?**
**Answer**:
Standard `KFold` assigns samples to folds uniformly at random, which can produce folds with varying class proportions. In imbalanced problems, a validation fold might contain very few or zero positive instances. `StratifiedKFold` forces each fold to preserve the exact population class proportions, reducing cross-validation variance.

---

### **Q15: How does `QuantileTransformer` work, and what are its risks?**
**Answer**:
`QuantileTransformer` maps the empirical cumulative distribution function (ECDF) of a feature to a uniform or standard normal distribution.
**Risks**:
1. It distorts metric distances: linear relationships between variables become non-linear.
2. It cannot extrapolate: out-of-sample values exceeding the training maximum are clipped to the maximum quantile.
3. It can turn ties (repeated values, like zeroes) into arbitrary ranks if noise is added, or create spikes in the output distribution.

---

### **Q16: How do you prevent target leakage when using Target Encoding?**
**Answer**:
1. Never calculate target encoding on the full dataset before splitting.
2. Within cross-validation, compute target encoding using **out-of-fold target encoding** (e.g. using $K$-fold cross-fitting where fold $k$'s categories are encoded using targets from folds $j \\ne k$).
3. Apply m-estimate empirical Bayesian smoothing:
   $$\\hat{S}_i = \\frac{n_i \\cdot \\bar{y}_i + m \\cdot \\bar{y}_{\\text{global}}}{n_i + m}$$
   This shrinks rare categories toward the global target mean.

---

### **Q17: What is the role of `FunctionTransformer(validate=False)`?**
**Answer**:
`FunctionTransformer` wraps arbitrary Python functions into a Scikit-Learn transformer. Setting `validate=True` causes Scikit-Learn to convert the input to a float NumPy array, which drops pandas DataFrame column names and breaks on string/categorical data. Setting `validate=False` allows the function to operate on pandas DataFrames directly.

---

### **Q18: What is an Ingestion Data Quality Gate, and how does it differ from model preprocessing?**
**Answer**:
An **Ingestion Data Quality Gate** verifies data integrity against business and schema contracts (e.g., checking column presence, row count, null percentages, impossible values) before any model ingestion. If critical constraints fail, execution halts (`FAIL`). **Model Preprocessing** runs after the quality gate on validated data, transforming values into numeric matrices for learning algorithms.

---

### **Q19: What is the difference between MCAR, MAR, and MNAR missing data mechanisms?**
**Answer**:
- **MCAR (Missing Completely at Random)**: Missingness is independent of both observed and unobserved data ($P(M|Y_{\\text{obs}}, Y_{\\text{mis}}) = P(M)$). Imputation does not introduce bias.
- **MAR (Missing at Random)**: Missingness depends on observed features but not the missing value itself (e.g., younger individuals are less likely to report income). Imputation using other features is valid.
- **MNAR (Missing Not at Random)**: Missingness depends on the unobserved value itself (e.g., individuals with high debt decline to report debt). Imputation can introduce bias; adding a missing indicator (`MissingIndicator`) preserves this signal.

---

### **Q20: Why should customer IDs never be passed as features to a machine learning model?**
**Answer**:
Identifiers (e.g. `customer_id`, `UUID`) are arbitrary primary keys. If passed to a tree model or neural network, the model can memorize specific ID values and associate them with the target outcome. This produces high training accuracy that fails completely on new customers with unseen IDs.

---

### **Q21: How do you handle multi-collinearity during preprocessing?**
**Answer**:
Multi-collinearity (e.g., `annual_income` and `monthly_income` = `annual_income / 12`) causes unstable coefficients and inflated standard errors in linear models. It can be addressed by:
1. Calculating Variance Inflation Factor (VIF) and dropping redundant features ($VIF > 10$).
2. Using $L_2$ regularization (`Ridge`, `LogisticRegression`), which stabilizes coefficient estimation under collinearity.
3. Combining correlated features into a single composite metric (e.g., ratio or difference).

---

### **Q22: How does `sparse_output=True` in `OneHotEncoder` optimize memory?**
**Answer**:
A dense matrix of shape $(65000, 100)$ of 64-bit floats consumes $65000 \\times 100 \\times 8 \\approx 52$ MB. In a one-hot encoded matrix, each row contains only a few non-zero entries. A Compressed Sparse Row (CSR) matrix stores only the non-zero values and their coordinates, reducing memory consumption by $80\\% - 95\\%$ and speeding up linear model training.

---

### **Q23: What is the trade-off between Box-Cox and Yeo-Johnson transformations?**
**Answer**:
- **Box-Cox**: Strictly requires strictly positive values ($x > 0$). If the data contains zeroes or negative values, an artificial shift parameter $\\lambda_2$ must be added, which can distort the distribution.
- **Yeo-Johnson**: An extension of Box-Cox that natively supports positive, zero, and negative values ($x \\in \\mathbb{R}$) using modified power equations, making it more flexible for general tabular pipelines.

---

### **Q24: What is the risk of selecting features based on correlation with the target on the full dataset?**
**Answer**:
Features may correlate with the target on a particular dataset purely by chance. If feature selection is performed on the full dataset before splitting, the selected features reflect noise specific to the test set, leading to overoptimistic performance estimates that fail to generalize.

---

### **Q25: Why should you use `SimpleImputer(add_indicator=True)`?**
**Answer**:
When data is Missing Not at Random (MNAR), missingness itself carries predictive signal (e.g., loan applicants who omit income may have higher default risk). `add_indicator=True` appends a binary column ($1$ if imputed, $0$ if observed), allowing the model to learn from both the imputed value and the fact that it was missing.

---

### **Q26: What is the purpose of nested cross-validation?**
**Answer**:
When hyperparameters are tuned using cross-validation, the reported best CV score has an optimistic bias because the hyperparameters were selected to maximize that specific score. Nested cross-validation uses an outer CV loop to evaluate generalization and an inner CV loop for hyperparameter tuning, providing an unbiased estimate of the entire tuning process.

---

### **Q27: How does `class_weight='balanced'` work in Scikit-Learn?**
**Answer**:
`class_weight='balanced'` adjusts the loss function weights inversely proportional to class frequencies:
$$w_c = \\frac{N}{K \\cdot N_c}$$
For a binary dataset with 85% class 0 and 15% class 1, misclassifying a minority instance incurs $\\approx 5.67\\times$ higher penalty than misclassifying a majority instance, shifting model focus toward minority class recall without requiring synthetic resampling.

---

### **Q28: Why must custom Scikit-Learn transformers avoid `*args` and `**kwargs` in `__init__`?**
**Answer**:
Scikit-Learn's `BaseEstimator` relies on explicit keyword arguments in `__init__` to inspect, clone, and configure parameters via `get_params()` and `set_params()`. Using `*args` or `**kwargs` breaks parameter cloning in `GridSearchCV` and `cross_val_score`.

---

### **Q29: How do you verify that a deployed pipeline produces identical predictions to the training environment?**
**Answer**:
1. Save a sample validation batch along with the model artifact during training.
2. In the deployment CI/CD pipeline, deserialize the saved pipeline and generate predictions on the validation batch.
3. Assert bit-for-bit parity using `np.testing.assert_allclose(actual, expected, rtol=1e-7)`.
4. Check that library dependencies match the training manifest.

---

### **Q30: What is the primary operational failure mode of `StandardScaler` in production?**
**Answer**:
If production data encounters an unexpected extreme value (e.g. annual income of $100M due to a currency conversion bug), `StandardScaler` produces an extreme z-score (e.g. $z = 1500$). When passed to a linear model, this single feature can dominate the prediction, causing an extreme probability output. Using `RobustScaler` or bounding inputs during quality checks prevents this failure mode.
"""))

    # Markdown: Section 53 - Production Scenario & Case-Based Interview Questions
    cells.append(('markdown', """---

## 53. 20 Production Scenario & Case-Based Interview Questions

These scenario-based questions assess practical debugging, problem-solving, and architectural decision-making in real-world production environments.

---

### **Scenario 1: The 99.8% Test Accuracy Paradox**
**Scenario**: You build a customer churn model on 500,000 records. After building a preprocessing pipeline, your test accuracy is 99.8% and ROC-AUC is 0.999. Your manager wants to deploy immediately. What do you do?
**Response**:
Halt deployment immediately. Real-world customer churn is inherently noisy; 99.8% accuracy almost certainly indicates **data leakage**.
1. **Target Leakage**: Check for features populated during or after cancellation (e.g., `cancellation_fee_charged`, `survey_feedback_score`, `account_closed_flag`).
2. **Duplicate Leakage**: Check if duplicate customer accounts exist across train and test sets.
3. **Primary Key Inclusion**: Confirm that `customer_id` or account numbers were not passed as predictive features.
4. **Temporal Overlap**: If data is time-ordered, verify whether future records leaked into training folds.

---

### **Scenario 2: The Production API Crash on New Cities**
**Scenario**: A fraud detection pipeline works in staging, but crashes with HTTP 500 errors within 10 minutes of going live in production.
**Response**:
The most common cause is `OneHotEncoder` encountering an unseen categorical level and raising `ValueError: Found unknown categories`.
- **Immediate Fix**: Set `handle_unknown='ignore'` on `OneHotEncoder` and pool rare categories using `RareCategoryGrouper(min_frequency=0.01)`.
- **Preventative Action**: Add an API schema validation layer that catches unexpected categories and logs them to monitoring before routing to the model.

---

### **Scenario 3: The Broken API Payload (All Nulls Imputed)**
**Scenario**: An upstream microservice changes its JSON response key from `annual_income` to `yearly_income`. Incoming requests now pass `annual_income = NaN`. The pipeline does not crash, but starts approving high-risk loans. Why?
**Response**:
The pipeline's `SimpleImputer(strategy='median')` silently imputed the training median for every incoming applicant because the column was completely missing. The model evaluated these applicants as average-income earners.
- **Fix**: Implement an **Ingestion Data Quality Gate** that verifies required column names and checks that column missingness does not exceed an acceptable threshold ($< 20\\%$). If a required column is $100\\%$ missing, the request should fail immediately with an alert.

---

### **Scenario 4: High Inference Latency Under Load**
**Scenario**: Your ML pipeline meets its 20ms latency SLA during single-request testing, but latency spikes to 800ms during peak traffic hours.
**Response**:
1. **Dense Matrix Memory Allocation**: If `OneHotEncoder(sparse_output=False)` produces a wide dense matrix for every request, memory allocation and garbage collection create latency spikes under concurrency.
2. **DataFrame Overhead**: Converting individual JSON payloads into pandas DataFrames adds overhead. Use lightweight dictionary access or NumPy arrays for single-record scoring.
3. **Model Compilation**: Compile the Scikit-Learn pipeline to ONNX or TensorRT for low-latency inference.

---

### **Scenario 5: Concept Drift in Credit Scoring Post-Launch**
**Scenario**: Three months after deploying a credit scoring pipeline, default rates among approved applicants double, but offline test metrics were strong.
**Response**:
This indicates **covariate shift** or **concept drift**:
1. Run a Kolmogorov-Smirnov test (`scipy.stats.ks_2samp`) on numerical features to compare current production distributions against training data distributions.
2. Check for population drift in applicant demographics or economic conditions (e.g., interest rate increases).
3. Establish automated retraining pipelines that refresh training data on a rolling temporal schedule.

---

### **Scenario 6: Catastrophic Memory Crash on Sparse Expansion**
**Scenario**: Running `ColumnTransformer` on a 2-million-row dataset causes an out-of-memory (OOM) crash during one-hot encoding.
**Response**:
1. Configure `OneHotEncoder(sparse_output=True)` to produce a SciPy CSR matrix instead of a dense NumPy array.
2. Group rare categories before encoding using `RareCategoryGrouper` to reduce the number of output columns.
3. Use a linear model or algorithm that accepts sparse CSR input directly without requiring dense conversion.

---

### **Scenario 7: Box-Cox Fails on Negative Balances**
**Scenario**: A data scientist adds `PowerTransformer(method='box-cox')` to a pipeline containing financial balances, and the pipeline throws a `ValueError`.
**Response**:
Box-Cox requires strictly positive values ($x > 0$). Financial accounts often have zero balances or negative balances (overdrafts).
- **Fix**: Switch to `PowerTransformer(method='yeo-johnson')`, which supports positive, zero, and negative values natively.

---

### **Scenario 8: Group Entity Contamination in Healthcare**
**Scenario**: A diagnostic model predicts patient disease risk with 94% accuracy in cross-validation, but drops to 61% when evaluated at a partner hospital.
**Response**:
Patients had multiple visit records in the training dataset. Standard $K$-Fold cross-validation placed visits from the same patient across both training and validation folds, allowing the model to memorize patient-specific baselines.
- **Fix**: Use `GroupKFold` or `StratifiedGroupKFold` grouped by `patient_id` so that all records for any given patient remain strictly within the same fold.

---

### **Scenario 9: Upstream Currency Format Drift**
**Scenario**: A third-party data feed changes its income format from numeric (`75000.0`) to formatted string (`"$75,000.00"`). The pipeline crashes with `could not convert string to float`.
**Response**:
This reflects a missing data cleaning layer at the ingestion boundary.
- **Fix**: Implement an ingestion sanitizer using regular expressions to strip currency symbols, commas, and whitespace before passing data to the statistical pipeline.

---

### **Scenario 10: Asymmetric Classification Costs**
**Scenario**: In a fraud detection pipeline with 1% fraud rate, your baseline achieves 99% accuracy but business losses from undetected fraud remain high.
**Response**:
Accuracy is the wrong objective; False Negatives (missed fraud) carry high financial cost, while False Positives (flagging a valid transaction) carry low cost.
1. Switch optimization metric to **Recall** or **F1-Score**.
2. Configure `class_weight='balanced'` in the estimator.
3. Calibrate the decision threshold on validation data to maximize net financial savings:
   $$\\text{Net Savings} = \\text{Fraud Prevented} \\times \\text{Avg Fraud Loss} - \\text{False Alarms} \\times \\text{Review Cost}$$

---

### **Scenario 11: Silent Feature Dropping in Scikit-Learn**
**Scenario**: An engineer adds a new feature `credit_utilization_ratio` to the input DataFrame, but the model's predictions do not change.
**Response**:
`ColumnTransformer` was configured with explicit feature lists and `remainder='drop'`. Because the new feature was not added to any transformer list, it was silently discarded.
- **Fix**: Add the new feature name to the appropriate transformer list in the `ColumnTransformer` configuration.

---

### **Scenario 12: Inconsistent Prediction Outputs Across Operating Systems**
**Scenario**: A model trained on Linux produces slightly different probability predictions when deployed to a Windows production server.
**Response**:
1. Check Scikit-Learn, NumPy, and SciPy patch versions between environments for differences in underlying C/BLAS libraries (OpenBLAS vs MKL).
2. Check for differing default float precision (float32 vs float64) or architecture-specific compiler flags.
3. Containerize the inference service using Docker to guarantee identical runtime environments.

---

### **Scenario 13: Overfitting from High Cardinality Zip Codes**
**Scenario**: A model includes 5-digit zip codes as a categorical feature with One-Hot Encoding. Cross-validation accuracy is high, but test performance on new zip codes is poor.
**Response**:
5-digit zip codes have high cardinality ($> 40,000$ unique codes). Most zip codes have very few samples, allowing the model to overfit on local sample noise.
- **Fix**: Aggregate zip codes to broader geographic regions (e.g. 3-digit prefix, state, or metro area), or use target encoding with smoothing.

---

### **Scenario 14: Data Leakage in Rolling Window Features**
**Scenario**: In a stock price prediction model, you compute a 7-day rolling average of closing prices. Test set predictions achieve near-perfect directional accuracy.
**Response**:
If the rolling window was computed using `df['close'].rolling(7).mean()` centered on the current day (`center=True`), the rolling average includes prices from the next 3 days, leaking future information into the current prediction.
- **Fix**: Use trailing rolling windows only (`center=False`), ensuring feature calculations use strictly past observations.

---

### **Scenario 15: Out-of-Range Predictions After MinMax Scaling**
**Scenario**: A neural network requires input features bounded in $[0, 1]$ via `MinMaxScaler`. In production, predictions degrade because some transformed features are $> 1.0$.
**Response**:
`MinMaxScaler` normalizes data using training minimum and maximum: $x_{\\text{scaled}} = \\frac{x - x_{\\text{min}}}{x_{\\text{max}} - x_{\\text{min}}}$. In production, new observations can exceed the historical maximum, producing values $> 1.0$.
- **Fix**: Configure `MinMaxScaler(clip=True)` to enforce strict $[0, 1]$ bounds on out-of-sample data.

---

### **Scenario 16: Multiprocessing Deadlock During Cross-Validation**
**Scenario**: Setting `n_jobs=-1` on `cross_val_score` causes the Jupyter Notebook kernel to hang indefinitely on a Windows machine.
**Response**:
On Windows, Python's multiprocessing uses `spawn` instead of `fork`. If custom classes (like `RareCategoryGrouper`) are defined in interactive notebook scopes without `if __name__ == '__main__':` guards, worker processes can hang when serializing.
- **Fix**: Move custom transformer definitions into standalone `.py` modules, or set `n_jobs=1` for interactive notebook debugging.

---

### **Scenario 17: Silent Target Contamination During Feature Engineering**
**Scenario**: A data scientist creates a feature `avg_customer_spend_by_segment = df.groupby('segment')['spend'].transform('mean')` before splitting. Does this leak data?
**Response**:
Yes. The group mean incorporates spending values from test set records, shifting the segment averages used during training.
- **Fix**: Compute group statistics strictly on the training partition, and map those precomputed values onto the test set using a lookup table or custom transformer.

---

### **Scenario 18: Unstable Feature Importances in Linear Models**
**Scenario**: Two highly correlated features ($r = 0.98$) are included in an unregularized linear regression model. Their coefficients have huge magnitudes with opposite signs ($+450.2$ and $-448.9$).
**Response**:
This is a classic manifestation of **severe multicollinearity**. The correlation inflates the variance of the coefficient estimates.
- **Fix**: Drop one of the redundant features, use PCA, or apply $L_2$ regularization (`Ridge`), which shrinks correlated coefficients toward each other.

---

### **Scenario 19: Missing Category Levels in Test Set Confusion Matrix**
**Scenario**: In a multi-class problem with classes `[0, 1, 2]`, `confusion_matrix(y_test, y_pred)` returns a $2 \\times 2$ matrix instead of $3 \\times 3$.
**Response**:
The test partition did not contain any instances of class `2` (e.g. due to non-stratified splitting), causing `confusion_matrix` to infer only 2 classes from the data.
- **Fix**: Pass the full label set explicitly: `confusion_matrix(y_test, y_pred, labels=[0, 1, 2])`.

---

### **Scenario 20: Preprocessing Model Degradation Over Time**
**Scenario**: A model's AUC drops from 0.88 to 0.72 over six months in production, but retraining the model on recent data does not restore performance.
**Response**:
The issue may lie in the **preprocessing assumptions**, not just model weights:
1. Category frequencies may have shifted, making historical one-hot encodings obsolete.
2. Missingness patterns may have changed (e.g. a previously reliable feature is now frequently missing).
3. Check whether the preprocessing pipeline itself needs reconfiguration (e.g. updating rare category thresholds, adjusting clipping bounds).
"""))

    return cells
