"""
part11_case_studies_and_interview_prep.py - Part 11: 5 Real-World Case Studies & 40 Advanced Interview Questions
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 59: 5 Real-World Case Studies
    cells.append(('markdown', """## Part 11: 5 Real-World Case Studies & 40 Advanced Interview Questions

---

### 36. 5 Deep Real-World Case Studies

Each case study follows our rigorous enterprise framework:
$$\\text{Business Problem} \\longrightarrow \\text{Temporal Data} \\longrightarrow \\text{Feature Engineering} \\longrightarrow \\text{Leakage Risks} \\longrightarrow \\text{Validation Strategy} \\longrightarrow \\text{Model} \\longrightarrow \\text{Evaluation} \\longrightarrow \\text{Business Interpretation}$$

---

#### Case Study 1 — E-Commerce: Next-Purchase Propensity
- **Business Problem**: A major multi-category e-commerce platform wants to trigger personalized retention discounts to active shoppers who are likely to purchase within the next 14 days.
- **Temporal Data**: 15 million web click events, checkout timestamps, customer registration dates, and seasonal campaign calendars.
- **Feature Engineering**:
  - Point-in-time recency ($t - t_{\\text{last\\_order}}$).
  - Multi-horizon rolling spend (7D, 30D, 90D) with `.shift(1)`.
  - Velocity ratio: $\\frac{\\text{Spend}_{7\\text{D}}}{\\frac{7}{30} \\text{Spend}_{30\\text{D}} + 1}$.
  - Day-of-week and month-of-year cyclical sine/cosine coordinates.
- **Leakage Risks**:
  - Incorporating orders placed after the campaign send timestamp.
  - Computing user lifetime value using future orders.
- **Validation Strategy**: Chronological split. Train on Q1–Q3; evaluate on Q4 out-of-time holiday cohort.
- **Model**: Gradient Boosted Trees (LightGBM) with binary log-loss.
- **Evaluation**: Precision@Top-10% and Area Under the Precision-Recall Curve (PR-AUC).
- **Business Interpretation**: Customers with high 7-day velocity and an inactivity anomaly ratio below 1.2 exhibit a 4.5x higher purchase conversion rate; coupon discounts should be targeted at those whose velocity is decelerating ($0.4 \\le \\text{velocity} \\le 0.8$).

---

#### Case Study 2 — Financial Credit Risk: Loan Default Hazard Modeling
- **Business Problem**: A digital fintech lender needs to predict 90-day delinquency risk for revolving credit lines.
- **Temporal Data**: Monthly statements, payment timestamps, minimum payment due dates, and bank clearing confirmations over 4 years.
- **Feature Engineering**:
  - Days past due recency: $\\max(0, t_{\\text{payment}} - t_{\\text{due}})$.
  - Rolling 6-month delinquency frequency count.
  - Expanding maximum delinquency days since account opening.
  - Ratio of payment amount to balance statement: $\\frac{\\text{Payment}_{t}}{\\text{StatementBalance}_{t-1}}$.
- **Leakage Risks**:
  - Incorporating debt collections status or restructured loan flags assigned post-default.
  - Using future credit bureau updates retroactively populated in the database.
- **Validation Strategy**: Expanding window walk-forward validation with 6-month prediction horizons and 3-month blackout buffer to avoid label overlap.
- **Model**: Calibrated Logistic Regression with Weight of Evidence (WOE) encoding and monotonicity constraints.
- **Evaluation**: Brier Score, Gini coefficient ($2 \\cdot \\text{AUC} - 1$), and Kolmogorov-Smirnov (KS) statistic.
- **Business Interpretation**: The single highest risk signal is not income, but the rolling trend ratio of partial payments: customers who transition from paying full balance to paying minimum balance over 2 consecutive months have an 8-fold increase in 90-day default hazard.

---

#### Case Study 3 — Subscription SaaS: Enterprise Churn Early Warning System
- **Business Problem**: A B2B SaaS platform must identify enterprise accounts exhibiting disengagement 90 days before annual renewal.
- **Temporal Data**: Daily active user (DAU) seat logins, API request volumes, customer support ticket timestamps, and contract start/end dates.
- **Feature Engineering**:
  - Inactivity Anomaly Ratio: $\\frac{\\text{DaysSinceLastAdminLogin}}{\\text{AccountHistoricalMeanLoginGap} + 1}$.
  - Rolling 30D / 90D API call consumption ratio (consumption momentum).
  - Latency between ticket filing and issue resolution in business days.
  - Days remaining until contract renewal: $t_{\\text{renewal}} - t_{\\text{evaluation}}$.
- **Leakage Risks**:
  - Customer success cancellation notes entered weeks prior to effective churn date.
  - Using final contract term value.
- **Validation Strategy**: Cohort-based chronological validation split by contract renewal quarter.
- **Model**: Random Forest Classifier with cost-sensitive misclassification penalties.
- **Evaluation**: Recall at $80\\%$ Precision threshold to ensure Customer Success teams only intervene on genuine flight risks.
- **Business Interpretation**: Enterprise accounts whose weekly API velocity drops below $0.6$ while days-to-renewal is between 60 and 90 represent the primary churn segment, allowing customer success to intervene 60 days before contract lapse.

---

#### Case Study 4 — Cybersecurity & Payments: High-Frequency Fraud Detection
- **Business Problem**: A card payment network must score authorization requests in under 50 milliseconds to block card-testing attacks and account takeovers.
- **Temporal Data**: Millisecond authorization logs, terminal IDs, geolocation coordinates, and cardholder account creation timestamps.
- **Feature Engineering**:
  - Short-horizon velocity: Transaction count in the last 10 minutes (`rolling('10min')`).
  - Inter-transaction latency in seconds: $t_i - t_{i-1}$.
  - Geovelocity: Physical distance between successive transaction locations divided by elapsed time (flagging physically impossible travel $>800$ km/h).
  - Intraday hour cyclical encoding and binary night indicator (01:00 to 04:00 local time).
- **Leakage Risks**:
  - Chargeback labels (which take 30–60 days to report) mistakenly joined into real-time feature streams.
  - Clock desynchronization across distributed point-of-sale terminals.
- **Validation Strategy**: Chronological split by hour; test on the subsequent 48 hours.
- **Model**: Extremely randomized trees / shallow decision forests optimized for microsecond C++ inference.
- **Evaluation**: False Positive Rate (FPR) constrained strictly to $< 0.01\\%$ with maximum Detection Rate.
- **Business Interpretation**: Rapid bursts of $>3$ micro-transactions under \\$2.00 within 60 seconds followed by an order exceeding \\$500 captures card-testing bots with $99.2\\%$ precision.

---

#### Case Study 5 — Retail & Supply Chain: Store-Level Demand Forecasting
- **Business Problem**: A nationwide grocery chain needs daily item-level demand forecasts across 500 stores to optimize replenishment and minimize perishables waste.
- **Temporal Data**: Daily SKU sales, stockout indicators, promo circular dates, local school calendar schedules, and weather history.
- **Feature Engineering**:
  - Multi-scale sales lags: $\\text{Lag}_1$, $\\text{Lag}_7$ (same day last week), $\\text{Lag}_{14}$, $\\text{Lag}_{28}$.
  - Rolling statistics: 7D, 14D, and 28D rolling means and rolling standard deviations.
  - Calendar components: Day of week, month progress, is_payday (1st and 15th), days until next public holiday.
  - Promotional event window flags: `is_promo_active`, `days_since_promo_start`, `days_until_promo_end`.
- **Leakage Risks**:
  - Centered rolling windows including future sales.
  - Using actual same-day stockout indicators that are only logged at store closing.
- **Validation Strategy**: Multi-step rolling origin cross-validation (forecasting a 14-day horizon repeatedly across a 12-month period).
- **Model**: Temporal Fusion Transformer (TFT) or LightGBM with Tweedie / Poisson deviance loss.
- **Evaluation**: Weighted Mean Absolute Percentage Error (wMAPE) and Root Mean Squared Logarithmic Error (RMSLE).
- **Business Interpretation**: The 7-day lag combined with the payday indicator explains $68\\%$ of variance in staple categories (milk, eggs), whereas promotional event window indicators dominate discretionary and confectionery sales.
"""))

    # Section 60: 40 Advanced Interview Questions
    cells.append(('markdown', """### 37. 40 Advanced Interview Questions & Complete Answers

---

#### Module 1: Foundational Temporal Concepts (Q1–Q10)

##### Q1: What is the fundamental difference between cross-sectional and temporal feature engineering?
**Answer**: In cross-sectional data, observations are assumed independent and identically distributed (i.i.d.), allowing arbitrary shuffling. In temporal feature engineering, data has an immutable arrow of time: observations are autocorrelated, order is strictly causal, and features at time $t$ may only consume information from the past ($\\mathcal{D}_{\\le t}$).

##### Q2: Why is `train_test_split(shuffle=True)` considered an immediate red flag in temporal machine learning?
**Answer**: Shuffling leaks future knowledge into the training partition. The model memorizes patterns, regimes, and macro-trends from future dates, yielding artificially optimistic validation metrics that collapse when deployed live.

##### Q3: Define Recency formally. Why is it often the most predictive customer feature?
**Answer**: Formally, $\\text{Recency}(t) = t - \\max\\{t_i : t_i < t\\}$. It captures physical latency since the entity's prior action. Human memory, habit formation, and engagement decay exponentially over time; thus, recency directly models customer retention probability.

##### Q4: What is a lag feature, and how does it differ from a lead feature?
**Answer**: A lag feature extracts the value of a covariate from $k$ steps in the past ($x_{t-k}$), which is strictly causal and permissible. A lead feature extracts a value from $k$ steps in the future ($x_{t+k}$), which represents future information and is strictly forbidden as a real-time predictor.

##### Q5: Explain the difference between an observation-based rolling window and a time-based rolling window.
**Answer**: An observation window (e.g. `rolling(5)`) averages the last 5 transactions regardless of when they occurred. A time-based window (e.g. `rolling('30D')`) averages all transactions occurring within the preceding 30 physical calendar days. Irregular event burstiness causes observation windows to confound time with frequency.

##### Q6: Why is `.shift(1)` required before computing rolling windows on event data?
**Answer**: When predicting an outcome associated with transaction $t$, including $x_t$ inside the rolling window leaks the current transaction's characteristics into the historical baseline. Shifting by 1 guarantees that the rolling window only measures behavior strictly preceding the current event.

##### Q7: What is an expanding window feature, and how does it differ from a rolling window?
**Answer**: An expanding window has a fixed historical origin ($t_0$) and a moving boundary ($t$), accumulating all historical data up to $t$. A rolling window has a moving origin ($t - W$) and moving boundary ($t$), maintaining a fixed historical lookback width $W$.

##### Q8: Why does ordinal encoding of calendar months ($1$ to $12$) distort distance-based algorithms?
**Answer**: Ordinal distance between December ($12$) and January ($1$) is $|12 - 1| = 11$, whereas in circular reality they are adjacent (distance = 1). Algorithms like Linear Regression, SVM, KNN, and Neural Networks treat December and January as polar opposites.

##### Q9: How does cyclical encoding mathematically solve the calendar boundary problem?
**Answer**: By projecting the scalar month $m$ onto 2D polar coordinates using $x_{\\sin} = \\sin(2\\pi m / 12)$ and $x_{\\cos} = \\cos(2\\pi m / 12)$. On the unit circle, the Euclidean distance between $(x_{\\sin, 12}, x_{\\cos, 12})$ and $(x_{\\sin, 1}, x_{\\cos, 1})$ is identical to the distance between any other adjacent pair of months.

##### Q10: Why must you sort by `['entity_id', 'timestamp']` before invoking `.groupby().shift()`?
**Answer**: Pandas `.shift()` operates on row index positions. If the DataFrame is not sorted chronologically by entity, `.shift(1)` will pull an arbitrary row that happened in the future or belongs to a different temporal regime, corrupting the feature matrix.

---

#### Module 2: Advanced Mechanics & Mathematics (Q11–Q20)

##### Q11: How do you handle customer tenure without inducing temporal leakage?
**Answer**: Tenure must be computed dynamically relative to the event timestamp: $\\text{Tenure}(t_i) = t_i - t_{\\text{registration}}$. Computing tenure relative to `today()` or dataset maximum assigns future lifespan to early transactions.

##### Q12: What is the Inactivity Anomaly Ratio, and why is it superior to raw recency?
**Answer**: $\\text{InactivityRatio} = \\frac{\\text{Recency}}{\\text{HistoricalMeanGap} + \\epsilon}$. It contextualizes recency against the entity's idiosyncratic baseline cadence. A 20-day gap for a daily buyer is alarming (ratio = 20), whereas a 20-day gap for a quarterly buyer is normal (ratio = 0.22).

##### Q13: What is the danger of executing `df.groupby('cust')['amount'].transform('sum')`?
**Answer**: `transform('sum')` performs a full-history aggregation, summing all past AND future orders across the dataset and broadcasting that total to every row. This injects future lifetime spending into day-1 events. The correct point-in-time alternative is `cumsum()`.

##### Q14: How do you prevent division by zero when engineering trend and velocity ratios?
**Answer**: Use safe numerical regularization: $\\text{Ratio} = \\frac{\\text{Numerator}}{\\text{Denominator} + \\epsilon}$, where $\\epsilon$ is a small positive constant ($10^{-5}$ or $1.0$ depending on metric scale).

##### Q15: In a transactional dataset, what is the physical meaning of negative durations ($t_{\\text{end}} < t_{\\text{start}}$)?
**Answer**: It indicates causality violations, asynchronous database race conditions, clock skew across distributed servers, or corrupted manual logging (e.g., delivery recorded before order placement).

##### Q16: What is the difference between calendar days and business days, and where does it matter?
**Answer**: Calendar days count every physical 24-hour cycle (including weekends/holidays). Business days exclude weekends and statutory holidays. In B2B SaaS, banking wire transfers, and fulfillment SLAs, business days accurately capture operational working cycles.

##### Q17: How does `TimeSeriesSplit` differ from standard `KFold` cross-validation?
**Answer**: `KFold` creates $K$ random partitions without respect to time. `TimeSeriesSplit` enforces an expanding window where Fold $k$ trains strictly on records $0 \\dots t_k$ and validates on $t_k \\dots t_{k+1}$, guaranteeing that test data is strictly chronologically subsequent to training data.

##### Q18: What is walk-forward validation with a sliding window?
**Answer**: A temporal validation strategy where the training window duration is fixed (e.g., exactly 12 months) and rolls forward along with the validation window, preventing the model from training on stale, non-stationary regimes from years past.

##### Q19: Why does zero transaction activity on a given day NOT represent missing data?
**Answer**: An inactive day is a legitimate physical event representing zero transactions. Treating it as missing and forward-filling with `ffill()` invents non-existent revenue. It must be filled with `0.0` for volume and amount.

##### Q20: What is the Coefficient of Variation ($CV$), and what behavioral signal does it capture?
**Answer**: $CV = \\frac{\\sigma}{\\mu}$. It is a scale-invariant measure of volatility. A customer with high $CV$ has erratic, bursty order sizes, whereas low $CV$ indicates highly predictable, routine subscription-like purchasing.

---

#### Module 3: System Design & Practical Architecture (Q21–Q30)

##### Q21: What is the RFM framework, and how do you implement it in a leakage-free manner?
**Answer**: Recency, Frequency, and Monetary scoring. To make it leakage-free, choose a fixed historical reference date $T_{\\text{ref}}$, filter strictly to events $\\le T_{\\text{ref}}$, compute $R$, $F$, and $M$ within that historical window, and predict outcomes in $(T_{\\text{ref}}, T_{\\text{ref}} + \\Delta t]$.

##### Q22: Why should timestamps be stored in UTC but converted to local time for feature engineering?
**Answer**: UTC provides an unambiguous, monotonically increasing physical reference frame essential for database joins and event sequencing. However, human habits (sleeping, working, dining) align with local sun time (wall-clock time); local conversion is required to extract meaningful hour-of-day features.

##### Q23: How do you handle daylight saving time (DST) transitions in hourly features?
**Answer**: Store timestamps as UTC-aware datetime objects. When converting to local time, handle ambiguous times (the repeated autumn hour) and non-existent times (the skipped spring hour) using Pandas `ambiguous='infer'` or `'NaT'`.

##### Q24: What is the "glide path of disengagement" in churn modeling?
**Answer**: The observable multi-week trajectory where a user's short-term activity velocity ($7\\text{D}$) declines relative to their medium-term ($30\\text{D}$) and long-term ($90\\text{D}$) historical baseline prior to complete churn.

##### Q25: How do you engineer category switching latency features?
**Answer**: Sort chronologically by entity and timestamp, check if `category != category.shift(1)`, and calculate the elapsed time since the previous category transition.

##### Q26: What is a temporal event window, and why is it more predictive than raw dates?
**Answer**: Features like `is_black_friday_window` or `days_since_promo_start`. Raw dates (e.g. `2024-11-29`) do not generalize across years, whereas relative distance to major promotional events captures behavioral surges robustly.

##### Q27: How do you engineer features from irregular timestamp event streams?
**Answer**: Use time-delta differences, group-level backward rolling windows (`rolling('30D')`), and point-in-time state flags rather than forcing rigid index resampling that invents artificial rows.

##### Q28: What is Target Mean Encoding in a temporal context, and how do you prevent leakage?
**Answer**: Encoding high-cardinality categories using historical target means. In temporal data, target encoding must be computed strictly using out-of-fold historical records prior to the current split to avoid leaking future labels.

##### Q29: How do you detect temporal drift in features between training and production?
**Answer**: Track the Population Stability Index (PSI) and Wasserstein Distance across numerical and temporal feature distributions over weekly sliding windows. A $\\text{PSI} > 0.25$ indicates severe distributional shift.

##### Q30: What is the Golden Rule of Temporal Machine Learning?
**Answer**: $\\mathbf{x}_t = f(\\mathcal{D}_{\\le t})$. At prediction time $t$, features may only consume information that physically existed and was accessible at or before time $t$.

---

#### Module 4: Production, Latency & Governance (Q31–Q40)

##### Q31: How do you build an online feature store for real-time temporal features (e.g. 5-minute rolling spend)?
**Answer**: Use an in-memory streaming engine (e.g., Redis, Feast, Apache Flink) that maintains sliding state windows using Redis sorted sets (ZSETs), scoring incoming events by millisecond epoch timestamp and trimming entries older than the window horizon.

##### Q32: What is the Point-in-Time Correctness guarantee in enterprise feature stores?
**Answer**: The capability to reproduce the exact state of any entity's feature vector at any historical millisecond in the past, guaranteeing that offline model training perfectly mirrors online inference.

##### Q33: How do you handle new customers (cold-start) in temporal feature pipelines?
**Answer**: Initialize recency to 0 (or a large domain sentinel like 999.0), set inter-event gaps to zero, and provide an explicit `is_first_transaction` binary indicator so tree and linear models can learn cold-start behavior explicitly.

##### Q34: Why should a production Scikit-Learn transformer store `fitted_max_date_`?
**Answer**: To validate inference payloads. If an incoming inference payload contains timestamps dated prior to or dramatically past the training horizon, the transformer can raise a data drift warning.

##### Q35: When should a Data Scientist prefer Logistic Regression over Random Forest for temporal modeling?
**Answer**: When regulatory interpretability is required (e.g., Fair Lending / credit scoring), when monotonicity constraints are mandatory (e.g., higher delinquency recency must strictly decrease credit score), and when low inference latency ($<1$ ms) is required.

##### Q36: Why does feature importance in tree models NOT prove causality in temporal features?
**Answer**: Gini importance and split gain measure predictive association, not counterfactual causation. For example, a customer filing zero support tickets in 60 days may predict churn, but forcing them to file a ticket will not prevent churn.

##### Q37: How do you handle non-stationarity in financial and macroeconomic time series?
**Answer**: Transform raw levels (prices, GDP) into stationary temporal features using fractional differentiation, first-differencing (log returns), or relative ratios against historical moving averages.

##### Q38: What is the impact of label delay on temporal validation design?
**Answer**: If a churn or fraud label takes 60 days to mature, there must be a 60-day "blackout buffer" between the end of the training set and the start of the validation set to simulate realistic model retraining cadence.

##### Q39: How do you optimize vectorized temporal feature calculation across 100 million rows in Python?
**Answer**: Avoid Python `apply()` loops; use vectorized NumPy array broadcasting, Polars / DuckDB columnar engines, and pre-sorted memory contiguous buffers with `.diff()` and `.shift()`.

##### Q40: What are the three questions you ask when auditing an unfamiliar temporal dataset?
**Answer**:
1. What is the physical timestamp of when this event occurred vs. when it was recorded in the database?
2. Has the data been sorted chronologically before any lag or difference operations?
3. What is the exact prediction cutoff $T$, and does any feature access data past $T$?
"""))

    return cells
