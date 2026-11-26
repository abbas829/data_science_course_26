"""part07_real_world_case_studies.py
Sections 22 through 25:
- Section 22: Case Study 1 — Real-Time Transaction Fraud Detection System
- Section 23: Case Study 2 — High-Scale E-Commerce Product Recommendation System
- Section 24: Case Study 3 — Multi-Horizon Retail Demand Forecasting System
- Section 25: Case Study 4 — Customer Churn Prediction and Retention Automation
"""

def get_cells():
    cells = []

    # Section 22
    cells.append(("markdown", """# SECTION 22 — Real-World System Design Case Study 1: Fraud Detection

### 22.1 System Requirements & Mission-Critical Constraints
- **Business Problem:** An international payments provider processes 150 million transactions daily. Credit card fraud results in $45 million in annual chargebacks and fines from payment networks (Visa/Mastercard).
- **Latency SLO:** The fraud scoring service sits directly in the payment checkout authorization flow. **Inference p99 latency must be $\le 35$ milliseconds**, or the payment gateway times out and auto-declines legitimate cardholders.
- **Asymmetric Loss:** Missing a fraudulent charge costs $250. Intervening with two-factor authentication (SMS OTP) on a legitimate shopper costs $0.15 in SMS fees and minor friction.
- **Extreme Imbalance:** Only 0.08% of transactions are fraudulent (1 in 1,250).

---

### 22.2 End-to-End System Architecture

```
                                  +---------------------------------------+
                                  | Client App / Merchant POS Terminal    |
                                  +---------------------------------------+
                                                      |
                                                      v [HTTP POST /v1/authorize (12 ms budget)]
                                  +---------------------------------------+
                                  | Payment Gateway API & Ingress Envoy   |
                                  +---------------------------------------+
                                         /                         \\
               [Parallel Feature Lookup]/                           \\[Async Event Stream]
                                       v                             v
+----------------------------------------+               +----------------------------------+
| In-Memory Online Store (Redis Cluster) |               | Event Queue (Apache Kafka Topic) |
| - Velocity: Tx count in last 5 minutes |               | - Full Raw Transaction Log       |
| - Amount: Spend sum in last 24 hours   |               +----------------------------------+
| - Geolocation delta from last swipe    |                                 |
+----------------------------------------+                                 v
                                       \\                         +----------------------------------+
                                        \\                        | Data Lake (S3 Bronze Zone)       |
                                         v                        | - Used for Offline Retraining    |
+-------------------------------------------------------------+   +----------------------------------+
| Fraud Scoring Microservice (C++ / ONNX Runtime / LightGBM)  |
| 1. Synthesize request payload + Redis velocity features     |
| 2. Predict fraud probability: p = Model(x)                  |
| 3. Apply Multi-Tier Decision Engine:                        |
|    - If p < 0.02:  APPROVE TRANSACTION (Instant 200 OK)     |
|    - If 0.02 <= p < 0.25: STEP-UP 2FA (SMS OTP Challenge)   |
|    - If p >= 0.25: HARD DECLINE & ALERT SECURITY            |
+-------------------------------------------------------------+
                                       |
                                       v
+-------------------------------------------------------------+
| Human Review Queue (Post-Transaction Gray-Zone Audit)       |
| - Fraud analysts inspect flagged high-value accounts        |
| - Ground truth labels fed back after 30-60 day dispute lag  |
+-------------------------------------------------------------+
```

---

### 22.3 Key Architectural Decisions & Trade-Offs
1. **LightGBM in ONNX Runtime over Deep Learning:** Deep neural networks provide negligible accuracy gain on tabular payment velocities while adding 20ms of GPU latency jitter. A compiled 60-tree LightGBM model evaluated in C++/ONNX executes in **0.8 milliseconds on standard CPU cores**.
2. **Three-Tier Decision Thresholds:** Rather than a binary Accept/Decline, introducing a middle **Step-up Authentication** tier (SMS OTP / Biometric challenge) captures suspicious transactions without insulting legitimate customers.
3. **Handling Delayed Feedback:** Ground truth fraud labels take 60 days to arrive via bank chargeback networks. The monitoring system cannot track live ROC-AUC. Instead, it monitors **Feature PSI** and **Prediction Distribution Drift** (e.g., if the proportion of declined transactions jumps from 1.2% to 4.5%, an immediate incident is declared).
4. **Important Governance Principle:** A model prediction is an **operational risk score**, not legal proof of fraud. Denials must provide regulatory adverse action notices.
"""))

    # Section 23
    cells.append(("markdown", """# SECTION 23 — Real-World System Design Case Study 2: Recommendation System

### 23.1 System Requirements & The Scale Funnel
- **Business Problem:** An e-commerce marketplace with 60 million active users and 120 million catalog items aims to maximize conversion rate and gross merchandise value (GMV).
- **Latency SLO:** Homepage recommendation rails must render within **30 milliseconds (p95)**.
- **The Scale Problem:** Scoring 120 million items with a complex deep learning model for every user request in 30ms is mathematically impossible ($1.2 \times 10^8$ model evaluations per page load!).

---

### 23.2 The Classic Two-Stage Recommender Architecture
Modern industrial recommendation systems (e.g., YouTube, Netflix, Amazon) solve this via a **Two-Stage Funnel**:

```
[120,000,000 Total Items in Catalog]
                 |
                 v
+----------------------------------------------------------------------------------------------------+
| STAGE 1: CANDIDATE GENERATION / RETRIEVAL (Funnel: 120,000,000 -> 500 Candidates in < 8 ms)        |
| - Employs Two-Tower Vector Embeddings (User Tower & Item Tower).                                   |
| - User history mapped to query vector u; item catalog indexed in vector DB (HNSW / Milvus / Faiss).|
| - Approximate Nearest Neighbor (ANN) search retrieves top 500 cosine-similar items in < 5 ms.      |
+----------------------------------------------------------------------------------------------------+
                 |
                 v [500 Candidate Items]
+----------------------------------------------------------------------------------------------------+
| STAGE 2: HEAVY RANKING & CONVERSION SCORING (Funnel: 500 -> 50 Items in < 15 ms)                   |
| - Deep Ranking Network (DLRM) or GBDT with 250 dense & sparse features:                            |
|   - Real-time user context (device, search query, hour of day).                                   |
|   - Dynamic item signals (stock availability, 24h sales velocity, discount percentage).            |
|   - User-item interaction cross-features (user affinity for item category).                       |
| - Computes P(Click) * P(Purchase | Click) * Item Margin.                                          |
+----------------------------------------------------------------------------------------------------+
                 |
                 v [50 Scored Items]
+----------------------------------------------------------------------------------------------------+
| STAGE 3: RE-RANKING, BUSINESS RULES & DIVERSITY (Funnel: 50 -> Top 10 Displayed Items in < 3 ms)   |
| - Remove out-of-stock items and recently purchased items.                                          |
| - Enforce Category Diversity (Max 2 items from the same brand or product category).                |
| - Inject Exploration Items (Epsilon-greedy multi-armed bandit to solve cold-start).                |
+----------------------------------------------------------------------------------------------------+
                 |
                 v
[Top 10 High-Converting, Diverse Recommendations Delivered to User Screen]
```

---

### 23.3 Offline Evaluation vs. Online A/B Testing
- **Offline Evaluation (NDCG@K, Recall@K):** Evaluated against historical holdout click logs. Essential for pruning weak candidate algorithms, but biased by historical presentation (users only clicked what was previously shown).
- **Online A/B Testing (Conversion Rate, GMV, Click-Through Rate):** The ultimate source of truth. Models are deployed to 5% canary traffic and evaluated over 14 days against active production baselines.
"""))

    # Section 24
    cells.append(("markdown", """# SECTION 24 — Real-World System Design Case Study 3: Demand Forecasting

### 24.1 System Requirements & The Asymmetric Loss of Stockouts
- **Business Problem:** A nationwide supermarket chain needs to forecast daily customer demand across 4,500 retail stores and 35,000 perishable grocery SKUs to automate daily warehouse replenishment.
- **Forecast Horizons:**
  - **Day+1:** Perishable milk, bread, and fresh produce restocking.
  - **Day+7:** Packaged dry goods replenishment from regional distribution centers.
  - **Day+30:** Supplier procurement contracts.
- **Asymmetric Business Risk:**
  - **Under-forecasting (Stockout):** Empty shelves lead to immediate lost revenue, competitor defection, and severe customer dissatisfaction (Cost multiplier: $5\times$).
  - **Over-forecasting (Spoilage):** Excess perishable milk spoils after 5 days, incurring discard costs (Cost multiplier: $1\times$).

---

### 24.2 Architecture and Modeling Strategy
1. **Hierarchical Time-Series Validation:** Data is split strictly chronologically using rolling-window evaluation. Never use standard random K-Fold CV, which leaks future seasonal demand into past training partitions.
2. **Quantile Loss (Pinball Loss) Regression:** Rather than predicting the conditional mean using Mean Squared Error (which assumes symmetric penalties), the system fits **Quantile Regressors**:
   - $P_{50}$ (Median forecast for baseline planning).
   - $P_{90}$ (Upper safety-stock bound for high-margin, low-shelf-life goods to avoid stockouts).
   - $P_{10}$ (Lower bound for warehouse storage capacity limits).
3. **Exogenous Feature Integration:** Historical sales lags (7, 14, 28 days), calendar holiday flags, local weather forecasts, circular season encodings, and scheduled promotional flyer discounts.
"""))

    # Section 25
    cells.append(("markdown", """# SECTION 25 — Real-World System Design Case Study 4: Customer Churn Prediction

### 25.1 System Requirements & The Uplift Paradox
- **Business Problem:** A B2B SaaS platform ($250/month per seat) experiences a 6% monthly churn rate. The customer success team wants to identify accounts at risk of cancellation 30 days prior to contract renewal.
- **Architectural Cadence:** Weekly batch scoring job executed every Sunday night; scores written to Salesforce CRM.

---

### 25.2 The Critical Difference Between Churn Prediction and Churn Prevention
A fundamental mistake in churn system design is treating the model prediction as the final business outcome. **Predicting that a customer will churn does not mean you can prevent them from churning.**

Customers fall into four distinct behavioral quadrants:

```
+-----------------------------------------------------------------------------------+
|                        CUSTOMER RETENTION BEHAVIORAL QUADRANTS                    |
+------------------------------+----------------------------------------------------+
| 1. The Sure Things           | 2. The Lost Causes                                 |
| Will renew regardless of     | Have moved to a competitor, went bankrupt, or hate |
| marketing contact. Giving a  | the software. Contacting them wastes retention     |
| discount wastes revenue!     | budget with zero impact.                           |
+------------------------------+----------------------------------------------------+
| 3. The Sleeping Dogs         | 4. The Persuadables (THE TARGET!)                  |
| Forgotten subscriptions.     | At risk of churning due to solvable issues         |
| Sending an email reminds     | (lack of onboarding, billing bug). Calling them    |
| them to cancel immediately!  | saves the account!                                 |
+------------------------------+----------------------------------------------------+
```

An advanced ML architecture implements **Uplift Modeling** (Causal Machine Learning), training models to estimate the **Incremental Treatment Effect**:

$$\tau(x) = E[Y | X=x, \text{Contacted}] - E[Y | X=x, \text{Control}]$$

Retention resources are allocated exclusively to the accounts with the highest positive $\tau(x)$ uplift score!
"""))

    return cells
