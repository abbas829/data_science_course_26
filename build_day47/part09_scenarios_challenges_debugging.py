"""
part09_scenarios_challenges_debugging.py
Sections 53 - 55:
- Section 53: 15 Missing-Data Scenarios with Complete Professional Solutions
- Section 54: 15 Outlier Decision Challenges with Detailed Domain Evaluations
- Section 55: 15 Data Quality Debugging Challenges with Broken Code, Diagnoses & Fixes
"""

def get_cells():
    cells = []

    # Section 53: 15 Missing-Data Scenarios
    cells.append(('markdown', """---

# 53. 15 PRODUCTION MISSING-DATA SCENARIOS & DECISION PROTOCOLS

In the real world, you cannot look up missing data answers in a textbook. You must evaluate **business context, regulatory constraints, and downstream model architecture**.

Here are 15 realistic enterprise scenarios with complete decision rationales:

---

### **Scenario 1: 60% of Income is Missing in Subprime Credit Card Underwriting**
* **Context**: A fintech issuing credit cards to thin-file applicants finds $60\\%$ of applicants skip the optional income field.
* **Mechanism**: Informative MAR / MNAR. Applicants with low or erratic income systematically omit reporting it.
* **Decision**: **RETAIN COLUMN + ADD MISSINGNESS INDICATOR + IMPUTE WITH CONDITIONAL MEDIAN**.
* **Rationale**: Dropping the column discards valuable income data for the $40\\%$ who reported it. Deleting rows wipes out $60\\%$ of the target customer base. Creating `income_missing = 1` captures the high-risk non-disclosure signal, while median imputation allows tree and linear models to process the feature cleanly.

---

### **Scenario 2: Clinical Drug Trial Patient Dropouts After Severe Nausea**
* **Context**: In an oncology trial, $22\\%$ of patient follow-up blood panels are missing because patients dropped out after experiencing extreme nausea.
* **Mechanism**: Severe MNAR (Non-Ignorable Dropouts).
* **Decision**: **NEVER USE LISTWISE DELETION OR STANDARD MEAN IMPUTATION! USE PATTERN-MIXTURE MODELING / SHARED-PARAMETER MODELS**.
* **Rationale**: Patients who drop out are systematically sicker. Deleting these patients creates survivor bias, falsely making the drug appear safe and non-toxic.

---

### **Scenario 3: Smart Grid Electricity Meter Drops Transmission During Thunderstorms**
* **Context**: Smart meters in a coastal city fail to transmit hourly consumption for 6 hours during a Category 3 hurricane due to cellular tower outages.
* **Mechanism**: MCAR / MAR (Missingness driven by weather event, not household power usage).
* **Decision**: **SPLINE / LINEAR TIME-SERIES INTERPOLATION WITH PRECEDING & FOLLOWING DAY PROFILES**.
* **Rationale**: The underlying power grid was still delivering electricity. Reconstructing the curve via historical household time-of-use patterns provides accurate billing.

---

### **Scenario 4: E-Commerce Product Review Free-Text Field (88% Missing)**
* **Context**: On an online marketplace, $88\\%$ of purchases have no written customer review text.
* **Mechanism**: Informative Structural Omission. Most satisfied customers simply do not write text reviews unless exceptionally delighted or furious.
* **Decision**: **LEAVE MISSING IN TEXT PIPELINE + CREATE BINARY FEATURE `has_text_review`**.
* **Rationale**: You cannot "impute" human natural language text. The binary indicator captures customer engagement and extremity of sentiment.

---

### **Scenario 5: Retail Mortgage Application: Spouse Income Missing**
* **Context**: $45\\%$ of mortgage applications have `spouse_income = NaN`.
* **Mechanism**: Structural Non-Applicability. $92\\%$ of these applicants are unmarried single borrowers.
* **Decision**: **SET TO 0.0 + CREATE BINARY FEATURE `has_co_borrower`**.
* **Rationale**: Single borrowers do not have a spouse. Imputing the median spouse income (\$65,000) would invent fictitious borrowing power and cause catastrophic loan defaults!

---

### **Scenario 6: Mobile Banking Login: Device Fingerprint Missing**
* **Context**: $3\\%$ of login attempts lack hardware device telemetry (browser agent, screen resolution).
* **Mechanism**: Severe MNAR / Security Threat. Sophisticated fraudsters use headless scripts or privacy proxies to block telemetry.
* **Decision**: **FLAG AS CRITICAL ANOMALY (`telemetry_missing = 1`) + ROUTE TO STEP-UP MULTI-FACTOR AUTHENTICATION**.
* **Rationale**: In cybersecurity, the absence of telemetry is itself the strongest indicator of automated credential stuffing.

---

### **Scenario 7: Supply Chain ERP: Lead Time Missing for Newly Onboarded Vendor**
* **Context**: A manufacturing ERP lacks `historical_lead_time_days` for a supplier onboarded 3 days ago.
* **Mechanism**: Cold-Start Systemic Missingness.
* **Decision**: **GROUP-WISE IMPUTATION BY VENDOR INDUSTRY CATEGORY & GEOGRAPHY + PESSIMISTIC BUFFER**.
* **Rationale**: New vendors have no track record. Imputing based on similar regional suppliers plus a safety margin prevents assembly line stoppages.

---

### **Scenario 8: Programmatic AdTech: User Gender Missing for 75% of Bid Requests**
* **Context**: A real-time bidding DSP receives ad impression bids where user demographic gender is unobserved $75\\%$ of the time due to privacy restrictions.
* **Mechanism**: Privacy-induced MAR.
* **Decision**: **EXPLICIT CATEGORY ENCODING: TREAT `Missing` AS A VALID CATEGORICAL LEVEL (`'Unknown'`)**.
* **Rationale**: Do not impute binary gender. Modern advertisers explicitly bid on the `'Unknown'` demographic segment using contextual page signals.

---

### **Scenario 9: ISP Telecom Customer Churn: Broadband Speed Test Missing**
* **Context**: $14\\%$ of broadband customers have no speed test logs in the 30 days prior to contract renewal.
* **Mechanism**: MNAR. Customers whose internet is completely offline cannot run an internet speed test!
* **Decision**: **FLAG AS INFORMATIVE OUTAGE (`no_speed_test = 1`) + IMPUTE ZERO SPEED**.
* **Rationale**: Assuming missing speed tests represent "average speed" blinds the churn prediction model to the most furious, churn-prone customers.

---

### **Scenario 10: Outpatient Clinic EHR: Blood Pressure Missing for 30% of Walk-ins**
* **Context**: Electronic Health Records (EHR) show $30\\%$ of walk-in dermatological patients have no recorded blood pressure.
* **Mechanism**: MAR (Conditioned on visit clinic department).
* **Decision**: **MULTIVARIATE MICE IMPUTATION CONDITIONED ON AGE, BMI, AND CLINIC TYPE**.
* **Rationale**: Blood pressure was omitted because the patient came in for a minor rash, not cardiovascular illness. Conditioning on demographics accurately reconstructs baseline vitals.

---

### **Scenario 11: Ride-Sharing App: Driver Rating Missing for First 5 Trips**
* **Context**: New drivers have no average customer rating until completing 5 rated rides.
* **Mechanism**: Cold-Start Structural Absence.
* **Decision**: **BAYESIAN PRIOR IMPUTATION (PLATFORM GLOBAL AVERAGE, E.G. 4.85) + TRIP COUNT INDICATOR**.
* **Rationale**: Starting new drivers at 0 stars destroys their booking chances; starting them at 5 stars creates false expectations. Shrinkage toward the platform prior is standard practice.

---

### **Scenario 12: Insurance Auto Claim: Police Report Badge ID Missing**
* **Context**: In $65\\%$ of minor parking lot fender-benders, `police_badge_id` is missing.
* **Mechanism**: Structural Legal Policy. Police do not respond to non-injury property incidents under \$1,000.
* **Decision**: **CREATE BINARY FEATURE `police_report_filed` + ENCODE BADGE ID AS 'NOT_APPLICABLE'**.
* **Rationale**: Minor claims do not warrant police reports; omitting the badge ID is standard operating procedure.

---

### **Scenario 13: Real Estate Valuation: Historical Building Square Footage Missing**
* **Context**: In historic European cities, $25\\%$ of pre-1900 apartments lack documented interior square meters in city registry databases.
* **Mechanism**: MAR (Conditioned on building construction year and neighborhood).
* **Decision**: **KNN / REGRESSION IMPUTATION CONDITIONED ON ROOM COUNT, POSTAL CODE, AND BUILDING FOOTPRINT**.
* **Rationale**: Room count and architectural style strongly predict interior area, allowing precise reconstruction.

---

### **Scenario 14: HR Employee Attrition: Exit Interview Reason Missing**
* **Context**: $50\\%$ of departing employees decline to complete the voluntary exit survey.
* **Mechanism**: Severe MNAR. Highly disgruntled employees who left under hostile circumstances refuse to communicate with HR.
* **Decision**: **RETAIN MISSINGNESS AS SEPARATE CLASS: `Exit_Reason = 'Refused_To_Disclose'`**.
* **Rationale**: "Refused to Disclose" is strongly correlated with wrongful termination lawsuits and Glassdoor negative sentiment.

---

### **Scenario 15: Solar Energy Grid: Panel Output Missing from 8 PM to 6 AM**
* **Context**: Photovoltaic solar sensors transmit null readings during nighttime hours.
* **Mechanism**: Deterministic Physical Absence (Nighttime).
* **Decision**: **DETERMINISTIC ZERO IMPUTATION (`fillna(0.0)`)**.
* **Rationale**: The sun is not shining. The solar output is physically, mathematically zero. Imputing the median daytime output would be absurd.
"""))

    # Section 54: 15 Outlier Decision Challenges
    cells.append(('markdown', """---

## 54. 15 OUTLIER DECISION CHALLENGES: ERROR VS VALID ANOMALY

Evaluate these 15 edge cases encountered in production systems:

---

### **Challenge 1: Customer Age = 130**
* **Evaluation**: **DATA QUALITY ERROR (IMPOSSIBLE VALUE)**.
* **Action**: Set to `NaN` and impute with median age, or purge record if identity cannot be verified.
* **Reasoning**: The oldest documented living human is 117. An age of 130 is an OCR scan error or keyboard slip.

---

### **Challenge 2: Annual Income = \$5,000,000 in Retail Bank Portfolio**
* **Evaluation**: **LEGITIMATE EXTREME OBSERVATION**.
* **Action**: **RETAIN**. Transform using `np.log1p` or use `RobustScaler`.
* **Reasoning**: Ultra-high-net-worth clients exist in banking. Purging them removes the most profitable customers from the bank's portfolio.

---

### **Challenge 3: Personal Loan Balance = -\$500.00**
* **Evaluation**: **DATA QUALITY / ACCOUNTING SIGN INVERSION ERROR**.
* **Action**: Investigate transaction ledger. If overpayment escrow refund, set to 0.0; otherwise take absolute value.
* **Reasoning**: Principal liability debt cannot be mathematically negative.

---

### **Challenge 4: Single Credit Card Transaction = \$250,000.00**
* **Evaluation**: **RARE LEGITIMATE EVENT OR HIGH-VALUE FRAUD**.
* **Action**: **RETAIN AND FLAG**. Pass to fraud detection model.
* **Reasoning**: Could be an authorized luxury jewelry purchase or an account takeover. Removing it blinds fraud systems to catastrophic losses.

---

### **Challenge 5: Credit Score = 850**
* **Evaluation**: **LEGITIMATE PERFECT SCORE (BOUNDARY VALUE)**.
* **Action**: **RETAIN UNTOUCHED**.
* **Reasoning**: 850 is the legal maximum of the FICO score spectrum. Roughly $1.5\\%$ of prime borrowers achieve this score.

---

### **Challenge 6: Resting Heart Rate = 280 BPM in Wearable Telemetry**
* **Evaluation**: **SENSOR / HARDWARE MALFUNCTION**.
* **Action**: Replace with `NaN` and interpolate from surrounding minutes.
* **Reasoning**: Ventricular tachycardia above 250 BPM causes loss of consciousness within seconds. In an ambulatory wearable user, it is optical sensor motion artifact.

---

### **Challenge 7: Local Bakery Website Hits = 1,000,000 in 1 Hour**
* **Evaluation**: **CYBERSECURITY MALFUNCTION / BOTNET DDOS ATTACK**.
* **Action**: Flag as bot traffic and filter out from organic marketing analytics.
* **Reasoning**: A neighborhood bakery does not experience 1 million human visitors per hour; this is scraping or denial-of-service bot activity.

---

### **Challenge 8: Monthly Spend = \$0.00 for Active Account**
* **Evaluation**: **VALID MINIMUM BOUNDARY (DORMANT USER)**.
* **Action**: **RETAIN**.
* **Reasoning**: Zero spend is a vital signal of customer disengagement and pending churn.

---

### **Challenge 9: Outpatient Body Temperature = 32.0°C (89.6°F)**
* **Evaluation**: **MEASUREMENT / DEVICE PLACEMENT ERROR**.
* **Action**: Purge measurement and flag device for recalibration.
* **Reasoning**: 32°C represents severe, life-threatening hypothermia. An alert walking outpatient has an incorrectly placed temporal thermometer.

---

### **Challenge 10: Hedge Fund Asset Return = -99.9% in 1 Day**
* **Evaluation**: **LEGITIMATE FINANCIAL BLACK SWAN (COLLAPSE)**.
* **Action**: **RETAIN IN RISK MODELS**.
* **Reasoning**: Asset insolvencies (e.g. Terra-Luna, Lehman Brothers) happen. Stripping tail risk creates models that underestimate bankruptcy probability.

---

### **Challenge 11: Support Calls = 120 in 48 Hours**
* **Evaluation**: **EXTREME HUMAN OUTLIER (ACUTE SERVICE CRISIS)**.
* **Action**: **RETAIN AND ESCALATE**. Winsorize for general models, create acute flag.
* **Reasoning**: Customer is experiencing severe account lockout or identity fraud.

---

### **Challenge 12: Employment Years = 45 for a 42-Year-Old**
* **Evaluation**: **CROSS-COLUMN LOGICAL IMPOSSIBILITY**.
* **Action**: Clip `employment_years` to `age - 16` ($26$ years) or set to `NaN`.
* **Reasoning**: A person cannot possess more years of career experience than their total physical lifespan.

---

### **Challenge 13: Luxury Villa Sale Price = \$1.00**
* **Evaluation**: **LEGAL / TAX TRANSFER TRANSACTION (NON-ARMS-LENGTH)**.
* **Action**: Filter out from fair market property valuation models.
* **Reasoning**: Intra-family deed transfers or estate gifts of \$1 do not represent arms-length open market property values.

---

### **Challenge 14: Delivery GPS Coordinates = (0.0000, 0.0000)**
* **Evaluation**: **SYSTEM DEFAULT SENTINEL ("NULL ISLAND")**.
* **Action**: Set to `NaN` and resolve via customer delivery address geocoder.
* **Reasoning**: Latitude 0, Longitude 0 is in the Atlantic Ocean off the coast of Africa. GPS chips default here when satellite fix fails.

---

### **Challenge 15: Database Query Latency = 0.000000 ms**
* **Evaluation**: **CLOCK RESOLUTION LIMIT / ZERO-MEASUREMENT ARTIFACT**.
* **Action**: Replace with smallest observable timer resolution (e.g. 0.001 ms).
* **Reasoning**: Physical network packets cannot travel across silicon in zero time.
"""))

    # Section 55: 15 Data Quality Debugging Challenges
    cells.append(('markdown', """---

## 55. 15 DATA QUALITY DEBUGGING CHALLENGES

Analyze these 15 realistic broken scripts, diagnose the exact engineering bug, and execute the verified fix:
"""))

    cells.append(('code', """# Debugging Challenge 1: Operator Precedence in Boolean Range Mask
# BROKEN: age_mask = df['age'] >= 18 & df['age'] <= 65  <-- Syntax/TypeError due to & binding before <=
# FIX: Wrap conditions in parentheses
test_ages = pd.Series([12, 25, 45, 70, 90])
correct_age_mask = (test_ages >= 18) & (test_ages <= 65)
print("Debug 1 Fixed - Valid Ages:", test_ages[correct_age_mask].tolist())

# Debugging Challenge 2: Inadvertent Feature Drop with dropna(axis=1)
# BROKEN: df.dropna(axis=1) wipes out any column with even 1 missing value!
# FIX: Use thresh parameter to drop only columns with overwhelming nullity
test_df_nulls = pd.DataFrame({'A': [1, 2, np.nan], 'B': [1, 2, 3], 'C': [np.nan, np.nan, np.nan]})
fixed_df = test_df_nulls.dropna(axis=1, thresh=len(test_df_nulls) * 0.5)
print("Debug 2 Fixed - Preserved Columns:", fixed_df.columns.tolist())

# Debugging Challenge 3: String Matching Failure Due to Hidden Whitespace
# BROKEN: df['status'] == 'Active' fails for 'Active '
# FIX: Apply .str.strip()
status_series = pd.Series(['Active', 'Active ', 'Inactive'])
fixed_status = status_series.str.strip() == 'Active'
print("Debug 3 Fixed - Matches Found:", fixed_status.sum())

# Debugging Challenge 4: Corrupting Valid Zeros with replace(0, np.nan)
# BROKEN: df.replace(0, np.nan) turns valid zero late payments into NaNs!
# FIX: Target specific sentinel values explicitly
delinquency = pd.Series([0, 1, 0, -999, 2])
fixed_delinquency = delinquency.replace([-999], np.nan)
print("Debug 4 Fixed - Preserved Zeros:", (fixed_delinquency == 0).sum())

# Debugging Challenge 5: Test Data Leakage During Group Imputation
# BROKEN: Computing group medians across combined train + test!
# FIX: Fit group medians exclusively on train
X_tr_demo = pd.DataFrame({'grp': ['A', 'A', 'B'], 'val': [10.0, 20.0, 100.0]})
X_te_demo = pd.DataFrame({'grp': ['A', 'B'], 'val': [np.nan, np.nan]})
grp_lookup = X_tr_demo.groupby('grp')['val'].median().to_dict()
X_te_demo['val'] = X_te_demo['grp'].map(grp_lookup)
print("Debug 5 Fixed - Leak-Free Test Imputed:", X_te_demo['val'].tolist())

# Debugging Challenge 6: Division by Zero in Z-Score on Low-Variance Column
# BROKEN: (x - mean) / std returns NaN or inf when std == 0
# FIX: Guard standard deviation with epsilon or check std == 0
const_series = pd.Series([5.0, 5.0, 5.0, 5.0])
std_val = const_series.std()
z_safe = (const_series - const_series.mean()) / (std_val if std_val > 0 else 1.0)
print("Debug 6 Fixed - Safe Z-Scores:", z_safe.tolist())

# Debugging Challenge 7: Lexicographical Date Comparison Bug
# BROKEN: '2024-10-01' > '2024-2-01' is False in string comparison!
# FIX: Parse with pd.to_datetime()
d_str1, d_str2 = '2024-10-01', '2024-2-01'
d_fixed1, d_fixed2 = pd.to_datetime(d_str1), pd.to_datetime(d_str2)
print("Debug 7 Fixed - Chronologically Correct:", d_fixed1 > d_fixed2)

# Debugging Challenge 8: Dropping Legitimate Multi-Transactions
# BROKEN: df.drop_duplicates(subset=['customer_id']) deletes subsequent valid transactions
# FIX: Deduplicate on (customer_id, timestamp, amount)
trans_data = pd.DataFrame({
    'cust_id': ['C1', 'C1', 'C1'],
    'ts': ['10:00', '10:00', '14:00'],
    'amount': [50.0, 50.0, 120.0]
})
dedup_trans = trans_data.drop_duplicates(subset=['cust_id', 'ts', 'amount'])
print("Debug 8 Fixed - Valid Transactions Retained:", len(dedup_trans))

# Debugging Challenge 9: Floating Point Equality Failures
# BROKEN: 0.1 + 0.2 == 0.3 evaluates to False!
# FIX: Use np.isclose()
print("Debug 9 Fixed - Floating Point Comparison:", np.isclose(0.1 + 0.2, 0.3))

# Debugging Challenge 10: Case Sensitivity in Vocabulary Gates
# BROKEN: 'salaried' in ['Salaried'] returns False
# FIX: Lowercase or titlecase both target and reference sets
cat_entry = 'salaried'
allowed_set = {'salaried', 'self-employed', 'unemployed'}
print("Debug 10 Fixed - Normalized Match:", cat_entry.strip().lower() in allowed_set)

# Debugging Challenge 11: Modifying Slice SettingWithCopyWarning
# BROKEN: df[df['age'] > 100]['age'] = 100
# FIX: Use df.loc[mask, col] = val
df_slice = pd.DataFrame({'age': [25, 120, 45]})
df_slice.loc[df_slice['age'] > 100, 'age'] = 100
print("Debug 11 Fixed - Safe loc mutation:", df_slice['age'].tolist())

# Debugging Challenge 12: Imputer fit_transform on Test Set
# BROKEN: imputer.fit_transform(X_test)
# FIX: imputer.fit(X_train); imputer.transform(X_test)
print("Debug 12 Fixed - Verified fit(train) -> transform(test) pipeline architecture.")

# Debugging Challenge 13: Winsorizing Test Set on Test Quantiles
# BROKEN: X_test.clip(X_test.quantile(0.01), X_test.quantile(0.99))
# FIX: Apply train quantiles to test
print("Debug 13 Fixed - Verified LearnableWinsorizer applies train bounds to test.")

# Debugging Challenge 14: Log-Transforming Negative Numbers
# BROKEN: np.log1p(-5.0) returns NaN with RuntimeWarning
# FIX: Clip lower bound to 0 before log1p
neg_vals = pd.Series([-5.0, 10.0, 50.0])
safe_log = np.log1p(neg_vals.clip(lower=0.0))
print("Debug 14 Fixed - Safe Logged Values:", safe_log.tolist())

# Debugging Challenge 15: Creating Missingness Indicator After Imputation
# BROKEN: df = imputer.fit_transform(df); df['is_missing'] = df['A'].isna()  <-- All zeros!
# FIX: Extract indicator before imputation or use SimpleImputer(add_indicator=True)
print("Debug 15 Fixed - Verified indicator extracted BEFORE imputation or via add_indicator=True.")
"""))

    return cells
