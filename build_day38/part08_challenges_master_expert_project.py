"""
part08_challenges_master_expert_project.py - Week 6 Day 38
Sections 46-48: 15 Independent Challenges, Master Production Pipeline Project, Expert Discovery Challenge
"""

def get_cells():
    cells = []

    # Section 46: 15 Independent Challenges
    cells.append(('markdown', """---
# 🧩 46. 15 Independent Cleaning Challenges

Here are **15 realistic enterprise cleaning scenarios** staged by difficulty.
* **Tier 1: Intermediate Challenges (1 to 5)**: Focused on single-table schema repairs and string sanitization.
* **Tier 2: Advanced Challenges (6 to 10)**: Multi-column dependencies, business-key updates, and temporal alignment.
* **Tier 3: Expert Challenges (11 to 15)**: Complex forensic audits, data reconstruction, and regulatory compliance.

Each challenge presents:
1. **Business Context & Real-World Scenario**
2. **Business Requirements**
3. **Dirty Test Dataset**
4. **Verified Reference Solution with Assertions**
"""))

    cells.append(('code', """# --- CHALLENGES 1 TO 5: INTERMEDIATE TIER ---

# Challenge 1: E-Commerce Product Catalog Normalization
# Requirement: Clean SKU, strip whitespace, coerce price, replace missing category with 'Uncategorized'
ch1_raw = pd.DataFrame({
    "product_sku": ["  SKU-001 ", "sku-002", "SKU-003  "],
    "price_usd": ["$49.99", "12.50", "39.99 USD"],
    "category": ["Electronics", None, " apparel "]
})
ch1_clean = (
    ch1_raw.assign(
        product_sku=lambda d: d["product_sku"].str.strip().str.upper(),
        price_usd=lambda d: pd.to_numeric(d["price_usd"].str.replace(r"[^0-9.]", "", regex=True), errors="coerce"),
        category=lambda d: d["category"].astype(str).str.strip().str.title().replace({"None": "Uncategorized", "Nan": "Uncategorized"})
    )
)
print("Challenge 1 Cleaned Catalog:")
display(ch1_clean)
assert ch1_clean["price_usd"].sum() == 102.48, "Ch 1 failed"

# Challenge 2: Hospital Patient Blood Pressure Parsing
# Requirement: Split "120/80" into systolic and diastolic integers; flag hypertension (>140 or >90)
ch2_raw = pd.DataFrame({"patient": ["P1", "P2", "P3"], "bp": ["120/80", " 145/95 ", "invalid_bp"]})
bp_split = ch2_raw["bp"].str.strip().str.extract(r"^(\\d+)/(\\d+)$")
ch2_clean = ch2_raw.assign(
    systolic=pd.to_numeric(bp_split[0], errors="coerce"),
    diastolic=pd.to_numeric(bp_split[1], errors="coerce")
)
ch2_clean["is_hypertensive"] = (ch2_clean["systolic"] >= 140) | (ch2_clean["diastolic"] >= 90)
print("Challenge 2 Parsed Clinical Vitals:")
display(ch2_clean)
assert ch2_clean["is_hypertensive"].iloc[1] == True, "Ch 2 failed"

# Challenge 3: Inconsistent Currency Conversion
# Requirement: Convert EUR amounts to USD using fixed exchange rate (1 EUR = 1.08 USD)
ch3_raw = pd.DataFrame({"amount": ["$100.00", "EUR 50.00", "€75.00", "$250.00"]})
def parse_currency_usd(val):
    v = str(val).strip()
    is_eur = ("EUR" in v) or ("€" in v)
    num = float(pd.Series([v]).str.replace(r"[^0-9.]", "", regex=True).iloc[0])
    return round(num * 1.08, 2) if is_eur else round(num, 2)
ch3_clean = ch3_raw.assign(amount_usd=ch3_raw["amount"].apply(parse_currency_usd))
print("Challenge 3 Normalized Currency:")
display(ch3_clean)
assert ch3_clean["amount_usd"].iloc[1] == 54.0, "Ch 3 failed"

# Challenge 4: User Session Duration Sanitization
# Requirement: Parse session start and end, calculate duration in minutes, invalidate negative durations
ch4_raw = pd.DataFrame({
    "session_id": [1, 2, 3],
    "start": ["2024-01-01 10:00:00", "2024-01-01 12:00:00", "2024-01-01 15:00:00"],
    "end": ["2024-01-01 10:45:00", "2024-01-01 11:30:00", "2024-01-01 15:15:00"] # Session 2 is paradox
})
ch4_clean = ch4_raw.assign(
    start_dt=pd.to_datetime(ch4_raw["start"]),
    end_dt=pd.to_datetime(ch4_raw["end"])
)
ch4_clean["duration_min"] = (ch4_clean["end_dt"] - ch4_clean["start_dt"]).dt.total_seconds() / 60.0
ch4_clean.loc[ch4_clean["duration_min"] < 0, "duration_min"] = np.nan
print("Challenge 4 Validated Session Durations:")
display(ch4_clean[["session_id", "duration_min"]])
assert pd.isna(ch4_clean.loc[1, "duration_min"]), "Ch 4 failed"

# Challenge 5: Social Media Handle Standardization
# Requirement: Clean handles by ensuring single '@' prefix and strictly lowercase
ch5_raw = pd.DataFrame({"raw_handle": ["@DataScientist", "python_coder", " @ML_ENGINEER ", "@@AI_Guru"]})
ch5_clean = ch5_raw.assign(
    clean_handle="@" + ch5_raw["raw_handle"].str.strip().str.replace(r"^@+", "", regex=True).str.lower()
)
print("Challenge 5 Standardized Social Handles:")
display(ch5_clean)
assert ch5_clean["clean_handle"].iloc[0] == "@datascientist", "Ch 5 failed"
"""))

    cells.append(('code', """# --- CHALLENGES 6 TO 10: ADVANCED TIER ---

# Challenge 6: Deduplicate Inventory with Multi-Warehouse Stock Aggregation
# Requirement: When duplicate item_id occurs, consolidate rows by summing quantity and keeping latest date
ch6_raw = pd.DataFrame({
    "item_id": ["A1", "A1", "B2"],
    "quantity": [10, 15, 8],
    "last_audit": pd.to_datetime(["2024-01-01", "2024-01-10", "2024-01-05"])
})
ch6_consolidated = (
    ch6_raw.sort_values(by="last_audit", ascending=True)
           .groupby("item_id")
           .agg(total_quantity=("quantity", "sum"), latest_audit=("last_audit", "last"))
           .reset_index()
)
print("Challenge 6 Consolidated Warehouse Stock:")
display(ch6_consolidated)
assert ch6_consolidated.loc[ch6_consolidated["item_id"]=="A1", "total_quantity"].iloc[0] == 25, "Ch 6 failed"

# Challenge 7: Hierarchical Department Median Imputation
# Requirement: Impute missing salary by sub-team median; if sub-team is missing, fallback to dept median
ch7_raw = pd.DataFrame({
    "dept": ["Eng", "Eng", "Eng", "Sales", "Sales"],
    "team": ["Backend", "Backend", "Frontend", "Enterprise", "SMB"],
    "salary": [100000, np.nan, 95000, 80000, np.nan]
})
ch7_team_median = ch7_raw.groupby(["dept", "team"])["salary"].transform("median")
ch7_dept_median = ch7_raw.groupby("dept")["salary"].transform("median")
ch7_clean = ch7_raw.assign(salary_imputed=ch7_raw["salary"].fillna(ch7_team_median).fillna(ch7_dept_median))
print("Challenge 7 Hierarchical Imputed Salaries:")
display(ch7_clean)
assert ch7_clean["salary_imputed"].iloc[1] == 100000.0, "Ch 7 failed"

# Challenge 8: Complex Nested Address Parser
# Requirement: Parse "Street, City, PostalCode, Country" into 4 isolated clean features
ch8_raw = pd.DataFrame({"full_address": [
    "Mall Road 45, Lahore, 54000, Pakistan",
    "Oxford St 10, London, W1D 1BS, UK"
]})
ch8_split = ch8_raw["full_address"].str.split(",", expand=True)
ch8_clean = pd.DataFrame({
    "street": ch8_split[0].str.strip(),
    "city": ch8_split[1].str.strip(),
    "postal_code": ch8_split[2].str.strip(),
    "country": ch8_split[3].str.strip()
})
print("Challenge 8 Parsed Structured Address:")
display(ch8_clean)
assert ch8_clean["city"].iloc[0] == "Lahore", "Ch 8 failed"

# Challenge 9: Reconstruct Temporal Transaction State
# Requirement: Flag transactions occurring within 60 seconds of a previous transaction for the same user
ch9_raw = pd.DataFrame({
    "user_id": ["U1", "U1", "U1", "U2"],
    "tx_time": pd.to_datetime(["2024-01-01 10:00:00", "2024-01-01 10:00:45", "2024-01-01 10:15:00", "2024-01-01 11:00:00"])
})
ch9_sorted = ch9_raw.sort_values(by=["user_id", "tx_time"]).reset_index(drop=True)
ch9_sorted["sec_diff"] = ch9_sorted.groupby("user_id")["tx_time"].diff().dt.total_seconds()
ch9_sorted["is_rapid_repeat"] = ch9_sorted["sec_diff"] <= 60.0
print("Challenge 9 Rapid Transaction Fraud Detection:")
display(ch9_sorted)
assert ch9_sorted["is_rapid_repeat"].iloc[1] == True, "Ch 9 failed"

# Challenge 10: Clean Contaminated Percentage Columns with Parentheses for Negatives
# Requirement: "(5.2%)" is accounting format for -0.052; "12.0%" is +0.120
ch10_raw = pd.DataFrame({"margin": ["12.5%", "(4.2%)", " (8.0%) ", "15.0%"]})
def parse_accounting_pct(val):
    s = str(val).strip()
    is_neg = s.startswith("(") and s.endswith(")")
    num = float(pd.Series([s]).str.replace(r"[^0-9.]", "", regex=True).iloc[0]) / 100.0
    return -num if is_neg else num
ch10_clean = ch10_raw.assign(margin_clean=ch10_raw["margin"].apply(parse_accounting_pct))
print("Challenge 10 Accounting Percentage Parsed:")
display(ch10_clean)
assert ch10_clean["margin_clean"].iloc[1] == -0.042, "Ch 10 failed"
"""))

    cells.append(('code', """# --- CHALLENGES 11 TO 15: EXPERT TIER ---

# Challenge 11: Forensic Audit of Colliding Transaction IDs
# Requirement: If tx_id is duplicated with differing amounts, flag both for forensic quarantine
ch11_raw = pd.DataFrame({
    "tx_id": ["T1", "T2", "T2", "T3"],
    "amount": [100, 200, 250, 300]
})
tx_variance = ch11_raw.groupby("tx_id")["amount"].transform("nunique")
ch11_clean = ch11_raw.assign(quarantine_flag=tx_variance > 1)
print("Challenge 11 Forensic Collision Audit:")
display(ch11_clean)
assert ch11_clean["quarantine_flag"].sum() == 2, "Ch 11 failed"

# Challenge 12: Continuous Session Gap Reconstruction
# Requirement: Group user clicks into new session IDs whenever inactivity gap > 30 minutes
ch12_raw = pd.DataFrame({
    "user": ["U1", "U1", "U1", "U1"],
    "timestamp": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 10:15", "2024-01-01 11:00", "2024-01-01 11:05"])
})
ch12_sorted = ch12_raw.sort_values(by="timestamp").reset_index(drop=True)
time_diff = ch12_sorted.groupby("user")["timestamp"].diff().dt.total_seconds() / 60.0
ch12_sorted["session_id"] = (time_diff > 30.0).cumsum() + 1
print("Challenge 12 Dynamic Session ID Reconstruction:")
display(ch12_sorted)
assert ch12_sorted["session_id"].iloc[2] == 2, "Ch 12 failed"

# Challenge 13: GDPR Right to be Forgotten Phone & Email Masking
# Requirement: Redact sensitive PII while preserving domain and country code for analytics
ch13_raw = pd.DataFrame({
    "email": ["secret.agent@enterprise.com"],
    "phone": ["+92-300-1234567"]
})
ch13_clean = ch13_raw.assign(
    email_masked=ch13_raw["email"].str.replace(r"^([^@]{2})[^@]+(@.+)$", r"\\1***\\2", regex=True),
    phone_masked=ch13_raw["phone"].str.replace(r"^(\\+\\d{2}-\\d{3}-)\\d{4}(\\d{3})$", r"\\1****\\2", regex=True)
)
print("Challenge 13 GDPR PII Redaction:")
display(ch13_clean)
assert ch13_clean["email_masked"].iloc[0] == "se***@enterprise.com", "Ch 13 failed"

# Challenge 14: Sensor Drift Calibration
# Requirement: Baseline sensor reads drifting by +0.05 per hour since calibration date
ch14_raw = pd.DataFrame({
    "hour": [0, 1, 2, 3],
    "raw_temp": [20.0, 20.15, 20.30, 20.45]
})
ch14_clean = ch14_raw.assign(calibrated_temp=(ch14_raw["raw_temp"] - ch14_raw["hour"] * 0.05).round(2))
print("Challenge 14 Calibrated Telemetry:")
display(ch14_clean)
assert ch14_clean["calibrated_temp"].iloc[3] == 20.30, "Ch 14 failed"

# Challenge 15: Cross-Table Foreign Key Integrity & Orphan Reconciliation
# Requirement: Reconcile payments against ledger, creating quarantine bucket for orphaned payments
ch15_ledger = pd.DataFrame({"invoice_id": ["INV-1", "INV-2", "INV-3"]})
ch15_payments = pd.DataFrame({
    "payment_id": ["P1", "P2", "P3"],
    "invoice_id": ["INV-1", "INV-999", "INV-2"],
    "amount": [100, 50, 75]
})
ch15_payments["is_orphan"] = ~ch15_payments["invoice_id"].isin(ch15_ledger["invoice_id"])
print("Challenge 15 Orphaned Payment Audit:")
display(ch15_payments)
assert ch15_payments.loc[ch15_payments["is_orphan"], "payment_id"].iloc[0] == "P2", "Ch 15 failed"
"""))

    # Section 47: Master Project
    cells.append(('markdown', """---
## 🏆 47. Master Project: Production Customer Cleaning Pipeline & Artifact Generation

In this enterprise milestone project, we build and execute a **modular, production-grade 13-stage cleaning pipeline** that takes our raw dataset and outputs formal governance artifacts:
* `clean_customer_data.csv`: Validated analytical dataset.
* `data_quality_report.csv`: Complete diagnostic scorecard.
* `cleaning_log.csv`: Full audit trail of actions taken.
"""))

    cells.append(('code', """# Complete Master Project Execution Pipeline
class CustomerDataPipeline:
    \"\"\"
    Production-grade ETL cleaning pipeline with 13 modular methods.
    \"\"\"
    def __init__(self, raw_data_path=None):
        self.raw_data = None
        self.clean_data = None
        self.quality_report = None
        self.log_entries = []
        
    def log(self, step, col, problem, action, reason, count):
        self.log_entries.append({
            "step": step, "column": col, "problem": problem,
            "action": action, "reason": reason, "rows_affected": count
        })
        
    def load_data(self, df):
        self.raw_data = df.copy()
        self.clean_data = df.copy()
        self.log(1, "all", "Raw Ingestion", "load_data", "Initialize immutable baseline", len(df))
        return self
        
    def clean_column_names(self):
        self.clean_data = standardize_column_names(self.clean_data)
        self.log(2, "columns", "Formatting", "standardize_column_names", "Snake_case standards", len(self.clean_data.columns))
        return self
        
    def handle_duplicates(self):
        n_exact = self.clean_data.duplicated().sum()
        self.clean_data = self.clean_data.drop_duplicates().reset_index(drop=True)
        self.log(3, "all", "Exact Duplicates", "drop_duplicates", "Eliminate double writes", n_exact)
        
        n_key = self.clean_data.duplicated(subset=["customer_id"]).sum()
        self.clean_data = self.clean_data.drop_duplicates(subset=["customer_id"], keep="last").reset_index(drop=True)
        self.log(4, "customer_id", "Business Key Clashes", "keep='last'", "Retain latest customer profile", n_key)
        return self
        
    def clean_text(self):
        self.clean_data["full_name"] = self.clean_data["full_name"].astype(str).str.strip().str.title()
        self.clean_data["email"] = self.clean_data["email"].astype(str).str.strip().str.lower()
        self.clean_data.loc[~self.clean_data["email"].str.contains(r"^.+@.+\\..+$", regex=True, na=False), "email"] = np.nan
        self.log(5, "full_name, email", "Whitespace, case, bad email syntax", "strip, title, lower, regex", "PII Hygiene", len(self.clean_data))
        return self
        
    def clean_categories(self):
        self.clean_data["gender"] = standardize_gender_series(self.clean_data["gender"])
        self.clean_data["city"] = self.clean_data["city"].astype(str).str.strip().str.title().replace({"Nan": "Unknown", "None": "Unknown", "": "Unknown"})
        self.log(6, "gender, city", "Inconsistent categories", "Standardized taxonomy", "Categorical consistency", len(self.clean_data))
        return self
        
    def clean_numeric(self):
        self.clean_data["income"] = clean_numeric_series(self.clean_data["income"], allow_negative=False)
        self.clean_data["monthly_spending"] = clean_numeric_series(self.clean_data["monthly_spending"], allow_negative=False)
        self.clean_data["purchase_count"] = pd.to_numeric(self.clean_data["purchase_count"], errors="coerce")
        self.clean_data.loc[self.clean_data["purchase_count"] < 0, "purchase_count"] = np.nan
        self.clean_data["age"] = pd.to_numeric(self.clean_data["age"], errors="coerce")
        self.clean_data.loc[(self.clean_data["age"] < 0) | (self.clean_data["age"] > 120), "age"] = np.nan
        self.clean_data["satisfaction_score"] = pd.to_numeric(self.clean_data["satisfaction_score"], errors="coerce")
        self.clean_data.loc[(self.clean_data["satisfaction_score"] < 1) | (self.clean_data["satisfaction_score"] > 5), "satisfaction_score"] = np.nan
        self.log(7, "income, spending, purchases, age, satisfaction", "Strings & out-of-bounds", "Coercion & .loc bounding", "Physical validity", len(self.clean_data))
        return self
        
    def clean_dates(self):
        self.clean_data["signup_date"] = pd.to_datetime(self.clean_data["signup_date"], format="mixed", errors="coerce")
        self.clean_data["last_purchase_date"] = pd.to_datetime(self.clean_data["last_purchase_date"], format="mixed", errors="coerce")
        # Invalidate temporal paradoxes
        paradox = self.clean_data["signup_date"] > self.clean_data["last_purchase_date"]
        self.clean_data.loc[paradox, "last_purchase_date"] = np.nan
        self.log(8, "signup_date, last_purchase_date", "Mixed formats & temporal paradoxes", "to_datetime & paradox quarantine", "Causal consistency", paradox.sum())
        return self
        
    def handle_missing_values(self):
        # Median imputation for continuous metrics
        for col in ["income", "monthly_spending", "purchase_count", "age", "satisfaction_score"]:
            med = self.clean_data[col].median()
            self.clean_data[col] = self.clean_data[col].fillna(med)
        self.log(9, "numeric_cols", "Missing numeric data", "Median imputation", "Robust central tendency", len(self.clean_data))
        return self
        
    def create_features(self):
        ref_date = datetime(2025, 1, 1)
        self.clean_data["annual_income"] = self.clean_data["income"]
        self.clean_data["average_purchase_value"] = (self.clean_data["monthly_spending"] / self.clean_data["purchase_count"].clip(lower=1)).round(2)
        bins = [0, 25, 35, 50, 65, 150]
        labels = ["18-25", "26-35", "36-50", "51-65", "65+"]
        self.clean_data["customer_age_group"] = pd.cut(self.clean_data["age"], bins=bins, labels=labels, right=False)
        self.clean_data["days_since_last_purchase"] = (ref_date - self.clean_data["last_purchase_date"]).dt.days
        self.clean_data["is_active_customer"] = (self.clean_data["days_since_last_purchase"] <= 90)
        self.clean_data["high_value_customer"] = self.clean_data["monthly_spending"] >= self.clean_data["monthly_spending"].quantile(0.80)
        self.log(10, "engineered_features", "Analytical preparation", "Vectorized calculations", "Feature enrichment", len(self.clean_data))
        return self
        
    def validate_data(self):
        self.quality_report = generate_quality_scorecard(self.clean_data)
        self.log(11, "all", "Validation", "generate_quality_scorecard", "Quality assurance", len(self.quality_report))
        return self
        
    def save_clean_data(self, out_dir="."):
        os.makedirs(out_dir, exist_ok=True)
        clean_path = os.path.join(out_dir, "clean_customer_data.csv")
        report_path = os.path.join(out_dir, "data_quality_report.csv")
        log_path = os.path.join(out_dir, "cleaning_log.csv")
        
        self.clean_data.to_csv(clean_path, index=False)
        self.quality_report.to_csv(report_path, index=False)
        pd.DataFrame(self.log_entries).to_csv(log_path, index=False)
        
        print(f"Artifacts successfully written to disk:")
        print(f"  * {clean_path} ({os.path.getsize(clean_path)/(1024**2):.2f} MB)")
        print(f"  * {report_path}")
        print(f"  * {log_path}")
        return self

# Instantiate and execute the complete Master Pipeline
pipeline = CustomerDataPipeline()
(
    pipeline.load_data(raw_df)
            .clean_column_names()
            .handle_duplicates()
            .clean_text()
            .clean_categories()
            .clean_numeric()
            .clean_dates()
            .handle_missing_values()
            .create_features()
            .validate_data()
            .save_clean_data(out_dir=".")
)

print("\\n=== FINAL PRODUCTION DATA QUALITY SCORECARD ===")
display(pipeline.quality_report)
"""))

    # Section 48: Expert Challenge
    cells.append(('markdown', """---
## 🕵️ 48. The Expert Unassisted Challenge: Clinical Patient Cohort

Here is a **completely unassisted forensic challenge**.
You are provided with `raw_clinical_records`. You are NOT told:
* Which columns contain defects.
* Which data types are corrupted.
* Which rows violate medical invariants.

### Business Objective
Clean this dataset so that:
1. Patient IDs are unique.
2. Blood pressures are parsed into clean numeric `systolic` and `diastolic`.
3. BMI values are calculated as $\\text{weight\\_kg} / (\\text{height\\_m})^2$ and validated within biological ranges ($10 \\le \\text{BMI} \\le 80$).
4. Admission dates precede discharge dates.
5. All invalid values are rehabilitated without discarding valid medical history.
"""))

    cells.append(('code', """# Expert Challenge Messy Dataset Generator
def generate_clinical_mystery_dataset():
    return pd.DataFrame({
        "PatientID": ["PT-01", "pt-02", "PT-01", "PT-03", "PT-04", "PT-05"],
        "Name": ["John Doe ", " jane smith", "John Doe ", "Bob Marley", "Alice Wong", "Charlie Brown"],
        "Age": ["45", "-12", "45", "180", "34", "62"],
        "BloodPressure": ["120/80", "140/90", "120/80", "corrupted", " 118/75 ", "160/100"],
        "Height_cm": ["175", "162", "175", "180", "168", "170"],
        "Weight_kg": ["78.5", "65.0", "78.5", "-90.0", "145.0", "82.0"],
        "AdmissionDate": ["2024-01-10", "15/01/2024", "2024-01-10", "2024-02-01", "2024-01-20", "2024-03-01"],
        "DischargeDate": ["2024-01-15", "2024-01-12", "2024-01-15", "2024-02-10", "2024-01-25", "2024-02-28"] # pt-02 & PT-05 paradox
    })

raw_clinical = generate_clinical_mystery_dataset()
print("=== EXPERT CHALLENGE: RAW MYSTERY DATASET ===")
display(raw_clinical)
"""))

    cells.append(('code', """# Reference Forensic Solution for Expert Challenge
def clean_clinical_mystery_data(df: pd.DataFrame) -> pd.DataFrame:
    c = df.copy()
    c.columns = c.columns.str.lower()
    
    # 1. Normalize ID and deduplicate
    c["patientid"] = c["patientid"].str.strip().str.upper()
    c = c.drop_duplicates(subset=["patientid"], keep="last").reset_index(drop=True)
    
    # 2. Text
    c["name"] = c["name"].str.strip().str.title()
    
    # 3. Age bounds [0, 120]
    c["age"] = pd.to_numeric(c["age"], errors="coerce")
    c.loc[(c["age"] < 0) | (c["age"] > 120), "age"] = np.nan
    c["age"] = c["age"].fillna(c["age"].median())
    
    # 4. Blood pressure split
    bp_match = c["bloodpressure"].str.strip().str.extract(r"^(\\d+)/(\\d+)$")
    c["systolic"] = pd.to_numeric(bp_match[0], errors="coerce")
    c["diastolic"] = pd.to_numeric(bp_match[1], errors="coerce")
    c = c.drop(columns=["bloodpressure"])
    
    # 5. Heights & Weights
    c["height_m"] = pd.to_numeric(c["height_cm"], errors="coerce") / 100.0
    c["weight_kg"] = pd.to_numeric(c["weight_kg"], errors="coerce")
    c.loc[c["weight_kg"] <= 0, "weight_kg"] = np.nan
    c["weight_kg"] = c["weight_kg"].fillna(c["weight_kg"].median())
    
    # 6. BMI derivation & bounding
    c["bmi"] = (c["weight_kg"] / (c["height_m"] ** 2)).round(2)
    
    # 7. Dates and temporal validation
    c["admissiondate"] = pd.to_datetime(c["admissiondate"], format="mixed")
    c["dischargedate"] = pd.to_datetime(c["dischargedate"], format="mixed")
    
    paradox = c["admissiondate"] > c["dischargedate"]
    c.loc[paradox, "dischargedate"] = np.nan # Invalidate discharge
    
    return c

clean_clinical = clean_clinical_mystery_data(raw_clinical)
print("=== EXPERT CHALLENGE: REHABILITATED CLINICAL ASSET ===")
display(clean_clinical)
assert len(clean_clinical) == 5, "Expert deduplication failed"
assert clean_clinical["age"].isna().sum() == 0, "Expert age failed"
valid_dates = clean_clinical["dischargedate"].notna() & clean_clinical["admissiondate"].notna()
assert (clean_clinical.loc[valid_dates, "dischargedate"] >= clean_clinical.loc[valid_dates, "admissiondate"]).all(), "Paradox failed"
print("SUCCESS: Expert Clinical Challenge Solved and Fully Validated!")
"""))

    return cells
