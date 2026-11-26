"""
part09_case_study_and_projects.py - Sections 58, 59, 60 for Week 6 Day 37
Case Study (10,000+ rows, 13 steps), Master Project (Pandas Dataset Explorer), and Expert Challenge (20,000+ rows, 15+ cols)
"""

def get_cells():
    cells = []

    # Section 58: Case Study
    cells.append(('markdown', """# 58. Comprehensive Case Study: 10,000+ Customer Portfolio Exploration

In this end-to-end case study, we simulate a senior data analyst receiving a multi-branch customer portfolio export containing **10,500 records**.

We will systematically execute all **13 Industry Steps**:
1. **Load Dataset**
2. **Inspect Shape**
3. **Inspect Column Headers**
4. **Audit Data Types**
5. **Analyze Missing Values**
6. **Detect & Resolve Duplicate Records**
7. **Explore Categorical Distributions**
8. **Compute Comprehensive Summary Statistics**
9. **Filter High-Value Customer Subsets**
10. **Sort & Rank Strategic Portfolios**
11. **Engineer Derived Business Features**
12. **Perform Core Business Performance Analysis**
13. **Export the Cleaned Exploratory Dataset**

---
"""))

    cells.append(('code', """# Step 1: Synthesize and Load 10,500 Customer Portfolio
rng_case = np.random.default_rng(101)
n_case = 10500

case_ids = np.arange(200001, 200001 + n_case - 150)
case_ids = np.concatenate([case_ids, rng_case.choice(case_ids[:1000], size=150, replace=False)])
rng_case.shuffle(case_ids)

case_names = [f"Client_{cid}" for cid in case_ids]
case_ages = rng_case.integers(19, 78, size=n_case).astype(float)
case_ages[rng_case.choice(n_case, size=240, replace=False)] = np.nan

case_branches = rng_case.choice(["South Region", "Central Region", "North Region", "Overseas"], size=n_case, p=[0.40, 0.35, 0.20, 0.05])
case_incomes = np.round(np.exp(rng_case.normal(10.9, 0.6, size=n_case)), -2)
case_spend = np.round(case_incomes * rng_case.uniform(0.01, 0.05, size=n_case) + rng_case.normal(200, 40, size=n_case), 2)
case_credit = np.clip(np.round(rng_case.normal(675, 80, size=n_case)), 320, 850)
case_csat = np.clip(np.round(rng_case.normal(3.9, 0.8, size=n_case), 1), 1.0, 5.0)
case_csat[rng_case.choice(n_case, size=310, replace=False)] = np.nan

case_df = pd.DataFrame({
    "account_id": case_ids,
    "client_name": case_names,
    "age": case_ages,
    "branch_region": case_branches,
    "annual_income": case_incomes,
    "monthly_bill": case_spend,
    "credit_rating": case_credit,
    "satisfaction_rating": case_csat,
    "status": rng_case.choice(["Active", "Dormant", "Pending"], size=n_case, p=[0.82, 0.14, 0.04])
})

print(f"Step 1: Dataset loaded into memory. Total rows: {len(case_df):,}")
"""))

    cells.append(('code', """# Steps 2, 3, 4: Shape, Columns, Dtypes
print(f"Step 2: Shape -> {case_df.shape[0]:,} Rows × {case_df.shape[1]} Columns")
print(f"Step 3: Column Names -> {list(case_df.columns)}")
print("\\nStep 4: Data Types:")
print(case_df.dtypes)
"""))

    cells.append(('code', """# Steps 5 & 6: Missing Values & Duplicates
null_summary = pd.DataFrame({
    "Null_Count": case_df.isna().sum(),
    "Null_Pct": (case_df.isna().mean() * 100).round(2)
})
print("Step 5: Missing Values Audit:")
display(null_summary[null_summary["Null_Count"] > 0])

exact_dups = case_df.duplicated().sum()
id_dups = case_df.duplicated(subset=["account_id"]).sum()
print(f"\\nStep 6: Duplicate Audit -> Exact Row Dupes: {exact_dups} | Duplicate account_id: {id_dups}")
"""))

    cells.append(('code', """# Step 7 & 8: Categorical Distributions & Numerical Summary
print("Step 7: Categorical Distribution for Branch Region:")
display(case_df["branch_region"].value_counts(normalize=True).mul(100).round(2).astype(str) + "%")

print("\\nStep 8: Numerical Descriptive Statistics:")
display(case_df.describe().round(2))
"""))

    cells.append(('code', """# Steps 9 & 10: Filtering & Sorting
# High-Value Filter: Active clients with income > $80k and credit >= 700
hv_clients = case_df.query("status == 'Active' and annual_income > 80000 and credit_rating >= 700").copy()
print(f"Step 9: High-Value Active Clients: {len(hv_clients):,}")

# Step 10: Sort by annual income descending, then monthly bill
sorted_hv = hv_clients.sort_values(by=["annual_income", "monthly_bill"], ascending=[False, False]).reset_index(drop=True)
print("\\nStep 10: Top 5 Highest Value Active Clients:")
display(sorted_hv[["account_id", "branch_region", "annual_income", "monthly_bill", "credit_rating"]].head(5))
"""))

    cells.append(('code', """# Step 11: Feature Engineering
sorted_hv["annual_bill"] = sorted_hv["monthly_bill"] * 12
sorted_hv["wallet_share_pct"] = ((sorted_hv["annual_bill"] / sorted_hv["annual_income"]) * 100).round(2)
sorted_hv["client_tier"] = pd.cut(
    sorted_hv["annual_income"],
    bins=[80000, 100000, 150000, np.inf],
    labels=["Tier_1_Silver", "Tier_2_Gold", "Tier_3_Diamond"]
)
print("Step 11: Derived Columns Created:")
display(sorted_hv[["account_id", "annual_income", "annual_bill", "wallet_share_pct", "client_tier"]].head(3))
"""))

    cells.append(('code', """# Step 12 & 13: Business Analysis & Clean Export
print("Step 12: Business Analysis — Summary by Client Tier:")
tier_summary = sorted_hv.groupby("client_tier", observed=False).agg(
    total_clients=("account_id", "count"),
    avg_income=("annual_income", "mean"),
    avg_annual_bill=("annual_bill", "mean"),
    avg_wallet_share=("wallet_share_pct", "mean")
).round(2)
display(tier_summary)

# Step 13: Export Cleaned Exploratory Dataset
export_path = "./sample_data/cleaned_portfolio_exploration.csv"
sorted_hv.to_csv(export_path, index=False)
print(f"\\nStep 13: Cleaned exploratory dataset exported to: {export_path}")
"""))

    # Section 59: Final Master Project
    cells.append(('markdown', """# 59. Final Master Project: Build a Production `PandasDatasetExplorer`

We now build an industrial-grade, object-oriented exploratory tool: `PandasDatasetExplorer`.

### Core Capabilities:
1. **Automated Diagnostic Profile:** Produces dataset shape, column names, memory footprints, missingness counts, duplicate records, potential ID keys, and constant columns.
2. **Selective Column Projections:** Fluent filtering and extraction.
3. **Multi-Condition Row Filtering:** Dynamic predicate execution.
4. **Hierarchical Sorting:** Flexible ascending/descending ordering.
5. **Feature Derivation:** Adding vectorized business metrics.
6. **Clean Export Engine:** Safe CSV persistence without index contamination.
"""))

    cells.append(('code', """class PandasDatasetExplorer:
    \"\"\"
    Production-grade Dataset Exploration & Diagnostic Engine.
    Accepts any Pandas DataFrame and provides unified diagnostics, filtering, and export.
    \"\"\"
    def __init__(self, df, dataset_name="Target Dataset"):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected input to be a pandas DataFrame.")
        self.df = df.copy()
        self.name = dataset_name
        
    def profile(self):
        \"\"\"Generates a comprehensive diagnostic audit of the DataFrame.\"\"\"
        total_rows = len(self.df)
        total_cols = self.df.shape[1]
        exact_dups = self.df.duplicated().sum()
        mem_mb = self.df.memory_usage(deep=True).sum() / (1024 * 1024)
        
        # Identify potential primary keys (unique non-null columns)
        potential_keys = [c for c in self.df.columns if self.df[c].nunique() == total_rows and self.df[c].notna().all()]
        # Identify constant columns (zero variance)
        constant_cols = [c for c in self.df.columns if self.df[c].nunique() <= 1]
        
        print("=" * 80)
        print(f"       PANDAS DATASET EXPLORER: {self.name.upper()}")
        print("=" * 80)
        print(f"  * Dimensions       : {total_rows:,} Rows × {total_cols} Columns")
        print(f"  * Memory Footprint : {mem_mb:.2f} MB")
        print(f"  * Duplicate Rows   : {exact_dups:,}")
        print(f"  * Potential Keys   : {potential_keys if potential_keys else 'None identified'}")
        print(f"  * Constant Columns : {constant_cols if constant_cols else 'None'}")
        print("-" * 80)
        
        # Build column inventory table
        records = []
        for col in self.df.columns:
            n_null = self.df[col].isna().sum()
            n_uniq = self.df[col].nunique()
            records.append({
                "Column": col,
                "Dtype": str(self.df[col].dtype),
                "Missing": n_null,
                "Missing %": f"{(n_null / total_rows) * 100:.1f}%",
                "Unique": n_uniq,
                "Cardinality Ratio": f"{(n_uniq / total_rows):.4f}"
            })
        display(pd.DataFrame(records))
        print("=" * 80)
        return self
        
    def filter_rows(self, query_expr):
        \"\"\"Filters rows using Pandas query expression and returns a new explorer instance.\"\"\"
        filtered = self.df.query(query_expr).reset_index(drop=True)
        print(f"Filter '{query_expr}' matched {len(filtered):,} / {len(self.df):,} rows.")
        return PandasDatasetExplorer(filtered, f"{self.name} (Filtered)")
        
    def sort(self, by, ascending=True):
        \"\"\"Sorts the DataFrame.\"\"\"
        sorted_df = self.df.sort_values(by=by, ascending=ascending).reset_index(drop=True)
        return PandasDatasetExplorer(sorted_df, f"{self.name} (Sorted)")
        
    def export(self, filepath):
        \"\"\"Safely exports to CSV without index column.\"\"\"
        self.df.to_csv(filepath, index=False)
        print(f"Exported {len(self.df):,} rows to {filepath}")
        return self

# Instantiate and test the Master Project Explorer
explorer = PandasDatasetExplorer(raw_df, "Enterprise Customer Master")
explorer.profile()

# Fluent chained pipeline test
(
    explorer
    .filter_rows("income > 75000 and city in ['Lahore', 'Islamabad']")
    .sort(by="income", ascending=False)
    .export("./sample_data/master_explorer_export.csv")
)
"""))

    # Section 60: Expert Challenge
    cells.append(('markdown', """# 60. Expert Challenge: 20,000+ Row Unfamiliar Telecom Audit

### Business Scenario:
You are the Lead Data Analyst for **Apex Telecom**. The infrastructure data engineering team has exported a dump of **22,000 subscriber accounts** (`telecom_audit.csv`). The business unit suspects:
1. Significant missing values in usage logs.
2. Accidental duplicate subscribers generated during a billing migration.
3. Outlier usage roaming fees requiring audit.
4. Data type corruption where churn flags and phone numbers were ingested as floats or strings.

### Task Requirements:
1. Synthesize and load the 22,000-row unfamiliar dataset.
2. Run an independent full-suite exploration without hand-holding.
3. Isolate at-risk subscribers: High roaming spend (> $150), tenure < 6 months, and CSAT < 2.5.
4. Provide a definitive reference audit summary.
"""))

    cells.append(('code', """# Synthesize Unfamiliar 22,000 Telecom Dataset
rng_tel = np.random.default_rng(777)
n_tel = 22000

sub_ids = np.arange(5000001, 5000001 + n_tel - 300)
sub_ids = np.concatenate([sub_ids, rng_tel.choice(sub_ids[:2000], size=300, replace=False)])
rng_tel.shuffle(sub_ids)

call_mins = rng_tel.integers(10, 1800, size=n_tel).astype(float)
call_mins[rng_tel.choice(n_tel, size=450, replace=False)] = np.nan

data_gb = np.round(rng_tel.exponential(scale=15.0, size=n_tel), 2)
roaming_fee = np.round(rng_tel.exponential(scale=25.0, size=n_tel), 2)
# Inject extreme roaming outliers
roaming_fee[rng_tel.choice(n_tel, size=50, replace=False)] += rng_tel.uniform(200, 800, size=50)

tenure_months = rng_tel.integers(1, 72, size=n_tel)
csat_tel = np.clip(np.round(rng_tel.normal(3.5, 1.1, size=n_tel), 1), 1.0, 5.0)
csat_tel[rng_tel.choice(n_tel, size=600, replace=False)] = np.nan

telecom_df = pd.DataFrame({
    "subscriber_id": sub_ids,
    "plan_type": rng_tel.choice(["Prepaid", "Postpaid_Basic", "Postpaid_Unlimited", "Corporate"], size=n_tel),
    "tenure_months": tenure_months,
    "monthly_call_minutes": call_mins,
    "monthly_data_gb": data_gb,
    "monthly_roaming_fee": roaming_fee,
    "monthly_bill": np.round(25.0 + (data_gb * 1.5) + roaming_fee + rng_tel.normal(10, 5, size=n_tel), 2),
    "customer_support_calls": rng_tel.poisson(lam=2, size=n_tel),
    "satisfaction_rating": csat_tel,
    "churn_risk": rng_tel.choice(["Low", "Medium", "High"], size=n_tel, p=[0.60, 0.28, 0.12])
})

print(f"Unfamiliar Telecom Dataset Assembled: {telecom_df.shape[0]:,} Rows × {telecom_df.shape[1]} Columns")
"""))

    cells.append(('markdown', """### Reference Solution to Expert Challenge: Full Diagnostic & Risk Audit"""))

    cells.append(('code', """# Reference Audit Execution
print("=== APEX TELECOM DATA AUDIT REPORT ===")
print(f"Total Rows: {len(telecom_df):,} | Total Columns: {telecom_df.shape[1]}")
print(f"Duplicate Subscriber IDs: {telecom_df.duplicated(subset=['subscriber_id']).sum():,}")

# Missing values
print("\\nMissing Values Inventory:")
print(telecom_df.isna().sum()[telecom_df.isna().sum() > 0])

# Roaming Outlier Audit (IQR Fence)
q1_r = telecom_df["monthly_roaming_fee"].quantile(0.25)
q3_r = telecom_df["monthly_roaming_fee"].quantile(0.75)
iqr_r = q3_r - q1_r
roaming_upper_fence = q3_r + 1.5 * iqr_r
roaming_outliers = telecom_df[telecom_df["monthly_roaming_fee"] > roaming_upper_fence]
print(f"\\nRoaming Upper IQR Fence: ${roaming_upper_fence:.2f}")
print(f"Roaming Outlier Accounts : {len(roaming_outliers):,} ({len(roaming_outliers)/len(telecom_df)*100:.2f}%)")

# Critical Flight-Risk Cohort
at_risk_cohort = telecom_df.query(
    "monthly_roaming_fee > 150 and tenure_months < 6 and satisfaction_rating < 2.5"
)
print(f"\\nCRITICAL FLIGHT RISK ACCOUNTS: {len(at_risk_cohort):,}")
display(at_risk_cohort[["subscriber_id", "plan_type", "tenure_months", "monthly_roaming_fee", "satisfaction_rating", "churn_risk"]])
"""))

    return cells
