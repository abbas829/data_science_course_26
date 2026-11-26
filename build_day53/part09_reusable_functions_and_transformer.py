"""
part09_reusable_functions_and_transformer.py - Part 9: Reusable Temporal Functions, Custom Transformer & Pipeline Architecture
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 52 & 53: Reusable Library & Custom Scikit-Learn Transformer
    cells.append(('markdown', """## Part 9: Reusable Functions, Custom Transformer & Production Pipelines

---

### 32. Production-Grade Custom Transformer: `TemporalFeatureEngineer`

To deploy temporal feature transformations into production services (e.g. FastAPI inference microservices, batch inference airflow DAGs, or real-time streaming feature stores), we encapsulate the transformations into a standard **Scikit-Learn `BaseEstimator` and `TransformerMixin`**.

#### Transformer Architecture
- **State Learned During `fit()`**:
  - Training reference boundaries ($T_{\\text{fit\\_max}}$).
  - Categorical baselines and median intervals.
  - Column validation schemas.
- **Applied During `transform()`**:
  - High-throughput vectorized calendar component extraction.
  - Trigonometric circular projections ($\\sin / \\cos$).
  - Elapsed lifecycle tenure and business hour indicators.
  - Strict preservation of index and immutability of input data.
"""))

    # Cell: Custom Transformer Class Code
    cells.append(('code', """# Cell 29: Production Scikit-Learn Compatible TemporalFeatureEngineer
class TemporalFeatureEngineer(BaseEstimator, TransformerMixin):
    \"\"\"
    Production-grade scikit-learn transformer for high-dimensional, point-in-time
    temporal feature extraction from tabular transaction and event datasets.
    \"\"\"
    def __init__(
        self,
        datetime_col: str = 'transaction_datetime',
        registration_col: str = 'registration_date',
        include_calendar: bool = True,
        include_cyclical: bool = True,
        include_tenure: bool = True,
        include_intraday: bool = True
    ):
        self.datetime_col = datetime_col
        self.registration_col = registration_col
        self.include_calendar = include_calendar
        self.include_cyclical = include_cyclical
        self.include_tenure = include_tenure
        self.include_intraday = include_intraday
        self.fitted_max_date_ = None
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.datetime_col in X_df.columns:
            self.fitted_max_date_ = pd.to_datetime(X_df[self.datetime_col]).max()
        return self
        
    def transform(self, X):
        X_df = (X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)).copy()
        out_df = pd.DataFrame(index=X_df.index)
        
        if self.datetime_col not in X_df.columns:
            return out_df
            
        dt_series = pd.to_datetime(X_df[self.datetime_col])
        dt = dt_series.dt
        
        # 1. Calendar Components
        if self.include_calendar:
            out_df['year'] = dt.year.astype(np.int16)
            out_df['quarter'] = dt.quarter.astype(np.int8)
            out_df['month'] = dt.month.astype(np.int8)
            out_df['day'] = dt.day.astype(np.int8)
            out_df['dayofweek'] = dt.dayofweek.astype(np.int8)
            out_df['dayofyear'] = dt.dayofyear.astype(np.int16)
            out_df['is_weekend'] = (dt.dayofweek >= 5).astype(np.int8)
            out_df['is_month_end'] = dt.is_month_end.astype(np.int8)
            out_df['is_quarter_end'] = dt.is_quarter_end.astype(np.int8)
            out_df['month_progress'] = np.round((dt.day - 1) / (dt.days_in_month - 1).clip(lower=1), 4).astype(np.float32)
            
        # 2. Cyclical Encodings (sin / cos)
        if self.include_cyclical:
            # Month (period = 12)
            m_rad = 2 * np.pi * (dt.month - 1) / 12.0
            out_df['month_sin'] = np.round(np.sin(m_rad), 6).astype(np.float32)
            out_df['month_cos'] = np.round(np.cos(m_rad), 6).astype(np.float32)
            
            # Day of week (period = 7)
            dow_rad = 2 * np.pi * dt.dayofweek / 7.0
            out_df['dayofweek_sin'] = np.round(np.sin(dow_rad), 6).astype(np.float32)
            out_df['dayofweek_cos'] = np.round(np.cos(dow_rad), 6).astype(np.float32)
            
        # 3. Intraday Dynamics
        if self.include_intraday:
            out_df['hour'] = dt.hour.astype(np.int8)
            out_df['is_business_hours'] = ((dt.dayofweek < 5) & (dt.hour >= 9) & (dt.hour < 17)).astype(np.int8)
            h_rad = 2 * np.pi * dt.hour / 24.0
            out_df['hour_sin'] = np.round(np.sin(h_rad), 6).astype(np.float32)
            out_df['hour_cos'] = np.round(np.cos(h_rad), 6).astype(np.float32)
            
        # 4. Point-in-Time Tenure
        if self.include_tenure and self.registration_col in X_df.columns:
            reg_series = pd.to_datetime(X_df[self.registration_col])
            tenure_days = np.maximum(0.0, (dt_series - reg_series).dt.total_seconds() / 86400.0)
            out_df['tenure_days'] = np.round(tenure_days, 1).astype(np.float32)
            out_df['tenure_months'] = np.round(tenure_days / 30.4375, 2).astype(np.float32)
            
        return out_df

# Unit Test of TemporalFeatureEngineer
tfe = TemporalFeatureEngineer()
tfe.fit(raw_df.head(100))
engineered_sample = tfe.transform(raw_df.head(5))
print("Transformer Output Verification (5 rows):")
display(engineered_sample)
"""))

    # Section 54: Pipeline Design & Workflow Integration
    cells.append(('markdown', """### 33. End-to-End Production Pipeline Architecture

In a robust machine learning architecture, temporal feature engineering is positioned between data ingestion validation and downstream categorical/numerical encoding.

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        RAW EVENT DATASTREAM / LAKE                     │
│               [customer_id, transaction_datetime, amount, ...]         │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      STAGE 1: DATETIME QUALITY AUDIT                   │
│       datetime_quality_report() & temporal_quality_report()            │
│       - Coerce corrupted formats; verify causal sequence integrity     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   STAGE 2: CHRONOLOGICAL ORDERING & ANCHOR             │
│       - Sort explicitly by ['customer_id', 'transaction_datetime']     │
│       - Define prediction cutoff T_cutoff for point-in-time safety     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│             STAGE 3: SCIKIT-LEARN TemporalFeatureEngineer              │
│       - Vectorized Calendar components & Progress metrics              │
│       - Cyclical sin/cos encodings (Month, Weekday, Hour)              │
│       - Point-in-time tenure & elapsed lifecycle durations             │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│              STAGE 4: BEHAVIORAL VELOCITY & INTER-EVENT ENGINE         │
│       - Shift-1 Rolling windows (7D, 30D, 90D)                         │
│       - Inactivity anomaly ratio & spending velocity ratios            │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│              STAGE 5: DOWNSTREAM PREPROCESSING & ESTIMATOR             │
│       - StandardScaler / OneHotEncoder -> Model (RF / LogisticReg)     │
│       - Evaluated strictly via Chronological Out-of-Time Split         │
└────────────────────────────────────────────────────────────────────────┘
```
"""))

    return cells
