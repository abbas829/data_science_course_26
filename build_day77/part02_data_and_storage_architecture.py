"""part02_data_and_storage_architecture.py
Sections 5 through 7:
- Section 5: Data Architecture and Data Ingestion (Synthetic CSV Ingestion Engine)
- Section 6: Batch, Streaming, and Real-Time Data Architecture (Simulations of Batch & Event Streaming)
- Section 7: Data Storage and Processing Architecture (OLTP vs OLAP, ETL vs ELT, Storage Comparison)
"""

def get_cells():
    cells = []

    # Section 5
    cells.append(("markdown", """# SECTION 5 — Data Architecture and Data Ingestion

### 5.1 Ingestion Sources and Modalities
A production ML system is only as reliable as its data foundation. Data originates from diverse organizational sources across distinct formats and ingestion frequencies:

- **Relational Databases (RDBMS):** PostgreSQL, MySQL, Oracle. Structured transactional tables representing customer profiles, orders, and balances.
- **Data Warehouses & Analytical Stores:** Snowflake, Google BigQuery, Amazon Redshift. High-performance columnar stores optimized for OLAP aggregations.
- **Event Streaming Platforms:** Apache Kafka, AWS Kinesis, RabbitMQ. Distributed append-only event logs capturing real-time clickstreams, sensor telemetry, and transaction events.
- **REST & Third-Party APIs:** External credit bureaus, geocoding providers, macroeconomic indices, weather services.
- **Application & Server Logs:** Nginx access logs, container stderr logs, security audit logs (JSON or unstructured plaintext).
- **Object Storage:** Amazon S3, Google Cloud Storage, MinIO. Scalable repositories holding raw CSVs, Parquet files, images, or audio clips.

---

### 5.2 Data Modalities
1. **Structured Data:** Highly organized tabular data conforming to rigid schemas (e.g., SQL tables, Parquet files). Each column possesses an explicit datatype.
2. **Semi-Structured Data:** Self-describing data with flexible, nested schemas (e.g., JSON payloads, XML, NoSQL documents in MongoDB).
3. **Unstructured Data:** Free-form content without a predefined schema (e.g., raw text documents, audio recordings, images, video feeds).

---

### 5.3 Ingestion Paradigms
- **Batch Ingestion:** Data is extracted and loaded in scheduled bulk groups (e.g., hourly, daily at midnight). Ideal for high throughput when near-real-time freshness is unnecessary.
- **Streaming Ingestion:** Individual records or micro-batches are ingested continuously within milliseconds of event generation.
- **Incremental Ingestion (Change Data Capture / CDC):** Rather than scanning entire multi-terabyte tables, CDC reads database transaction logs (e.g., Debezium reading PostgreSQL WAL) to extract only `INSERT`, `UPDATE`, and `DELETE` deltas.
- **Data Synchronization:** Maintaining bidirectional or unidirectional consistency across operational databases, data lakes, and online feature stores.

---

### 5.4 The Modern Data Architecture Pipeline
Enterprise data architectures follow a multi-zone progression (frequently called the *Medallion Architecture*):

```
+----------------------------------------------------------------------------------------------------+
|                                    ENTERPRISE DATA ARCHITECTURE                                    |
|                                                                                                    |
| [Source Systems]        [Ingestion Layer]       [Raw Lake / Bronze]       [Transformed / Silver]  |
|  - Postgres OLTP   -->   - Airbyte / Fivetran -->  - Immutable S3 Raw  -->  - Schema Validation     |
|  - Kafka Streams   -->   - Kafka Connect      -->  - Raw JSON / Parquet-->  - Deduplication         |
|  - Partner APIs    -->   - Python Ingestion   -->  - Cryptographic Hash-->  - Unit Normalization    |
|                                                                                       |            |
|                                                                                       v            |
| [Prediction Inputs]     [Serving API]          [Model Artifact]          [Feature Store / Gold]   |
|  - Real-time JSON  -->   - FastAPI Service <--- - Serialized Model  <--- - Point-in-Time Curated   |
|  - Request Payload -->   - Input Validator ---> - Scikit-Learn / GB <--- - Training Datasets      |
+----------------------------------------------------------------------------------------------------+
```

---

### 5.5 Why Raw Data Must Be Immutably Preserved
A foundational design rule of data engineering is: **Never overwrite, mutate, or discard raw ingested data.**

Raw data should be stored immutably in append-only object storage (Bronze zone) for three critical reasons:
1. **Pipeline Bug Recovery:** If a data transformation bug is discovered six months later, having the untouched raw data allows engineers to re-run the pipeline and backfill historical features accurately.
2. **Auditing & Regulatory Compliance:** In financial and healthcare applications, legal regulations (e.g., Sarbanes-Oxley, GDPR, HIPAA) mandate that organizations prove exactly what data was received and when.
3. **Unsupervised Exploratory Research:** Future feature engineering hypotheses may require raw signals that were discarded during initial aggressive pruning.

Let us build a self-contained, defensive Python ingestion engine that receives raw CSV data, generates cryptographic checksums, validates structural contracts, and writes an immutable audit record.
"""))

    # Section 5 Code
    cells.append(("code", """import os
import hashlib
import json
import time
import pandas as pd
import numpy as np

# Create clean local directories for data architecture simulation
DATA_DIR = "simulated_data_architecture"
RAW_DIR = os.path.join(DATA_DIR, "raw_bronze")
CLEANSED_DIR = os.path.join(DATA_DIR, "cleansed_silver")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANSED_DIR, exist_ok=True)

# 1. Generate synthetic raw ingestion batch (simulating incoming housing deed records)
n_records = 250
synthetic_raw_data = pd.DataFrame({
    "property_id": [f"PROP_{1000 + i}" for i in range(n_records)],
    "sq_footage": rng.integers(low=600, high=4500, size=n_records),
    "bedrooms": rng.integers(low=1, high=6, size=n_records),
    "bathrooms": rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0], size=n_records),
    "zipcode": rng.choice(["94102", "94103", "94107", "94110", "INVALID_ZIP"], size=n_records, p=[0.24, 0.24, 0.24, 0.24, 0.04]),
    "sale_price": rng.integers(low=250000, high=2200000, size=n_records),
    "ingestion_timestamp": [time.strftime("%Y-%m-%d %H:%M:%S") for _ in range(n_records)]
})

# Add intentional schema edge cases: 2% missing values
mask_missing = rng.random(n_records) < 0.02
synthetic_raw_data.loc[mask_missing, "sq_footage"] = np.nan

# 2. Write raw batch to Bronze Layer (Immutable Raw Store)
batch_filename = "batch_20261101_deed_records.csv"
raw_filepath = os.path.join(RAW_DIR, batch_filename)
synthetic_raw_data.to_csv(raw_filepath, index=False)

# Compute SHA-256 hash of raw file for cryptographic audit integrity
hasher = hashlib.sha256()
with open(raw_filepath, "rb") as f:
    hasher.update(f.read())
raw_checksum = hasher.hexdigest()

# 3. Defensive Ingestion & Sanitization Engine (Silver Layer)
def ingest_and_sanitize_batch(raw_path: str, expected_checksum: str) -> tuple[pd.DataFrame, dict]:
    # A. Verify Checksum
    h = hashlib.sha256()
    with open(raw_path, "rb") as f:
        h.update(f.read())
    if h.hexdigest() != expected_checksum:
        raise ValueError("CRITICAL: Raw data checksum mismatch! File corrupted in transit.")
        
    df_raw = pd.read_csv(raw_path)
    initial_count = len(df_raw)
    
    # B. Schema Contract Validation
    required_cols = {"property_id", "sq_footage", "bedrooms", "bathrooms", "zipcode", "sale_price"}
    missing_cols = required_cols - set(df_raw.columns)
    if missing_cols:
        raise KeyError(f"Data Contract Violation: Missing columns {missing_cols}")
        
    # C. Quarantine Invalid Records (Data Quality Gate)
    valid_zip_mask = df_raw["zipcode"].str.match(r"^\d{5}$", na=False)
    valid_sqft_mask = df_raw["sq_footage"].notna() & (df_raw["sq_footage"] > 300)
    valid_price_mask = df_raw["sale_price"].notna() & (df_raw["sale_price"] > 50000)
    
    clean_mask = valid_zip_mask & valid_sqft_mask & valid_price_mask
    df_clean = df_raw[clean_mask].copy()
    quarantined_count = initial_count - len(df_clean)
    
    # D. Save Cleansed Parquet/CSV to Silver Layer
    cleansed_path = os.path.join(CLEANSED_DIR, "cleansed_" + os.path.basename(raw_path))
    df_clean.to_csv(cleansed_path, index=False)
    
    audit_metadata = {
        "raw_file": raw_path,
        "sha256": expected_checksum,
        "total_records_ingested": initial_count,
        "records_accepted": len(df_clean),
        "records_quarantined": quarantined_count,
        "quarantine_rate_pct": round((quarantined_count / initial_count) * 100, 2),
        "cleansed_output_path": cleansed_path
    }
    return df_clean, audit_metadata

# Execute Ingestion
df_cleansed, ingestion_audit = ingest_and_sanitize_batch(raw_filepath, raw_checksum)

print("=" * 65)
print("DATA INGESTION & DATA CONTRACT SANITIZATION SUMMARY")
print("=" * 65)
print(json.dumps(ingestion_audit, indent=2))
print("=" * 65)
"""))

    # Section 6
    cells.append(("markdown", """# SECTION 6 — Batch, Streaming, and Real-Time Data Architecture

### 6.1 The Three Major ML Processing Patterns
When designing an ML system, choosing between **Batch**, **Streaming**, and **Real-Time Request-Response** determines your entire software stack, latency boundaries, and operational cost:

```
+---------------------------------------------------------------------------------------------------+
| Pattern               | Trigger                  | Ingestion Latency | Processing Engine           |
+---------------------------------------------------------------------------------------------------+
| 1. Batch              | Scheduled Cron (Daily)   | Hours to Days     | Spark, SQL, Airflow         |
| 2. Streaming          | Continuous Event Stream  | Seconds (Near-RT) | Kafka, Flink, Spark Stream  |
| 3. Real-Time (On-Dem) | Interactive HTTP/gRPC    | Milliseconds (<50)| FastAPI, Triton, Envoy, K8s |
+---------------------------------------------------------------------------------------------------+
```

---

### 6.2 Architectural Comparison Across Core Engineering Dimensions

| Architectural Dimension | Batch Processing | Streaming Processing | Real-Time Request-Response |
|---|---|---|---|
| **Processing Unit** | Bounded dataset chunks (tables/partitions). | Unbounded continuous event streams. | Individual HTTP request payload. |
| **End-to-End Latency** | Minutes to hours (high). | 100 ms to seconds (near-real-time). | Sub-50 milliseconds (ultra-low). |
| **System Throughput** | Massive parallel throughput ($10^7$ rows/hr). | High continuous throughput ($10^5$ events/sec). | Moderate concurrency (100–10,000 RPS). |
| **Infrastructure Complexity**| Low: Scheduled scripts or orchestrator jobs. | High: Distributed state, watermarks, offsets. | High: Multi-region load balancers, auto-scalers. |
| **Compute Cost** | Lowest: Ephemeral spot clusters, batch jobs. | Moderate-High: 24/7 streaming nodes. | Moderate-High: Reserved server capacity. |
| **State Management** | Trivial: Read from disk, write to disk. | Complex: Stateful sliding windows, tumbling. | Stateless: Feature cache lookups. |
| **Failure Recovery** | Simple: Re-run failed scheduled job. | Complex: Reprocess from Kafka offset checkpoint.| Simple: Instant HTTP error response & retry. |
| **Typical Use Cases** | Weekly churn scoring, demand planning. | Sensor monitoring, fraud velocity counters. | Live fraud checkout, search ranking. |

---

### 6.3 Practical Simulations: Batch vs. Event Streaming
To deeply understand these patterns without requiring heavyweight external Kafka or Spark infrastructure, let us write two native Python implementations:
1. **Batch Engine:** Reads historical transaction records in chunks, applies transformations, computes batch metrics, and writes precomputed scores.
2. **Streaming Engine:** Simulates an event queue where transactions arrive asynchronously; maintains a stateful 60-second sliding window calculating velocity features (e.g., number of purchases in the last minute) in real time.
"""))

    # Section 6 Code
    cells.append(("code", """import collections
import time
import pandas as pd
import numpy as np

# ==============================================================================
# PATTERN A: BATCH PROCESSING SIMULATION (Scheduled Bulk Scoring)
# ==============================================================================
print("1. RUNNING BATCH PROCESSING SIMULATION (Chunked Scoring)")
start_batch = time.perf_counter()

# Simulate a large batch of 5,000 records
batch_records = pd.DataFrame({
    "account_id": [f"ACC_{rng.integers(100, 300)}" for _ in range(5000)],
    "transaction_amount": rng.uniform(5.0, 1500.0, size=5000),
    "risk_score_baseline": rng.uniform(0.1, 0.9, size=5000)
})

# Process in chunks (simulating memory-constrained database batch scoring)
chunk_size = 1000
precomputed_scores = []

for chunk_idx, chunk in batch_records.groupby(np.arange(len(batch_records)) // chunk_size):
    # Vectorized batch transformation
    scored_chunk = chunk.copy()
    scored_chunk["final_risk_score"] = scored_chunk["risk_score_baseline"] * (scored_chunk["transaction_amount"] / 1000.0)
    precomputed_scores.append(scored_chunk)

df_batch_results = pd.concat(precomputed_scores, ignore_index=True)
batch_duration = time.perf_counter() - start_batch

print(f"   Batch Completed: {len(df_batch_results):,} records processed in {batch_duration*1000:.2f} ms")
print(f"   Batch Throughput: {len(df_batch_results) / batch_duration:,.0f} records/second")

# ==============================================================================
# PATTERN B: STREAMING / EVENT-DRIVEN VELOCITY AGGREGATION SIMULATION
# ==============================================================================
print("\\n2. RUNNING STREAMING / EVENT-DRIVEN ENGINE SIMULATION")
# Sliding window state: tracks timestamps of transactions per account for the last 60 seconds
class RealTimeVelocityFeatureEngine:
    def __init__(self, window_seconds: float = 60.0):
        self.window_seconds = window_seconds
        # account_id -> deque of event timestamps
        self.history = collections.defaultdict(collections.deque)
        
    def process_incoming_event(self, account_id: str, current_time: float) -> dict:
        q = self.history[account_id]
        # Evict events older than window
        cutoff = current_time - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()
            
        # Current velocity feature is current count in window
        tx_count_in_window = len(q)
        
        # Append current event
        q.append(current_time)
        
        # Return computed real-time feature vector
        return {
            "account_id": account_id,
            "current_time": current_time,
            "tx_velocity_60s": tx_count_in_window + 1, # including current
            "is_velocity_spike": (tx_count_in_window + 1) >= 4
        }

engine = RealTimeVelocityFeatureEngine(window_seconds=60.0)
simulated_clock = 1000.0 # base timestamp in seconds

# Simulate rapid-fire transactions for target account ACC_999 vs regular accounts
event_sequence = [
    ("ACC_101", simulated_clock + 0.1),
    ("ACC_999", simulated_clock + 0.2), # 1st tx
    ("ACC_102", simulated_clock + 1.0),
    ("ACC_999", simulated_clock + 5.0), # 2nd tx
    ("ACC_999", simulated_clock + 12.0),# 3rd tx
    ("ACC_999", simulated_clock + 18.0),# 4th tx -> SPIKE!
    ("ACC_999", simulated_clock + 85.0),# 5th tx -> prior events aged out!
]

print("   Streaming Event Processing Stream:")
for acc_id, ts in event_sequence:
    res = engine.process_incoming_event(acc_id, ts)
    if acc_id == "ACC_999":
        print(f"   [t={ts - 1000.0:4.1f}s] Event: {acc_id} | Velocity in 60s window: {res['tx_velocity_60s']} | Velocity Spike Flag: {res['is_velocity_spike']}")
"""))

    # Section 7
    cells.append(("markdown", """# SECTION 7 — Data Storage and Processing Architecture

### 7.1 Comparing Modern Storage Technologies
Choosing the appropriate storage layer is a balancing act between read latency, write latency, query complexity, storage cost, and consistency:

```
+---------------------------------------------------------------------------------------------------------+
| Storage Archetype      | Read Latency | Primary Query Format   | Cost per TB/mo | Ideal Use Case        |
+---------------------------------------------------------------------------------------------------------+
| Operational DB (OLTP)  | < 2 ms       | Primary Key SQL (Row)  | $150 - $300    | User auth, accounts   |
| In-Memory Cache (Redis)| < 0.5 ms     | Key-Value lookups      | $800 - $1500   | Online feature store  |
| Data Warehouse (OLAP)  | 200 ms - 5 s | Columnar SQL (Snowflake)| $25 - $40     | BI, Aggregations      |
| Data Lake (Object S3)  | 50 ms - 2 s  | Parquet / JSON files   | $20 - $25      | Bronze raw immutable  |
| Lakehouse (Delta/Iceb) | 100 ms - 3 s | ACID SQL on Parquet    | $25 - $35      | Cleaned ML feature sets|
| Offline Feature Store  | 10 s - 10 min| Time-travel SQL joins  | $30 - $50      | Training data snapshots|
+---------------------------------------------------------------------------------------------------------+
```

---

### 7.2 OLTP vs. OLAP Systems
- **OLTP (Online Transaction Processing):** Row-oriented databases (PostgreSQL, MySQL). Optimized for extreme write concurrency, row-level updates, ACID transactions, and sub-millisecond point lookups (`SELECT * FROM users WHERE user_id = '123'`). Unsuitable for machine learning training because scanning a billion rows to compute average customer spend will lock the database and crash production.
- **OLAP (Online Analytical Processing):** Column-oriented databases (Snowflake, BigQuery, ClickHouse). Optimized for scanning billions of rows across a few specific columns (`SELECT AVG(spend) FROM orders WHERE year = 2026`). Columnar compression yields 10x-50x storage savings and blazing aggregation speeds.

---

### 7.3 ETL vs. ELT Architecture
- **Traditional ETL (Extract-Transform-Load):** Data is extracted from source systems, transformed on an intermediate compute server (e.g., custom Python script), and loaded into a destination database. 
  - *Drawback:* If the transformation logic contains an error, the raw data is lost or altered, requiring complex source re-extractions.
- **Modern ELT (Extract-Load-Transform):** Raw data is extracted and immediately loaded into the Data Lake / Lakehouse without mutation. Transformations are executed downstream inside the analytical engine using SQL, dbt, or Spark.
  - *Benefit:* Raw data is preserved immutably, and transformations are fully version-controlled, testable, and re-runnable.

---

### 7.4 Architectural Pragmatism: Do You Need a Data Lake or Feature Store?
A pervasive failure mode among novice machine learning engineers is **architectural overengineering**. 

- If your enterprise processes 20,000 tabular rows per week for a sales forecast, installing Kubernetes, Apache Kafka, Apache Spark, and Feast is engineering malpractice. A single scheduled Python script querying a PostgreSQL read replica and saving to a versioned Parquet file is reliable, maintainable, and practically free.
- Conversely, if you serve 50,000 real-time fraud predictions per second across distributed payment gateways with sub-30ms latency, an in-memory Online Feature Store backed by Redis and Apache Flink is mandatory.
"""))

    return cells
