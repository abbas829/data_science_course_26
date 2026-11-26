"""
part07_leakage_splits_and_validation.py - Part 7: Temporal Leakage, Chronological Splits, TimeSeriesSplit & Point-in-Time Validation
Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering
"""

def get_cells():
    cells = []

    # Section 43: Temporal Leakage (The 8 Deadly Sins)
    cells.append(('markdown', """## Part 7: Temporal Leakage, Chronological Splits, TimeSeriesSplit & Point-in-Time Validation

---

### 27. The 8 Deadly Sins of Temporal Leakage

Temporal leakage is the most prevalent, insidious, and costly defect in production predictive analytics. It occurs when features incorporate information that **could not physically have been known at prediction time $t$**.

| # | Leakage Scenario | Why It Leaks | Correct Point-in-Time Approach |
|---|---|---|---|
| **1** | **Future Transactions** | Includes orders placed at $t+k$ to compute features at $t$. | Filter strictly to $\\mathcal{D}_{\\le t}$ prior to calculation. |
| **2** | **Next Transaction Amount** | Using forward leads (`shift(-1)`) directly exposes future intent. | Strictly restrict features to historical lags (`shift(+1)`). |
| **3** | **Full-History Spending** | `groupby().transform('sum')` assigns future lifetime revenue to day-1 orders. | Use expanding sum: `groupby().cumsum()`. |
| **4** | **Final Account Status** | Labeling a customer as "VIP" based on their 2024 tier during a 2022 transaction. | Compute tier status dynamically as of transaction timestamp. |
| **5** | **Future Cancellation Info** | Including whether an order was later cancelled when predicting shipment delay. | Only use events logged prior to the prediction timestamp. |
| **6** | **Centered / Unshifted Rolling** | `rolling(center=True)` or rolling including current row without `.shift(1)`. | Pre-shift variables with `.shift(1)` before window aggregation. |
| **7** | **Random Train/Test Split** | Training on records from October to predict records from March. | Partition strictly chronologically by calendar cutoff. |
| **8** | **Future Target Encoding** | Target-encoding categories using the global dataset mean. | Fit encoders strictly on historical training folds. |

---

### 28. Chronological Train/Validation/Test Split

#### Why Random Splitting is Dangerous
In standard machine learning, `train_test_split(shuffle=True)` is routine. In temporal data, shuffling destroys causality:
- The training set contains events from November 2024.
- The test set contains events from February 2022.
- The model memorizes macroeconomic trends, seasonal spikes, and customer trajectories from the future and tests them on the past!

#### Chronological 3-Way Partition Design
We partition our 3-year transaction history (2022–2024) into strictly disjoint temporal epochs:
1. **Training Set ($70\\%$)**: `2022-01-01` to `2023-12-31` (24 months of learning history).
2. **Validation Set ($15\\%$)**: `2024-01-01` to `2024-06-30` (6 months for tuning & threshold optimization).
3. **Out-of-Time Test Set ($15\\%$)**: `2024-07-01` to `2024-12-31` (6 months simulating true production deployment).
"""))

    # Cell: Chronological Split Code & Distribution Visualization
    cells.append(('code', """# Cell 24: Chronological Data Partitioning
train_cutoff = pd.Timestamp('2024-01-01 00:00:00')
val_cutoff   = pd.Timestamp('2024-07-01 00:00:00')

# Partition masks
train_mask = raw_df['transaction_datetime'] < train_cutoff
val_mask   = (raw_df['transaction_datetime'] >= train_cutoff) & (raw_df['transaction_datetime'] < val_cutoff)
test_mask  = raw_df['transaction_datetime'] >= val_cutoff

train_split = raw_df[train_mask]
val_split   = raw_df[val_mask]
test_split  = raw_df[test_mask]

print("Chronological Partition Summary:")
print(f"  * Train Set      : {len(train_split):,} rows ({len(train_split)/len(raw_df)*100:.1f}%) | {train_split['transaction_datetime'].min().date()} to {train_split['transaction_datetime'].max().date()}")
print(f"  * Validation Set : {len(val_split):,} rows ({len(val_split)/len(raw_df)*100:.1f}%) | {val_split['transaction_datetime'].min().date()} to {val_split['transaction_datetime'].max().date()}")
print(f"  * Test Set       : {len(test_split):,} rows ({len(test_split)/len(raw_df)*100:.1f}%) | {test_split['transaction_datetime'].min().date()} to {test_split['transaction_datetime'].max().date()}")

# Visualization 7: Chronological Train / Val / Test Partition Timeline
fig = plt.figure(figsize=(10, 3.5))
ax = fig.add_subplot(111)

# Plot horizontal bars representing the three disjoint temporal epochs
ax.broken_barh([(0, 24)], (2, 0.8), facecolors='tab:blue', edgecolors='black', label='Train (2022-2023, 24 mo)')
ax.broken_barh([(24, 6)], (2, 0.8), facecolors='tab:orange', edgecolors='black', label='Validation (H1 2024, 6 mo)')
ax.broken_barh([(30, 6)], (2, 0.8), facecolors='tab:green', edgecolors='black', label='Test (H2 2024, 6 mo)')

ax.set_ylim(1, 4)
ax.set_xlim(-1, 37)
ax.set_yticks([])
ax.set_xlabel("Elapsed Calendar Months (Starting 2022-01-01)", fontsize=11)
ax.set_title("Strict Chronological Train / Validation / Test Splitting Schema", fontsize=13, pad=12)
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()
"""))

    # Section 45 & 46: TimeSeriesSplit & Walk-Forward Validation
    cells.append(('markdown', """### 29. Time-Aware Cross-Validation: `TimeSeriesSplit` vs. Walk-Forward

#### 1. Concept: Expanding-Window Cross-Validation
Standard `KFold` randomly samples validation rows throughout the timeline. `TimeSeriesSplit` enforces temporal ordering: each successive fold uses an expanding training history to predict a forward out-of-sample block.

$$\\text{Fold 1: } \\text{Train}[0 : t_1] \\longrightarrow \\text{Validate}[t_1 : t_2]$$

$$\\text{Fold 2: } \\text{Train}[0 : t_2] \\longrightarrow \\text{Validate}[t_2 : t_3]$$

$$\\text{Fold 3: } \\text{Train}[0 : t_3] \\longrightarrow \\text{Validate}[t_3 : t_4]$$

#### 2. Concept: Walk-Forward Validation (Sliding Window)
In fast-moving environments (high-frequency trading, fast-fashion retail), behavior from 3 years ago may be obsolete. **Walk-forward sliding window validation** fixes the training window duration (e.g., exactly 12 months) and rolls both training and validation forward together.
"""))

    # Cell: TimeSeriesSplit visualization code
    cells.append(('code', """# Cell 25: TimeSeriesSplit Architecture & Visualization
n_splits = 4
tscv = TimeSeriesSplit(n_splits=n_splits)

# Visualize TimeSeriesSplit schema across timeline
fig = plt.figure(figsize=(10, 4.5))
ax = fig.add_subplot(111)

dummy_data = np.arange(100)
for fold, (tr_idx, val_idx) in enumerate(tscv.split(dummy_data)):
    # Training interval
    ax.broken_barh([(0, len(tr_idx))], (n_splits - fold - 0.35, 0.7), facecolors='tab:blue', edgecolors='black', label='Train Fold' if fold == 0 else "")
    # Validation interval
    ax.broken_barh([(len(tr_idx), len(val_idx))], (n_splits - fold - 0.35, 0.7), facecolors='tab:orange', edgecolors='black', label='Validation Fold' if fold == 0 else "")

ax.set_yticks(range(n_splits))
ax.set_yticklabels([f"Fold {n_splits - i}" for i in range(n_splits)])
ax.set_xlabel("Relative Time Sequence (%)", fontsize=11)
ax.set_title("Expanding Window Time-Series Cross-Validation (TimeSeriesSplit)", fontsize=13, pad=12)
ax.legend(loc='lower right', framealpha=0.9)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()
"""))

    # Section 47: Point-in-Time Correctness Checklist
    cells.append(('markdown', """### 30. The Point-in-Time Feature Checklist

Before promoting any temporal feature to staging or production, run through this 7-point audit checklist:

```text
[ ] 1. Temporal Reference Anchor: Is this feature calculated relative to the event timestamp t,
       rather than dataset maximum or current wall-clock time?
[ ] 2. The Shift-1 Invariant: Has the current observation been excluded (via .shift(1))
       from historical rolling and expanding windows?
[ ] 3. Ordering Invariant: Was the dataset explicitly sorted by ['entity_id', 'timestamp']
       prior to running group-level lag, shift, or cumulative operations?
[ ] 4. Lead Ban: Are all forward-looking operations (.shift(-1)) completely absent
       from the candidate feature matrix?
[ ] 5. Train-Only Fitting: Were encoders, scalers, and target summaries fitted
       EXCLUSIVELY on data strictly prior to the validation cutoff?
[ ] 6. Zero Activity vs. Missing: Are periods of zero transactions represented
       as 0.0 rather than forward-filled last known values?
[ ] 7. Timezone Alignment: Are raw timestamps stored in UTC and converted
       to local wall-clock time only for circadian behavioral features (hour of day)?
```
"""))

    return cells
