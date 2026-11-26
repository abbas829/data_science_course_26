"""
part01_foundations_series.py - Sections 1 to 9 for Week 6 Day 37
Pandas Foundations — Series, DataFrames, Indexing, Selection, Filtering & Dataset Exploration
"""

def get_cells():
    cells = []

    # Title & Roadmap
    cells.append(('markdown', """# WEEK 6 — DAY 37
## Phase 4: Data Analysis with Python
# Pandas Foundations — Series, DataFrames, Indexing, Selection, Filtering & Dataset Exploration

---

### Course Roadmap Context
* **Weeks 1–2:** Python Programming Foundations, Data Structures, OOP, Functional Patterns
* **Weeks 3–4:** Mathematics for Data Science — Probability, Statistics, Linear Algebra, Calculus
* **Week 5:** SQL Mastery — Analytical Queries, Window Functions, Recursive CTEs & Database Performance
* **Week 6 (Current):** **Phase 4 Launch — Data Analysis with Python**
  * **Days 34–35:** NumPy Architecture, Strides, Advanced Indexing, Einsum & Memory Layouts
  * **Day 36:** NumPy for Real-World Data Science — Statistics, Outliers, Distributions, Feature Engineering & Simulation
  * **Day 37 (Today):** **Pandas Foundations — Series, DataFrames, Indexing, Selection, Filtering & Dataset Exploration**
* **Week 7:** Advanced Pandas — GroupBy, Reshaping, Merging, Time Series & Feature Analytics
* **Weeks 8–26:** Data Visualization, Machine Learning, Deep Learning, MLOps & Production AI Systems

---
"""))

    # Section 1: Day 37 Learning Objectives
    cells.append(('markdown', """## 1. Day 37 Learning Objectives

In Days 34–36, you established complete mastery over low-level numerical computing with NumPy: contiguous memory buffers, strided multidimensional arrays (`ndarray`), vectorized broadcasting, and mathematical transformations.

Today marks your decisive transition from **numerical computing** to **real-world tabular data analysis**. Real-world data is rarely a pristine homogeneous matrix of numbers: it is messy, heterogeneous, labeled, missing entries, structured across rows and columns, and filled with business semantics.

```text
       NumPy (Raw Numerical Arrays)
                   ↓
      Pandas (Labeled Tabular Analysis)
                   ↓
  Real-World Tabular Data Science & ML
```

### Core Competencies You Will Master Today:
1. **The Pandas Data Model:** Understand why Pandas exists, how it sits on top of NumPy, and how explicit axis labels transform analysis.
2. **Pandas Series:** Master 1D labeled structures, data alignment, attributes (`values`, `index`, `dtype`, `name`), and label-based vs. positional indexing.
3. **Pandas DataFrames:** Master 2D labeled tables, column and row models, structural attributes (`shape`, `dtypes`, `info()`, `describe()`).
4. **Dataset Inspection & Exploration:** Implement a professional 10-step exploratory workflow to diagnose any unfamiliar dataset systematically.
5. **Precise Indexing & Selection:** Eliminate index confusion forever by mastering `.loc[]` (label-based) vs. `.iloc[]` (position-based).
6. **Vectorized Boolean Filtering:** Compose complex logical masks using bitwise `&`, `|`, `~`, `.isin()`, `.between()`, and `.query()`.
7. **Sorting & Index Management:** Sort by values, sort by index, set custom keys, and safely reset indices without index corruption.
8. **Column Mutation & Engineering:** Create derived business metrics, safely modify columns, rename axes, and drop unnecessary features without triggering `SettingWithCopyWarning`.
9. **Data Type Diagnostics & Casting:** Inspect dtypes, convert using `pd.to_numeric()` with error coercion, and manage memory with categorical types.
10. **File I/O Foundations:** Robustly ingest and export CSV and Excel files using `pd.read_csv()`, `pd.read_excel()`, `df.to_csv()`, and `pathlib.Path`.
"""))

    # Section 2: Teaching Philosophy
    cells.append(('markdown', """## 2. Teaching Philosophy & Pedagogical Contract

In this course, syntax is never taught in isolation. Memorizing function names without understanding the underlying problem leads to brittle knowledge and debugging paralysis.

Every core concept in this notebook adheres strictly to the **10-Step Pedagogical Blueprint**:

$$\\text{Concept} \\longrightarrow \\text{Why It Exists} \\longrightarrow \\text{Mental Model} \\longrightarrow \\text{Syntax} \\longrightarrow \\text{Small Example} \\longrightarrow \\text{Real Dataset Example} \\longrightarrow \\text{Practice} \\longrightarrow \\text{Solution} \\longrightarrow \\text{Common Mistakes} \\longrightarrow \\text{Expert Note}$$

> [!IMPORTANT]
> **No Magic, No Guesswork:** When Pandas does something surprising—like introducing `NaN` when adding two Series, or raising a `SettingWithCopyWarning`—we will inspect the underlying pointers, axis labels, and memory model so you always know *why* it happened and *how* to write robust production code.
"""))

    # Section 3: Start with the Big Picture
    cells.append(('markdown', """## 3. The Big Picture: Python Data Science Ecosystem

To appreciate Pandas, you must see where it fits inside the end-to-end Python scientific computing stack:

```text
                    ┌─────────────────────────────────────────────────┐
                    │               Scikit-Learn / PyTorch            │
                    │           (Machine Learning & Deep Learning)    │
                    └────────────────────────▲────────────────────────┘
                                             │ Feature Matrices & Targets
                    ┌────────────────────────┴────────────────────────┐
                    │            Matplotlib / Seaborn / Plotly        │
                    │               (Visual Analytics & EDA)          │
                    └────────────────────────▲────────────────────────┘
                                             │ Clean Labeled Data
                    ┌────────────────────────┴────────────────────────┐
                    │                     PANDAS                      │
                    │       (Tabular Data Manipulation, Cleaning,     │
                    │         Alignment, Reshaping & I/O Engine)      │
                    └────────────────────────▲────────────────────────┘
                                             │ Vectorized Math & Buffers
                    ┌────────────────────────┴────────────────────────┐
                    │                      NUMPY                      │
                    │        (Contiguous ndarray Memory, SIMD,        │
                    │           Linear Algebra, Broadcasting)         │
                    └────────────────────────▲────────────────────────┘
                                             │ Core Types & Protocols
                    ┌────────────────────────┴────────────────────────┐
                    │               Standard Python Runtime           │
                    │            (CPython, Garbage Collector)         │
                    └─────────────────────────────────────────────────┘
```

### Structural Comparison: NumPy Array vs. Pandas Series vs. Pandas DataFrame

| Dimension | NumPy `ndarray` | Pandas `Series` | Pandas `DataFrame` |
| :--- | :--- | :--- | :--- |
| **Dimensions** | $N$-dimensional ($1\\text{D}, 2\\text{D}, \\dots, N\\text{D}$) | $1$-dimensional ($1\\text{D}$) | $2$-dimensional ($2\\text{D}$) |
| **Data Types** | Strictly homogeneous (single `dtype`) | Homogeneous per Series | Heterogeneous across columns |
| **Row Index** | Implicit integer positions ($0, 1, \\dots, N-1$) | Explicit labeled `Index` (integers, strings, dates) | Explicit labeled `Index` (shared across columns) |
| **Column Index** | None (accessed by integer axis 1) | Optional `name` attribute | Explicit labeled `columns` index |
| **Label Alignment** | None (raises error if shapes differ) | **Automatic alignment** by index labels | **Automatic alignment** by index AND columns |
| **Missing Data** | `np.nan` (floats only) or masked arrays | Built-in support (`NaN`, `None`, `pd.NA`, `NaT`) | Built-in support across all data types |
| **Primary Purpose** | Fast numerical linear algebra & array math | Labeled 1D feature / statistical variable | Labeled tabular database / analytical dataset |
"""))

    # Section 4: Pandas Mental Model
    cells.append(('markdown', """## 4. The Pandas Mental Model

A Pandas DataFrame is **not** simply a 2D NumPy array.

A DataFrame is conceptually an **ordered dictionary of Pandas Series**, where each Series represents a column, and all Series share an identical **Index** (row labels):

```text
                                 Columns Index
                       "Name"        "Age"       "Salary"
                     (object/str)   (int64)      (float64)
                   ┌─────────────┬───────────┬─────────────┐
        Row 0  ──► │ Ali         │ 25        │ 50000.0     │
  Row   Row 1  ──► │ Sara        │ 29        │ 65000.0     │
  Index Row 2  ──► │ Ahmed       │ 31        │ 72000.0     │
        Row 3  ──► │ Ayesha      │ 24        │ 58000.0     │
                   └─────────────┴───────────┴─────────────┘
                          ▲           ▲             ▲
                          │           │             │
                    pd.Series 1   pd.Series 2   pd.Series 3
```

### Core Anatomy of a DataFrame:
1. **Values (`df.values` / `to_numpy()`):** The underlying 2D array of data.
2. **Row Index (`df.index`):** Explicit labels for each row (by default integers $0, 1, 2, \\dots$, but can be strings, dates, or hierarchical).
3. **Column Index (`df.columns`):** Explicit labels for each column.
4. **Data Types (`df.dtypes`):** Each column has its own explicit data type, allowing strings, integers, floats, booleans, and datetimes in the same table.
"""))

    # Section 5: Import Pandas
    cells.append(('markdown', """## 5. Importing Pandas and Environment Verification

By universal community convention established over 15 years, Pandas is imported with the alias `pd`:

```python
import pandas as pd
import numpy as np
```

Let us import the libraries and inspect the runtime version.
"""))

    cells.append(('code', """import pandas as pd
import numpy as np
import sys

print(f"Python Version : {sys.version.split()[0]}")
print(f"NumPy Version  : {np.__version__}")
print(f"Pandas Version : {pd.__version__}")

# Verify basic pandas object creation
test_s = pd.Series([10, 20, 30], index=['a', 'b', 'c'])
print("\\nSanity Check Series:")
print(test_s)
"""))

    # Section 6: Pandas Series Deep Dive
    cells.append(('markdown', """## 6. Pandas Series: The Fundamental Building Block

A **Pandas Series** is a one-dimensional labeled array capable of holding data of any type (integers, strings, floating point numbers, Python objects).

### Creating a Series from Various Sources:
1. **Python List:** Default integer index $0, 1, \\dots, N-1$ assigned.
2. **NumPy 1D Array:** Retains original buffer; wraps it with an explicit index.
3. **Python Dictionary:** Dictionary keys automatically become the Series index; dictionary values become the data.
4. **Scalar Value:** Replicated across a specified custom index.

Let us inspect the 4 creation methods and analyze their attributes: `values`, `index`, `dtype`, and `name`.
"""))

    cells.append(('code', """# 1. From Python List
s_list = pd.Series([100, 250, 475, 890], name="list_series")

# 2. From NumPy Array
np_arr = np.array([3.14, 2.718, 1.414, 1.732], dtype=np.float64)
s_numpy = pd.Series(np_arr, name="math_constants")

# 3. From Python Dictionary (keys -> index, values -> data)
capital_dict = {"Pakistan": "Islamabad", "Japan": "Tokyo", "Germany": "Berlin", "Canada": "Ottawa"}
s_dict = pd.Series(capital_dict, name="capitals")

# 4. From Scalar with explicit Index
s_scalar = pd.Series(99.9, index=['q1', 'q2', 'q3', 'q4'], name="target_kpi")

print("--- Series from List ---")
print(s_list)
print("\\n--- Series from Dictionary ---")
print(s_dict)
print("\\n--- Series from Scalar ---")
print(s_scalar)

print("\\n--- Key Attributes of s_dict ---")
print(f"Index    : {s_dict.index}")
print(f"Values   : {s_dict.values} (Type: {type(s_dict.values)})")
print(f"Dtype    : {s_dict.dtype}")
print(f"Name     : {s_dict.name}")
print(f"Shape    : {s_dict.shape}")
print(f"Size     : {s_dict.size}")
"""))

    # Section 7: Custom Series Index
    cells.append(('markdown', """## 7. Custom Series Index: Label-Based vs. Positional Access

When working with a Series with a custom index, you can query elements by **label** or by **integer position**.

Consider exam scores for four students:
```python
scores = pd.Series([85, 90, 72, 95], index=["Ali", "Sara", "Ahmed", "Ayesha"], name="data_science_scores")
```

### Two Access Paradigms:
* **Label-based access (`.loc[]` or direct index):** Access by student name (`scores["Ali"]` or `scores.loc["Ali"]`).
* **Positional access (`.iloc[]`):** Access by 0-based sequential offset (`scores.iloc[0]` is the first student).

> [!CAUTION]
> In legacy Pandas code, direct indexing `scores[0]` worked ambiguously. In modern Pandas, you should **always** use `.loc[]` for labels and `.iloc[]` for integer positions to prevent subtle bugs when the index itself contains integers!
"""))

    cells.append(('code', """scores = pd.Series(
    [85, 90, 72, 95],
    index=["Ali", "Sara", "Ahmed", "Ayesha"],
    name="exam_score"
)

print("Original Scores Series:")
print(scores)

# Label-based retrieval
print(f"\\nScore for Sara (label access): {scores['Sara']}")
print(f"Score for Sara (.loc access)  : {scores.loc['Sara']}")

# Positional retrieval
print(f"First student (.iloc[0])      : {scores.iloc[0]} ({scores.index[0]})")
print(f"Last student (.iloc[-1])      : {scores.iloc[-1]} ({scores.index[-1]})")

# Multi-label selection
print("\\nSubset selection (Ali & Ayesha):")
print(scores.loc[["Ali", "Ayesha"]])

# Slicing with labels (NOTE: Endpoint IS INCLUDED in label slicing!)
print("\\nLabel slice 'Ali':'Ahmed' (Ahmed is INCLUDED):")
print(scores.loc["Ali":"Ahmed"])

# Slicing with integer positions (NOTE: Endpoint is EXCLUDED, standard Python rule!)
print("\\nPositional slice 0:2 (Index 2 is EXCLUDED):")
print(scores.iloc[0:2])
"""))

    # Section 8: Series Operations
    cells.append(('markdown', """## 8. Series Operations: Vectorization, Filtering, and Aggregation

Because Pandas Series wraps a NumPy buffer underneath, all operations are **vectorized**:
* Arithmetic operations operate element-wise across all items in parallel without Python `for` loops.
* Comparisons produce a **Boolean Series** with the exact same index labels.
* Statistical aggregations (`mean()`, `median()`, `std()`, `min()`, `max()`) reduce the Series to a scalar while automatically skipping missing (`NaN`) values.

Notice how Pandas **preserves index labels** throughout all transformations.
"""))

    cells.append(('code', """# Vectorized arithmetic (curve grades by 5% + 2 bonus points)
curved_scores = (scores * 1.05) + 2
print("Curved Scores (Labels preserved):")
print(curved_scores)

# Boolean filtering (find students scoring >= 90)
high_achievers_mask = scores >= 90
print("\\nBoolean Mask:")
print(high_achievers_mask)

print("\\nFiltered High Achievers:")
print(scores[high_achievers_mask])

# Aggregations
print("\\n--- Statistical Summary ---")
print(f"Mean Score   : {scores.mean():.2f}")
print(f"Median Score : {scores.median():.2f}")
print(f"Std Dev      : {scores.std():.2f}")
print(f"Min Score    : {scores.min()} ({scores.idxmin()})")
print(f"Max Score    : {scores.max()} ({scores.idxmax()})")

# Sorting values vs index
print("\\nSorted by Score Descending:")
print(scores.sort_values(ascending=False))
"""))

    # Section 9: Series Alignment
    cells.append(('markdown', """## 9. Series Label Alignment: The Superpower and the Trap

In NumPy, adding two 1D arrays requires them to have the exact same length or compatible broadcastable shapes. If array `a` has length 4 and array `b` has length 4, NumPy adds `a[0] + b[0]`, `a[1] + b[1]`, etc., completely oblivious to what each index represents.

In Pandas, **operations align on index labels, NOT on position!**

When you compute `s1 + s2`:
1. Pandas computes the **union** of the index labels from both Series.
2. For every matching label present in both, it computes the sum.
3. For any label present in one Series but missing in the other, it inserts **`NaN`** (Not a Number) because the result of `value + undefined` is mathematically undefined.

Let us observe this fundamental mechanism in action:
"""))

    cells.append(('code', """# Series 1: Q1 Revenue for products
q1_sales = pd.Series([120, 300, 450], index=["Laptops", "Smartphones", "Tablets"])

# Series 2: Q2 Revenue (includes "Smartwatches", but missing "Tablets")
q2_sales = pd.Series([150, 380, 95], index=["Smartphones", "Laptops", "Smartwatches"])

print("--- Q1 Sales ---")
print(q1_sales)
print("\\n--- Q2 Sales ---")
print(q2_sales)

# Automatic label alignment
total_sales = q1_sales + q2_sales
print("\\n--- Total Sales (q1_sales + q2_sales) ---")
print(total_sales)

# Explanation of alignment:
# - "Laptops": 120 + 380 = 500.0 (Matched!)
# - "Smartphones": 300 + 150 = 450.0 (Matched even though order differed!)
# - "Smartwatches": NaN + 95 = NaN (Missing in Q1!)
# - "Tablets": 450 + NaN = NaN (Missing in Q2!)

# Professional Solution: using .add() with fill_value=0
clean_total = q1_sales.add(q2_sales, fill_value=0.0)
print("\\n--- Clean Total using .add(fill_value=0.0) ---")
print(clean_total)
"""))

    return cells
