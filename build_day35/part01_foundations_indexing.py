"""
part01_foundations_indexing.py - Sections 1 to 16 for Week 6 Day 35
"""

def get_cells():
    cells = []

    # 1. Title & Roadmap Context
    cells.append(('markdown', """# WEEK 6 — DAY 35
## Phase 4: Data Analysis with Python
# Advanced NumPy — Advanced Indexing, Broadcasting, Vectorization, Memory, Performance & ML Numerical Patterns

---

### Course Roadmap Context
* **Weeks 1–2:** Python Programming Fundamentals, Data Structures, OOP, Functional Patterns
* **Weeks 3–4:** Mathematics for Data Science, Statistics, Probability, Linear Algebra, Multivariable Calculus
* **Week 5:** SQL Mastery — Fundamentals, Advanced Joins, Window Functions, Recursive CTEs, Optimization
* **Week 6 (Current):** **Phase 4 Launch — Numerical Computing with NumPy**
  * **Day 34 (Yesterday):** NumPy Fundamentals — Architecture, ndarray, Axis, Basic Indexing, Broadcasting & Core Projects
  * **Day 35 (Today):** **Advanced NumPy — Advanced Indexing, Strides, Memory Layout, C vs. F Contiguity, Einsum & ML Pipelines**
* **Weeks 7–8:** Pandas for Data Manipulation & Analytics
* **Weeks 9–26:** Machine Learning, Deep Learning, Computer Vision, NLP & Production AI Engineering

---
"""))

    # 2. Learning Objectives
    cells.append(('markdown', """## 2. Learning Objectives & Pedagogical Roadmap

Yesterday, in Day 34, you mastered fundamental array creation, dimensional collapse, basic slicing, and introductory vectorization.
Today, in Day 35, you transition from a **comfortable NumPy user to an expert numerical computing engineer**.

### Core Competencies You Will Master Today:
1. **The Advanced NumPy Memory Model:** Master how metadata, pointers, strides, byte orders, and buffer flags (`C_CONTIGUOUS`, `F_CONTIGUOUS`, `OWNDATA`, `WRITEABLE`) interact at hardware speeds.
2. **Advanced & Fancy Indexing Mechanics:** Navigate integer coordinate arrays, coordinate pairs vs. rectangular Cartesian products (`np.ix_`), and understand why advanced indexing always creates memory copies.
3. **Specialized Selection & Mutation Operators:** Wield `np.take`, `np.put`, `np.take_along_axis`, and `np.put_along_axis` for dynamic multi-axis data extraction.
4. **Multi-Condition Vectorization:** Replace nested conditional branches with `np.select` and `np.choose` for industrial-grade business logic.
5. **Advanced Tensor Broadcasting:** Internalize multi-dimensional shape compatibility rules across high-dimensional tensors and predict shapes with `np.broadcast_shapes`.
6. **SIMD Vectorization Engineering:** Systematically refactor iterative Python loops into vectorized C implementations, avoiding the synthetic wrapper overhead of `np.vectorize`.
7. **Einstein Summation Notation (`np.einsum`):** Demystify tensor contractions, batched matrix products, and inner/outer products through index subscripts.
8. **Memory-Conscious Numerical Preprocessing:** Build pure NumPy implementations of Z-score standardization, Min-Max scaling, Robust IQR scaling, and chunked pairwise distance calculations.
9. **Machine Learning Batch Pipelines:** Engineer mini-batch data loaders, train/test splitting, and vectorized linear hypotheses ($X w + b$) without external libraries.
10. **Performance Profiling & Anti-Pattern Elimination:** Diagnose 50 common advanced bugs, identify memory bottlenecks, and prevent unnecessary array materialization.
"""))

    # 3. Environment Setup
    cells.append(('markdown', """## 3. Environment Setup & Reproducible Runtime

### 1. Explanation
We configure our numerical runtime with strict reproducibility. We import NumPy, Pandas, Matplotlib, and time utilities, verifying that we are operating on modern NumPy (2.x+).
We instantiate a modern **PCG64** pseudo-random generator:
```python
rng = np.random.default_rng(42)
```
"""))

    cells.append(('code', """# Environment Setup & Version Verification
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 65)
print(f"Python Executable : {sys.executable}")
print(f"Python Version    : {sys.version.split()[0]}")
print(f"NumPy Version     : {np.__version__}")
print(f"Pandas Version    : {pd.__version__}")
print("=" * 65)

# Initialize reproducible random generator
SEED = 42
rng = np.random.default_rng(SEED)
print(f"Initialized PCG64 Random Generator with Seed = {SEED}")
"""))

    # 4. Advanced NumPy Mental Model
    cells.append(('markdown', """## 4. The Advanced NumPy Architectural Mental Model

### 1. Conceptual Hierarchy
In advanced data science and deep learning, you must view an `ndarray` not as a Python object, but as a **lightweight C-struct metadata header wrapping a raw binary buffer**:

```text
                     +---------------------------------------+
                     |         ndarray Python Wrapper        |
                     +---------------------------------------+
                                         |
         +-------------------------------+-------------------------------+
         |                                                               |
         v                                                               v
+-------------------------------+                               +-------------------------------+
|       Structural Metadata     |                               |       Contiguous RAM Buffer   |
|-------------------------------|                               |-------------------------------|
| * shape   : (N0, N1, ..., Nk) |                               | 0x7ffd0000: [00 00 00 00 ...] |
| * dtype   : float64 (8 bytes) | -- strided pointer arithmetic | 0x7ffd0008: [00 00 00 00 ...] |
| * strides : (s0, s1, ..., sk) |                               | 0x7ffd0010: [00 00 00 00 ...] |
| * flags   : C_CONTIG, OWNDATA |                               | 0x7ffd0018: [00 00 00 00 ...] |
+-------------------------------+                               +-------------------------------+
         |                                                               |
         +-------------------------------+-------------------------------+
                                         |
                                         v
                     +---------------------------------------+
                     |          Execution Engine             |
                     |---------------------------------------|
                     | * SIMD Vectorization (AVX-512, NEON)  |
                     | * Zero-Copy Broadcasting (0-strides)  |
                     | * BLAS / LAPACK Matrix Acceleration   |
                     | * Strided View Slicing                |
                     +---------------------------------------+
```

### 2. The Golden Rule of Advanced NumPy:
> **An array's shape and layout are merely an interpretation of its byte strides.**
> You can reshape, transpose, slice, and broadcast arrays in $O(1)$ constant time without touching or moving a single byte in RAM, simply by modifying the metadata strides!
"""))

    # 5. Advanced Indexing
    cells.append(('markdown', """## 5. Advanced Indexing vs. Basic Slicing: Views vs. Copies

### 1. Explanation: The Critical Architectural Distinction
NumPy divides indexing into two mutually exclusive regimes:
1. **Basic Indexing (Slicing):** Occurs when indexing with integers, slices (`start:stop:step`), or `None` (`np.newaxis`).
   * **Memory Guarantee:** ALWAYS returns a **VIEW** sharing the parent array's memory buffer. Modifying elements mutates the original data.
2. **Advanced (Fancy) Indexing:** Occurs when indexing with **integer arrays, lists of integers, or boolean masks**.
   * **Memory Guarantee:** ALWAYS returns a **DEEP COPY**! NumPy must allocate a brand-new contiguous buffer because the requested indices may be non-monotonic, repeated, or scattered irregularly across RAM.
"""))

    cells.append(('code', """# Empirical Verification: Basic Slicing (View) vs. Fancy Indexing (Copy)
base_data = np.array([10, 20, 30, 40, 50, 60])

# Basic Slicing -> VIEW
slice_view = base_data[1:4]

# Fancy Indexing -> COPY
fancy_copy = base_data[[1, 2, 3]]

print("Original Array        :", base_data)
print("slice_view.base is base_data :", slice_view.base is base_data, "(Shared Memory View)")
print("fancy_copy.base is base_data :", fancy_copy.base is base_data, "(Independent Deep Copy)")

# Mutate both and observe effect on base_data
slice_view[0] = 999
fancy_copy[1] = 777

print("\\nAfter mutating slice_view[0] = 999 and fancy_copy[1] = 777:")
print("Base Array Post-Mutation    :", base_data)
print("slice_view                  :", slice_view)
print("fancy_copy                  :", fancy_copy)
"""))

    # 6. Integer Array Indexing
    cells.append(('markdown', """## 6. Integer Array Indexing & 2D Coordinate Pair Selection

### 1. Explanation
When you pass arrays of integers as indices:
```python
result = arr[index_array]
```
The output array acquires the **exact shape of the index array**, populated by the elements located at those indices.

### 2. 2D Coordinate Selection vs. Slicing
In a 2D matrix, a common beginner misconception is assuming `matrix[[0, 2], [1, 3]]` extracts a 2x2 submatrix.
**It does NOT!**
Instead, NumPy pairs the index arrays element-by-element to extract individual coordinate points:
* Point 0: `(row 0, col 1)`
* Point 1: `(row 2, col 3)`
Resulting shape: `(2,)`.
"""))

    cells.append(('code', """# Integer Coordinate Selection in 2D Space
matrix = np.array([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
    [90, 100, 110, 120]
])

print("2D Source Matrix (Shape 3x4):\\n", matrix)

# 1D selection: Extracting row 0, row 2
row_selection = matrix[[0, 2]]
print("\\nSelected Rows [0, 2] (Shape 2x4):\\n", row_selection)

# Coordinate Pair Selection: Extracting (0, 1) and (2, 3)
row_coords = np.array([0, 2])
col_coords = np.array([1, 3])
coord_elements = matrix[row_coords, col_coords]

print("\\nCoordinate Extraction matrix[[0, 2], [1, 3]]:")
print("  * Coordinate (0, 1) ->", matrix[0, 1])
print("  * Coordinate (2, 3) ->", matrix[2, 3])
print("Extracted Array Result:", coord_elements, "| Result Shape:", coord_elements.shape)
"""))

    # 7. Selecting Rows & Columns
    cells.append(('markdown', """## 7. Selecting Arbitrary Rows and Column Subsets

### 1. Explanation
In data science, we frequently re-order, shuffle, or sub-sample tabular feature matrices:
* Selecting specific observation rows (e.g. bootstrapping, stratification).
* Selecting specific feature columns (e.g. feature selection, dropping collinear attributes).
"""))

    cells.append(('code', """# Arbitrary Row & Column Selection on Diagnostic Records
# 6 patients x 4 features [Age, Systolic_BP, Glucose, BMI]
X = np.array([
    [25, 120, 85, 22.4],  # Patient 0
    [64, 145, 130, 31.2], # Patient 1
    [42, 118, 92, 24.1],  # Patient 2
    [71, 160, 145, 29.8], # Patient 3
    [33, 115, 78, 21.0],  # Patient 4
    [55, 138, 110, 27.5]  # Patient 5
])

print("Diagnostic Feature Matrix X (Shape 6x4):\\n", X)

# Select Patients [1, 3, 5] (High-risk elderly cohort)
elderly_idx = np.array([1, 3, 5])
X_elderly = X[elderly_idx]
print("\\nElderly Cohort Rows [1, 3, 5]:\\n", X_elderly)

# Select specific features: Age (col 0) and Glucose (col 2) for all selected rows
features_idx = np.array([0, 2])
X_subfeatures = X[elderly_idx[:, np.newaxis], features_idx]
print("\\nSubmatrix [Elderly Rows x Features (Age, Glucose)]:\\n", X_subfeatures)
"""))

    # 8. Selecting Row/Column Pairs vs np.ix_
    cells.append(('markdown', """## 8. Coordinate Pairs vs. Cartesian Subgrids: `np.ix_()`

### 1. The Cross-Product Problem
If you pass two 1D integer index arrays $R$ and $C$ of length $K$:
* `matrix[R, C]` extracts $K$ discrete points along the diagonal of coordinates: $(R_0, C_0), (R_1, C_1), \\dots$
* But what if you want the full **Cartesian product submatrix** of all rows in $R$ intersecting all columns in $C$?

### 2. The Solution: `np.ix_()`
`np.ix_()` converts 1D sequences into 2D broadcastable index arrays:
* Row array of shape $(M,)$ becomes $(M, 1)$
* Column array of shape $(N,)$ becomes $(1, N)$
Broadcasting them together selects the full $M \\times N$ rectangular cross-section!
"""))

    cells.append(('code', """# Cartesian Grid Extraction: matrix[np.ix_(rows, cols)]
grid = np.arange(10, 260, 10).reshape(5, 5)
print("5x5 Matrix:\\n", grid)

target_rows = np.array([0, 2, 4])
target_cols = np.array([1, 3])

# Anti-pattern / Mistake: direct indexing attempts coordinate pairing
try:
    bad_attempt = grid[target_rows, target_cols]
except IndexError as e:
    print("\\nDirect indexing grid[target_rows, target_cols] FAILS because lengths mismatch (3 != 2):", e)

# The correct industrial solution: np.ix_()
ix_rows, ix_cols = np.ix_(target_rows, target_cols)
print(f"\\nnp.ix_ transformed shapes: rows={ix_rows.shape}, cols={ix_cols.shape}")

sub_grid = grid[np.ix_(target_rows, target_cols)]
print("Extracted 3x2 Rectangular Cross-Section:\\n", sub_grid)
"""))

    # 9. Mixing Boolean and Integer Indexing
    cells.append(('markdown', """## 9. Combining Boolean Masks with Integer Array Indexing

### 1. Explanation
Real-world data science queries often combine a **boolean condition along one axis** with an **explicit integer selection along another axis**:
* Select all patients whose Systolic BP exceeds $130$ (Boolean filter across rows), but extract only features `[Glucose, BMI]` (Integer selection across columns).
"""))

    cells.append(('code', """# Combining Boolean Row Filtering with Integer Column Extraction
# Features: [Age, Systolic_BP, Glucose, BMI]
patient_data = np.array([
    [25, 120, 85, 22.4],
    [64, 145, 130, 31.2],
    [42, 118, 92, 24.1],
    [71, 160, 145, 29.8],
    [33, 115, 78, 21.0],
    [55, 138, 110, 27.5]
])

# Step 1: Boolean mask for hypertension (BP > 130) along rows
hypertension_mask = patient_data[:, 1] > 130

# Step 2: Target columns: Glucose (col 2) and BMI (col 3)
target_feature_cols = np.array([2, 3])

# Combined selection:
hypertension_metabolic = patient_data[hypertension_mask][:, target_feature_cols]

print("Hypertension Mask  :", hypertension_mask)
print("Hypertensive Patients [Glucose, BMI]:\\n", hypertension_metabolic)
"""))

    # 10. Advanced Assignment
    cells.append(('markdown', """## 10. Advanced In-Place Assignment & Value Modification

### 1. Explanation
While advanced indexing creates a copy when reading data, **advanced assignment mutates the source array directly in-place**:
```python
arr[index_array] = new_values
arr[boolean_mask] = new_values
```
NumPy maps the assigned values directly to the computed memory offsets without allocating intermediate parent arrays.
"""))

    cells.append(('code', """# Advanced In-Place Assignment
data_matrix = np.arange(12).reshape(3, 4).astype(np.float64)
print("Original Matrix:\\n", data_matrix)

# 1. Update specific coordinates in-place
coords_r = np.array([0, 2])
coords_c = np.array([1, 3])
data_matrix[coords_r, coords_c] = -99.0
print("\\nAfter assigning -99.0 to coords (0,1) and (2,3):\\n", data_matrix)

# 2. Vectorized Feature Modification: Scale column 0 by 10 for all rows
data_matrix[:, 0] *= 10.0
print("\\nAfter multiplying Column 0 by 10 in-place:\\n", data_matrix)
"""))

    # 11. np.take()
    cells.append(('markdown', """## 11. Array Extraction via `np.take()`

### 1. Explanation
`np.take(a, indices, axis=None)` extracts elements from an array along an explicit axis.
* If `axis=None`: Treats the array as a flattened 1D array.
* If `axis=k`: Extracts slices along dimension $k$.

### 2. `np.take` vs. Fancy Indexing:
`np.take` is often cleaner than fancy indexing when writing generic, dimension-agnostic library code where the axis is passed dynamically as a variable.
"""))

    cells.append(('code', """# np.take Demonstrations
arr_2d = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90],
    [100, 110, 120]
])
print("Source Array (4x3):\\n", arr_2d)

# Extract rows 0 and 2 (axis=0)
rows_extracted = np.take(arr_2d, indices=[0, 2], axis=0)
print("\\nnp.take(axis=0, indices=[0, 2]):\\n", rows_extracted)

# Extract columns 0 and 2 (axis=1)
cols_extracted = np.take(arr_2d, indices=[0, 2], axis=1)
print("\\nnp.take(axis=1, indices=[0, 2]):\\n", cols_extracted)

# Flat extraction (axis=None)
flat_extracted = np.take(arr_2d, indices=[1, 5, 8], axis=None)
print("\\nnp.take(axis=None, indices=[1, 5, 8]):", flat_extracted)
"""))

    # 12. np.put()
    cells.append(('markdown', """## 12. In-Place Flat Modification via `np.put()`

### 1. Explanation
`np.put(a, indices, values)` modifies elements of an array in-place, treating the array as flattened.
* If `values` has fewer elements than `indices`, it repeats/cycles through `values`.
* **Use Case:** High-performance buffer modification when working with linear memory offsets or low-level algorithms.
"""))

    cells.append(('code', """# np.put Demonstration
arr = np.zeros((3, 3), dtype=np.int32)
print("Initial Zeros Matrix:\\n", arr)

# Set flat indices 0, 4, 8 (the main diagonal) to 99
np.put(arr, [0, 4, 8], 99)
print("\\nAfter np.put(arr, [0, 4, 8], 99):\\n", arr)
"""))

    # 13. np.take_along_axis()
    cells.append(('markdown', """## 13. Dynamic Index Selection: `np.take_along_axis()`

### 1. Explanation: The Dynamic Index Problem
Suppose you have a 2D matrix of scores, and you compute `best_col_idx = np.argmax(scores, axis=1)` to find the top exam for each student.
`best_col_idx` is a 1D vector containing a different column index for every row: e.g. `[2, 0, 1, 2]`.
How do you extract those specific values?
* Standard indexing `scores[:, best_col_idx]` fails because it broadcasts the entire index vector across all rows!
* **`np.take_along_axis()`** solves this cleanly by indexing 1D slices along a designated axis using a matching coordinate tensor!
"""))

    cells.append(('code', """# np.take_along_axis Demonstration: Extracting Top Exam Scores
# 4 students (rows) x 3 exams (columns)
exam_scores = np.array([
    [75, 88, 92],  # Student 0: Best is Exam 2 (92)
    [95, 82, 70],  # Student 1: Best is Exam 0 (95)
    [60, 89, 72],  # Student 2: Best is Exam 1 (89)
    [84, 81, 98]   # Student 3: Best is Exam 2 (98)
])

print("Exam Scores (4 students x 3 exams):\\n", exam_scores)

# Step 1: Find best exam index per student (axis=1)
# keepdims=True is MANDATORY for take_along_axis!
top_exam_indices = np.argmax(exam_scores, axis=1, keepdims=True)
print("\\nTop Exam Column Index per Student (Shape 4x1):\\n", top_exam_indices)

# Step 2: Extract top score values using np.take_along_axis
top_scores = np.take_along_axis(exam_scores, top_exam_indices, axis=1)
print("\\nExtracted Top Scores via np.take_along_axis (Shape 4x1):\\n", top_scores)
"""))

    # 14. np.put_along_axis()
    cells.append(('markdown', """## 14. Dynamic Mutation: `np.put_along_axis()`

### 1. Explanation
`np.put_along_axis(arr, indices, values, axis)` complements `take_along_axis` by writing values into an array at 1D coordinate offsets that vary per slice.
* **Use Case:** Zeroing out the highest-performing feature or masking out top-ranked anomalies dynamically per row.
"""))

    cells.append(('code', """# np.put_along_axis: Masking Out the Highest Score per Student
scores_copy = exam_scores.copy()
print("Scores Before Masking:\\n", scores_copy)

# Zero out each student's highest score dynamically
np.put_along_axis(scores_copy, top_exam_indices, values=0, axis=1)
print("\\nScores After Setting Each Student's Top Exam to 0:\\n", scores_copy)
"""))

    # 15. np.select()
    cells.append(('markdown', """## 15. Multi-Condition Vectorized Classification: `np.select()`

### 1. Explanation: Beyond Binary `np.where()`
While `np.where()` handles binary `if-else` branching, real-world business logic requires evaluating **multiple mutually exclusive conditions**:
```text
Score >= 80  --> 'Excellent'
Score >= 60  --> 'Good'
Score >= 40  --> 'Average'
Otherwise    --> 'Poor'
```
Instead of unreadable nested `np.where()` statements, **`np.select(condlist, choicelist, default=...)`** evaluates a list of boolean masks sequentially and selects the corresponding branch in vectorized C.
"""))

    cells.append(('code', """# np.select Multi-Tier Classification Demonstration
scores = np.array([92, 78, 55, 38, 81, 64, 42, 19])
print("Student Scores:", scores)

# Define conditions in priority order
conditions = [
    scores >= 80,
    scores >= 60,
    scores >= 40
]

# Define corresponding outputs
choices = [
    "Tier 1: Excellent",
    "Tier 2: Good",
    "Tier 3: Average"
]

# Vectorized multi-branch classification
classifications = np.select(conditions, choices, default="Tier 4: Poor")

print("\\nMulti-Condition Classifications (np.select):")
for s, c in zip(scores, classifications):
    print(f"  Score {s:2d} -> {c}")
"""))

    # 16. np.choose()
    cells.append(('markdown', """## 16. Integer Index Mapping: `np.choose()`

### 1. Explanation: `np.choose()` vs. `np.select()`
* **`np.select()`**: Takes a list of **boolean condition masks** and chooses from corresponding values.
* **`np.choose()`**: Takes an array of **integer index codes** ($0, 1, 2, \\dots, K-1$) and pulls elements from a list of $K$ choice arrays or scalars.
* **Constraint:** Integer codes must satisfy $0 \\le \\text{code} < K$, otherwise an `IndexError` is raised.
"""))

    cells.append(('code', """# np.choose Demonstration
# Customer loyalty status codes: 0=Bronze, 1=Silver, 2=Gold
customer_codes = np.array([0, 2, 1, 1, 0, 2, 0])

# Choice array of discount percentages
# Choice 0: 0% discount, Choice 1: 10% discount, Choice 2: 25% discount
discounts = np.choose(customer_codes, choices=[0.00, 0.10, 0.25])

print("Customer Loyalty Codes :", customer_codes)
print("Allocated Discount Rate:", discounts)
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 01 loaded successfully with {len(cells)} cells.")
