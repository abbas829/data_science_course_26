"""
part01_foundations.py - Sections 1 to 7 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 1. Title & Header
    cells.append(('markdown', """# WEEK 6 — DAY 34
## Phase 4: Data Analysis with Python
# NumPy Fundamentals — Complete Study + Hands-On Practice

---

### Course Roadmap Context
* **Weeks 1–2:** Python Programming Fundamentals, Data Structures, OOP, Functional Patterns
* **Weeks 3–4:** Mathematics for Data Science, Statistics, Probability, Linear Algebra, Multivariable Calculus
* **Week 5:** SQL Mastery — Fundamentals, Advanced Joins, Window Functions, Recursive CTEs, Optimization
* **Week 6 (Current):** **Phase 4 Launch — Numerical Computing with NumPy**
  * **Day 34 (Today):** NumPy Fundamentals — Architecture, ndarray, Axis, Indexing, Vectorization, Broadcasting & Projects
  * **Day 35 (Tomorrow):** Advanced NumPy — Strides, Memory Layout, Fancy Indexing, Einsum & High-Performance Computing
* **Weeks 7–8:** Pandas for Data Manipulation & Analytics
* **Weeks 9–26:** Exploratory Data Analysis, Machine Learning, Deep Learning, MLOps & Generative AI

---
"""))

    # 2. Learning Objectives
    cells.append(('markdown', """## 2. Learning Objectives & Pedagogical Roadmap

By the conclusion of this study module, you will have developed an industrial-grade understanding of **NumPy (Numerical Python)**. You will understand not merely the syntax of API calls, but the underlying C-memory architecture, cache dynamics, vectorization mechanics, and mathematical operations that power the global data science ecosystem.

### Core Competencies You Will Master:
1. **The Architectural Shift:** Understand why standard Python lists fail at scale and how contiguous C-buffers and homogenous typing unlock $50\\times$ to $100\\times$ execution speedups.
2. **The `ndarray` Data Model:** Master elements, dimensions, strides, shapes, sizes, and data types (`dtypes`) across 1D, 2D, and N-dimensional tensors.
3. **The Axis Philosophy:** Demystify `axis=0` vs `axis=1` through the formal **Dimensional Collapse Principle**, ending axis confusion forever.
4. **Creation, Inspection & Memory Profiling:** Efficiently instantiate arrays using specialized constructors (`zeros`, `ones`, `arange`, `linspace`, `eye`) and profile memory footprints (`itemsize`, `nbytes`).
5. **Precision Indexing, Slicing & Masking:** Slice multidimensional matrices, apply boolean masks with bitwise operators (`&`, `|`, `~`), and implement vectorized conditional logic via `np.where()`.
6. **Structural Transformations:** Master reshaping, dimension inference with `-1`, transposition, concatenation, and understand the critical difference between `flatten()` (copy) and `ravel()` (view).
7. **SIMD Vectorization & Universal Functions (`ufuncs`):** Replace slow bytecode interpreter loops with CPU-level SIMD operations across arithmetic, exponential, and trigonometric functions.
8. **Broadcasting Mechanics:** Internalize the 4 formal broadcasting rules that allow NumPy to compute operations across tensors of disparate dimensions without redundant memory copies.
9. **Numerical Linear Algebra & Random Simulations:** Perform true matrix products (`@`), solve linear systems ($Ax = b$) without numerical inversion drift, and conduct Monte Carlo simulations with modern `np.random.Generator`.
10. **Defensive NumPy Engineering:** Recognize and prevent 30 common production bugs, master view vs. copy semantics, and build complete analytical pipelines.
"""))

    # 3. Environment Setup
    cells.append(('markdown', """## 3. Environment Setup & Reproducibility in Data Science

### 1. Explanation
Before performing numerical calculations, we configure our Python analytical runtime. We import:
* `numpy` (aliased as `np`): The fundamental library for array computing.
* `pandas` (aliased as `pd`): For tabular representation and downstream integration.
* `matplotlib.pyplot` (aliased as `plt`): For scientific visualization of numerical distributions.

Furthermore, we initialize a **reproducible random number generator** using NumPy's modern Generator API:
```python
rng = np.random.default_rng(42)
```

### 2. Why Reproducibility Matters in Data Science
In scientific computing and machine learning, pseudo-random numbers govern:
1. **Train/Validation/Test Splits:** Ensuring models are evaluated against the exact same data partitions across experiments.
2. **Weight Initialization:** Guaranteeing neural networks start from identical stochastic weight configurations so architectural tweaks can be isolated.
3. **Monte Carlo Simulations & Bootstrapping:** Enabling peer review, scientific auditability, and regulatory compliance (e.g., in medical AI or quantitative finance).
4. **Debugging:** Reproducing edge-case algorithmic failures deterministically.

NumPy 1.17+ introduced `np.random.default_rng()`, which implements the state-of-the-art **PCG64 (Permuted Congruential Generator)**. This replaced the legacy Mersenne Twister (`np.random.seed()`), offering superior statistical distribution properties, resistance to bias, and significantly faster generation.
"""))

    cells.append(('code', """# Environment Setup
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Verify runtime versions
print("=" * 60)
print(f"Python Version    : {sys.version.split()[0]}")
print(f"NumPy Version     : {np.__version__}")
print(f"Pandas Version    : {pd.__version__}")
print("=" * 60)

# Instantiate reproducible random generator (PCG64 bit generator)
SEED = 42
rng = np.random.default_rng(SEED)
print(f"Initialized Modern Random Generator with Seed = {SEED}")
print(f"Sample Reproducible Draw [0, 1): {rng.random():.6f}")
"""))

    # 4. What is NumPy?
    cells.append(('markdown', """## 4. What is NumPy?

### 1. Explanation
**NumPy** (Numerical Python), created in 2005 by Travis Oliphant by unifying the earlier *Numeric* and *Numarray* projects, is the foundational building block of the entire Python Scientific and AI stack.

At its core, NumPy provides:
1. The **`ndarray`**: An $N$-dimensional homogeneous array object storing data in contiguous blocks of memory.
2. **Compiled C/Fortran Routines**: Fast mathematical operations that execute at native CPU speeds, bypassing Python's interpreter overhead.
3. **Broadcasting Functions**: Vectorized arithmetic operations across arrays of differing shapes.
4. **Linear Algebra, Fourier Transforms & Random Simulation**: Built-in BLAS/LAPACK bindings for high-performance linear algebraic computation.

### 2. The Problem NumPy Solves: The CPython Overhead
Standard Python (CPython) is an interpreted, dynamically typed language. When you create a Python list of integers:
```python
numbers = [1, 2, 3]
```
CPython does not store raw integers in memory. Instead:
* Each number is an individual heap-allocated C struct called a `PyObject` (specifically `PyLongObject`), consuming 28 bytes for a single integer!
* The list itself is an array of **pointers** (memory addresses) referencing these scattered `PyObject` structs across RAM.
* Every arithmetic operation requires **pointer dereferencing**, dynamic type checking ("is this an int, float, or string?"), and boxing/unboxing the result into a new `PyObject`.
* This causes severe **cache misses** at the CPU level and prevents vectorization.

NumPy eliminates this completely. An `ndarray` stores **raw, unboxed C primitives** in a single, contiguous slice of system memory. A 64-bit integer takes exactly 8 bytes—reducing memory by over $70\\%$ and enabling the CPU cache to prefetch entire arrays for instant computation.

### 3. Conceptual Flow: NumPy as the Bedrock of Modern AI
Every major library in Data Science, Machine Learning, and Deep Learning either wraps NumPy or was designed to mimic its exact data model:

```text
                     +---------------------------+
                     |      Python Language      |
                     +---------------------------+
                                   |
                                   v
                     +---------------------------+
                     |       NumPy ndarray       |  <-- Contiguous C memory,
                     +---------------------------+      SIMD Vectorization, Strides
                                   |
         +-------------------------+-------------------------+
         |                                                   |
         v                                                   v
+-------------------+                               +-------------------+
|      Pandas       |                               |   Scikit-Learn    |
| (Series / DataFrames built                         | (Feature Matrices X,
|  directly on ndarrays)                            |  Target Vectors y)
+-------------------+                               +-------------------+
         |                                                   |
         +-------------------------+-------------------------+
                                   |
                                   v
             +-------------------------------------------+
             |           TensorFlow & PyTorch            |
             | (Tensors share NumPy strides, memory      |
             |  layout, and zero-copy array conversions) |
             +-------------------------------------------+
                                   |
                                   v
             +-------------------------------------------+
             |   Machine Learning / Deep Learning / AI   |
             +-------------------------------------------+
```
"""))

    # 5. Python Lists vs NumPy Arrays
    cells.append(('markdown', """## 5. Python Lists vs NumPy Arrays

### 1. Explanation & Demonstrations
Let us inspect the concrete behavioral, memory, and syntactic differences between standard Python lists and NumPy arrays.

Consider multiplying a list by an integer versus multiplying an array by an integer:
```python
python_list = [1, 2, 3, 4, 5]
numpy_array = np.array([1, 2, 3, 4, 5])
```
* In Python, the `*` operator on a list is defined as **sequence replication** (duplicating the list elements).
* In NumPy, the `*` operator on an `ndarray` is defined as **element-wise scalar multiplication** (vectorized arithmetic).
"""))

    cells.append(('code', """# Code Demonstration: Python List vs. NumPy Array Arithmetic Behavior
python_list = [1, 2, 3, 4, 5]
numpy_array = np.array([1, 2, 3, 4, 5])

print("Original Python List :", python_list)
print("python_list * 2      :", python_list * 2)
print("-" * 50)
print("Original NumPy Array :", numpy_array)
print("numpy_array * 2      :", numpy_array * 2)
"""))

    cells.append(('markdown', """### 2. Deep Explanation: Why the Outputs Differ
1. **Python List Polymorphism:** Python lists are generic containers designed to hold arbitrary, heterogenous objects (`[1, "text", 3.14, None]`). Because Python cannot assume that the elements support numerical arithmetic, the multiplication operator `*` implements sequence repetition, creating a new list with the pointers duplicated: `[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]`.
2. **NumPy Mathematical Vectorization:** An `ndarray` is an algebraic vector. NumPy assumes mathematical intent and applies the operation directly to each unboxed native primitive in C via SIMD instructions, yielding `[ 2,  4,  6,  8, 10]`.

### 3. Comprehensive Architectural Comparison

| Dimension | Python List | NumPy `ndarray` |
| :--- | :--- | :--- |
| **Memory Layout** | Non-contiguous; array of 64-bit pointers to scattered heap objects | Single contiguous block of raw binary memory |
| **Data Types** | Heterogeneous (any arbitrary mix of Python objects) | Strictly Homogeneous (all elements share identical `dtype`) |
| **Item Memory Size** | ~28 bytes per integer (`PyObject` overhead) | Exactly 1, 2, 4, or 8 bytes per element based on `dtype` |
| **Arithmetic Operations** | Concatenation / Sequence Repetition; requires explicit loops | Vectorized element-wise operations compiled in C |
| **Multidimensionality** | Lists of lists; nested pointer dereferencing | Native N-D tensor with unified strides and shape metadata |
| **Hardware Acceleration** | None; constrained to single-core interpreter loop | Automatic SIMD (AVX, SSE) vectorization & multi-threaded BLAS |
| **Interoperability** | Standard library only | Direct input format for Pandas, Scikit-learn, PyTorch, PySpark |
"""))

    cells.append(('code', """# Memory Footprint Comparison: Python List vs. NumPy Array
import sys

# 1,000,000 integers
n = 1_000_000
py_list = list(range(n))
np_arr = np.arange(n, dtype=np.int64)

# Memory calculation
# Python list: container size + sum of individual PyObject sizes
py_list_mem = sys.getsizeof(py_list) + (n * sys.getsizeof(py_list[0]))
np_arr_mem = np_arr.nbytes + sys.getsizeof(np_arr)

print(f"Memory for {n:,} integers:")
print(f"  Python List : {py_list_mem / (1024**2):.2f} MB")
print(f"  NumPy Array : {np_arr_mem / (1024**2):.2f} MB")
print(f"  Efficiency  : NumPy uses {py_list_mem / np_arr_mem:.1f}x LESS memory!")
"""))

    # 6. ndarray
    cells.append(('markdown', """## 6. The `ndarray` Architecture: Dimensions, Shape, Size & Dtype

### 1. Explanation
The central data structure in NumPy is the **`ndarray`** ($N$-dimensional array).
Every `ndarray` is defined by six essential metadata properties:
1. **Element:** The individual scalar value residing at a specific memory offset.
2. **Dimension (`ndim`):** The number of axes (indices required to address an element).
   * 1D = Vector ($1$ axis)
   * 2D = Matrix ($2$ axes: rows and columns)
   * 3D = Cube / Tensor ($3$ axes: layers, rows, columns)
3. **Axis:** A specific direction or coordinate along which the array is indexed.
4. **Shape (`shape`):** A tuple of integers giving the size of the array along each axis.
5. **Size (`size`):** The total number of elements in the array (the product of the shape tuple).
6. **Data Type (`dtype`):** The exact binary representation and byte size of each element.

### 2. Meaningful 1D, 2D, and 3D Demonstrations
Let us construct meaningful real-world examples:
* **1D Array:** Stock prices observed at consecutive hourly timestamps.
* **2D Array:** A tabular dataset of 4 real-estate properties across 3 features (Price in \\$k, Square Footage, Bedrooms).
* **3D Array:** Environmental sensor readings recorded across 2 monitoring stations, 3 days, and 4 daily time intervals (Morning, Noon, Evening, Night).
"""))

    cells.append(('code', """# 1D Array: Hourly Stock Prices (Vector)
prices_1d = np.array([142.50, 143.10, 142.85, 144.20], dtype=np.float64)

print("--- 1D ARRAY (Vector) ---")
print("Array Content:\\n", prices_1d)
print(f"ndim  (Dimensions) : {prices_1d.ndim}")
print(f"shape (Axes Sizes) : {prices_1d.shape}")
print(f"size  (Total Items): {prices_1d.size}")
print(f"dtype (Data Type)  : {prices_1d.dtype}")
print()

# 2D Array: Real Estate Features [Price($k), SqFt, Bedrooms] (Matrix)
real_estate_2d = np.array([
    [450.0, 1850.0, 3.0],
    [620.0, 2400.0, 4.0],
    [310.0, 1100.0, 2.0],
    [890.0, 3200.0, 5.0]
], dtype=np.float64)

print("--- 2D ARRAY (Matrix: 4 Properties x 3 Features) ---")
print("Array Content:\\n", real_estate_2d)
print(f"ndim  (Dimensions) : {real_estate_2d.ndim}")
print(f"shape (Axes Sizes) : {real_estate_2d.shape}  -> (4 rows, 3 columns)")
print(f"size  (Total Items): {real_estate_2d.size}")
print(f"dtype (Data Type)  : {real_estate_2d.dtype}")
print()

# 3D Array: Environmental Sensors (2 Stations x 3 Days x 4 Time Slots)
# Shape: (stations=2, days=3, timeslots=4)
sensor_3d = np.array([
    # Station 0
    [
        [21.2, 25.4, 23.1, 19.8], # Day 0
        [22.0, 26.1, 24.0, 20.2], # Day 1
        [20.5, 24.8, 22.9, 18.9]  # Day 2
    ],
    # Station 1
    [
        [18.5, 22.1, 20.4, 16.9], # Day 0
        [19.1, 23.0, 21.2, 17.5], # Day 1
        [18.0, 21.8, 19.9, 16.2]  # Day 2
    ]
], dtype=np.float32)

print("--- 3D ARRAY (Tensor: 2 Stations x 3 Days x 4 Slots) ---")
print("Array Content:\\n", sensor_3d)
print(f"ndim  (Dimensions) : {sensor_3d.ndim}")
print(f"shape (Axes Sizes) : {sensor_3d.shape}  -> (2 stations, 3 days, 4 readings)")
print(f"size  (Total Items): {sensor_3d.size}")
print(f"dtype (Data Type)  : {sensor_3d.dtype}")
"""))

    # 7. Axis - VERY IMPORTANT
    cells.append(('markdown', """## 7. Axis — The Dimensional Collapse Principle

### 1. Explanation: Why Axis Confusion Occurs
In NumPy, beginners frequently memorize phrases like:
* *"Axis 0 means rows"*
* *"Axis 1 means columns"*

**This casual phrasing is dangerous and fundamentally causes confusion.**
When you execute `arr.sum(axis=0)`, you are **not** computing the sum of each row! You are computing the sum **down the columns**, collapsing the rows, yielding a 1D array with as many elements as there are columns!

### 2. The Formal Mental Model: The Dimensional Collapse Rule
When you specify `axis=k` in an aggregation function (`sum`, `mean`, `std`, `max`):
> **NumPy performs the reduction ACROSS axis $k$, COLLAPSING that specific dimension out of the resulting shape.**

Let us formalize this mathematically:
* Given an array with shape `(d0, d1, d2)`:
  * Aggregating along `axis=0` collapses `d0`: The result shape is `(d1, d2)`.
  * Aggregating along `axis=1` collapses `d1`: The result shape is `(d0, d2)`.
  * Aggregating along `axis=2` collapses `d2`: The result shape is `(d0, d1)`.

### 3. Concrete 2D Matrix Walkthrough
Consider the matrix `M` of shape `(2, 3)`:
```text
        Axis 1 -> (Columns: Index 0, 1, 2)
              Col 0   Col 1   Col 2
Axis 0   Row 0 [ 10,     20,     30 ]
  |      Row 1 [ 40,     50,     60 ]
  v
```

#### Operation A: `arr.sum(axis=0)`
* Collapse Axis 0 (the rows).
* For each column index $j$, sum across row 0 and row 1:
  * Col 0: $10 + 40 = 50$
  * Col 1: $20 + 50 = 70$
  * Col 2: $30 + 60 = 90$
* **Resulting Shape:** `(3,)`
* **Resulting Array:** `[50, 70, 90]` (Column totals!)

#### Operation B: `arr.sum(axis=1)`
* Collapse Axis 1 (the columns).
* For each row index $i$, sum across all columns:
  * Row 0: $10 + 20 + 30 = 60$
  * Row 1: $40 + 50 + 60 = 150$
* **Resulting Shape:** `(2,)`
* **Resulting Array:** `[60, 150]` (Row totals!)
"""))

    cells.append(('code', """# Concrete Demonstration of the Dimensional Collapse Principle
arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("Original Array:")
print(arr)
print(f"Original Shape: {arr.shape} (2 rows, 3 columns)\\n")

# Aggregating along axis=0
sum_axis0 = arr.sum(axis=0)
mean_axis0 = arr.mean(axis=0)
print("--- AXIS = 0 (Collapse Axis 0 -> Aggregate along Columns) ---")
print(f"arr.sum(axis=0)  : {sum_axis0} | Result Shape: {sum_axis0.shape}")
print(f"arr.mean(axis=0) : {mean_axis0} | Result Shape: {mean_axis0.shape}")
print("Meaning: Average score per subject / column across all students\\n")

# Aggregating along axis=1
sum_axis1 = arr.sum(axis=1)
mean_axis1 = arr.mean(axis=1)
print("--- AXIS = 1 (Collapse Axis 1 -> Aggregate along Rows) ---")
print(f"arr.sum(axis=1)  : {sum_axis1} | Result Shape: {sum_axis1.shape}")
print(f"arr.mean(axis=1) : {mean_axis1} | Result Shape: {mean_axis1.shape}")
print("Meaning: Total and average score per student across all subjects")
"""))

    cells.append(('markdown', """### 4. Practice & Conceptual Verification
**Self-Check Question:**
Suppose an image tensor has shape `(100, 256, 256, 3)` representing `(batch_size, height, width, channels)`.
If you compute `tensor.mean(axis=(1, 2))`, what is the resulting shape and what does it represent?

* **Answer:**
  * Axes 1 and 2 are collapsed (`height` and `width` dimensions are eliminated).
  * Resulting shape: `(100, 3)`.
  * Meaning: The average color intensity for each of the 3 channels across every individual image in the 100-image batch!
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 01 loaded successfully with {len(cells)} cells.")
