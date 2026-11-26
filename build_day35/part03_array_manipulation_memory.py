"""
part03_array_manipulation_memory.py - Sections 27 to 38 for Week 6 Day 35
"""

def get_cells():
    cells = []

    # 27. Repeat and Tile
    cells.append(('markdown', """## 27. Replicating Arrays: `np.repeat()` vs. `np.tile()`

### 1. Explanation: Element-Wise vs. Block Tiling
* **`np.repeat(a, repeats, axis=None)`**: Repeats **individual elements** sequentially:
  `[1, 2, 3] -> [1, 1, 2, 2, 3, 3]`.
* **`np.tile(a, reps)`**: Repeats the **entire array block** as a whole:
  `[1, 2, 3] -> [1, 2, 3, 1, 2, 3]`.

### 2. The Architectural Warning:
Both `repeat` and `tile` allocate **new physical memory buffers**!
Before tiling an array to match another tensor's dimensions, ask yourself:
> *"Can this be achieved via zero-copy broadcasting instead?"*
In $95\\%$ of mathematical operations, broadcasting is strictly superior because it consumes zero additional RAM.
"""))

    cells.append(('code', """# np.repeat vs np.tile Demonstrations
base_arr = np.array([[1, 2], [3, 4]])
print("Base Array (2x2):\\n", base_arr)

# 1. np.repeat across axis 0 (repeats each row)
repeated_rows = np.repeat(base_arr, repeats=2, axis=0)
print("\\nnp.repeat(repeats=2, axis=0):\\n", repeated_rows)

# 2. np.tile (tiles entire 2x2 block 2 times vertically, 3 times horizontally)
tiled_blocks = np.tile(base_arr, reps=(2, 3))
print("\\nnp.tile(reps=(2, 3)):\\n", tiled_blocks)
"""))

    # 28. Advanced Sorting & Partial Selection
    cells.append(('markdown', """## 28. Advanced Sorting & Partial Selection: `argsort` vs. `argpartition`

### 1. The Top-$K$ Selection Bottleneck
Suppose you have an array of $1,000,000$ e-commerce products and you need to find the **Top 10 highest-grossing items**:
* A full sort (`np.argsort`) sorts all 1,000,000 items in $O(N \\log N)$ time.
* **`np.argpartition(arr, kth)`** uses the quickselect algorithm to partition elements in $O(N)$ linear time!
  * All elements smaller than the $k$-th element are moved before it; all larger elements are moved after it.
  * It does not sort the entire array, delivering massive speedups for Top-$K$ ranking problems!
"""))

    cells.append(('code', """# Full Sort vs. Linear-Time Partial Selection (Top-K)
import time

N_ITEMS = 500_000
product_sales = rng.uniform(10.0, 50_000.0, size=N_ITEMS)
K = 5 # We want the Top 5 items

# Method 1: Full Sort via argsort (O(N log N))
t0 = time.perf_counter()
full_sorted_idx = np.argsort(product_sales)
top5_full = full_sorted_idx[-K:][::-1]
t1 = time.perf_counter()
time_full = t1 - t0

# Method 2: Partial Selection via argpartition (O(N))
t2 = time.perf_counter()
# -K partitions so that the K largest elements are in the final K positions
partial_idx = np.argpartition(product_sales, -K)[-K:]
# Sort ONLY the top 5 elements (O(K log K))
top5_partition = partial_idx[np.argsort(-product_sales[partial_idx])]
t3 = time.perf_counter()
time_partition = t3 - t2

print(f"Top 5 Product Indices (Full Sort)     : {top5_full}")
print(f"Top 5 Product Indices (argpartition)  : {top5_partition}")
print(f"Full argsort Execution Time          : {time_full * 1000:.2f} ms")
print(f"argpartition Execution Time           : {time_partition * 1000:.2f} ms")
print(f"Speedup Factor                        : {time_full / time_partition:.1f}x FASTER!")
"""))

    # 29. Searching
    cells.append(('markdown', """## 29. Fast Ordered Searching with `np.searchsorted()`

### 1. Explanation
`np.searchsorted(sorted_array, values, side='left')` executes a vectorized binary search in $O(\\log N)$ time.
It finds the exact index positions where elements from `values` should be inserted into `sorted_array` to maintain sorted order.
* **Applications:** Bin assignment, continuous quantile mapping, threshold lookup, and empirical CDF calculations.
"""))

    cells.append(('code', """# Fast Binary Search Threshold Mapping
# Tier thresholds for credit scoring
tier_cutoffs = np.array([580, 670, 740, 800]) # Poor, Fair, Good, Very Good, Exceptional
customer_scores = np.array([620, 780, 510, 840, 710, 670])

# Find bin index for each customer score in O(log N) time
tier_indices = np.searchsorted(tier_cutoffs, customer_scores, side='right')

tier_labels = ["Poor", "Fair", "Good", "Very Good", "Exceptional"]
print("Cutoffs        :", tier_cutoffs)
print("Customer Scores:", customer_scores)
print("Assigned Tiers :", [tier_labels[idx] for idx in tier_indices])
"""))

    # 30. Histogram Computation
    cells.append(('markdown', """## 30. Numerical Density Estimation: `np.histogram()`

### 1. Explanation: Computation without Visualization
`np.histogram(arr, bins=10, range=None, density=False)` calculates frequency counts and bin edges numerically in pure C, without needing Matplotlib or a GUI display.
* Returns a tuple: `(counts, bin_edges)` where `len(bin_edges) == len(counts) + 1`.
"""))

    cells.append(('code', """# Fast Numerical Histogram Computation
sample_measurements = rng.normal(loc=100.0, scale=15.0, size=50_000)

# Compute 5 discrete bins
counts, edges = np.histogram(sample_measurements, bins=5)

print("Histogram Frequency Distribution (50,000 samples):")
print("-" * 55)
for i in range(len(counts)):
    pct = (counts[i] / len(sample_measurements)) * 100
    print(f"Bin #{i+1}: [{edges[i]:6.1f} to {edges[i+1]:6.1f}] -> Count: {counts[i]:6d} ({pct:5.1f}%)")
"""))

    # 31. Binning with NumPy
    cells.append(('markdown', """## 31. Feature Discretization: `np.digitize()`

### 1. Explanation
`np.digitize(x, bins, right=False)` maps continuous numeric observations into discrete categorical bin codes.
* If `bins` are monotonic ascending, it assigns continuous variables (e.g. Age, Income) into integer category intervals.
"""))

    cells.append(('code', """# Continuous Feature Discretization with np.digitize
customer_ages = np.array([19, 28, 45, 62, 34, 71, 15, 53])

# Age bins: [0-18, 18-35, 35-50, 50-65, 65+]
age_bins = np.array([18, 35, 50, 65])

# Discretize continuous age into category codes
bin_codes = np.digitize(customer_ages, age_bins)

category_map = {
    0: "Youth (<18)",
    1: "Young Adult (18-34)",
    2: "Middle-Aged (35-49)",
    3: "Pre-Retirement (50-64)",
    4: "Senior (65+)"
}

print("Raw Ages    :", customer_ages)
print("Bin Codes   :", bin_codes)
print("Demographic Segments:")
for age, code in zip(customer_ages, bin_codes):
    print(f"  Age {age:2d} -> {category_map[code]}")
"""))

    # 32. Memory Model
    cells.append(('markdown', """## 32. The NumPy Physical Memory Architecture

### 1. Deep Memory Model Breakdown
When you inspect an `ndarray`, understand the physical separation between metadata and heap data:
```text
[ Python Heap ]
  ndarray struct:
    * ob_refcnt : 1
    * ob_type   : <class 'numpy.ndarray'>
    * data      : 0x00007ffe81204000  (Pointer to raw binary buffer)
    * ndim      : 2
    * shape     : [3, 4]
    * strides   : [32, 8]             (Bytes to jump per axis index)
    * dtype     : float64             (8-byte IEEE double precision)
    * flags     : C_CONTIGUOUS, OWNDATA, WRITEABLE
```
The raw buffer is simply a block of consecutive binary words in system RAM.
"""))

    # 33. nbytes
    cells.append(('markdown', """## 33. Memory Footprint Optimization via `nbytes` and Dtype Downcasting

### 1. Explanation: Hardware Memory Sizing
Choosing the appropriate precision can reduce memory usage by up to $87.5\\%$:
* `float64`: 8 bytes per number
* `float32`: 4 bytes per number (standard in deep neural networks)
* `float16`: 2 bytes per number (standard in LLM inference / quantization)
* `int8`: 1 byte per number (standard in image masks / activations)
"""))

    cells.append(('code', """# Dtype Memory Sizing Comparison on 10,000,000 Elements
N_ELEM = 10_000_000

dtypes = [np.float64, np.float32, np.int64, np.int32, np.int16, np.int8]

print(f"Memory Footprint for {N_ELEM:,} Elements Across Data Types:")
print("-" * 65)
for dt in dtypes:
    # Calculate hypothetical memory without physical allocation
    item_bytes = np.dtype(dt).itemsize
    total_mb = (N_ELEM * item_bytes) / (1024**2)
    print(f"dtype: {str(dt.__name__):10s} | Item: {item_bytes} byte(s) | Total Memory: {total_mb:6.1f} MB")
"""))

    # 34. Array Flags
    cells.append(('markdown', """## 34. Inspecting Memory Behavior with Array Flags (`arr.flags`)

### 1. Explanation: Core Flags
Every array exposes an `arr.flags` object detailing memory characteristics:
* `C_CONTIGUOUS`: True if data is stored in C row-major order.
* `F_CONTIGUOUS`: True if data is stored in Fortran column-major order.
* `OWNDATA`: True if the array allocated and owns its memory buffer (False if it is a view!).
* `WRITEABLE`: True if data can be mutated.
"""))

    cells.append(('code', """# Array Flags Inspection
a = np.ones((3, 3), dtype=np.float64)
slice_a = a[:2, :2]
transposed_a = a.T

print("Original Array 'a' Flags:\\n", a.flags)
print("-" * 50)
print(f"a.flags.owndata            : {a.flags.owndata} (Owns heap buffer)")
print(f"slice_a.flags.owndata      : {slice_a.flags.owndata} (View: does NOT own data)")
print(f"transposed_a.flags.c_contiguous: {transposed_a.flags.c_contiguous} (Transposing breaks C-contiguity!)")
print(f"transposed_a.flags.f_contiguous: {transposed_a.flags.f_contiguous} (Transposed becomes F-contiguous!)")
"""))

    # 35. Strides
    cells.append(('markdown', """## 35. Demystifying Strides (`arr.strides`)

### 1. Explanation: How NumPy Calculates Memory Addresses
**Strides** are a tuple of integers specifying **how many bytes the memory pointer must advance in RAM to step by 1 index along each respective dimension**.

For a 2D array of shape $(M, N)$ with element size $B$ bytes:
* In C-order:
  * Strides along columns (Axis 1): $\\text{strides}[1] = B$
  * Strides along rows (Axis 0): $\\text{strides}[0] = N \\times B$
* Address of element $(i, j)$:
  $$\\text{Address}(i, j) = \\text{Base\\_Pointer} + (i \\times \\text{strides}[0]) + (j \\times \\text{strides}[1])$$
"""))

    cells.append(('code', """# Strides Calculation Walkthrough
# 3 rows x 4 columns of float64 (8 bytes each)
mat_strides = np.arange(12, dtype=np.float64).reshape(3, 4)

print("Matrix (Shape 3x4, dtype float64):\\n", mat_strides)
print("Item Size in Bytes :", mat_strides.itemsize)
print("Array Strides Tuple:", mat_strides.strides)
print("Explanation:")
print(f"  * To move 1 column right (Axis 1): Jump {mat_strides.strides[1]} bytes (1 float64).")
print(f"  * To move 1 row down (Axis 0)    : Jump {mat_strides.strides[0]} bytes (4 columns * 8 bytes).")

# Strides of a Transposed View:
mat_T = mat_strides.T
print("\\nTransposed Matrix Strides:", mat_T.strides)
print("Notice: Transposition merely swapped the strides (8, 32) without moving any data!")
"""))

    # 36. C-Order vs F-Order
    cells.append(('markdown', """## 36. C-Order vs. Fortran-Order: Cache Locality & Traversal Speed

### 1. Explanation: The CPU Cache Line Effect
A modern CPU loads data from RAM into L1/L2 cache in **64-byte cache lines** (8 contiguous `float64` numbers).
* **C-Contiguous Arrays:** Elements of each row are stored sequentially. Traversing row-by-row maximizes cache hits.
* **Fortran-Contiguous Arrays:** Elements of each column are stored sequentially. Traversing column-by-column maximizes cache hits.
* If you traverse a C-contiguous array column-by-column across millions of rows, you incur a **cache miss on every single element**, degrading performance significantly!
"""))

    cells.append(('code', """# Cache Locality Benchmark: Row Traversal vs. Column Traversal
import time

# Create a large 5000 x 5000 matrix (C-order)
SIZE = 4000
mat_c = np.ones((SIZE, SIZE), order='C')

# Benchmark 1: Row-wise sum (traverses contiguous memory)
t0 = time.perf_counter()
sum_rows = np.sum(mat_c, axis=1) # collapses columns, steps along rows
t1 = time.perf_counter()
time_row = t1 - t0

# Benchmark 2: Column-wise sum (jumps across strides)
t2 = time.perf_counter()
sum_cols = np.sum(mat_c, axis=0) # collapses rows, steps down columns
t3 = time.perf_counter()
time_col = t3 - t2

print(f"Row-Wise Traversal (Contiguous Cache Hits) : {time_row * 1000:.2f} ms")
print(f"Col-Wise Traversal (Non-Contiguous Strides): {time_col * 1000:.2f} ms")
print(f"Contiguous memory traversal is {time_col / time_row:.1f}x faster!")
"""))

    # 37. Contiguous Arrays
    cells.append(('markdown', """## 37. Restoring Memory Layout: `np.ascontiguousarray()`

### 1. Explanation
When you transpose or slice an array with steps, the resulting view becomes non-contiguous.
Passing a non-contiguous array into high-performance C extensions, Cython routines, PyTorch CUDA tensors, or BLAS routines can trigger performance warnings or silent buffer copies.
* **`np.ascontiguousarray(a)`**: Guarantees C-contiguity, allocating a new contiguous buffer only if necessary.
* **`np.asfortranarray(a)`**: Guarantees Fortran-contiguity.
"""))

    cells.append(('code', """# Restoring Contiguity with np.ascontiguousarray
orig = np.ones((4, 4))
transposed = orig.T

print("Transposed is C-contiguous?", transposed.flags.c_contiguous)

# Restore C-contiguity
realigned = np.ascontiguousarray(transposed)
print("Realigned is C-contiguous? :", realigned.flags.c_contiguous)
print("Realigned owns its data?   :", realigned.flags.owndata)
"""))

    # 38. Advanced Views vs Copies
    cells.append(('markdown', """## 38. Advanced Views vs. Copies: `shares_memory()` and `may_share_memory()`

### 1. The Definitive Memory Behavior Matrix

| Operation | Syntax Example | Return Type | Shares Memory? | Modifies Original? |
| :--- | :--- | :---: | :---: | :---: |
| **Standard Slicing** | `arr[1:5]` | **View** | Yes | Yes |
| **Transposition** | `arr.T` | **View** | Yes | Yes |
| **Reshaping** | `arr.reshape(2, 5)` | **View** (if contiguous) | Yes | Yes |
| **Broadcast View** | `np.broadcast_to(arr, ...)`| **View** (read-only) | Yes | Read-only |
| **Fancy Indexing** | `arr[[0, 2, 4]]` | **Copy** | No | No |
| **Boolean Masking** | `arr[arr > 0]` | **Copy** | No | No |
| **Explicit Copy** | `arr.copy()` | **Copy** | No | No |

### 2. Testing Memory Overlap:
* `np.shares_memory(a, b)`: Exact, deterministic test of whether two arrays share memory locations.
* `np.may_share_memory(a, b)`: Faster heuristic test, occasionally returning false positives on complex strided slices.
"""))

    cells.append(('code', """# Empirical Memory Sharing Verification
master_arr = np.arange(10)

view_slice = master_arr[2:6]
copy_fancy = master_arr[[2, 3, 4, 5]]
copy_explicit = master_arr[2:6].copy()

print("np.shares_memory(master_arr, view_slice)    :", np.shares_memory(master_arr, view_slice))
print("np.shares_memory(master_arr, copy_fancy)    :", np.shares_memory(master_arr, copy_fancy))
print("np.shares_memory(master_arr, copy_explicit) :", np.shares_memory(master_arr, copy_explicit))
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 03 loaded successfully with {len(cells)} cells.")
