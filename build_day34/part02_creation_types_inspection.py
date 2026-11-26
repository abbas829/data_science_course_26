"""
part02_creation_types_inspection.py - Sections 8 to 11 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 8. Array Creation
    cells.append(('markdown', """## 8. Array Creation Functions

### 1. Explanation
NumPy provides a rich family of array creation routines tailored for different scientific workflows:
* Memory allocation without values: `empty`
* Baseline initializations: `zeros`, `ones`, `full`
* Sequence and interval generators: `arange`, `linspace`
* Identity and diagonal matrices: `eye`, `identity`

Each constructor allows explicitly declaring the shape and the `dtype`, avoiding costly re-allocations during data ingestion.
"""))

    cells.append(('code', """# Array Creation: Comprehensive Reference
# 1. np.array(): Converts sequence to ndarray
arr_from_list = np.array([10, 20, 30], dtype=np.int32)

# 2. np.zeros(): Buffer filled with zeros (ideal for accumulators/masks)
arr_zeros = np.zeros(shape=(2, 4), dtype=np.float64)

# 3. np.ones(): Buffer filled with ones (ideal for multiplicative baselines/weights)
arr_ones = np.ones(shape=(3, 2), dtype=np.float32)

# 4. np.full(): Buffer filled with a constant scalar value
arr_full = np.full(shape=(2, 3), fill_value=7.5, dtype=np.float64)

# 5. np.empty(): Allocates uninitialized memory buffer (FASTEST, contains arbitrary garbage)
arr_empty = np.empty(shape=(2, 2), dtype=np.float64)

# 6. np.arange(): Half-open interval [start, stop) with defined step
arr_arange = np.arange(start=0, stop=10, step=2)

# 7. np.linspace(): Closed interval [start, stop] with defined number of points
arr_linspace = np.linspace(start=0.0, stop=1.0, num=5)

# 8. np.eye(): 2D identity matrix or diagonal offset (k-th diagonal)
arr_eye = np.eye(N=3, M=4, k=1)

# 9. np.identity(): Strictly square identity matrix
arr_identity = np.identity(n=3, dtype=np.float64)

print("1. np.array()   :\\n", arr_from_list)
print("\\n2. np.zeros()   :\\n", arr_zeros)
print("\\n3. np.ones()    :\\n", arr_ones)
print("\\n4. np.full()    :\\n", arr_full)
print("\\n5. np.empty()   :\\n", arr_empty)
print("\\n6. np.arange()  :\\n", arr_arange)
print("\\n7. np.linspace():\\n", arr_linspace)
print("\\n8. np.eye()     :\\n", arr_eye)
print("\\n9. np.identity():\\n", arr_identity)
"""))

    cells.append(('markdown', """### 2. Creation Routines: Specification, Use Cases & Pitfalls

| Constructor | Syntax | Primary Use Case | Critical Common Mistake |
| :--- | :--- | :--- | :--- |
| **`np.array()`** | `np.array(object, dtype=None)` | Converting Python lists/tuples to array | Passing multiple dimensions as loose arguments instead of a list of lists. |
| **`np.zeros()`** | `np.zeros(shape, dtype=float)` | Initializing gradient buffers, feature counters | Forgetting that default `dtype` is `float64` when integers are needed. |
| **`np.ones()`** | `np.ones(shape, dtype=float)` | Bias term initialization, multi-class baseline weights | Supplying shape as loose integers `np.ones(2, 3)` instead of tuple `np.ones((2, 3))`. |
| **`np.full()`** | `np.full(shape, fill_value, dtype)` | Fill-value masks, default hyperparameter tensors | Providing a float `fill_value` while specifying an integer `dtype`, causing truncation. |
| **`np.empty()`** | `np.empty(shape, dtype=float)` | Pre-allocating scratchpad memory when immediately overwriting | Assuming `empty()` produces zeros. It reads raw uninitialized RAM garbage! |
| **`np.arange()`** | `np.arange([start,] stop[, step], dtype)` | Discrete index ranges, integer sequences | Using floating-point steps, which introduces rounding artifacts. |
| **`np.linspace()`** | `np.linspace(start, stop, num=50, endpoint=True)` | Continuous plotting grids, mathematical function domains | Confusing the 3rd argument (`num` points) with `step` size. |
| **`np.eye()`** | `np.eye(N, M=None, k=0, dtype=float)` | One-hot encoding basis, regularization identity matrix $\\lambda I$ | Confusing `N` (rows) and `M` (columns) when building non-square matrices. |
| **`np.identity()`** | `np.identity(n, dtype=float)` | Strict $N \\times N$ linear algebra transformation | Attempting to pass rectangular dimensions (e.g. `(3, 4)` raises an error). |
"""))

    # 9. arange vs linspace
    cells.append(('markdown', """## 9. `np.arange` vs. `np.linspace`: Precision & Selection Rules

### 1. Explanation: Step-Driven vs. Count-Driven
* **`np.arange(start, stop, step)`**: **Step-driven generation.** You specify the distance between successive elements. The interval is half-open: $[\\text{start}, \\text{stop})$.
* **`np.linspace(start, stop, num)`**: **Count-driven generation.** You specify the exact total number of points desired. By default, the interval is closed: $[\\text{start}, \\text{stop}]$.

### 2. The Floating-Point Hazard with `np.arange`
Under IEEE 754 floating-point representation, numbers like $0.1$ cannot be represented with exact binary precision ($0.1_{10} = 0.0001100110011..._2$).
When adding $0.1$ repeatedly inside `np.arange`, floating-point drift accumulates:
* The stop condition can be evaluated inconsistently due to round-off error, sometimes unpredictably including or excluding the endpoint!
* `np.linspace` avoids this completely by computing:
  $$x_i = \\text{start} + i \\times \\left(\\frac{\\text{stop} - \\text{start}}{\\text{num} - 1}\\right)$$
  This guarantees exact endpoints and deterministic spacing.
"""))

    cells.append(('code', """# Demonstration: np.arange vs np.linspace
# Case 1: Integer intervals where step is explicitly known
range_step = np.arange(0, 10, 2)
print("np.arange(0, 10, 2)   :", range_step, f"(len={len(range_step)})")

# Case 2: Evenly spaced points across an interval
points_count = np.linspace(0, 10, 6)
print("np.linspace(0, 10, 6) :", points_count, f"(len={len(points_count)})")

print("-" * 60)
# Demonstrating floating-point drift in arange:
drift_arange = np.arange(0.0, 1.0, 0.1)
safe_linspace = np.linspace(0.0, 1.0, 11)

print("arange(0.0, 1.0, 0.1) length:", len(drift_arange))
print("Last 3 elements of arange    :", drift_arange[-3:])
print("linspace(0.0, 1.0, 11) length:", len(safe_linspace))
print("Last 3 elements of linspace  :", safe_linspace[-3:])
print("Endpoints exactly matched    :", safe_linspace[0] == 0.0 and safe_linspace[-1] == 1.0)
"""))

    # 10. Data Types
    cells.append(('markdown', """## 10. Data Types (`dtypes`), Precision & Integer Overflow

### 1. Explanation
Unlike standard Python, where integers grow arbitrarily large and floats are always 64-bit IEEE 754 doubles, NumPy gives the Data Scientist explicit, low-level control over binary data representation.

#### Common NumPy Data Types:
* **Integers:**
  * Signed: `int8` ($-128$ to $127$), `int16`, `int32`, `int64` (default in 64-bit OS)
  * Unsigned: `uint8` ($0$ to $255$, standard for image pixels), `uint16`, `uint32`, `uint64`
* **Floating-Point:**
  * `float16` (half precision, vital for GPU memory in LLMs / Deep Learning)
  * `float32` (single precision, standard for PyTorch / TensorFlow tensors)
  * `float64` (double precision, standard in scientific computing and statistics)
* **Boolean:** `bool` (1 byte per boolean, `True` or `False`)
* **String / Object:** `<U{n}>` (fixed-width unicode string) or `object` (pointer to Python object; destroys vectorization)

### 2. Type Conversion with `astype()`
To change an array's data type, use the `arr.astype()` method. This allocates a new array with the converted binary values:
"""))

    cells.append(('code', """# Data Type Demonstrations and Conversions
arr_float = np.array([1.2, 3.7, -4.9, 0.0], dtype=np.float64)
print("Original Float64 Array :", arr_float)
print("Original dtype          :", arr_float.dtype)
print("Item size (bytes each)  :", arr_float.itemsize)

# Conversion to int32 (truncates decimal values toward zero)
arr_int = arr_float.astype(np.int32)
print("\\nConverted to int32      :", arr_int)
print("New dtype               :", arr_int.dtype)
print("Item size (bytes each)  :", arr_int.itemsize)

# Conversion to boolean (0.0 -> False, all non-zero -> True)
arr_bool = arr_float.astype(bool)
print("\\nConverted to bool       :", arr_bool)
"""))

    cells.append(('markdown', """### 3. The Danger of Integer Overflow
In standard Python, `10**100` calculates seamlessly because Python integers have arbitrary precision.
In NumPy, fixed-width integer types have hard physical hardware boundaries. If a calculation exceeds the maximum representable value, it silently wraps around to negative values (**overflow**) without raising an error!
"""))

    cells.append(('code', """# Demonstrating Silent Integer Overflow in NumPy
# Signed 8-bit integer range: [-128, 127]
arr_int8 = np.array([125, 126, 127], dtype=np.int8)
print("Original int8 array :", arr_int8)

# Adding 1 in-place causes overflow
overflowed = arr_int8 + np.int8(1)
print("Added 1 to array    :", overflowed)
print("NOTICE: 127 + 1 wrapped around to:", overflowed[-1], "(SILENT OVERFLOW!)")

# Contrast with int64 (safe for normal values up to ~9 quintillion)
safe_arr = arr_int8.astype(np.int64) + 1
print("Safe with int64     :", safe_arr)
"""))

    # 11. Array Inspection
    cells.append(('markdown', """## 11. Array Inspection & Profiling

### 1. Explanation
When debugging complex data pipelines or validating feature matrices in machine learning, you must inspect array metadata rather than attempting to print millions of numbers to the terminal.

Essential metadata attributes:
* `arr.ndim`: Number of dimensions (axes)
* `arr.shape`: Dimensions tuple $(d_0, d_1, \\dots, d_{k-1})$
* `arr.size`: Total element count ($d_0 \\times d_1 \\times \\dots$)
* `arr.dtype`: Element data type
* `arr.itemsize`: Memory consumed per single element (in bytes)
* `arr.nbytes`: Total memory consumed by array buffer (`size * itemsize`)

### 2. Reusable Inspection Utility: `inspect_array()`
Below is an industrial-grade inspection function to use throughout your Data Science workflows:
"""))

    cells.append(('code', """# Industrial-Grade Array Inspection Function
def inspect_array(arr: np.ndarray, name: str = "Array") -> None:
    \"\"\"
    Inspects and displays comprehensive metadata and memory profile of a NumPy array.
    \"\"\"
    print("=" * 65)
    print(f" METADATA PROFILE : {name}")
    print("=" * 65)
    print(f"  * Type            : {type(arr).__name__}")
    print(f"  * Dimensions (ndim): {arr.ndim}")
    print(f"  * Shape           : {arr.shape}")
    print(f"  * Total Size      : {arr.size:,} elements")
    print(f"  * Data Type (dtype): {arr.dtype}")
    print(f"  * Item Size       : {arr.itemsize} bytes")
    print(f"  * Total Memory    : {arr.nbytes:,} bytes ({arr.nbytes / 1024:.2f} KB)")
    print(f"  * Contiguous      : C-contiguous={arr.flags['C_CONTIGUOUS']}, F-contiguous={arr.flags['F_CONTIGUOUS']}")
    if arr.size > 0:
        print(f"  * Value Range     : Min = {np.min(arr):.4g} | Max = {np.max(arr):.4g} | Mean = {np.mean(arr):.4g}")
    print(f"  * Preview:\\n{arr if arr.size <= 12 else np.array2string(arr, max_line_width=80, threshold=10)}")
    print("=" * 65)

# Test inspect_array on realistic ML Feature Matrix
sample_feature_matrix = rng.normal(loc=50.0, scale=15.0, size=(1000, 8))
inspect_array(sample_feature_matrix, name="Customer Feature Matrix (1000 x 8)")
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 02 loaded successfully with {len(cells)} cells.")
