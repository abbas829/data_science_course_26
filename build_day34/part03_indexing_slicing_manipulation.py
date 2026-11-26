"""
part03_indexing_slicing_manipulation.py - Sections 12 to 22 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 12. Indexing
    cells.append(('markdown', """## 12. Multi-Dimensional Array Indexing

### 1. Explanation
Indexing in NumPy extends standard Python indexing into $N$ orthogonal spatial dimensions.
Instead of chained brackets like Python's `matrix[row][col]` (which performs multiple sequential pointer dereferences), NumPy uses a **single comma-separated tuple of indices**:
```python
matrix[row_idx, col_idx]
```
This accesses the contiguous memory offset in a single $O(1)$ stride calculation.

### 2. 1D, 2D, and 3D Indexing Mechanics
* **1D Vector:** `arr[i]` (positive indexing: $0$ to $N-1$; negative indexing: $-1$ is the last element).
* **2D Matrix:** `arr[row, col]` (Row coordinate along Axis 0, Column coordinate along Axis 1).
* **3D Tensor:** `arr[depth, row, col]` (Depth/Layer along Axis 0, Row along Axis 1, Column along Axis 2).

```text
2D Matrix Indexing Grid (3 rows x 4 columns):
            Col 0      Col 1      Col 2      Col 3
  Row 0  [ (0, 0),    (0, 1),    (0, 2),    (0, 3) ]
  Row 1  [ (1, 0),    (1, 1),    (1, 2),    (1, 3) ]
  Row 2  [ (2, 0),    (2, 1),    (2, 2),    (2, 3) ]
```
"""))

    cells.append(('code', """# Multi-Dimensional Indexing Demonstrations
# 1D Vector Indexing
vec = np.array([100, 105, 110, 115, 120])
print("vec[0]  (first) :", vec[0])
print("vec[-1] (last)  :", vec[-1])
print("vec[2]  (third) :", vec[2])

# 2D Matrix Indexing
mat = np.array([
    [10, 20, 30, 40],
    [50, 60, 70, 80],
    [90, 100, 110, 120]
])
print("\\n2D Matrix:\\n", mat)
print("mat[0, 0]  (top-left)       :", mat[0, 0])
print("mat[1, 2]  (row 1, col 2)   :", mat[1, 2])
print("mat[-1, -1](bottom-right)   :", mat[-1, -1])

# 3D Tensor Indexing: (2 batches, 3 rows, 2 features)
tensor = np.array([
    [[1, 2], [3, 4], [5, 6]],
    [[7, 8], [9, 10], [11, 12]]
])
print("\\n3D Tensor Shape:", tensor.shape)
print("tensor[0, 1, 1] (batch 0, row 1, col 1):", tensor[0, 1, 1])
print("tensor[1, 2, 0] (batch 1, row 2, col 0):", tensor[1, 2, 0])
"""))

    # 13. Slicing
    cells.append(('markdown', """## 13. Array Slicing: 1D to Multi-Dimensional Rectangular Subsets

### 1. Explanation
Slicing extracts sub-arrays using the `[start:stop:step]` syntax along any axis.
Key principles:
* `start` is inclusive; `stop` is exclusive.
* If omitted: `start` defaults to 0, `stop` defaults to axis length, `step` defaults to 1.
* A colon `:` by itself selects the entire axis.
* Negative step `::-1` reverses the axis.
* **Crucial Rule:** Slicing creates a **VIEW**, not a copy! Modifying sliced elements modifies the parent array.

### 2. Slicing Practice Across Dimensional Subsets
Let us master:
1. First and last elements
2. Selected rows and columns
3. Strided slices (every second element)
4. Axis reversal
5. Rectangular 2D submatrices
"""))

    cells.append(('code', """# Slicing Master Class
grid = np.arange(1, 26).reshape(5, 5)
print("Original 5x5 Grid:\\n", grid)

# 1. First 2 rows, all columns
print("\\n1. First 2 rows (grid[:2, :]):\\n", grid[:2, :])

# 2. All rows, last 2 columns
print("\\n2. Last 2 columns (grid[:, -2:]):\\n", grid[:, -2:])

# 3. Specific row 2, columns 1 through 3
print("\\n3. Row 2, cols 1:4 (grid[2, 1:4]):\\n", grid[2, 1:4])

# 4. Central 3x3 submatrix
print("\\n4. Central 3x3 submatrix (grid[1:4, 1:4]):\\n", grid[1:4, 1:4])

# 5. Strided slice: Every 2nd row, every 2nd column
print("\\n5. Strided Subgrid (grid[::2, ::2]):\\n", grid[::2, ::2])

# 6. Reverse all rows, keep columns forward
print("\\n6. Inverted Row Order (grid[::-1, :]):\\n", grid[::-1, :])
"""))

    # 14. Boolean Indexing
    cells.append(('markdown', """## 14. Boolean Indexing & Conditional Masking

### 1. Explanation: What is a Boolean Mask?
Applying a comparison operator (`>`, `<`, `==`, `!=`, `>=`, `<=`) to a NumPy array does not return a single boolean.
Instead, it executes an element-wise comparison across all elements, producing a **Boolean Mask array of identical shape** containing `True` or `False`.

When you index an array with this mask:
```python
filtered = arr[mask]
```
NumPy extracts only the elements corresponding to `True`, flattening them into a 1D vector.

### 2. Combining Conditions: Why `&`, `|`, `~` Instead of `and`, `or`, `not`
A classic beginner trap is writing:
```python
# THIS THROWS AN EXCEPTION:
arr[(arr > 20) and (arr < 80)]
```
Why does this fail?
1. In Python, `and`, `or`, and `not` evaluate the **truthiness of the entire container object** by calling `bool(container)`. NumPy arrays reject this with:
   `ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()`
2. Python's bitwise operators `&` (AND), `|` (OR), and `~` (NOT) are **overloaded by NumPy** to perform element-wise logical operations across boolean arrays.
3. **Parentheses are mandatory:** In Python, comparison operators (`>`, `<`) have *lower* precedence than bitwise operators (`&`, `|`). Without parentheses, `arr > 20 & arr < 80` evaluates as `20 & arr` first, which produces incorrect logic or syntax errors.
"""))

    cells.append(('code', """# Boolean Masking Demonstration
data = np.array([12, 45, 68, 23, 89, 54, 31, 95, 7, 76])
print("Original Dataset:", data)

# Simple condition: values > 50
mask_gt50 = data > 50
print("\\nMask (data > 50) :", mask_gt50)
print("Filtered Values  :", data[mask_gt50])

# Compound condition: values between 20 and 80 (exclusive)
compound_mask = (data > 20) & (data < 80)
print("\\nCompound Mask ((data > 20) & (data < 80)):", compound_mask)
print("Values in (20, 80):", data[compound_mask])

# Disjunction condition: extreme values (< 15 OR > 85)
extreme_mask = (data < 15) | (data > 85)
print("\\nExtreme Values (< 15 | > 85):", data[extreme_mask])

# Negation condition: NOT extreme values
normal_mask = ~extreme_mask
print("Non-Extreme Values (~extreme):", data[normal_mask])
"""))

    # 15. np.where()
    cells.append(('markdown', """## 15. Vectorized Conditional Logic: `np.where()`

### 1. Explanation
`np.where()` is the vectorized equivalent of an `if-else` ternary operator:
```python
result = np.where(condition, value_if_true, value_if_false)
```
If `condition` is `True` at index $i$, NumPy selects `value_if_true[i]`. Otherwise, it selects `value_if_false[i]`.
The values can be scalars (which broadcast across the array) or matching arrays.

When called **without replacement arguments**:
```python
indices = np.where(condition)
```
It returns a tuple of coordinate arrays identifying the indices where `condition` is `True`.

### 2. Five Real-World Data Science Scenarios
Let us implement 5 distinct, meaningful practical examples:
1. **Academic Performance:** Classifying exam scores into Pass/Fail.
2. **Sales Analytics:** Flagging high-revenue vs. low-revenue transactions.
3. **Environmental Science:** Categorizing temperature deviations into Warming/Cooling anomalies.
4. **E-Commerce Pricing:** Classifying products into Premium vs. Economy tiers.
5. **Customer Loyalty Strategy:** Allocating discount rates (15% for loyal accounts, 5% for standard).
"""))

    cells.append(('code', """# Five Meaningful Real-World np.where Examples

# Example 1: Student Pass/Fail Classification (Threshold = 60)
exam_scores = np.array([55, 78, 92, 43, 61, 88, 59])
exam_status = np.where(exam_scores >= 60, "Pass", "Fail")
print("1. Exam Status    :", list(zip(exam_scores, exam_status)))

# Example 2: Sales Revenue Classification (Threshold = $5,000)
transactions = np.array([1200, 5400, 8900, 3200, 6100, 4800])
sales_tier = np.where(transactions >= 5000, "High-Value", "Standard")
print("2. Sales Tiers    :", list(zip(transactions, sales_tier)))

# Example 3: Climate Anomaly Classification (Baseline = 0.0 C deviation)
temp_anomalies = np.array([-1.2, 0.4, 1.8, -0.5, 2.1, 0.0])
climate_flag = np.where(temp_anomalies > 0.0, "Positive Anomaly", "Negative/Neutral")
print("3. Climate Flags  :", list(zip(temp_anomalies, climate_flag)))

# Example 4: Product Price Categorization (Threshold = $100)
prices = np.array([29.99, 149.50, 89.00, 299.99, 45.00])
price_tier = np.where(prices >= 100.0, "Premium Tier", "Budget Tier")
print("4. Price Tiers    :", list(zip(prices, price_tier)))

# Example 5: Dynamic Customer Discount Rate Calculation (VIP spend >= $500)
customer_spend = np.array([250, 750, 120, 1200, 490])
discount_rate = np.where(customer_spend >= 500, 0.15, 0.05)
final_bill = customer_spend * (1 - discount_rate)
print("5. Customer Spend :", customer_spend)
print("   Discount Rate  :", discount_rate)
print("   Final Bill     :", final_bill)

# Bonus: Coordinate Extraction via np.where(condition)
high_spend_indices = np.where(customer_spend >= 500)[0]
print("\\nIndices of VIP customers:", high_spend_indices)
"""))

    # 16. Array Modification
    cells.append(('markdown', """## 16. Array Modification & In-Place Mutation

### 1. Explanation
NumPy arrays are **mutable**. You can update individual elements, rectangular slices, or boolean masked subsets in-place.
Unlike creating a new array, in-place modification overwrites the existing contiguous memory buffer directly, saving memory and avoiding heap allocations.

### 2. Masked Modification (ReLU Activation Example)
In Machine Learning, the Rectified Linear Unit (ReLU) activation function sets all negative values to zero:
$$f(x) = \\max(0, x)$$
In NumPy, this is executed in a single vectorized statement:
```python
arr[arr < 0] = 0
```
"""))

    cells.append(('code', """# Array Mutation Demonstrations
# Single Element & Slice Mutation
mut_arr = np.array([10, 20, 30, 40, 50])
print("Original Array :", mut_arr)

mut_arr[0] = 999
print("After Index Mod:", mut_arr)

mut_arr[1:3] = [222, 333]
print("After Slice Mod:", mut_arr)

# Boolean Masked Mutation: Implementing ReLU / Floor Clipping
signal = np.array([-5.2, 12.4, -0.8, 45.0, -18.3, 3.1])
print("\\nRaw Signal Data    :", signal)

# Clamp all negative numbers to 0.0 in-place
signal[signal < 0] = 0.0
print("After ReLU Clamping:", signal)
"""))

    # 17. Reshaping
    cells.append(('markdown', """## 17. Array Reshaping & Dimension Inference with `-1`

### 1. Explanation
Reshaping reinterprets the dimensions and strides of an array's underlying memory buffer without moving data.
* **The Cardinal Rule:** The total number of elements must remain invariant:
  $$\\prod_{k} \\text{old\\_shape}_k = \\prod_{j} \\text{new\\_shape}_j = \\text{arr.size}$$
  If you attempt to reshape an array of 12 elements into `(3, 5)` ($15$ elements), NumPy raises a `ValueError`.

### 2. Dimension Inference with `-1`
When you specify `-1` for one of the dimensions in `reshape()`, NumPy automatically calculates the required size along that axis based on the total elements:
$$\\text{inferred\\_dim} = \\frac{\\text{total\\_size}}{\\prod \\text{specified\\_dims}}$$
You may use `-1` for **at most one** dimension per reshape call.
"""))

    cells.append(('code', """# Reshaping Demonstrations
seq = np.arange(1, 13) # 12 elements
print("Original 1D Vector (size=12):", seq)

# Reshape into (3, 4)
mat_3x4 = seq.reshape(3, 4)
print("\\nReshaped to (3, 4):\\n", mat_3x4)

# Reshape into (6, 2)
mat_6x2 = seq.reshape(6, 2)
print("\\nReshaped to (6, 2):\\n", mat_6x2)

# Automated dimension inference with -1:
# We want 2 rows, let NumPy infer the columns
auto_cols = seq.reshape(2, -1)
print(f"\\nReshape (2, -1) -> Inferred shape: {auto_cols.shape}:\\n", auto_cols)

# In Machine Learning, converting a 1D target vector into a 2D column vector:
column_vector = seq.reshape(-1, 1)
print(f"\\nColumn Vector (-1, 1) Shape: {column_vector.shape}")
"""))

    # 18. Flatten vs Ravel
    cells.append(('markdown', """## 18. `flatten()` vs. `ravel()`: Memory Copies vs. Views

### 1. Explanation: The Deep Architectural Difference
Both `flatten()` and `ravel()` collapse an $N$-dimensional array into a 1D vector. However, their memory behavior is fundamentally different:
* **`flatten()`**: **ALWAYS allocates a new copy** of the array in memory.
* **`ravel()`**: **Returns a contiguous VIEW** whenever possible. It does NOT allocate a new buffer unless the original array was non-contiguous in memory.

### 2. Practical Consequence: The Accidental Mutation Trap
If you modify an array returned by `ravel()`, **the original multi-dimensional array is mutated**!
If you modify an array returned by `flatten()`, the original array remains untouched.

### 3. Selection Rule:
* Use `ravel()` when reading or iterating through data for maximum speed and zero memory allocation.
* Use `flatten()` or `ravel().copy()` when you intend to modify the resulting 1D array without corrupting the source data.
"""))

    cells.append(('code', """# Flatten vs Ravel: Empirical Memory & Mutation Test
orig_for_flatten = np.array([[1, 2, 3], [4, 5, 6]])
orig_for_ravel   = np.array([[1, 2, 3], [4, 5, 6]])

# Apply flatten and ravel
flat = orig_for_flatten.flatten()
rav  = orig_for_ravel.ravel()

# Test view sharing via base attribute
print("flat.base is orig_for_flatten :", flat.base is orig_for_flatten, "(Independent Copy)")
print("rav.base is orig_for_ravel   :", rav.base is orig_for_ravel, "(Shared Memory View)")

# Modify element 0 in each
flat[0] = 999
rav[0]  = 999

print("\\nAfter modifying flat[0] = 999:")
print("Original Array (flatten):\\n", orig_for_flatten, "-> UNCHANGED!")

print("\\nAfter modifying rav[0] = 999:")
print("Original Array (ravel)  :\\n", orig_for_ravel, "-> MUTATED!")
"""))

    # 19. Transpose
    cells.append(('markdown', """## 19. Matrix Transposition: `arr.T` and `np.transpose()`

### 1. Explanation
Transposition swaps the axes of an array:
* For a 2D matrix of shape $(M, N)$, transposition reverses the shape to $(N, M)$:
  $$(A^T)_{i, j} = A_{j, i}$$
* In NumPy, `arr.T` is a **zero-copy view** achieved simply by reversing the strides metadata!
* For $N$-dimensional tensors, `np.transpose(arr, axes=(...))` allows arbitrary permutation of axes.

### 2. Why Transposition Matters in Data Science & AI:
1. **Feature Alignment:** In Linear Regression, transforming feature matrix $X$ ($N \\times D$) to $X^T$ ($D \\times N$) to compute the Normal Equation:
   $$\\theta = (X^T X)^{-1} X^T y$$
2. **Covariance Matrices:** Computing sample covariance matrices $\\Sigma = \\frac{1}{N} X^T X$.
3. **Neural Network Backpropagation:** Propagating error gradients backward through dense layers requires multiplying incoming gradients by the transposed weight matrix:
   $$\\delta^{(l-1)} = (W^{(l)})^T \\delta^{(l)}$$
"""))

    cells.append(('code', """# Matrix Transposition Demonstrations
# Tabular feature matrix: 3 samples x 2 features
features = np.array([
    [175.0, 70.0],  # Sample 0: [Height (cm), Weight (kg)]
    [160.0, 55.0],  # Sample 1
    [182.0, 85.0]   # Sample 2
])

print("Original Feature Matrix (3 samples x 2 features):\\n", features)
print("Shape:", features.shape)

features_transposed = features.T
print("\\nTransposed Matrix (2 features x 3 samples):\\n", features_transposed)
print("Shape:", features_transposed.shape)

# Verify zero-copy view
print("\\nfeatures.T shares memory buffer:", features_transposed.base is features)
"""))

    # 20. Concatenation
    cells.append(('markdown', """## 20. Concatenation along Specified Axes

### 1. Explanation: `np.concatenate()`
`np.concatenate([arr1, arr2, ...], axis=0)` joins a sequence of existing arrays along an **existing axis**.
* **Shape Compatibility Requirement:** All dimensions **except** the concatenation axis must match exactly.
  * Along `axis=0`: Columns must match ($N_1 \\times M$ and $N_2 \\times M \\to (N_1 + N_2) \\times M$).
  * Along `axis=1`: Rows must match ($N \\times M_1$ and $N \\times M_2 \\to N \\times (M_1 + M_2)$).
"""))

    cells.append(('code', """# Concatenation Demonstrations
batch_a = np.array([[1, 2, 3], [4, 5, 6]])  # shape (2, 3)
batch_b = np.array([[7, 8, 9], [10, 11, 12]]) # shape (2, 3)

# Concatenate along axis=0 (Row-wise: appending new samples)
concat_axis0 = np.concatenate([batch_a, batch_b], axis=0)
print("Concatenate axis=0 (Stack Rows) -> Shape:", concat_axis0.shape)
print(concat_axis0)

# Concatenate along axis=1 (Column-wise: appending new features)
concat_axis1 = np.concatenate([batch_a, batch_b], axis=1)
print("\\nConcatenate axis=1 (Stack Columns) -> Shape:", concat_axis1.shape)
print(concat_axis1)
"""))

    # 21. Stacking
    cells.append(('markdown', """## 21. Stacking: `vstack`, `hstack`, and `np.stack`

### 1. Explanation: The Crucial Difference Between Concatenation and Stacking
* **`np.vstack()` (Vertical Stack):** Stacks arrays vertically (along axis 0). Equivalent to `concatenate` along axis 0 for 2D arrays.
* **`np.hstack()` (Horizontal Stack):** Stacks arrays horizontally (along axis 1 for 2D, axis 0 for 1D).
* **`np.stack()` (New Dimension Stack):** **CREATES A BRAND NEW AXIS!**
  If you stack two 2D matrices of shape `(3, 4)` using `np.stack([a, b], axis=0)`, the resulting shape is `(2, 3, 4)`.
  This is the primary method used to assemble individual image frames into video tensors or mini-batches in Deep Learning.
"""))

    cells.append(('code', """# Stacking Demonstrations
arr1 = np.array([1, 2, 3])
arr2 = np.array([4, 5, 6])

print("arr1:", arr1)
print("arr2:", arr2)

# vstack: converts 1D to 2D rows and stacks
vstacked = np.vstack([arr1, arr2])
print("\\nnp.vstack([arr1, arr2]) -> Shape:", vstacked.shape)
print(vstacked)

# hstack: concatenates 1D arrays into longer 1D
hstacked = np.hstack([arr1, arr2])
print("\\nnp.hstack([arr1, arr2]) -> Shape:", hstacked.shape)
print(hstacked)

# np.stack: creates a brand new axis (axis=0 creates 2 x 3, axis=1 creates 3 x 2)
stacked_new_axis0 = np.stack([arr1, arr2], axis=0)
stacked_new_axis1 = np.stack([arr1, arr2], axis=1)
print("\\nnp.stack(axis=0) -> Shape:", stacked_new_axis0.shape)
print(stacked_new_axis0)
print("\\nnp.stack(axis=1) -> Shape:", stacked_new_axis1.shape)
print(stacked_new_axis1)
"""))

    # 22. Splitting
    cells.append(('markdown', """## 22. Splitting Arrays: `np.split()` vs. `np.array_split()`

### 1. Explanation
Splitting divides an array into multiple sub-arrays along a designated axis.
* **`np.split()`**: Requires **strict equal division**. If the array length along the axis is not cleanly divisible by the split count, it raises a `ValueError`.
* **`np.array_split()`**: Gracefully handles **unequal division**. If an array with 10 elements is split into 3 chunks, it returns chunks of sizes 4, 3, and 3.

### 2. Practical Application: K-Fold Cross-Validation & Batching
In Machine Learning, training sets rarely divide evenly by the number of cross-validation folds. `np.array_split` is the standard tool for partitioning datasets into $K$ evaluation folds.
"""))

    cells.append(('code', """# Splitting Demonstrations
dataset = np.arange(10) # 10 samples: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
print("Dataset to split:", dataset)

# Equal split with np.split (10 divides cleanly by 2)
split_equal = np.split(dataset, 2)
print("\\nnp.split(dataset, 2):")
for i, fold in enumerate(split_equal):
    print(f"  Chunk {i}: {fold}")

# Unequal split with np.array_split (10 does NOT divide evenly by 3)
try:
    np.split(dataset, 3)
except ValueError as e:
    print(f"\\nExpected error with np.split(dataset, 3): {e}")

# np.array_split handles this seamlessly:
split_unequal = np.array_split(dataset, 3)
print("\\nnp.array_split(dataset, 3) [Sizes: 4, 3, 3]:")
for i, fold in enumerate(split_unequal):
    print(f"  Fold {i} (len={len(fold)}): {fold}")
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 03 loaded successfully with {len(cells)} cells.")
