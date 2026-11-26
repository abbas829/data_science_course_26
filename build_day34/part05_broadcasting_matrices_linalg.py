"""
part05_broadcasting_matrices_linalg.py - Sections 31 to 37 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 31. Broadcasting
    cells.append(('markdown', """## 31. Broadcasting: The Core Mental Model

### 1. Explanation: What is Broadcasting?
**Broadcasting** is NumPy's mechanism for executing arithmetic operations between arrays of differing shapes **without making redundant copies of data in memory**.

When you add a scalar to a matrix:
```python
matrix + 10
```
NumPy does not allocate a new matrix filled with tens. Instead, it re-reads the scalar repeatedly using a stride of 0 bytes, executing the calculation with zero memory allocation overhead!

### 2. The Four Formal Rules of Broadcasting
When operating on two arrays $A$ and $B$, NumPy compares their shapes element-by-element, **starting from the trailing (rightmost) dimensions and working leftward**:

1. **Rule 1 (Alignment):** Align the shapes of both arrays on the right.
2. **Rule 2 (Prepend 1s):** If one array has fewer dimensions than the other, prepend dimensions of size `1` to the left until both shapes have identical rank.
3. **Rule 3 (Compatibility):** Two dimensions are compatible if and only if:
   * They are equal in size, OR
   * One of them is `1`.
4. **Rule 4 (Expansion):** Any dimension with size `1` is conceptually stretched to match the larger size along that axis.
5. **Failure Condition:** If at any dimension the sizes are unequal and neither is `1`, NumPy immediately raises a `ValueError: operands could not be broadcast together`.

### 3. Visual Compatibility Diagrams

```text
Case 1: (3, 3) + (3,)  --> VALID
Array A:      3  x  3
Array B:            3   (Prepend 1 -> 1 x 3)
Match?       OK    OK   (Dimension 1 expands to 3)
Result Shape: 3  x  3

Case 2: (3, 3) + (3, 1) --> VALID
Array A:      3  x  3
Array B:      3  x  1
Match?       OK    OK   (Dimension 1 expands to 3)
Result Shape: 3  x  3

Case 3: (3, 3) + (2,)  --> INVALID (FAILS!)
Array A:      3  x  3
Array B:            2
Match?       OK   FAIL! (3 != 2 and neither is 1)
Result:      ValueError: operands could not be broadcast together
```
"""))

    cells.append(('code', """# Broadcasting In Action
# Baseline 3x3 Matrix
matrix = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print("Original Matrix (3, 3):\\n", matrix)

# 1. Scalar Broadcasting: (3, 3) + ()
print("\\n1. Matrix + 5 (Scalar Broadcast):\\n", matrix + 5)

# 2. Row Vector Broadcasting: (3, 3) + (3,)
# Vector [1, 2, 3] is added to EVERY ROW
row_vec = np.array([1, 2, 3])
print("\\n2. Matrix + Row Vector [1, 2, 3]:\\n", matrix + row_vec)

# 3. Column Vector Broadcasting: (3, 3) + (3, 1)
# Vector [[100], [200], [300]] is added to EVERY COLUMN
col_vec = np.array([[100], [200], [300]])
print("\\n3. Matrix + Column Vector [[100], [200], [300]]:\\n", matrix + col_vec)

# 4. Incompatible Broadcasting Attempt: (3, 3) + (2,)
incompatible_vec = np.array([1, 2])
try:
    result = matrix + incompatible_vec
except ValueError as e:
    print("\\n4. Incompatible Broadcast Error Captured:")
    print("  ", e)
"""))

    # 32. Broadcasting Practice
    cells.append(('markdown', """## 32. Broadcasting Practice: 7 Progressive Applied Problems

Let us solidify broadcasting mechanics through seven progressive data science problems:
1. **Add Scalar:** Add constant offset to matrix.
2. **Add Row Vector:** Apply feature-wise baseline adjustments.
3. **Add Column Vector:** Apply observation-wise baseline adjustments.
4. **Row Normalization:** Subtract each row's mean from its elements (center rows).
5. **Column Normalization:** Divide each column by its standard deviation (scale features).
6. **Pairwise Euclidean Distance Matrix:** Compute distances between $M$ 2D coordinates using broadcasting without loops!
7. **Shape Mismatch Diagnosis:** Diagnose and correct an incompatible broadcast error.
"""))

    cells.append(('code', """# 7 Broadcasting Practice Exercises with Working Solutions
A = np.array([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]) # Shape (2, 3)
print("Base Matrix A (shape 2x3):\\n", A)

# Exercise 1: Add scalar 10.0
sol1 = A + 10.0
print("\\n1. Scalar Addition (A + 10.0):\\n", sol1)

# Exercise 2: Add row vector [1.0, 2.0, 3.0] (shape: (3,))
sol2 = A + np.array([1.0, 2.0, 3.0])
print("\\n2. Row Vector Addition:\\n", sol2)

# Exercise 3: Add column vector [[100.0], [200.0]] (shape: (2, 1))
sol3 = A + np.array([[100.0], [200.0]])
print("\\n3. Column Vector Addition:\\n", sol3)

# Exercise 4: Row Mean Centering (Subtract each row's mean)
# Row means have shape (2,). We MUST reshape to (2, 1) or keepdims=True to broadcast across columns!
row_means = A.mean(axis=1, keepdims=True) # shape (2, 1)
sol4 = A - row_means
print("\\n4. Row Centering (A - row_means):\\n", sol4)
print("   Verification: Row means are now zero:", np.round(sol4.mean(axis=1), 4))

# Exercise 5: Column Standardization (Divide by column std)
col_stds = A.std(axis=0) # shape (3,) -> matches trailing dimension directly
sol5 = A / col_stds
print("\\n5. Column Scaling (A / col_stds):\\n", sol5)

# Exercise 6: Pairwise Euclidean Distances using (M, 1, D) - (1, M, D)
coords = np.array([[0, 0], [3, 4], [6, 8]], dtype=np.float64) # 3 points in 2D
# Coords shape: (3, 2). Reshape to (3, 1, 2) and (1, 3, 2)
diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :] # shape (3, 3, 2)
dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
print("\\n6. Pairwise Euclidean Distance Matrix (3x3):\\n", np.round(dist_matrix, 2))

# Exercise 7: Incompatible Shape Fix
# Problem: Add vector v = [10, 20] to A along rows (A has 2 rows, 3 cols)
v = np.array([10, 20])
# v has shape (2,). Direct addition A + v FAILS because 3 != 2.
# Fix: Expand v to column vector (2, 1)
sol7 = A + v[:, np.newaxis] # or v.reshape(2, 1)
print("\\n7. Corrected Broadcast Addition (shape 2,1 to 2,3):\\n", sol7)
"""))

    # 33. Matrix Operations
    cells.append(('markdown', """## 33. Matrix Operations: Element-Wise vs. Matrix Product (`*` vs. `@`)

### 1. Explanation: The Critical Distinction
One of the most frequent beginner bugs in Data Science is confusing element-wise multiplication with matrix multiplication:
* **`A * B` or `np.multiply(A, B)`**: **Hadamard (Element-Wise) Product.** Multiplies corresponding elements: $C_{i, j} = A_{i, j} \\times B_{i, j}$. Arrays must have identical shapes or be broadcastable.
* **`A @ B` or `np.matmul(A, B)`**: **True Matrix Multiplication.** Computes the algebraic inner dot product of rows of $A$ with columns of $B$:
  $$C_{i, j} = \\sum_{k} A_{i, k} B_{k, j}$$
  The inner dimensions must match: $(M \\times K) @ (K \\times N) \\to (M \\times N)$.

### 2. `np.matmul()` vs. `np.dot()`
* For 2D matrices, `np.matmul` and `np.dot` produce identical results.
* For N-dimensional tensors ($N > 2$):
  * `np.matmul` treats arrays as stacks of matrices residing in the last two dimensions (batch matrix multiplication).
  * `np.dot` computes complex tensor contractions over the last axis of $A$ and the second-to-last axis of $B$.
* **Best Practice:** Use `@` or `np.matmul` for all standard matrix multiplications.
"""))

    cells.append(('code', """# Element-Wise (*) vs Matrix Multiplication (@)
M1 = np.array([
    [1, 2],
    [3, 4]
])

M2 = np.array([
    [5, 6],
    [7, 8]
])

print("Matrix M1:\\n", M1)
print("Matrix M2:\\n", M2)
print("-" * 50)

# Element-Wise Product
elem_wise = M1 * M2
print("1. Element-Wise Product (M1 * M2):\\n", elem_wise)
print("   (Calculation: [[1*5, 2*6], [3*7, 4*8]])\\n")

# Matrix Multiplication
mat_mul = M1 @ M2
print("2. Matrix Multiplication (M1 @ M2):\\n", mat_mul)
print("   (Calculation: [0,0] = 1*5 + 2*7 = 19; [0,1] = 1*6 + 2*8 = 22)")
"""))

    # 34. Matrix Multiplication
    cells.append(('markdown', """## 34. Matrix Multiplication in Machine Learning: $X W + b$

### 1. Explanation: The Mathematical Foundation of Machine Learning
In linear models (Linear Regression, Logistic Regression) and Deep Neural Network layers, predictions are generated via matrix multiplication:
$$\\hat{Y} = X W + b$$
Where:
* $X$: Feature Matrix of shape $(N, D)$ ($N$ samples, $D$ features)
* $W$: Weight Matrix of shape $(D, K)$ ($D$ features, $K$ target outputs)
* $b$: Bias Vector of shape $(K,)$ (broadcasted across all $N$ samples)
* $\\hat{Y}$: Prediction Matrix of shape $(N, K)$
"""))

    cells.append(('code', """# Machine Learning Linear Model Forward Pass
# Synthetic dataset: 4 customer records x 3 features [Age, Income($k), CreditScore/100]
X = np.array([
    [25.0, 45.0, 6.5],
    [38.0, 95.0, 7.8],
    [52.0, 120.0, 8.1],
    [19.0, 20.0, 5.8]
]) # Shape (4, 3)

# Model Weights: 3 features predicting 2 targets [DefaultRiskScore, MaxLoanApproval($k)]
W = np.array([
    [0.02, 1.5],
    [-0.01, 3.2],
    [-0.05, 12.0]
]) # Shape (3, 2)

# Bias Vector for the 2 outputs
b = np.array([0.10, 5.0]) # Shape (2,)

print(f"Feature Matrix X Shape : {X.shape} (N=4 samples, D=3 features)")
print(f"Weight Matrix W Shape  : {W.shape} (D=3 features, K=2 targets)")
print(f"Bias Vector b Shape    : {b.shape} (K=2 targets)\\n")

# Forward Pass Calculation: Y_hat = X @ W + b
predictions = X @ W + b
print("Output Predictions (N=4 x K=2):\\n", np.round(predictions, 2))
"""))

    # 35. Linear Algebra Operations
    cells.append(('markdown', """## 35. Linear Algebra: Determinant, Inverse, Eigenvalues & `solve()`

### 1. Explanation
NumPy wraps the world-standard LAPACK / BLAS libraries inside `np.linalg`:
* `np.linalg.det(A)`: Determinant of matrix $A$. If $\\det(A) = 0$, the matrix is singular and cannot be inverted.
* `np.linalg.inv(A)`: Computes the explicit matrix inverse $A^{-1}$.
* `np.linalg.solve(A, b)`: Solves the linear system $A x = b$ using LU decomposition.
* `np.linalg.eig(A)`: Computes eigenvalues and eigenvectors (the basis for Principal Component Analysis).

### 2. Crucial Best Practice: NEVER Invert When Solving $Ax = b$!
Beginners often solve $Ax = b$ by writing:
```python
x = np.linalg.inv(A) @ b  # POOR NUMERICAL PRACTICE!
```
**Why this is dangerous:**
Computing an explicit matrix inverse is $O(n^3)$, computationally slow, and suffers from extreme numerical instability due to floating-point rounding errors and loss of condition number precision.
**Always use:**
```python
x = np.linalg.solve(A, b) # OPTIMAL, STABLE & FAST!
```
"""))

    cells.append(('code', """# Linear Algebra Operations Demonstration
A = np.array([
    [3.0, 1.0],
    [1.0, 2.0]
])
b = np.array([9.0, 8.0])

print("System Matrix A:\\n", A)
print("Vector b        :", b)
print("-" * 50)

# 1. Determinant
det_A = np.linalg.det(A)
print(f"1. Determinant of A       : {det_A:.4f} (Non-singular)")

# 2. Solving Ax = b via np.linalg.solve
x_solution = np.linalg.solve(A, b)
print(f"2. Solution Vector x      : {x_solution}")
print(f"   Verification (A @ x): {A @ x_solution} (Matches b exactly!)")

# 3. Eigenvalues and Eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"\\n3. Eigenvalues             : {np.round(eigenvalues, 4)}")
print("   Eigenvectors (Columns) :\\n", np.round(eigenvectors, 4))
"""))

    # 36. Missing / NaN Values
    cells.append(('markdown', """## 36. Handling Missing Data: `NaN` Mechanics

### 1. Explanation
In real-world data science, missing values are inevitable. In NumPy, missing floating-point values are represented by **`np.nan`** (Not-a-Number, defined by IEEE 754).

#### Key Properties of `np.nan`:
1. **`np.nan != np.nan`**: By IEEE standard, `NaN` is not equal to anything, including itself! You cannot check for missing values using `arr == np.nan`. You MUST use `np.isnan(arr)`.
2. **Propagation:** Standard arithmetic and aggregation functions propagate `NaN`. A single `NaN` causes `np.mean()`, `np.sum()`, and `np.std()` to evaluate to `nan`!
3. **NaN-Aware Aggregations:** NumPy provides specialized functions that ignore missing values:
   `np.nanmean()`, `np.nanmedian()`, `np.nansum()`, `np.nanstd()`, `np.nanmin()`, `np.nanmax()`.
"""))

    cells.append(('code', """# NaN Mechanics Demonstration
# Array with missing sensor readings
readings = np.array([24.5, np.nan, 26.2, 25.1, np.nan, 27.8])
print("Sensor Readings:", readings)

# Testing for NaN
print("\\nIncorrect check (readings == np.nan):", readings == np.nan, "-> NEVER USE!")
print("Correct check (np.isnan(readings))  :", np.isnan(readings))

# Standard vs. NaN-Aware Aggregations
print("\\nStandard np.mean(readings) :", np.mean(readings), "(PROPAGATES NaN!)")
print("NaN-aware np.nanmean(readings):", np.round(np.nanmean(readings), 2))
print("NaN-aware np.nanstd(readings) :", np.round(np.nanstd(readings), 2))

# Vectorized Imputation: Replace NaNs with the cohort median
median_val = np.nanmedian(readings)
imputed_readings = np.where(np.isnan(readings), median_val, readings)
print(f"\\nImputed Readings (Median = {median_val:.2f}):", imputed_readings)
"""))

    # 37. Views vs Copies
    cells.append(('markdown', """## 37. Views vs. Copies: Preventing Silent Data Science Bugs

### 1. Explanation: The Mechanism
* **View (Shallow Reference):** Shares the exact same underlying memory data buffer as the original array, but maintains its own shape, strides, and offset metadata.
  * Standard slicing (`arr[1:4]`, `arr.T`) creates a **view**.
* **Copy (Deep Allocation):** Allocates a brand-new contiguous memory buffer and copies every binary value.
  * Fancy integer indexing (`arr[[0, 2]]`), boolean masking (`arr[arr > 5]`), and explicit `.copy()` create a **copy**.

### 2. How to Verify: The `base` Attribute
Every NumPy array has a `.base` attribute:
* If `arr.base is None`: The array owns its memory buffer.
* If `arr.base is not None`: The array is a view sharing memory with `arr.base`.
"""))

    cells.append(('code', """# Views vs Copies Demonstration
original = np.array([10, 20, 30, 40, 50])

# Slice creates a view
slice_view = original[1:4]

# Explicit copy
clean_copy = original[1:4].copy()

print("Original array       :", original)
print("slice_view.base is original :", slice_view.base is original, "(Shares memory!)")
print("clean_copy.base is original :", clean_copy.base is original, "(Independent buffer)")

# Mutating the view
slice_view[0] = 999
print("\\nAfter mutating slice_view[0] = 999:")
print("slice_view     :", slice_view)
print("Original Array :", original, "<- SILENTLY MUTATED!")

# Mutating the clean copy
clean_copy[0] = 555
print("\\nAfter mutating clean_copy[0] = 555:")
print("clean_copy     :", clean_copy)
print("Original Array :", original, "<- SAFE AND UNTOUCHED!")
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 05 loaded successfully with {len(cells)} cells.")
