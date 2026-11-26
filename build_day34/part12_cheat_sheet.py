"""
part12_cheat_sheet.py - Section 53: Comprehensive NumPy Cheat Sheet for Week 6 Day 34
"""

def get_cells():
    cells = []

    cells.append(('markdown', r"""## 53. Industrial NumPy Cheat Sheet & Quick Reference

This reference synthesizes every essential syntax pattern across the 25 core operational categories in NumPy:

---

### 1. Array Creation & Instantiation
| Function | Purpose | Syntax Example |
| :--- | :--- | :--- |
| `np.array()` | Converts Python sequence to ndarray | `np.array([1, 2, 3], dtype=np.float64)` |
| `np.zeros()` | Initializes array filled with zeros | `np.zeros((3, 4), dtype=np.int32)` |
| `np.ones()` | Initializes array filled with ones | `np.ones((2, 5))` |
| `np.full()` | Initializes array filled with constant | `np.full((3, 3), 7.5)` |
| `np.empty()` | Allocates uninitialized memory buffer | `np.empty((2, 2))` |
| `np.arange()` | Step-driven range [start, stop) | `np.arange(0, 10, 2)` |
| `np.linspace()` | Count-driven closed interval [start, stop] | `np.linspace(0.0, 1.0, 11)` |
| `np.eye()` | Identity matrix with diagonal offset | `np.eye(4, k=0)` |
| `np.identity()` | Strict N x N identity matrix | `np.identity(3)` |

---

### 2. Array Metadata & Inspection
| Attribute / Function | Purpose | Syntax Example |
| :--- | :--- | :--- |
| `arr.ndim` | Number of axes / dimensions | `arr.ndim -> 2` |
| `arr.shape` | Tuple of dimensions | `arr.shape -> (3, 4)` |
| `arr.size` | Total element count | `arr.size -> 12` |
| `arr.dtype` | Data type of elements | `arr.dtype -> dtype('float64')` |
| `arr.itemsize` | Bytes per individual element | `arr.itemsize -> 8` |
| `arr.nbytes` | Total memory consumed by buffer | `arr.nbytes -> 96` |
| `arr.base` | Reference to parent if view, else None | `arr.base is None` |

---

### 3. Indexing & Slicing
| Pattern | Operation | Example |
| :--- | :--- | :--- |
| `arr[i]` | 1D index lookup | `arr[0], arr[-1]` |
| `mat[r, c]` | 2D element lookup | `mat[1, 2]` |
| `tensor[d, r, c]` | 3D element lookup | `tensor[0, 1, 3]` |
| `arr[s:e:step]` | Strided slice | `arr[1:8:2]` |
| `mat[:2, 1:]` | Rectangular 2D slice | `mat[:2, 1:]` |
| `mat[::-1, :]` | Reverse rows | `mat[::-1, :]` |

---

### 4. Boolean Indexing & Conditional Logic
| Function / Operator | Purpose | Example |
| :--- | :--- | :--- |
| `arr > threshold` | Generate boolean mask | `mask = arr > 50` |
| `&`, `\|`, `~` | Element-wise AND, OR, NOT | `(arr > 20) & (arr < 80)` |
| `arr[mask]` | Filter array by mask | `filtered = arr[arr > 0]` |
| `np.where(c, t, f)` | Vectorized ternary operator | `np.where(scores >= 60, 'Pass', 'Fail')` |
| `np.where(c)` | Get indices where True | `indices = np.where(arr > 100)[0]` |

---

### 5. Reshaping, Views & Structural Transforms
| Function / Method | Purpose | Example |
| :--- | :--- | :--- |
| `arr.reshape()` | Reinterprets dimensions | `arr.reshape(3, 4)` or `arr.reshape(2, -1)` |
| `arr.T` | Matrix transposition | `mat.T` |
| `arr.flatten()` | Collapses to 1D (always copies) | `copy_1d = mat.flatten()` |
| `arr.ravel()` | Collapses to 1D (view if contiguous) | `view_1d = mat.ravel()` |
| `arr.copy()` | Explicit deep memory copy | `clean = arr.copy()` |

---

### 6. Combining & Partitioning
| Function | Purpose | Example |
| :--- | :--- | :--- |
| `np.concatenate()` | Joins arrays along existing axis | `np.concatenate([A, B], axis=0)` |
| `np.vstack()` | Stacks vertically (row-wise) | `np.vstack([a, b])` |
| `np.hstack()` | Stacks horizontally (column-wise) | `np.hstack([a, b])` |
| `np.stack()` | Stacks along a NEW axis | `np.stack([m1, m2], axis=0)` |
| `np.split()` | Splits array equally | `np.split(arr, 2)` |
| `np.array_split()` | Splits array unequally | `np.array_split(arr, 3)` |

---

### 7. Universal Functions (ufuncs) & Aggregations
| Function | Purpose | Example |
| :--- | :--- | :--- |
| `np.sqrt()`, `np.exp()` | Square root, natural exponential | `np.sqrt(x), np.exp(x)` |
| `np.log()`, `np.log1p()` | Natural log, log(1 + x) | `np.log(x), np.log1p(x)` |
| `np.abs()`, `np.clip()` | Absolute value, boundary clamping | `np.abs(x), np.clip(x, 0, 100)` |
| `np.sum()`, `np.mean()` | Total sum, arithmetic average | `arr.sum(axis=0), arr.mean(axis=1)` |
| `np.std()`, `np.var()` | Standard deviation, variance | `np.std(x, ddof=1), np.var(x)` |
| `np.min()`, `np.max()` | Minimum and maximum values | `np.min(arr), np.max(arr)` |
| `np.ptp()` | Peak-to-peak range (max - min) | `np.ptp(arr, axis=0)` |
| `np.argmin()`, `np.argmax()` | Indices of min and max values | `np.argmin(arr), np.argmax(arr)` |
| `np.sort()`, `arr.sort()` | Sorted copy vs. in-place sort | `np.sort(a) vs a.sort()` |
| `np.argsort()` | Indices that sort the array | `rankings = np.argsort(-scores)` |
| `np.unique()` | Sorted unique items and counts | `u, c = np.unique(arr, return_counts=True)` |

---

### 8. Matrix Multiplication & Linear Algebra
| Function / Operator | Purpose | Example |
| :--- | :--- | :--- |
| `*` | Hadamard element-wise multiplication | `A * B` |
| `@` or `np.matmul()` | Matrix dot product | `A @ B` |
| `np.linalg.det()` | Determinant of square matrix | `np.linalg.det(A)` |
| `np.linalg.inv()` | Matrix inversion | `np.linalg.inv(A)` |
| `np.linalg.solve()` | Solves Ax = b without inversion | `np.linalg.solve(A, b)` |
| `np.linalg.eig()` | Eigenvalues and eigenvectors | `vals, vecs = np.linalg.eig(A)` |
| `np.linalg.norm()` | Vector or matrix norm | `np.linalg.norm(x)` |
| `np.linalg.pinv()` | Pseudo-inverse via SVD | `np.linalg.pinv(A)` |

---

### 9. Missing Values & Data Cleaning
| Function | Purpose | Example |
| :--- | :--- | :--- |
| `np.isnan()` | Boolean mask of NaN entries | `np.isnan(arr)` |
| `np.nanmean()` | Mean ignoring NaNs | `np.nanmean(arr, axis=0)` |
| `np.nanstd()`, `np.nansum()` | Std and sum ignoring NaNs | `np.nanstd(arr), np.nansum(arr)` |
| `np.nanmedian()` | Median ignoring NaNs | `np.nanmedian(arr)` |
| Imputation pattern | Replace NaNs with column medians | `np.where(np.isnan(col), med, col)` |

---

### 10. Modern Random Generation (`np.random.default_rng`)
| Method | Purpose | Example |
| :--- | :--- | :--- |
| `rng.random()` | Uniform floats in [0.0, 1.0) | `rng.random(size=(3, 3))` |
| `rng.integers()` | Discrete integers [low, high) | `rng.integers(1, 100, size=10)` |
| `rng.uniform()` | Continuous uniform distribution | `rng.uniform(10.0, 50.0, size=5)` |
| `rng.normal()` | Gaussian normal distribution | `rng.normal(loc=0.0, scale=1.0, size=1000)` |
| `rng.choice()` | Random sampling from 1D array | `rng.choice(items, size=10, p=probs)` |
| `rng.shuffle()` | Shuffles array in-place | `rng.shuffle(arr)` |
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 12 loaded successfully with {len(cells)} cells.")
