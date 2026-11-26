"""
part11_interview_questions.py - Section 52: 100 NumPy Interview Questions with Complete Answers for Week 6 Day 34
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 52. Comprehensive Interview Preparation: 100 Technical Questions & Answers

This section serves as an industrial-grade interview guide for Data Scientist, Machine Learning Engineer, and Quantitative Analyst roles.
The **100 questions** are partitioned into 9 core technical categories:
1. **Fundamentals (20 Questions)**
2. **Array Structure & Metadata (15 Questions)**
3. **Indexing & Slicing Mechanics (10 Questions)**
4. **Broadcasting Mechanics (15 Questions)**
5. **SIMD Vectorization & Universal Functions (10 Questions)**
6. **Mathematical & Statistical Reductions (10 Questions)**
7. **Numerical Linear Algebra (10 Questions)**
8. **Memory Layout, Cache & Performance (5 Questions)**
9. **Applied Data Science & Machine Learning (5 Questions)**
"""))

    # Questions database
    categories = [
        ("Part 1: Fundamentals (20 Questions)", 1, [
            ("What is NumPy, and who created it?", "NumPy (Numerical Python) is the foundational open-source library for scientific computing in Python, providing the N-dimensional ndarray and compiled C/Fortran routines. It was created in 2005 by Travis Oliphant by unifying Numeric and Numarray."),
            ("Why is NumPy faster than standard Python lists for numerical operations?", "NumPy stores raw, unboxed C primitives in contiguous memory blocks, enabling CPU cache prefetching and SIMD vectorization. Python lists store pointers to scattered, boxed heap PyObjects, incurring pointer dereferencing and dynamic type checking on every iteration."),
            ("What is the primary data structure in NumPy?", "The ndarray (N-dimensional array), a homogeneous collection of data stored in contiguous memory with metadata defining shape, strides, and dtype."),
            ("What does homogeneous data mean in the context of NumPy?", "Every element within the ndarray occupies the exact same number of bytes and represents the exact same binary data type (e.g., int32, float64)."),
            ("How does NumPy relate to Pandas?", "Pandas Series and DataFrame structures wrap NumPy 1D and 2D ndarrays under the hood, adding relational index labels, alignment, and heterogeneous columnar typing."),
            ("How does NumPy relate to Scikit-Learn?", "Scikit-Learn estimators natively accept NumPy ndarrays as input feature matrices X (2D) and target vectors y (1D or 2D)."),
            ("How does NumPy relate to PyTorch and TensorFlow?", "PyTorch and TensorFlow tensors share NumPy's contiguous memory model, strides, and broadcasting semantics, and provide zero-copy memory conversions (torch.from_numpy())."),
            ("What happens when you multiply a Python list by an integer vs a NumPy array by an integer?", "Multiplying a list by n duplicates the list elements n times (sequence repetition). Multiplying an ndarray by n performs element-wise scalar multiplication."),
            ("Can a standard NumPy array contain elements of different data types?", "No. Standard ndarrays are strictly homogeneous. If initialized with mixed types, NumPy upcasts all elements to the lowest common denominator (e.g., ints and floats become floats; mixed with strings becomes Unicode)."),
            ("What is the purpose of the 'axis' parameter in NumPy functions?", "The axis parameter specifies the dimension along which a mathematical reduction or transformation occurs, following the Dimensional Collapse Principle (collapsing axis k)."),
            ("What is C-order vs Fortran-order memory layout?", "C-order (row-major) stores consecutive elements of a row adjacent in memory. Fortran-order (column-major) stores consecutive elements of a column adjacent in memory."),
            ("What is the GIL, and does NumPy bypass it?", "The Global Interpreter Lock (GIL) restricts CPython to one thread per process. NumPy releases the GIL during compiled C/BLAS numerical routines, allowing multi-core CPU parallelism."),
            ("What is the difference between np.array() and np.asarray()?", "np.array() by default creates a new copy of the input object. np.asarray() avoids copying if the input is already an ndarray with matching dtype."),
            ("How do you check the version of NumPy installed?", "Using np.__version__."),
            ("Why is np.random.default_rng() preferred over legacy np.random.seed()?", "default_rng() instantiates a modern PCG64 generator with superior statistical properties, better distribution uniformity, and independent thread safety, avoiding legacy global state pollution."),
            ("What is a scalar in NumPy terminology?", "A 0-dimensional array with shape () and ndim = 0, wrapping a single numeric primitive."),
            ("What is an itemsize in an ndarray?", "The number of bytes consumed by a single element (e.g., 4 bytes for float32, 8 bytes for float64)."),
            ("How do you convert a Python tuple of numbers into an ndarray?", "np.array((1, 2, 3)) or np.asarray((1, 2, 3))."),
            ("What is BLAS and LAPACK in the context of NumPy?", "Basic Linear Algebra Subprograms (BLAS) and Linear Algebra Package (LAPACK) are highly optimized, hardware-tuned Fortran/C libraries that execute matrix multiplication, inverses, and decompositions in NumPy."),
            ("What is the return type of an array comparison like arr > 5?", "A boolean ndarray of identical shape where each element is True or False depending on the condition.")
        ]),

        ("Part 2: Array Structure & Metadata (15 Questions)", 21, [
            ("What does arr.ndim represent?", "The number of array dimensions / axes (e.g., 1 for vector, 2 for matrix, 3 for tensor)."),
            ("What does arr.shape represent?", "A tuple of integers indicating the length of the array along each respective dimension."),
            ("What does arr.size represent?", "The total count of elements across all dimensions, equal to the mathematical product of arr.shape."),
            ("What is arr.nbytes?", "The total bytes consumed by the array's data buffer, equal to arr.size * arr.itemsize."),
            ("What is the difference between np.zeros() and np.empty()?", "np.zeros() allocates memory and initializes all bits to 0. np.empty() allocates raw uninitialized memory containing whatever arbitrary garbage was in RAM, executing faster."),
            ("What does np.full((2, 3), 7) produce?", "A 2x3 matrix where every element is initialized to the scalar 7."),
            ("What is the difference between np.eye() and np.identity()?", "np.identity() creates strictly square (N x N) identity matrices. np.eye() allows non-square (N x M) matrices and diagonal offset k."),
            ("What is the difference between np.arange() and np.linspace()?", "np.arange() is step-driven ([start, stop), half-open). np.linspace() is count-driven ([start, stop], closed, specifying total number of points)."),
            ("Why does np.arange(0.0, 1.0, 0.1) sometimes produce 10 vs 11 elements?", "IEEE 754 floating-point round-off error causes fractional accumulations to evaluate inconsistently against the stop boundary."),
            ("What happens during integer overflow in an int8 array?", "The value wraps around modulo 256 without raising an exception (e.g., 127 + 1 becomes -128)."),
            ("How do you cast an array from float64 to int32?", "arr.astype(np.int32), which returns a newly allocated integer array with truncated fractional parts."),
            ("What is arr.dtype.byteorder?", "The endianness indicator: '=' for native hardware, '<' for little-endian, and '>' for big-endian."),
            ("What is np.finfo() used for?", "To inspect machine limits for floating-point dtypes, such as eps (machine precision), min, and max."),
            ("What is np.iinfo() used for?", "To inspect minimum and maximum representable values for integer dtypes (e.g., np.iinfo(np.int16).max is 32767)."),
            ("What does arr.flags['C_CONTIGUOUS'] indicate?", "A boolean indicating whether array elements are laid out consecutively in row-major memory order.")
        ]),

        ("Part 3: Indexing & Slicing Mechanics (10 Questions)", 36, [
            ("What is the difference between arr[1, 2] and arr[1][2]?", "arr[1, 2] executes a single 2D strided memory access in C. arr[1][2] extracts an intermediate 1D slice object then indexes it, degrading performance."),
            ("Does slicing an ndarray create a view or a copy?", "Standard slicing (arr[start:stop:step]) always creates a memory view sharing data with the parent array."),
            ("How do you reverse all rows of a 2D matrix while preserving columns?", "matrix[::-1, :]."),
            ("What does an ellipsis (...) signify in array indexing?", "It expands to as many colons as necessary to address all unstated intermediate dimensions (e.g., tensor[..., 0])."),
            ("How do you extract the central 2x2 submatrix of a 4x4 matrix?", "matrix[1:3, 1:3]."),
            ("What is boolean indexing?", "Selecting array elements using a boolean mask of matching shape, returning a flattened 1D array of True elements."),
            ("Why must you use & and | instead of 'and' and 'or' for boolean masks?", "Python's 'and'/'or' evaluate container truthiness via bool(), which is ambiguous for arrays. Bitwise & and | are overloaded for element-wise logic."),
            ("Why are parentheses required in (arr > 2) & (arr < 8)?", "In Python operator precedence, bitwise & binds tighter than comparison >. Without parentheses, 2 & arr evaluates first."),
            ("What does np.where(arr > 0) return when called with a single argument?", "A tuple of coordinate arrays containing the indices along each dimension where the condition is True."),
            ("What is the effect of arr[arr < 0] = 0?", "An in-place boolean assignment that clamps all negative values to zero without creating a new array.")
        ]),

        ("Part 4: Broadcasting Mechanics (15 Questions)", 46, [
            ("What is broadcasting in NumPy?", "A set of rules allowing arithmetic operations between arrays of differing shapes without allocating redundant copies of data."),
            ("From which direction does NumPy align array dimensions for broadcasting?", "From right to left (trailing dimensions first)."),
            ("When are two dimensions compatible for broadcasting?", "When they are equal in size, or when one of them is equal to 1."),
            ("What happens when one array has fewer dimensions than the other?", "Dimensions of size 1 are prepended to the left of the smaller array's shape until ranks match."),
            ("Can shape (3, 4) broadcast with shape (4,)?", "Yes. Shape (4,) becomes (1, 4), which broadcasts across the 3 rows to produce shape (3, 4)."),
            ("Can shape (3, 4) broadcast with shape (3,)?", "No! Aligning right-to-left compares 4 with 3; since neither is 1, a ValueError is raised."),
            ("How do you fix shape (3, 4) + (3,) so they broadcast along rows?", "Reshape (3,) to (3, 1) using v[:, np.newaxis] or v.reshape(-1, 1)."),
            ("Can shape (5, 1, 4) broadcast with shape (2, 4)?", "Yes. (2, 4) aligns with trailing (1, 4). Dimension 1 expands to 2, yielding resulting shape (5, 2, 4)."),
            ("Does broadcasting allocate duplicate data in RAM?", "No. It sets the stride along the expanded dimension to 0 bytes, reading the same memory location repeatedly."),
            ("How do you subtract row means from each row of a matrix M using broadcasting?", "M - M.mean(axis=1, keepdims=True)."),
            ("What is the purpose of keepdims=True in aggregations?", "It preserves the collapsed axis with size 1, allowing direct broadcasting against the original array without manual reshaping."),
            ("What is np.newaxis?", "An alias for None used in index tuples to insert a new axis of size 1 (e.g., arr[:, np.newaxis])."),
            ("Can a scalar broadcast with any array?", "Yes. A scalar has shape () and broadcasts across any tensor shape."),
            ("What is an outer product computed via broadcasting?", "Multiplying a column vector (N, 1) by a row vector (1, M) to yield an (N, M) matrix."),
            ("Why is broadcasting faster than manual tiling with np.tile()?", "np.tile() allocates physical memory copies; broadcasting operates with zero memory allocation via stride tricks.")
        ]),

        ("Part 5: SIMD Vectorization & Universal Functions (10 Questions)", 61, [
            ("What is vectorization?", "Replacing explicit loops with batch operations executed in compiled C using SIMD CPU instructions."),
            ("What does SIMD stand for?", "Single Instruction, Multiple Data."),
            ("What is a ufunc in NumPy?", "A Universal Function: a compiled C function that operates element-by-element on ndarrays, supporting broadcasting and type casting."),
            ("Name 5 common mathematical ufuncs.", "np.sqrt(), np.exp(), np.log(), np.abs(), np.sin()."),
            ("What is the difference between np.maximum() and np.max()?", "np.maximum() is an element-wise ufunc comparing two arrays. np.max() is an aggregation reduction finding the maximum value along an axis."),
            ("What does np.clip(arr, 0, 100) do?", "It caps all values below 0 to 0 and all values above 100 to 100."),
            ("How does np.log1p(x) differ from np.log(1 + x)?", "np.log1p(x) calculates log(1 + x) with numerical precision for tiny x (|x| << 1), avoiding catastrophic cancellation."),
            ("What does np.exp(x) do?", "Computes natural exponential e^x for every element."),
            ("What is ufunc accumulation (np.add.accumulate)?", "It computes a running cumulative sum along an axis, equivalent to np.cumsum()."),
            ("Can you write a custom vectorized function in NumPy?", "Yes, using np.vectorize(), though it provides syntactic convenience rather than true C-speed vectorization.")
        ]),

        ("Part 6: Mathematical & Statistical Reductions (10 Questions)", 71, [
            ("What does arr.sum(axis=0) do on a 2D matrix?", "Collapses rows, computing the sum down each column, returning a 1D array of column totals."),
            ("What is the difference between np.mean() and np.median()?", "np.mean() is the arithmetic average (sensitive to outliers). np.median() is the middle 50th percentile (robust to outliers)."),
            ("What does the 'ddof' parameter control in np.var() and np.std()?", "Delta Degrees of Freedom. ddof=0 computes population variance (divisor N). ddof=1 computes sample variance (divisor N - 1)."),
            ("What does np.ptp() calculate?", "Peak-to-peak range: np.max(arr) - np.min(arr)."),
            ("What is the difference between np.max() and np.argmax()?", "np.max() returns the maximum numeric value. np.argmax() returns the index / position of the maximum value."),
            ("What does np.argsort() return?", "An array of indices that would sort the original array in ascending order."),
            ("How do you sort an array descending using argsort?", "np.argsort(-arr) for numbers, or arr[np.argsort(arr)[::-1]]."),
            ("What does np.unique(arr, return_counts=True) return?", "A tuple: (sorted_unique_elements, frequency_counts)."),
            ("What is np.cumsum()?", "Cumulative sum of elements along a given axis."),
            ("How does np.quantile(arr, 0.75) work?", "It computes the 75th percentile (3rd quartile) of the data distribution.")
        ]),

        ("Part 7: Numerical Linear Algebra (10 Questions)", 81, [
            ("What operator represents matrix multiplication in Python 3.5+?", "The @ operator (invoking __matmul__)."),
            ("What is the difference between A * B and A @ B?", "A * B is element-wise Hadamard multiplication. A @ B is algebraic matrix dot product."),
            ("What does np.linalg.det(A) calculate?", "The determinant of square matrix A."),
            ("Why should you avoid np.linalg.inv(A) @ b when solving Ax = b?", "Explicit matrix inversion is O(N^3), computationally slow, and numerically unstable. np.linalg.solve(A, b) is faster and numerically stable."),
            ("What does np.linalg.solve(A, b) do?", "Solves the linear system of equations Ax = b using LU decomposition."),
            ("What does np.linalg.eig(A) return?", "A tuple: (eigenvalues, eigenvectors) where columns of the second array are eigenvectors."),
            ("What does np.linalg.norm(x) calculate?", "The Euclidean L2 norm of vector x (sqrt of sum of squared elements)."),
            ("What is a singular matrix?", "A square matrix with determinant 0 (non-invertible due to linearly dependent rows/columns)."),
            ("What does np.linalg.pinv(A) compute?", "The Moore-Penrose pseudo-inverse of matrix A using Singular Value Decomposition (SVD)."),
            ("What is the dot product of two 1D vectors of length N?", "The scalar sum of products of corresponding entries: sum(u_i * v_i).")
        ]),

        ("Part 8: Memory Layout, Cache & Performance (5 Questions)", 91, [
            ("Why does iterating through an array in row-major order run faster than column-major order in C-contiguous arrays?", "Row-major iteration traverses contiguous memory addresses, maximizing CPU cache line hits and hardware prefetching."),
            ("How do you inspect whether an array owns its memory or is a view?", "Check arr.base. If arr.base is None, it owns its memory; otherwise, it references another buffer."),
            ("What is the difference between arr.flatten() and arr.ravel()?", "flatten() always returns an independent memory copy. ravel() returns a view whenever possible, modifying the original if mutated."),
            ("What are strides in an ndarray?", "A tuple of bytes indicating how many bytes must be stepped in memory to advance by one index along each axis."),
            ("How does in-place operation arr += 1 save memory compared to arr = arr + 1?", "arr += 1 mutates the existing buffer in-place. arr = arr + 1 allocates a brand new buffer for the right-hand side before rebinding.")
        ]),

        ("Part 9: Applied Data Science & Machine Learning (5 Questions)", 96, [
            ("How do you detect missing values in a NumPy array?", "Using np.isnan(arr), because arr == np.nan always evaluates to False."),
            ("What is the difference between np.mean() and np.nanmean()?", "np.mean() evaluates to nan if any nan is present. np.nanmean() ignores NaNs and averages valid elements."),
            ("How do you perform Min-Max normalization in NumPy?", "(X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))."),
            ("How do you perform Z-Score standardization in NumPy?", "(X - X.mean(axis=0)) / X.std(axis=0)."),
            ("How is a forward pass of a linear neural network layer implemented in pure NumPy?", "predictions = X @ weights + bias, where broadcasting automatically adds bias to every sample.")
        ])
    ]

    for cat_title, start_idx, qas in categories:
        md = f"### {cat_title}\n"
        for offset, (q, a) in enumerate(qas):
            q_num = start_idx + offset
            md += f"**Q{q_num}: {q}**\n* **Answer:** {a}\n\n"
        cells.append(('markdown', md))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 11 loaded successfully with {len(cells)} cells.")
