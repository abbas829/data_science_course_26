"""
part10_interview_questions.py - Section 65: 125 Advanced NumPy Interview Questions for Week 6 Day 35
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 65. Advanced Interview Preparation: 125 Technical Questions & Model Answers

This section provides an exhaustive technical preparation guide for Quantitative Developers, Machine Learning Engineers, and Data Scientists.
The **125 questions** are organized across 9 core architectural domains:
1. **Fundamentals & ndarray Model (15 Questions)**
2. **Advanced & Fancy Indexing (15 Questions)**
3. **Tensor Broadcasting Mechanics (20 Questions)**
4. **SIMD Vectorization & Universal Functions (15 Questions)**
5. **Memory Layout, Strides & Views vs. Copies (15 Questions)**
6. **Performance Optimization & Anti-Patterns (15 Questions)**
7. **Numerical Linear Algebra & Decompositions (10 Questions)**
8. **Einstein Summation (`np.einsum`) (5 Questions)**
9. **Machine Learning & Pipeline Applications (10 Questions)**
"""))

    categories = [
        ("Part 1: Fundamentals & ndarray Model (15 Questions)", 1, [
            ("What is the difference between an ndarray's shape and its strides?", "Shape defines the logical length along each dimension (e.g. (3, 4)). Strides define the physical number of bytes the memory pointer must advance in RAM to step by 1 index along each dimension (e.g. (32, 8) for float64)."),
            ("Can two arrays have identical shapes and dtypes but different strides?", "Yes. A transposed matrix or strided slice shares the same shape and dtype but has different strides (e.g. reversed or multiplied)."),
            ("What does arr.flags['OWNDATA'] indicate?", "A boolean indicating whether the ndarray allocated and owns its memory buffer (True) or is a view sharing memory with another object (False)."),
            ("What is the difference between np.empty() and np.zeros() at the OS level?", "np.zeros allocates memory and explicitly writes 0 bits to every byte (or requests zeroed pages from the OS). np.empty merely claims heap space without initializing, containing random preexisting RAM data, making it faster."),
            ("What happens to an array when you change its shape via arr.shape = (new_shape)?", "If the new shape is compatible with current strides and contiguity, it modifies the shape metadata in-place without copying data. If non-contiguous, it raises an AttributeError."),
            ("Why does arr.astype() always create a copy?", "Because converting data types changes the physical byte width or bit representation of each element, requiring allocating a new buffer and translating binary values."),
            ("What is the difference between itemsize and nbytes?", "itemsize is the byte size of a single element (e.g. 8 for float64). nbytes is total buffer memory, equal to itemsize * arr.size."),
            ("What is an array's byteorder flag?", "It specifies system endianness: '=' for native hardware, '<' for little-endian, '>' for big-endian, and '|' for not applicable (e.g. single-byte types)."),
            ("How does NumPy handle 0-dimensional arrays?", "A 0D array has shape () and ndim=0. It holds a single scalar wrapped in an ndarray, allowing it to participate in array operations and in-place mutations."),
            ("What is a structured array in NumPy?", "An ndarray whose dtype is composed of named fields of heterogeneous types, similar to a C-struct (e.g. dtype=[('id', 'i4'), ('price', 'f8')])."),
            ("What is the difference between float32 and float64 in terms of machine epsilon?", "float32 has ~7 decimal digits of precision with machine epsilon ~1.19e-7. float64 has ~15-17 decimal digits with epsilon ~2.22e-16."),
            ("How does NumPy implement memory alignment?", "NumPy attempts to align data buffers on byte boundaries divisible by the itemsize (e.g. 64-bit aligned for float64) to maximize CPU memory bus transfer efficiency."),
            ("What is the function of np.ascontiguousarray()?", "It returns an array laid out in C-contiguous row-major order. If the input is already C-contiguous, it returns the input without copying; otherwise, it creates a new contiguous copy."),
            ("What is Fortran order (F-order)?", "Column-major memory layout where elements of the same column are stored consecutively in RAM. Default in Fortran and MATLAB; available in NumPy via order='F'."),
            ("Can you instantiate an ndarray without a memory buffer?", "No. Every valid ndarray points to a valid memory address, even if its size is 0.")
        ]),

        ("Part 2: Advanced & Fancy Indexing (15 Questions)", 16, [
            ("Why does fancy indexing always return a copy, whereas slicing returns a view?", "Slices can be described using constant stride mathematics over an existing buffer. Fancy indexing selects arbitrary, non-monotonic, or repeated coordinates, which cannot be represented by a single linear stride formula, forcing memory allocation."),
            ("What is the output shape of matrix[row_idx, col_idx] when row_idx and col_idx are 1D arrays of length K?", "Shape (K,), containing the coordinate pairs (row_idx[i], col_idx[i]). It does NOT produce a K x K submatrix!"),
            ("How do you extract a rectangular K x M submatrix using row and column index arrays?", "Using np.ix_(rows, cols), or by broadcasting rows[:, None] and cols[None, :]."),
            ("What is the difference between arr[[0, 1]] and arr[0:2]?", "arr[[0, 1]] uses fancy indexing and returns a new memory copy. arr[0:2] uses basic slicing and returns a zero-copy view."),
            ("What happens if you assign values using duplicate indices in fancy indexing: arr[[1, 1]] = [10, 20]?", "The assignment evaluates sequentially; the last assigned value persists, so arr[1] becomes 20."),
            ("What happens with in-place increment on duplicate indices: arr[[1, 1]] += 1?", "Because arr[[1, 1]] extracts a temporary copy, the increment is only applied once to the underlying index in Python, not twice! To increment multiple times, use np.add.at()."),
            ("What is np.add.at(arr, indices, values)?", "An unbuffered in-place ufunc accumulation that correctly increments elements at repeated indices multiple times without dropping operations."),
            ("What does np.take(arr, indices, axis=1) do?", "Extracts slices along column axis 1 at the specified integer indices. Equivalent to fancy indexing along axis 1."),
            ("How does np.take_along_axis() differ from np.take()?", "np.take uses a single 1D index array applied statically. np.take_along_axis takes an index tensor of matching rank where the index values vary dynamically per 1D slice."),
            ("What is the requirement on the index array passed to np.take_along_axis?", "It must have the exact same number of dimensions (ndim) as the input array, and its shapes must match along all non-indexed axes."),
            ("What does np.put(arr, indices, values) do?", "Replaces elements at flat 1D memory indices in-place."),
            ("What is the difference between np.select() and np.where()?", "np.where handles a single binary condition (if-else). np.select takes an arbitrary list of boolean conditions and corresponding choices, evaluating in priority order."),
            ("What happens if none of the conditions in np.select() are met for an element?", "It assigns the value specified by the 'default' parameter (defaulting to 0)."),
            ("How does np.choose() work?", "It uses an array of integer codes (0 to K-1) to select elements from a list of K choice arrays or scalars."),
            ("What error occurs if an index in np.choose() equals K for K choices?", "ValueError: invalid entry in choice array; choice K out of bounds.")
        ]),

        ("Part 3: Tensor Broadcasting Mechanics (20 Questions)", 31, [
            ("What are the four formal rules of NumPy broadcasting?", "1. Compare dimensions right-to-left. 2. Prepend 1s to smaller ranks. 3. Dimensions are compatible if equal or if one is 1. 4. Dimensions of size 1 expand to match the other array."),
            ("Does broadcasting allocate duplicate data in system memory?", "No. It sets the byte stride along the expanded axis to 0 bytes, reading the identical memory address repeatedly."),
            ("What is the resulting shape of broadcasting (4, 1, 3) and (2, 3)?", "(4, 2, 3). Shape B prepends to (1, 2, 3); axis 1 expands to 2, axis 0 expands to 4."),
            ("Can shape (5, 3) broadcast with (5,)?", "No! Right-to-left comparison aligns 3 with 5; since neither is 1, it raises ValueError."),
            ("How do you make shape (5,) broadcast across columns of a (5, 3) matrix?", "Reshape (5,) to (5, 1) using v[:, np.newaxis] or v.reshape(-1, 1)."),
            ("What is the resulting shape of (10, 1, 1) + (1, 20, 30)?", "(10, 20, 30). Mutually orthogonal broadcasting across all three axes."),
            ("What is the difference between np.broadcast_to(arr, shape) and np.tile(arr, reps)?", "broadcast_to creates a zero-copy read-only view with stride 0. tile physically allocates and duplicates memory blocks."),
            ("Why is np.broadcast_to() marked read-only (writeable=False)?", "Because multiple array coordinates map to the same physical memory address; writing to one cell would mutate multiple cells simultaneously."),
            ("What function checks shape compatibility without performing array computation?", "np.broadcast_shapes(*shapes)."),
            ("Can a 0-dimensional scalar broadcast with any array?", "Yes. A scalar has shape () and broadcasts across any tensor shape."),
            ("How do you compute an outer product between 1D vectors a and b using broadcasting?", "a[:, np.newaxis] * b[np.newaxis, :]."),
            ("What does keepdims=True do in reductions (sum, mean)?", "Preserves the reduced axis with length 1 instead of collapsing it, allowing immediate broadcasting back against the original array."),
            ("What is the resulting shape of broadcasting (2, 3, 4) and (4,)?", "(2, 3, 4). The trailing dimension 4 matches directly."),
            ("What is the resulting shape of broadcasting (2, 3, 4) and (3, 1)?", "(2, 3, 4). Shape (3, 1) prepends to (1, 3, 1); axis 0 expands to 2, axis 2 expands to 4."),
            ("Can shape (3, 4) broadcast with (4, 3)?", "No. Aligning right-to-left compares 4 with 3, which fails."),
            ("How many bytes does np.broadcast_to(np.zeros(1), (1000, 1000)).nbytes report?", "8,000,000 bytes (logical size), but its underlying buffer consumes only 8 physical bytes!"),
            ("What are the strides of np.broadcast_to(np.array([1, 2, 3]), (4, 3))?", "(0, 8) for float64. The stride along axis 0 is 0 bytes!"),
            ("In what direction are dimensions compared during broadcasting?", "Strictly from right to left (trailing axes first)."),
            ("Can broadcasting occur between 3 or more arrays simultaneously?", "Yes. NumPy aligns all shapes right-to-left and finds the maximum dimension along each axis."),
            ("Why is broadcasting faster than explicit loops in Python?", "Broadcasting loops are executed in compiled C with zero-stride pointer reuse, bypassing Python interpreter overhead entirely.")
        ]),

        ("Part 4: SIMD Vectorization & Universal Functions (15 Questions)", 51, [
            ("What is SIMD vectorization?", "Single Instruction, Multiple Data: a CPU hardware architecture that allows a single vector register instruction to process multiple numerical values simultaneously."),
            ("What CPU vector instruction sets does NumPy leverage?", "Intel SSE, AVX, AVX-512, and ARM NEON."),
            ("Does np.vectorize() compile Python code to machine code?", "No. It is a syntactic convenience wrapper that runs a standard Python interpreter loop internally."),
            ("Why is true NumPy vectorization 50x-100x faster than np.vectorize?", "True vectorization runs compiled C routines that avoid Python object allocation, dynamic typing, and pointer dereferencing."),
            ("What is a ufunc reduction?", "An operation that reduces an array's dimension by applying a binary ufunc repeatedly along an axis (e.g. np.add.reduce is np.sum)."),
            ("What is ufunc accumulation?", "An operation that stores intermediate results of a reduction along an axis (e.g. np.add.accumulate is np.cumsum)."),
            ("What does np.maximum.accumulate(arr) calculate?", "The running peak (maximum watermark) up to each point in the array."),
            ("What does np.minimum.accumulate(arr) calculate?", "The running trough (minimum watermark) up to each point in the array."),
            ("What is the difference between np.diff() and np.ediff1d()?", "np.diff operates along a specified axis. np.ediff1d flattens the array before computing differences."),
            ("What does the 'n' parameter in np.diff(arr, n=2) represent?", "The order of differencing (e.g. n=2 calculates differences of differences, representing acceleration)."),
            ("How does np.clip(arr, a_min, a_max) work?", "It caps all elements smaller than a_min to a_min, and all larger than a_max to a_max, in compiled C."),
            ("What is catastrophic cancellation in floating-point math?", "Subdividing or subtracting two nearly identical large numbers, resulting in a severe loss of significant precision digits."),
            ("Why is np.log1p(x) preferred over np.log(1 + x) for small x?", "When |x| << 1, 1 + x rounds off to 1.0, losing precision. np.log1p evaluates log(1 + x) accurately via Taylor expansion."),
            ("Why is np.expm1(x) preferred over np.exp(x) - 1 for small x?", "It computes e^x - 1 accurately for tiny x without losing precision to floating-point truncation."),
            ("What is the Softmax cross-entropy numerical stability trick?", "Subtracting the maximum value from logits before exponentiation to prevent overflow to infinity: exp(x - max(x)).")
        ]),

        ("Part 5: Memory Layout, Strides & Views vs. Copies (15 Questions)", 66, [
            ("What are the strides of a C-contiguous matrix of shape (3, 4) with dtype float64?", "(32, 8). Moving 1 column steps 8 bytes; moving 1 row steps 4 * 8 = 32 bytes."),
            ("What are the strides of that same matrix when transposed (arr.T)?", "(8, 32). Transposition simply reverses the strides tuple."),
            ("Does transposing an array copy its data?", "No. Transposing is an O(1) operation that swaps shape and strides metadata, creating a view."),
            ("What is the difference between np.shares_memory() and np.may_share_memory()?", "np.shares_memory provides an exact, deterministic memory overlap test. np.may_share_memory is a faster heuristic with rare false positives."),
            ("Why does column-wise iteration on a large C-contiguous matrix run slower than row-wise iteration?", "Row-wise iteration accesses contiguous memory addresses, loading 64-byte cache lines efficiently. Column-wise iteration jumps across rows, causing cache misses on every access."),
            ("What does arr.base return for an array created via basic slicing?", "A reference to the parent array object whose memory buffer is being shared."),
            ("What does arr.base return for an array created via fancy indexing?", "None, because fancy indexing allocates an independent buffer and owns its data."),
            ("How does np.ravel() differ from np.flatten()?", "np.flatten always returns a newly allocated copy. np.ravel returns a view whenever contiguous memory permits."),
            ("Can reshaping an array ever force a copy?", "Yes. If an array is non-contiguous (e.g. after transposition and slicing), reshaping into certain shapes requires allocating a contiguous copy."),
            ("How can you verify if an array is contiguous?", "Check arr.flags['C_CONTIGUOUS'] or arr.flags['F_CONTIGUOUS']."),
            ("What is a 64-byte CPU cache line?", "The minimum unit of memory transferred between system RAM and CPU L1/L2 cache, holding 8 double-precision floats."),
            ("Why should you avoid repeatedly growing arrays with np.append in a loop?", "np.append reallocates a brand new buffer and copies all existing elements on every call, leading to O(N^2) quadratic runtime."),
            ("How does buffer pre-allocation solve the dynamic array bottleneck?", "By allocating the final required buffer upfront using np.empty(), subsequent assignments operate in O(1) constant time."),
            ("What is the memory overhead of a Python list of 1,000,000 integers vs an int64 ndarray?", "A Python list consumes ~36 MB due to 64-bit pointers and boxed PyObject structs. An int64 ndarray consumes exactly 8 MB."),
            ("Can an array view have a different dtype than its parent?", "Yes, using arr.view(new_dtype), which reinterprets the raw binary memory buffer under a different type layout.")
        ]),

        ("Part 6: Performance Optimization & Anti-Patterns (15 Questions)", 81, [
            ("What is the time complexity of full sorting vs quickselect for Top-K selection?", "Full sort (np.sort/argsort) is O(N log N). Quickselect (np.argpartition) is O(N) linear time."),
            ("When should you use np.argpartition over np.argsort?", "Whenever you only need the Top-K or Bottom-K elements and do not require the remaining N - K elements to be sorted."),
            ("Why is iterating through an ndarray in a Python loop considered an anti-pattern?", "Each loop iteration incurs CPython bytecode dispatch, dynamic type checking, and boundary checking, forfeiting SIMD speed."),
            ("How can downcasting float64 to float32 double your computational throughput?", "float32 uses half the memory (4 bytes vs 8 bytes), doubling the number of values that fit in CPU vector registers and L1/L2 caches."),
            ("What is an out-of-place operation in NumPy?", "An operation like a = a + b that allocates an intermediate buffer before rebinding, consuming extra memory."),
            ("How do you make arithmetic in-place to avoid temporary allocations?", "Use in-place augmented assignment operators: a += b, a *= 2.0."),
            ("What is the out= parameter present in many NumPy functions?", "An optional argument allowing you to specify a pre-allocated destination buffer to store the result, avoiding new allocations."),
            ("Why does repeated matrix-vector multiplication in a loop degrade if arrays are non-contiguous?", "BLAS routines require contiguous buffers. Non-contiguous inputs force BLAS to make internal temporary copies before computing."),
            ("How does chunking resolve memory limits in pairwise distance calculations?", "By partitioning N observations into chunks of size B, the memory drops from O(N^2 D) to O(B N D), allowing execution in RAM."),
            ("What is memory fragmentation and how can NumPy suffer from it?", "Allocating and freeing many temporary large arrays creates non-contiguous gaps in process RAM, eventually causing MemoryError even when total free RAM appears sufficient."),
            ("Why is converting an ndarray to a Python list and back an anti-pattern?", "It destroys contiguous memory, boxes raw numbers into PyObjects, and triggers massive heap reallocation."),
            ("What does the 'mode' parameter do in np.convolve?", "mode='full' computes full convolution (len N+M-1); mode='same' returns output of length max(N, M); mode='valid' computes output only where signals completely overlap."),
            ("Why is np.searchsorted faster than linear search?", "np.searchsorted executes binary search in O(log N) time on sorted data, compared to O(N) for linear scans."),
            ("What does np.digitize do in feature engineering?", "Bins continuous variables into discrete category codes, useful for decision tree binning and tabular feature encoding."),
            ("How do you benchmark execution time accurately in Python?", "Using time.perf_counter() with multiple iterations and warmup runs, or the timeit module.")
        ]),

        ("Part 7: Numerical Linear Algebra & Decompositions (10 Questions)", 96, [
            ("What is the difference between @, np.matmul, and np.dot?", "@ and np.matmul compute standard matrix products and batch matrix multiplications. np.dot performs matrix multiplication on 2D but tensor contractions on higher dimensions."),
            ("What algorithm does np.linalg.solve use internally?", "LAPACK routine gesv, which computes an LU decomposition with partial pivoting."),
            ("Why is np.linalg.solve(A, b) numerically superior to np.linalg.inv(A) @ b?", "Explicit matrix inversion introduces round-off error, squares condition numbers, and requires O(N^3) work; LU solving is faster and backward stable."),
            ("What does a matrix determinant det(A) = 0 signify?", "The matrix is singular (non-invertible); its columns or rows are linearly dependent."),
            ("What does np.linalg.pinv() compute?", "The Moore-Penrose pseudo-inverse using Singular Value Decomposition (SVD), working even on singular and non-square matrices."),
            ("What are eigenvalues and eigenvectors?", "Scalars lambda and non-zero vectors v such that A v = lambda v, computed via np.linalg.eig()."),
            ("What is a condition number (np.linalg.cond)?", "A measure of how sensitive the solution of a linear system is to numerical perturbations in input data. High condition numbers indicate ill-conditioned systems."),
            ("What is the Euclidean L2 norm of a vector?", "The square root of the sum of squared vector components: ||v|| = sqrt(sum(v_i^2)), computed via np.linalg.norm()."),
            ("What is the Frobenius norm of a matrix?", "The square root of the sum of the absolute squares of all matrix elements: sqrt(sum(A_ij^2))."),
            ("How do you compute the sample covariance matrix from centered data X without np.cov?", "(X.T @ X) / (N - 1).")
        ]),

        ("Part 8: Einstein Summation (np.einsum) (5 Questions)", 106, [
            ("What is the Einstein summation convention?", "Any index variable that appears repeatedly in input operands but is omitted from output subscripts is automatically summed over."),
            ("How do you express a matrix transpose using einsum?", "np.einsum('ij->ji', M)."),
            ("How do you express batched matrix multiplication (B, M, K) @ (B, K, N) in einsum?", "np.einsum('bij,bjk->bik', A, B)."),
            ("How do you compute the trace of a square matrix using einsum?", "np.einsum('ii->', M)."),
            ("What are the advantages of einsum over chaining transpose, reshape, and matmul?", "einsum expresses complex multidimensional tensor contractions in a single readable equation, avoiding intermediate array allocations.")
        ]),

        ("Part 9: Machine Learning & Pipeline Applications (10 Questions)", 111, [
            ("Why must feature scaling parameters (mu, sigma) be computed solely on training data?", "Computing statistics on the entire dataset causes data leakage, allowing test set information to contaminate model representations."),
            ("How do you handle zero-variance (constant) columns when standardizing features?", "Detect features where std == 0 and substitute 1.0 in the denominator to avoid division by zero."),
            ("What is the advantage of Robust Scaling (median/IQR) over Z-score standardization?", "Median and IQR are resilient to extreme outliers, whereas mean and standard deviation are heavily distorted by extreme values."),
            ("How does vectorization enable mini-batch training in deep learning?", "By grouping observations into a 2D matrix (B, D), weights into (D, K), and computing predictions via a single BLAS matrix product B @ W."),
            ("How is linear regression inference implemented in pure NumPy?", "y_pred = X @ weights + bias, where broadcasting automatically adds bias to every observation."),
            ("How is Binary Cross-Entropy loss computed stably in pure NumPy?", "-np.mean(y * np.log(np.clip(p, 1e-15, 1 - 1e-15)) + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1 - 1e-15)))."),
            ("How do you generate a random permutation for dataset shuffling?", "Using modern generator method rng.permutation(N)."),
            ("How is a confusion matrix constructed using pure NumPy?", "By summing boolean conjunctions across true and predicted labels: tp = np.sum((y==1) & (pred==1)), etc."),
            ("What is the normal equation for Ordinary Least Squares in pure NumPy?", "w = np.linalg.solve(X.T @ X, X.T @ y)."),
            ("How does NumPy serve as the foundation of Scikit-Learn and PyTorch?", "Both libraries adopt NumPy's ndarray memory model, strides, contiguous buffer layout, and C-interoperability conventions.")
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
    print(f"Part 10 loaded successfully with {len(cells)} cells.")
