"""
part08_guided_practice.py - Section 49: 50 Guided Practice Exercises for Week 6 Day 34
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 49. Guided Hands-On Practice: 50 Structured Exercises

This section provides **50 progressively challenging exercises** distributed across four competency tiers:
* **Level 1 — Beginner Foundations (Exercises 1–15)**
* **Level 2 — Intermediate Array Operations (Exercises 16–35)**
* **Level 3 — Advanced Broadcasting & Linear Algebra (Exercises 36–45)**
* **Level 4 — Real-World Data Science Pipelines (Exercises 46–50)**

Every exercise follows the required professional engineering format:
`Objective` $\\to$ `Problem` $\\to$ `Relevant Concept` $\\to$ `Starter Code` $\\to$ `Expected Result` $\\to$ `Working Solution` $\\to$ `Technical Explanation`.
"""))

    # Define all 50 exercises
    ex_defs = [
        # Level 1: 1-15
        (1, "Beginner", "1D Array Creation & Memory Inspection",
         "Create a 1D NumPy array containing the numbers [10, 20, 30, 40, 50] with dtype float64 and display its shape, ndim, and nbytes.",
         "np.array(), shape, ndim, nbytes",
         "# Starter Code\narr = np.array([10, 20, 30, 40, 50], dtype=np.float64)\n# TODO: print metadata\n",
         "Shape: (5,), ndim: 1, nbytes: 40 bytes (5 * 8 bytes).",
         """arr = np.array([10, 20, 30, 40, 50], dtype=np.float64)
print(f"Array: {arr}")
print(f"Shape: {arr.shape} | ndim: {arr.ndim} | nbytes: {arr.nbytes} bytes")""",
         "np.array wraps the Python list in a contiguous C array buffer. Each float64 takes 8 bytes, so 5 * 8 = 40 bytes."),

        (2, "Beginner", "2D Matrix Construction from Nested Lists",
         "Create a 3x3 matrix containing numbers 1 to 9 and inspect its row count and column count.",
         "Nested lists to 2D ndarray",
         "# Starter Code\nmatrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])\n# TODO: display shape\n",
         "Matrix of shape (3, 3).",
         """matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("Matrix:\\n", matrix)
print(f"Dimensions: {matrix.ndim}D | Shape: {matrix.shape}")""",
         "NumPy infers dimension 0 (3 rows) and dimension 1 (3 columns) from the nested list structure."),

        (3, "Beginner", "Generating Constant Baseline Arrays with np.full",
         "Create a 2x4 array pre-filled with the constant value 3.14.",
         "np.full(shape, fill_value)",
         "# Starter Code\n# TODO: create 2x4 array filled with 3.14\n",
         "Array of shape (2, 4) where all 8 elements equal 3.14.",
         """const_arr = np.full((2, 4), fill_value=3.14, dtype=np.float64)
print("Constant Array:\\n", const_arr)""",
         "np.full allocates a buffer and initializes all elements to the scalar value efficiently."),

        (4, "Beginner", "Sequential Range Generation with np.arange",
         "Generate an array of all even numbers from 10 up to (and including) 30.",
         "np.arange(start, stop, step)",
         "# Starter Code\n# TODO: generate even numbers 10 to 30 inclusive\n",
         "Array: [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30].",
         """evens = np.arange(10, 31, 2)
print("Even numbers 10 to 30:", evens)""",
         "Because stop is exclusive, setting stop=31 guarantees that 30 is included."),

        (5, "Beginner", "Evenly Spaced Domain Grids with np.linspace",
         "Generate exactly 7 evenly spaced numbers between 0.0 and 1.0.",
         "np.linspace(start, stop, num)",
         "# Starter Code\n# TODO: 7 points from 0.0 to 1.0\n",
         "Array of 7 floats starting at 0.0 and ending at 1.0 with delta 1/6.",
         """grid = np.linspace(0.0, 1.0, 7)
print("7 points on [0, 1]:", np.round(grid, 4))""",
         "np.linspace divides the closed interval [0, 1] into exactly 6 sub-intervals."),

        (6, "Beginner", "Identity Matrix Construction with np.eye",
         "Create a 4x4 identity matrix with integer data type.",
         "np.eye(N, dtype)",
         "# Starter Code\n# TODO: 4x4 identity matrix of int32\n",
         "4x4 matrix with 1 on the main diagonal and 0 elsewhere.",
         """I4 = np.eye(4, dtype=np.int32)
print("4x4 Identity Matrix:\\n", I4)""",
         "np.eye creates a diagonal identity matrix used as the multiplicative identity in matrix algebra."),

        (7, "Beginner", "Explicit Dtype Casting with astype()",
         "Cast an array of floats [1.9, 2.1, 3.8, 4.0] into integers.",
         "arr.astype(np.int32)",
         "# Starter Code\nfloats = np.array([1.9, 2.1, 3.8, 4.0])\n# TODO: cast to int\n",
         "Array: [1, 2, 3, 4] with dtype int32.",
         """floats = np.array([1.9, 2.1, 3.8, 4.0])
ints = floats.astype(np.int32)
print(f"Original: {floats} ({floats.dtype})")
print(f"Casted  : {ints} ({ints.dtype})")""",
         "astype(int32) truncates decimals towards zero and allocates a new integer buffer."),

        (8, "Beginner", "Multi-Dimensional Element Indexing",
         "Access the element in row 1, column 2 of a 3x3 matrix.",
         "matrix[r, c]",
         "# Starter Code\nM = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])\n# TODO: access row 1, col 2\n",
         "Value: 60.",
         """M = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
val = M[1, 2]
print("Element at M[1, 2]:", val)""",
         "Zero-indexing maps row 1 to the second row and col 2 to the third column."),

        (9, "Beginner", "1D Vector Slicing with Steps",
         "Extract every second element starting from index 1 to index 7 from a 10-element array.",
         "arr[start:stop:step]",
         "# Starter Code\na = np.arange(10)\n# TODO: slice from index 1 to 7 with step 2\n",
         "Array: [1, 3, 5, 7].",
         """a = np.arange(10)
subset = a[1:8:2]
print("Sliced subset:", subset)""",
         "Slice notation [1:8:2] visits indices 1, 3, 5, 7."),

        (10, "Beginner", "Array Inversion along Axis",
         "Reverse the order of elements in a 1D vector using negative striding.",
         "arr[::-1]",
         "# Starter Code\nv = np.array([1, 2, 3, 4, 5])\n# TODO: reverse v\n",
         "Array: [5, 4, 3, 2, 1].",
         """v = np.array([1, 2, 3, 4, 5])
v_rev = v[::-1]
print("Reversed vector:", v_rev)""",
         "A step of -1 traverses elements backwards from end to start without allocating extra data."),

        (11, "Beginner", "Extracting Rectangular Matrix Slices",
         "From a 4x4 matrix, extract the top-right 2x2 submatrix.",
         "matrix[:2, 2:]",
         "# Starter Code\nM = np.arange(16).reshape(4, 4)\n# TODO: extract top-right 2x2\n",
         "Submatrix: [[2, 3], [6, 7]].",
         """M = np.arange(16).reshape(4, 4)
top_right = M[:2, 2:]
print("Full Matrix:\\n", M)
print("Top-Right 2x2:\\n", top_right)""",
         "Rows :2 selects rows 0 and 1; columns 2: selects columns 2 and 3."),

        (12, "Beginner", "Vectorized Scalar Arithmetic",
         "Convert an array of Celsius temperatures [0, 20, 37, 100] to Fahrenheit: F = C * 9/5 + 32.",
         "Vectorized scalar multiplication and addition",
         "# Starter Code\ncelsius = np.array([0, 20, 37, 100])\n# TODO: compute fahrenheit\n",
         "Array: [32., 68., 98.6, 212.].",
         """celsius = np.array([0, 20, 37, 100])
fahrenheit = (celsius * 9/5) + 32
print("Celsius   :", celsius)
print("Fahrenheit:", fahrenheit)""",
         "Operations are applied element-wise without any Python loops."),

        (13, "Beginner", "Basic Summary Statistics",
         "Compute the sum, mean, and standard deviation of [12, 15, 18, 22, 25, 30].",
         "np.sum(), np.mean(), np.std()",
         "# Starter Code\ndata = np.array([12, 15, 18, 22, 25, 30])\n# TODO: compute stats\n",
         "Sum: 122, Mean: 20.33, Std: 6.07.",
         """data = np.array([12, 15, 18, 22, 25, 30])
print(f"Sum  : {np.sum(data)}")
print(f"Mean : {np.mean(data):.2f}")
print(f"Std  : {np.std(data):.2f}")""",
         "NumPy computes summary statistics over the entire flattened array in C."),

        (14, "Beginner", "Finding Extrema Values",
         "Find the minimum and maximum values in an array of sensor values.",
         "np.min(), np.max()",
         "# Starter Code\nsensors = np.array([14.2, 19.8, 12.1, 25.4, 18.0])\n# TODO: min and max\n",
         "Min: 12.1, Max: 25.4.",
         """sensors = np.array([14.2, 19.8, 12.1, 25.4, 18.0])
print(f"Min reading: {np.min(sensors)}")
print(f"Max reading: {np.max(sensors)}")""",
         "np.min and np.max scan the array in a single O(N) pass."),

        (15, "Beginner", "Memory Profiling: Itemsize and Nbytes",
         "Calculate the memory in bytes used by an array of 500,000 int32 integers.",
         "arr.itemsize, arr.nbytes",
         "# Starter Code\narr = np.zeros(500_000, dtype=np.int32)\n# TODO: calculate memory\n",
         "Itemsize: 4 bytes, Total: 2,000,000 bytes (approx 1.91 MB).",
         """arr = np.zeros(500_000, dtype=np.int32)
print(f"Itemsize: {arr.itemsize} bytes")
print(f"Total   : {arr.nbytes:,} bytes ({arr.nbytes / (1024**2):.2f} MB)")""",
         "Each 32-bit integer occupies 4 bytes. 500,000 * 4 = 2,000,000 bytes."),

        # Level 2: 16-35
        (16, "Intermediate", "Axis-0 Column Reductions on 2D Matrix",
         "Given a 3x3 matrix of sales, calculate the total revenue per column (axis=0).",
         "arr.sum(axis=0)",
         "# Starter Code\nsales = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])\n# TODO: sum axis=0\n",
         "Array: [120, 150, 180].",
         """sales = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
col_totals = sales.sum(axis=0)
print("Column Totals (axis=0):", col_totals)""",
         "axis=0 collapses the rows, aggregating down each column."),

        (17, "Intermediate", "Axis-1 Row Reductions on 2D Matrix",
         "Calculate the average score for each student (row) in a 4x3 score matrix.",
         "arr.mean(axis=1)",
         "# Starter Code\nscores = np.array([[80, 85, 90], [70, 75, 72], [90, 95, 92], [60, 65, 70]])\n# TODO: mean axis=1\n",
         "Student averages: [85.0, 72.33, 92.33, 65.0].",
         """scores = np.array([[80, 85, 90], [70, 75, 72], [90, 95, 92], [60, 65, 70]])
student_means = scores.mean(axis=1)
print("Student Means (axis=1):", np.round(student_means, 2))""",
         "axis=1 collapses columns, aggregating across each row independently."),

        (18, "Intermediate", "Boolean Mask Filtering",
         "Extract all numbers strictly greater than 50 from an array.",
         "arr[arr > threshold]",
         "# Starter Code\narr = np.array([25, 60, 45, 82, 12, 95, 51])\n# TODO: filter > 50\n",
         "Array: [60, 82, 95, 51].",
         """arr = np.array([25, 60, 45, 82, 12, 95, 51])
gt_50 = arr[arr > 50]
print("Values > 50:", gt_50)""",
         "arr > 50 creates a boolean mask. Indexing with this mask filters elements where mask is True."),

        (19, "Intermediate", "Compound Boolean Filtering with Bitwise AND",
         "Extract all values that are between 20 and 70 (inclusive) from an array.",
         "(arr >= 20) & (arr <= 70)",
         "# Starter Code\narr = np.array([10, 25, 50, 70, 85, 90, 40])\n# TODO: filter 20 <= x <= 70\n",
         "Array: [25, 50, 70, 40].",
         """arr = np.array([10, 25, 50, 70, 85, 90, 40])
filtered = arr[(arr >= 20) & (arr <= 70)]
print("Values in [20, 70]:", filtered)""",
         "The bitwise operator & performs element-wise logical AND across boolean vectors."),

        (20, "Intermediate", "Two-Way Categorization with np.where",
         "Classify exam scores >= 60 as 'Pass' and < 60 as 'Fail'.",
         "np.where(condition, 'Pass', 'Fail')",
         "# Starter Code\nscores = np.array([55, 78, 45, 90, 60, 82])\n# TODO: classify pass/fail\n",
         "Result: ['Fail', 'Pass', 'Fail', 'Pass', 'Pass', 'Pass'].",
         """scores = np.array([55, 78, 45, 90, 60, 82])
status = np.where(scores >= 60, "Pass", "Fail")
print("Status:", status)""",
         "np.where evaluates condition element-wise and selects from the two value branches."),

        (21, "Intermediate", "In-Place Threshold Modification (ReLU)",
         "Replace all negative numbers in an array with 0 in-place.",
         "arr[arr < 0] = 0",
         "# Starter Code\nsignals = np.array([-4.5, 3.2, -1.0, 8.7, -0.2])\n# TODO: replace negative with 0\n",
         "Array: [0., 3.2, 0., 8.7, 0.].",
         """signals = np.array([-4.5, 3.2, -1.0, 8.7, -0.2])
signals[signals < 0] = 0.0
print("ReLU Filtered:", signals)""",
         "Masked in-place assignment modifies the memory buffer directly without allocating new arrays."),

        (22, "Intermediate", "Reshaping 1D Array to 2D Matrix",
         "Reshape an array of 12 elements into a 3x4 matrix.",
         "arr.reshape(3, 4)",
         "# Starter Code\narr = np.arange(12)\n# TODO: reshape to 3x4\n",
         "Matrix of shape (3, 4).",
         """arr = np.arange(12)
matrix_3x4 = arr.reshape(3, 4)
print("Reshaped Matrix (3x4):\\n", matrix_3x4)""",
         "The total elements (12) match 3 * 4, allowing a valid reshape."),

        (23, "Intermediate", "Dimension Inference with -1",
         "Reshape an array of 20 elements into 4 rows, letting NumPy infer the number of columns.",
         "arr.reshape(4, -1)",
         "# Starter Code\narr = np.arange(20)\n# TODO: reshape (4, -1)\n",
         "Matrix of shape (4, 5).",
         """arr = np.arange(20)
mat = arr.reshape(4, -1)
print("Inferred Shape:", mat.shape)
print(mat)""",
         "NumPy infers the missing dimension as 20 // 4 = 5."),

        (24, "Intermediate", "Transforming 1D Vector into Column Vector",
         "Convert a 1D vector of shape (5,) into a 2D column vector of shape (5, 1).",
         "arr.reshape(-1, 1) or arr[:, np.newaxis]",
         "# Starter Code\nv = np.array([10, 20, 30, 40, 50])\n# TODO: convert to (5, 1)\n",
         "Column vector with shape (5, 1).",
         """v = np.array([10, 20, 30, 40, 50])
col_vec = v.reshape(-1, 1)
print(f"Original shape: {v.shape} -> New shape: {col_vec.shape}")
print(col_vec)""",
         "Column vectors are required by scikit-learn for target vectors and single-feature matrices."),

        (25, "Intermediate", "Matrix Transposition",
         "Transpose a 2x3 matrix into a 3x2 matrix.",
         "matrix.T",
         "# Starter Code\nM = np.array([[1, 2, 3], [4, 5, 6]])\n# TODO: transpose\n",
         "Transposed matrix of shape (3, 2).",
         """M = np.array([[1, 2, 3], [4, 5, 6]])
M_T = M.T
print(f"Original shape {M.shape} -> Transposed shape {M_T.shape}:\\n", M_T)""",
         "Transposition swaps axes 0 and 1 via stride manipulation without copying data."),

        (26, "Intermediate", "Row-Wise Concatenation (axis=0)",
         "Concatenate two matrices of shape (2, 3) along rows to form a (4, 3) matrix.",
         "np.concatenate([A, B], axis=0)",
         "# Starter Code\nA = np.ones((2, 3))\nB = np.zeros((2, 3))\n# TODO: concatenate axis=0\n",
         "Matrix of shape (4, 3).",
         """A = np.ones((2, 3))
B = np.zeros((2, 3))
C = np.concatenate([A, B], axis=0)
print("Concatenated Shape:", C.shape)
print(C)""",
         "Concatenation along axis=0 requires all other dimensions (columns) to match."),

        (27, "Intermediate", "Column-Wise Concatenation (axis=1)",
         "Concatenate two matrices of shape (3, 2) and (3, 4) along columns.",
         "np.concatenate([A, B], axis=1)",
         "# Starter Code\nA = np.ones((3, 2))\nB = np.zeros((3, 4))\n# TODO: concatenate axis=1\n",
         "Matrix of shape (3, 6).",
         """A = np.ones((3, 2))
B = np.zeros((3, 4))
C = np.concatenate([A, B], axis=1)
print("Concatenated Shape:", C.shape)""",
         "Along axis=1, row counts must match (3 == 3), producing 2 + 4 = 6 columns."),

        (28, "Intermediate", "Vertical Stacking with vstack",
         "Stack two 1D vectors vertically to create a 2D matrix.",
         "np.vstack([a, b])",
         "# Starter Code\na = np.array([1, 2, 3])\nb = np.array([4, 5, 6])\n# TODO: vstack\n",
         "2x3 matrix.",
         """a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
mat = np.vstack([a, b])
print("vstacked shape:", mat.shape)
print(mat)""",
         "np.vstack promotes 1D arrays to 2D rows and stacks them vertically."),

        (29, "Intermediate", "Creating 3D Tensors with np.stack",
         "Stack three 2D matrices of shape (4, 5) along a new axis 0 to form a (3, 4, 5) tensor.",
         "np.stack([m1, m2, m3], axis=0)",
         "# Starter Code\nm1 = np.ones((4, 5))\nm2 = np.ones((4, 5)) * 2\nm3 = np.ones((4, 5)) * 3\n# TODO: stack axis=0\n",
         "Tensor of shape (3, 4, 5).",
         """m1 = np.ones((4, 5))
m2 = np.ones((4, 5)) * 2
m3 = np.ones((4, 5)) * 3
tensor = np.stack([m1, m2, m3], axis=0)
print("3D Tensor Shape:", tensor.shape)""",
         "Unlike concatenate, np.stack creates an entirely new dimension."),

        (30, "Intermediate", "Dataset Partitioning with np.array_split",
         "Split an array of 11 items into 3 batches.",
         "np.array_split(arr, 3)",
         "# Starter Code\ndata = np.arange(11)\n# TODO: array_split into 3 chunks\n",
         "Three chunks of lengths 4, 4, and 3.",
         """data = np.arange(11)
splits = np.array_split(data, 3)
for i, s in enumerate(splits):
    print(f"Chunk {i} (len={len(s)}): {s}")""",
         "np.array_split handles unequal divisions gracefully where np.split would raise an exception."),

        (31, "Intermediate", "Logarithmic Scaling of Financial Data",
         "Apply natural log transformation np.log1p (log(1+x)) to right-skewed revenue values.",
         "np.log1p(revenues)",
         "# Starter Code\nrev = np.array([0, 100, 1000, 50000, 1000000], dtype=np.float64)\n# TODO: log1p\n",
         "Log-transformed values handling zero safely.",
         """rev = np.array([0, 100, 1000, 50000, 1000000], dtype=np.float64)
log_rev = np.log1p(rev)
print("Original Revenues :", rev)
print("Log1p Transformed :", np.round(log_rev, 2))""",
         "np.log1p calculates log(1 + x) accurately for small x and avoids -inf at zero."),

        (32, "Intermediate", "Finding Position of Maximum with np.argmax",
         "Identify which month (index) had the highest temperature in a 12-month array.",
         "np.argmax(arr)",
         "# Starter Code\ntemps = np.array([12, 14, 18, 22, 27, 31, 35, 34, 29, 23, 17, 13])\n# TODO: find hottest month\n",
         "Index 6 (July with 35 degrees).",
         """temps = np.array([12, 14, 18, 22, 27, 31, 35, 34, 29, 23, 17, 13])
hottest_idx = np.argmax(temps)
print(f"Hottest Month Index: {hottest_idx} (Temp: {temps[hottest_idx]} C)")""",
         "argmax returns the coordinate/index rather than the scalar value."),

        (33, "Intermediate", "Sorted Copy vs In-Place Sorting",
         "Demonstrate returning a sorted copy using np.sort vs mutating using arr.sort().",
         "np.sort(arr) vs arr.sort()",
         "# Starter Code\na = np.array([9, 3, 7, 1])\n# TODO: sort copy and in-place\n",
         "Both return [1, 3, 7, 9], one preserving original, one mutating.",
         """a = np.array([9, 3, 7, 1])
b = np.sort(a)
print("np.sort(a) returns :", b)
print("Original a is still:", a)
a.sort()
print("After a.sort(), a  :", a)""",
         "np.sort returns an independent copy; arr.sort mutates the underlying buffer in-place."),

        (34, "Intermediate", "Indirect Sorting via np.argsort",
         "Sort student names according to their exam grades using argsort.",
         "np.argsort(grades)",
         "# Starter Code\nnames = np.array(['Alice', 'Bob', 'Charlie', 'Diana'])\ngrades = np.array([88, 72, 95, 84])\n# TODO: sort names by grades descending\n",
         "Names sorted descending: ['Charlie', 'Alice', 'Diana', 'Bob'].",
         """names = np.array(['Alice', 'Bob', 'Charlie', 'Diana'])
grades = np.array([88, 72, 95, 84])
sort_order = np.argsort(-grades) # negative for descending
print("Sorted by grade:", names[sort_order])""",
         "argsort returns index permutations, enabling coordinated sorting across multiple arrays."),

        (35, "Intermediate", "Unique Element Frequency Analysis",
         "Extract unique category codes and their occurrence counts from a customer dataset.",
         "np.unique(arr, return_counts=True)",
         "# Starter Code\ncodes = np.array(['A', 'B', 'A', 'C', 'B', 'A', 'A'])\n# TODO: unique + counts\n",
         "A: 4, B: 2, C: 1.",
         """codes = np.array(['A', 'B', 'A', 'C', 'B', 'A', 'A'])
uniques, counts = np.unique(codes, return_counts=True)
for u, c in zip(uniques, counts):
    print(f"Category {u}: {c} times")""",
         "np.unique sorts unique items and optionally tallies occurrence counts."),

        # Level 3: 36-45
        (36, "Advanced", "Scalar-to-Matrix Broadcasting",
         "Add a scalar offset of 100 to all elements of a 3x3 matrix without memory duplication.",
         "matrix + scalar",
         "# Starter Code\nM = np.arange(9).reshape(3, 3)\n# TODO: add 100\n",
         "Matrix with all elements offset by 100.",
         """M = np.arange(9).reshape(3, 3)
res = M + 100
print("Broadcasting scalar +100:\\n", res)""",
         "Broadcasting treats the scalar as having a stride of 0 bytes, executing without extra allocation."),

        (37, "Advanced", "Row-Vector Broadcasting across 2D Matrix",
         "Add a 1D vector [1, 2, 3] to every row of a (4, 3) matrix.",
         "matrix + row_vector",
         "# Starter Code\nM = np.zeros((4, 3))\nv = np.array([1, 2, 3])\n# TODO: add v to M\n",
         "Matrix of shape (4, 3) where every row is [1, 2, 3].",
         """M = np.zeros((4, 3))
v = np.array([1, 2, 3])
res = M + v
print("Row broadcast result:\\n", res)""",
         "v of shape (3,) aligns with trailing axis 1 of M (4, 3) and expands across axis 0."),

        (38, "Advanced", "Column-Vector Centering via Broadcasting",
         "Subtract the mean of each row from that row's elements using keepdims=True.",
         "arr - arr.mean(axis=1, keepdims=True)",
         "# Starter Code\nM = np.array([[10, 20, 30], [100, 200, 300]])\n# TODO: row centering\n",
         "Centered matrix where each row has mean 0.",
         """M = np.array([[10, 20, 30], [100, 200, 300]], dtype=np.float64)
row_means = M.mean(axis=1, keepdims=True)
centered = M - row_means
print("Row means shape:", row_means.shape)
print("Centered Matrix:\\n", centered)
print("Row means verification:", centered.mean(axis=1))""",
         "keepdims=True maintains shape (2, 1), enabling proper broadcasting across columns."),

        (39, "Advanced", "Resolving Incompatible Broadcasting via np.newaxis",
         "Add vector v of shape (3,) to matrix M of shape (3, 5) along axis 0.",
         "M + v[:, np.newaxis]",
         "# Starter Code\nM = np.ones((3, 5))\nv = np.array([10, 20, 30])\n# TODO: broadcast v along rows of M\n",
         "Matrix of shape (3, 5) where row i is incremented by v[i].",
         """M = np.ones((3, 5))
v = np.array([10, 20, 30])
res = M + v[:, np.newaxis]
print("Shape of v[:, np.newaxis]:", v[:, np.newaxis].shape)
print("Broadcast Result:\\n", res)""",
         "np.newaxis converts (3,) to (3, 1), allowing it to broadcast across the 5 columns of M."),

        (40, "Advanced", "Element-Wise Product vs. Matrix Dot Product",
         "Given two 2x2 matrices, compute both the Hadamard product and the algebraic matrix product.",
         "A * B vs. A @ B",
         "# Starter Code\nA = np.array([[1, 2], [3, 4]])\nB = np.array([[2, 0], [1, 3]])\n# TODO: compute A * B and A @ B\n",
         "A * B = [[2, 0], [3, 12]], A @ B = [[4, 6], [10, 12]].",
         """A = np.array([[1, 2], [3, 4]])
B = np.array([[2, 0], [1, 3]])
print("Hadamard (A * B):\\n", A * B)
print("Matrix Product (A @ B):\\n", A @ B)""",
         "* multiplies element-by-element; @ computes the inner dot product of rows and columns."),

        (41, "Advanced", "Solving Linear Systems without Matrix Inversion",
         "Solve the linear system 2x + y = 8 and x + 3y = 9 using np.linalg.solve.",
         "np.linalg.solve(A, b)",
         "# Starter Code\nA = np.array([[2.0, 1.0], [1.0, 3.0]])\nb = np.array([8.0, 9.0])\n# TODO: solve Ax = b\n",
         "Solution: x = [3., 2.].",
         """A = np.array([[2.0, 1.0], [1.0, 3.0]])
b = np.array([8.0, 9.0])
x = np.linalg.solve(A, b)
print("Solution vector x:", x)
print("Verification (A @ x):", A @ x)""",
         "np.linalg.solve uses LU decomposition, avoiding the numerical inaccuracy of np.linalg.inv."),

        (42, "Advanced", "Detecting and Quantifying NaN Values",
         "Count total NaNs and percentage of missing values in a data matrix.",
         "np.isnan(arr), np.sum()",
         "# Starter Code\ndata = np.array([[1.0, np.nan, 3.0], [np.nan, 5.0, 6.0], [7.0, 8.0, np.nan]])\n# TODO: count NaNs\n",
         "Total NaNs: 3, Percentage: 33.3%.",
         """data = np.array([[1.0, np.nan, 3.0], [np.nan, 5.0, 6.0], [7.0, 8.0, np.nan]])
nan_mask = np.isnan(data)
nan_count = np.sum(nan_mask)
pct_missing = (nan_count / data.size) * 100
print(f"Total NaNs: {nan_count} / {data.size} ({pct_missing:.1f}%)")""",
         "np.isnan produces a boolean array; np.sum treats True as 1 to tally missing items."),

        (43, "Advanced", "NaN-Aware Statistical Aggregations",
         "Compute column means for an array containing NaNs without propagating missing values.",
         "np.nanmean(arr, axis=0)",
         "# Starter Code\ndata = np.array([[10.0, np.nan], [20.0, 30.0], [np.nan, 50.0]])\n# TODO: column nanmean\n",
         "Column means: [15.0, 40.0].",
         """data = np.array([[10.0, np.nan], [20.0, 30.0], [np.nan, 50.0]])
col_means = np.nanmean(data, axis=0)
print("NaN-aware Column Means:", col_means)""",
         "np.nanmean ignores NaN entries when computing the denominator and numerator."),

        (44, "Advanced", "Empirical Memory View Verification",
         "Verify whether slicing an array creates a memory view using .base attribute.",
         "arr.base is parent",
         "# Starter Code\nparent = np.arange(10)\nchild_slice = parent[2:6]\nchild_copy = parent[2:6].copy()\n# TODO: check .base\n",
         "child_slice.base is parent: True; child_copy.base is parent: False.",
         """parent = np.arange(10)
child_slice = parent[2:6]
child_copy = parent[2:6].copy()
print("child_slice shares memory:", child_slice.base is parent)
print("child_copy shares memory :", child_copy.base is parent)""",
         "The .base attribute holds a reference to the parent object if the array is a view."),

        (45, "Advanced", "Memory Performance Profiling",
         "Profile execution time difference between vectorized squaring and list comprehension on 500,000 floats.",
         "time.perf_counter benchmark",
         "# Starter Code\nimport time\nN = 500_000\n# TODO: benchmark python vs numpy\n",
         "NumPy is significantly faster (typically 20x to 80x).",
         """import time
N = 500_000
py_list = list(range(N))
np_arr = np.arange(N, dtype=np.float64)

t0 = time.perf_counter()
res_py = [x**2 for x in py_list]
t1 = time.perf_counter()

t2 = time.perf_counter()
res_np = np_arr ** 2
t3 = time.perf_counter()

print(f"Python list comp: {(t1 - t0)*1000:.2f} ms")
print(f"NumPy vectorized: {(t3 - t2)*1000:.2f} ms")
print(f"Speedup factor  : {(t1 - t0)/(t3 - t2):.1f}x")""",
         "NumPy leverages SIMD registers and unrolled C loops, bypassing Python bytecode dispatch."),

        # Level 4: 46-50
        (46, "Data Science", "Feature Min-Max Normalization",
         "Scale a 5x3 feature matrix so every feature column spans strictly [0.0, 1.0].",
         "(X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))",
         "# Starter Code\nX = np.array([[10, 500], [20, 300], [30, 800], [40, 200], [50, 600]], dtype=np.float64)\n# TODO: min-max scale\n",
         "Feature matrix with columns scaled in [0, 1].",
         """X = np.array([[10, 500], [20, 300], [30, 800], [40, 200], [50, 600]], dtype=np.float64)
col_min = X.min(axis=0)
col_max = X.max(axis=0)
X_scaled = (X - col_min) / (col_max - col_min)
print("Min-Max Scaled Features:\\n", np.round(X_scaled, 3))""",
         "Broadcasting subtracts col_min (shape (2,)) and divides by range along axis 0."),

        (47, "Data Science", "Z-Score Feature Standardization",
         "Standardize feature columns to have mean=0 and std=1.",
         "(X - X.mean(axis=0)) / X.std(axis=0)",
         "# Starter Code\nX = np.array([[170, 65], [180, 80], [165, 55], [190, 95]], dtype=np.float64)\n# TODO: standardize\n",
         "Standardized matrix with zero mean and unit variance per column.",
         """X = np.array([[170, 65], [180, 80], [165, 55], [190, 95]], dtype=np.float64)
mu = X.mean(axis=0)
sigma = X.std(axis=0)
X_z = (X - mu) / sigma
print("Standardized Matrix:\\n", np.round(X_z, 3))
print("Column Means:", np.round(X_z.mean(axis=0), 4))
print("Column Stds :", np.round(X_z.std(axis=0), 4))""",
         "Z-score scaling prevents features with large physical units from dominating machine learning loss functions."),

        (48, "Data Science", "Pairwise Euclidean Distance Matrix",
         "Compute pairwise Euclidean distances between 4 spatial points in 2D space without loops.",
         "np.sqrt(np.sum((pts[:, None, :] - pts[None, :, :])**2, axis=-1))",
         "# Starter Code\npts = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.float64)\n# TODO: pairwise distance matrix\n",
         "4x4 symmetric distance matrix with zeros on main diagonal.",
         """pts = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.float64)
diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :] # (4, 4, 2)
dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
print("Pairwise Euclidean Distance Matrix:\\n", np.round(dist_matrix, 3))""",
         "Broadcasting (4, 1, 2) with (1, 4, 2) produces all pairwise coordinate differences in a single tensor."),

        (49, "Data Science", "Sensor Glitch Imputation via Median",
         "Replace missing NaN values in sensor columns with the respective column median.",
         "np.where(np.isnan(col), np.nanmedian(col), col)",
         "# Starter Code\nsensors = np.array([[21.0, np.nan], [np.nan, 45.0], [23.0, 48.0], [22.0, 46.0]])\n# TODO: impute column medians\n",
         "Matrix where NaNs are replaced by column medians [22.0, 46.0].",
         """sensors = np.array([[21.0, np.nan], [np.nan, 45.0], [23.0, 48.0], [22.0, 46.0]])
for col in range(sensors.shape[1]):
    c_vals = sensors[:, col]
    med = np.nanmedian(c_vals)
    sensors[:, col] = np.where(np.isnan(c_vals), med, c_vals)
print("Imputed Sensor Matrix:\\n", sensors)""",
         "Column median imputation preserves feature scale without introducing extreme outlier distortion."),

        (50, "Data Science", "Linear Model Forward Pass Pipeline",
         "Implement a full forward pass predicting housing prices from 3 features using X @ w + b.",
         "y_pred = X @ w + b",
         "# Starter Code\nX = np.array([[2000, 3, 2], [1500, 2, 1], [3000, 4, 3]]) # SqFt, Beds, Baths\nw = np.array([0.15, 25.0, 15.0]) # weights in $k\nb = 50.0 # base price in $k\n# TODO: compute predicted prices\n",
         "Predicted housing prices in thousands of dollars.",
         """X = np.array([[2000, 3, 2], [1500, 2, 1], [3000, 4, 3]]) # SqFt, Beds, Baths
w = np.array([0.15, 25.0, 15.0]) # weights in $k
b = 50.0 # base price in $k

y_pred = X @ w + b
print("Feature Matrix X:\\n", X)
print(f"Weights: {w} | Bias: {b}")
print("Predicted Prices ($k):", y_pred)""",
         "Matrix-vector multiplication computes linear combinations of features across all observations simultaneously.")
    ]

    for num, level, obj, prob, concept, starter, expected, sol, explanation in ex_defs:
        md = f"""### Exercise {num} [{level}]: {obj}
* **Problem:** {prob}
* **Relevant Concept:** `{concept}`
* **Expected Result:** {expected}
"""
        cells.append(('markdown', md))
        cells.append(('code', sol))
        cells.append(('markdown', f"**Explanation:** {explanation}\n"))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 08 loaded successfully with {len(cells)} cells.")
