"""
part06_guided_practice.py - Section 61: 50 Advanced Practice Exercises for Week 6 Day 35
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 61. Guided Hands-On Practice: 50 Advanced Exercises

This lab provides **50 newly engineered advanced exercises** divided across 6 technical domains:
1. **Advanced & Fancy Indexing (Exercises 1–10)**
2. **Advanced Tensor Broadcasting (Exercises 11–20)**
3. **SIMD Vectorization Patterns (Exercises 21–30)**
4. **Memory Layout, Strides & Performance (Exercises 31–35)**
5. **Advanced Numerical Operations & Einsum (Exercises 36–40)**
6. **Machine Learning Numerical Patterns (Exercises 41–50)**

Every exercise follows the rigorous 8-point engineering standard:
`Objective` -> `Problem` -> `Starter Code` -> `Hint` -> `Expected Result` -> `Complete Solution` -> `Explanation` -> `Expert Note`.
"""))

    ex_defs = [
        # Domain 1: Advanced Indexing (1-10)
        (1, "Advanced Indexing", "Extract Diagonal via Integer Coordinates",
         "Given a 5x5 matrix, extract its main diagonal using integer array indexing without calling np.diag.",
         "M = np.arange(25).reshape(5, 5)", "Pair row indices [0..4] with identical column indices [0..4].",
         "1D array [0, 6, 12, 18, 24].",
         """M = np.arange(25).reshape(5, 5)
idx = np.arange(5)
diag_vals = M[idx, idx]
print("Extracted Diagonal:", diag_vals)""",
         "Passing two 1D integer arrays pairs elements coordinate-by-coordinate: (0,0), (1,1), etc.",
         "This operation creates a copy in memory, unlike np.diagonal which creates a view in modern NumPy."),

        (2, "Advanced Indexing", "Rectangular Submatrix via np.ix_",
         "Extract rows [0, 2, 4] and columns [1, 3] from a 5x5 matrix into a 3x2 submatrix.",
         "M = np.arange(25).reshape(5, 5)", "Use np.ix_ to broadcast 1D row and column arrays into 2D Cartesian grids.",
         "A 3x2 matrix intersecting the designated coordinates.",
         """M = np.arange(25).reshape(5, 5)
rows = np.array([0, 2, 4])
cols = np.array([1, 3])
submat = M[np.ix_(rows, cols)]
print("3x2 Submatrix via np.ix_:\\n", submat)""",
         "np.ix_ transforms rows to (3, 1) and cols to (1, 2), broadcasting across all combinations.",
         "Directly indexing M[rows, cols] would fail because row and column index arrays have different lengths (3 != 2)."),

        (3, "Advanced Indexing", "Dynamic Extraction with np.take_along_axis",
         "Given a 4x3 score matrix, extract the minimum score for each student along axis 1.",
         "scores = np.array([[88, 72, 95], [60, 85, 70], [90, 92, 88], [45, 62, 55]])",
         "Find min indices using np.argmin with keepdims=True, then pass to np.take_along_axis.",
         "A (4, 1) array of minimum scores: [[72], [60], [88], [45]].",
         """scores = np.array([[88, 72, 95], [60, 85, 70], [90, 92, 88], [45, 62, 55]])
min_indices = np.argmin(scores, axis=1, keepdims=True)
min_scores = np.take_along_axis(scores, min_indices, axis=1)
print("Min Scores per Student (4x1):\\n", min_scores)""",
         "take_along_axis dynamically indexes varying column coordinates per row.",
         "keepdims=True is strictly required so the index tensor matches the rank of the source array."),

        (4, "Advanced Indexing", "Dynamic In-Place Masking via np.put_along_axis",
         "In a 4x3 matrix, replace each student's lowest exam score with 0 in-place.",
         "scores = np.array([[88, 72, 95], [60, 85, 70], [90, 92, 88], [45, 62, 55]])",
         "Compute argmin(axis=1, keepdims=True) and pass to np.put_along_axis with values=0.",
         "Matrix where the lowest score in each row is zeroed out.",
         """scores = np.array([[88, 72, 95], [60, 85, 70], [90, 92, 88], [45, 62, 55]])
min_idx = np.argmin(scores, axis=1, keepdims=True)
np.put_along_axis(scores, min_idx, values=0, axis=1)
print("Scores after zeroing lowest exam:\\n", scores)""",
         "put_along_axis mutates elements directly at slice-dependent offsets in C.",
         "This is essential for dropout masks and dynamic feature thresholding in neural network layers."),

        (5, "Advanced Indexing", "Multi-Tier Categorization with np.select",
         "Classify continuous patient BMI into 4 clinical tiers: <18.5 Underweight, 18.5-24.9 Normal, 25-29.9 Overweight, >=30 Obese.",
         "bmi = np.array([17.2, 22.1, 27.5, 34.2, 24.0, 29.1])",
         "Construct a list of boolean condition masks and corresponding choice strings.",
         "Array of 6 clinical tier labels matching each patient's BMI.",
         """bmi = np.array([17.2, 22.1, 27.5, 34.2, 24.0, 29.1])
conds = [bmi < 18.5, bmi < 25.0, bmi < 30.0]
choices = ["Underweight", "Normal", "Overweight"]
clinical_tier = np.select(conds, choices, default="Obese")
print("BMI Tiers:", list(zip(bmi, clinical_tier)))""",
         "np.select evaluates conditions in order, stopping at the first True condition for each item.",
         "np.select is dramatically faster and cleaner than nesting ternary np.where calls."),

        (6, "Advanced Indexing", "Integer Code Mapping with np.choose",
         "Map integer customer status codes [0, 1, 2, 0, 2] to priority weights [0.1, 0.5, 1.0].",
         "codes = np.array([0, 1, 2, 0, 2])", "Pass integer array to np.choose along with choices list.",
         "Array: [0.1, 0.5, 1.0, 0.1, 1.0].",
         """codes = np.array([0, 1, 2, 0, 2])
weights = np.choose(codes, choices=[0.1, 0.5, 1.0])
print("Mapped Priority Weights:", weights)""",
         "np.choose uses integer codes as branch selectors directly in C.",
         "Ensure codes never exceed len(choices)-1 to avoid IndexError."),

        (7, "Advanced Indexing", "Flat Index Modification with np.put",
         "Set the four corners of a 5x5 matrix to 999 using flat indices.",
         "M = np.zeros((5, 5), dtype=int)", "The four corners in row-major 5x5 are indices 0, 4, 20, 24.",
         "Matrix where M[0,0], M[0,4], M[4,0], M[4,4] equal 999.",
         """M = np.zeros((5, 5), dtype=int)
np.put(M, [0, 4, 20, 24], 999)
print("Corners modified via np.put:\\n", M)""",
         "np.put modifies linear memory offsets directly without 2D stride decoding.",
         "np.put wraps around indices if mode is set, but default mode is 'raise'."),

        (8, "Advanced Indexing", "Cross-Filtering with Mixed Boolean and Integer Arrays",
         "From a 4x4 matrix, extract rows where row sum > 30, but keep only the first and last column.",
         "M = np.array([[5, 6, 7, 8], [10, 11, 12, 13], [1, 2, 3, 4], [20, 21, 22, 23]])",
         "Compute boolean mask for row sums, then chain with integer column slice [:, [0, -1]].",
         "Filtered submatrix of matching rows containing only 2 columns.",
         """M = np.array([[5, 6, 7, 8], [10, 11, 12, 13], [1, 2, 3, 4], [20, 21, 22, 23]])
row_mask = np.sum(M, axis=1) > 30
filtered = M[row_mask][:, [0, -1]]
print("Rows with sum > 30 (Cols 0 & 3):\\n", filtered)""",
         "Boolean mask reduces axis 0; subsequent integer indexing selects columns 0 and 3.",
         "Chaining boolean and integer indexing creates independent memory copies."),

        (9, "Advanced Indexing", "Extracting Arbitrary 3D Tensor Slices",
         "Extract channel 1 across batch items [0, 2] from an image tensor of shape (4, 3, 32, 32).",
         "tensor = rng.normal(size=(4, 3, 32, 32))", "Index batch axis with [0, 2] and channel axis with scalar 1.",
         "Sub-tensor of shape (2, 32, 32).",
         """tensor = rng.normal(size=(4, 3, 32, 32))
extracted = tensor[[0, 2], 1, :, :]
print("Extracted Sub-Tensor Shape:", extracted.shape)""",
         "Integer indexing on batch selects 2 items; scalar 1 collapses channel dimension.",
         "Remaining spatial dimensions (32, 32) are preserved via colons."),

        (10, "Advanced Indexing", "Multi-Index Feature Replacement",
         "In a 6x3 feature matrix, replace all values in column 1 for rows [1, 3, 5] with NaN.",
         "X = rng.uniform(10, 50, size=(6, 3))", "Use X[rows, 1] = np.nan.",
         "Matrix where X[1, 1], X[3, 1], X[5, 1] are NaN.",
         """X = rng.uniform(10, 50, size=(6, 3))
target_rows = np.array([1, 3, 5])
X[target_rows, 1] = np.nan
print("Feature Matrix after selective NaN injection:\\n", np.round(X, 2))""",
         "In-place advanced assignment updates specific coordinates without copying.",
         "This is the standard pattern for simulating Missing Completely at Random (MCAR) data."),

        # Domain 2: Broadcasting (11-20)
        (11, "Broadcasting", "Normalize Matrix Rows by Row Maxima",
         "Divide each row of a 3x4 matrix by its maximum value using keepdims=True.",
         "A = np.array([[2, 4, 8, 4], [10, 20, 5, 15], [3, 9, 6, 12]], dtype=float)",
         "Compute A.max(axis=1, keepdims=True) and divide.",
         "Matrix where every row has maximum value equal to 1.0.",
         """A = np.array([[2, 4, 8, 4], [10, 20, 5, 15], [3, 9, 6, 12]], dtype=float)
row_max = A.max(axis=1, keepdims=True)
A_norm = A / row_max
print("Row Normalized (Max=1):\\n", A_norm)
print("Verification - Row Maxima:", A_norm.max(axis=1))""",
         "keepdims=True maintains shape (3, 1), allowing column-wise expansion across (3, 4).",
         "Omitting keepdims creates shape (3,), which fails to broadcast properly across columns."),

        (12, "Broadcasting", "Subtract Column Means from 3D Tensor",
         "Given a sensor tensor of shape (10, 5, 3) (batches, time, sensors), subtract the mean sensor reading across batches and time.",
         "sensor_data = rng.normal(50, 10, size=(10, 5, 3))",
         "Compute sensor means across axes (0, 1) -> shape (3,). Directly broadcast against (10, 5, 3).",
         "Tensor of shape (10, 5, 3) where each of the 3 sensors has global mean 0.",
         """sensor_data = rng.normal(50, 10, size=(10, 5, 3))
sensor_means = sensor_data.mean(axis=(0, 1)) # shape (3,)
centered_sensors = sensor_data - sensor_means
print("Sensor Means Shape   :", sensor_means.shape)
print("Centered Tensor Shape:", centered_sensors.shape)
print("Mean per sensor post-centering:", np.round(centered_sensors.mean(axis=(0, 1)), 4))""",
         "Trailing dimension 3 aligns automatically with the 1D mean vector of length 3.",
         "Broadcasting rules prepend 1s to the left: (3,) -> (1, 1, 3)."),

        (13, "Broadcasting", "Outer Difference Table",
         "Compute an outer subtraction table D[i, j] = a[i] - b[j] for vectors of lengths 4 and 6.",
         "a = np.array([10, 20, 30, 40]); b = np.array([1, 2, 3, 4, 5, 6])",
         "Reshape a to (4, 1) and b to (1, 6), then subtract.",
         "A 4x6 difference matrix.",
         """a = np.array([10, 20, 30, 40])
b = np.array([1, 2, 3, 4, 5, 6])
diff_table = a[:, np.newaxis] - b[np.newaxis, :]
print("Outer Difference Table (Shape 4x6):\\n", diff_table)""",
         "Shapes (4, 1) and (1, 6) mutually expand to produce (4, 6).",
         "This is the foundation for distance matrices and dynamic programming alignment."),

        (14, "Broadcasting", "Channel-Specific Image Multipliers",
         "Multiply an RGB image of shape (100, 100, 3) by color balancing weights [1.2, 0.9, 1.1].",
         "img = np.ones((100, 100, 3))", "Multiply image directly by color weights vector of length 3.",
         "Tensor of shape (100, 100, 3) with scaled color channels.",
         """img = np.ones((100, 100, 3))
color_weights = np.array([1.2, 0.9, 1.1])
scaled_img = img * color_weights
print("Scaled Image Shape:", scaled_img.shape)
print("Pixel (0,0) Channels:", scaled_img[0, 0])""",
         "Trailing channel dimension 3 matches color_weights shape (3,).",
         "Zero memory is duplicated during channel scaling."),

        (15, "Broadcasting", "Pre-Validating High-Dimensional Shapes",
         "Validate whether shapes (8, 1, 64, 64) and (16, 1, 64) can broadcast using np.broadcast_shapes.",
         "s1 = (8, 1, 64, 64); s2 = (16, 1, 64)", "Call np.broadcast_shapes(s1, s2) inside a try-except block.",
         "Identify whether it succeeds or raises ValueError and explain why.",
         """s1 = (8, 1, 64, 64)
s2 = (16, 1, 64)
try:
    res_s = np.broadcast_shapes(s1, s2)
    print("Broadcasts to:", res_s)
except ValueError as e:
    print("Broadcasting Failed As Expected:", e)""",
         "Comparing right-to-left: 64 == 64 (OK), 64 != 1 (OK, 1 expands to 64), 1 != 16 (OK, 1 expands to 16), 8 != 1 (OK). Result is (8, 16, 64, 64).",
         "np.broadcast_shapes allows defensive assertion checks in custom deep learning layers."),

        (16, "Broadcasting", "Zero-Copy Broadcast View with np.broadcast_to",
         "Create a read-only broadcasted view of vector [5, 10, 15] into shape (4, 3) and verify memory sharing.",
         "v = np.array([5, 10, 15])", "Use np.broadcast_to(v, (4, 3)) and inspect .base.",
         "A 4x3 matrix sharing memory with v.",
         """v = np.array([5, 10, 15])
b_view = np.broadcast_to(v, (4, 3))
print("Broadcasted View:\\n", b_view)
print("Shares Memory with v?", b_view.base is v)""",
         "np.broadcast_to creates a view with byte stride 0 along axis 0.",
         "Attempting to modify b_view raises ValueError because it is marked non-writeable."),

        (17, "Broadcasting", "Applying Time-Varying Inflation to Multi-Product Sales",
         "Given monthly product sales (5 products x 12 months), apply 12 monthly inflation deflators.",
         "sales = rng.uniform(100, 500, size=(5, 12)); deflators = np.linspace(1.0, 1.06, 12)",
         "Divide sales by deflators directly.",
         "A 5x12 matrix with each column scaled by its corresponding monthly deflator.",
         """sales = rng.uniform(100, 500, size=(5, 12))
deflators = np.linspace(1.0, 1.06, 12)
real_sales = sales / deflators
print("Real Sales Shape:", real_sales.shape)
print("Month 0 deflator applied:", real_sales[0, 0] == sales[0, 0] / deflators[0])""",
         "deflators of shape (12,) aligns with trailing axis 1 (months).",
         "Broadcasting executes the column-wise deflation in native C."),

        (18, "Broadcasting", "Batch Centering of Feature Matrices",
         "Given a batch of 10 feature matrices of shape (10, 100, 5) (batch, samples, features), subtract each batch's feature mean.",
         "batch_X = rng.normal(size=(10, 100, 5))",
         "Compute mean along sample axis 1 with keepdims=True -> shape (10, 1, 5). Subtract from batch_X.",
         "Batch tensor of shape (10, 100, 5) where each batch matrix has zero-mean features.",
         """batch_X = rng.normal(size=(10, 100, 5))
batch_means = batch_X.mean(axis=1, keepdims=True) # shape (10, 1, 5)
batch_centered = batch_X - batch_means
print("Batch Centered Shape:", batch_centered.shape)
print("Mean of Batch 0 across samples:", np.round(batch_centered[0].mean(axis=0), 4))""",
         "keepdims=True maintains axis 1 with length 1, broadcasting across the 100 samples.",
         "This matches Layer Normalization and Batch Normalization operations in deep learning."),

        (19, "Broadcasting", "Distance to Multiple Anchor Points",
         "Compute Euclidean distances between 10 query points (10, 2) and 3 landmark points (3, 2).",
         "queries = rng.normal(size=(10, 2)); landmarks = np.array([[0, 0], [5, 5], [10, 0]])",
         "Reshape queries to (10, 1, 2) and landmarks to (1, 3, 2), then compute norm along axis -1.",
         "Distance matrix of shape (10, 3).",
         """queries = rng.normal(size=(10, 2))
landmarks = np.array([[0, 0], [5, 5], [10, 0]], dtype=float)
diff = queries[:, np.newaxis, :] - landmarks[np.newaxis, :, :] # (10, 3, 2)
dists = np.sqrt(np.sum(diff**2, axis=-1))
print("Query-to-Landmark Distance Matrix Shape:", dists.shape)""",
         "Shapes (10, 1, 2) and (1, 3, 2) broadcast to (10, 3, 2), computing all cross-differences.",
         "This is the computational core of Radial Basis Function (RBF) kernels."),

        (20, "Broadcasting", "Fixing Incompatible Feature Addition",
         "Fix the broadcast error when adding feature weights w of shape (4,) to matrix X of shape (4, 8) along rows.",
         "X = np.ones((4, 8)); w = np.array([1, 2, 3, 4])",
         "Expand w to shape (4, 1) using w[:, np.newaxis] or w.reshape(-1, 1).",
         "Matrix of shape (4, 8) where row i is incremented by w[i].",
         """X = np.ones((4, 8))
w = np.array([1, 2, 3, 4])
X_adjusted = X + w[:, np.newaxis]
print("Adjusted Matrix Shape:", X_adjusted.shape)
print("Row 0 Values:", X_adjusted[0, :3])
print("Row 1 Values:", X_adjusted[1, :3])""",
         "w[:, np.newaxis] turns the 1D vector into a 2D column vector (4, 1), broadcasting across columns.",
         "Always check whether you intend to broadcast across rows (requires column vector) or across columns (requires row vector)."),

        # Domain 3: Vectorization (21-30)
        (21, "Vectorization", "Vectorized Log-Sum-Exp for Numerical Stability",
         "Compute the numerically stable Log-Sum-Exp: log(sum(exp(x))) for an array with large numbers.",
         "x = np.array([1000.0, 1001.0, 1002.0])",
         "Subtract max(x) before exp: max_x + log(sum(exp(x - max_x))).",
         "Stable scalar float around 1002.4.",
         """x = np.array([1000.0, 1001.0, 1002.0])
# Naive np.log(np.sum(np.exp(x))) overflows to inf!
max_x = np.max(x)
stable_lse = max_x + np.log(np.sum(np.exp(x - max_x)))
print("Numerically Stable Log-Sum-Exp:", stable_lse)""",
         "Subtracting max_x shifts values so exp doesn't overflow to infinity.",
         "This trick is universal in Softmax cross-entropy loss computation in modern AI."),

        (22, "Vectorization", "Vectorized Softmax Function",
         "Implement the Softmax activation function across rows of a 2D logit matrix.",
         "logits = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 0.5]])",
         "Subtract row max, compute exp, and divide by row sum using keepdims=True.",
         "Matrix of probability distributions where each row sums to 1.0.",
         """logits = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 0.5]])
exp_shifted = np.exp(logits - np.max(logits, axis=1, keepdims=True))
probs = exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)
print("Softmax Probabilities:\\n", np.round(probs, 4))
print("Row Sums Verification:", np.sum(probs, axis=1))""",
         "keepdims=True ensures proper broadcasting during row-wise normalization.",
         "Softmax transforms unnormalized logits into valid multi-class probability vectors."),

        (23, "Vectorization", "Vectorized Moving Average with 1D Convolution",
         "Compute a 3-period simple moving average across a 10-element time series.",
         "ts = np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28], dtype=float)",
         "Use np.convolve with kernel np.ones(3)/3.0 and mode='valid'.",
         "Array of length 8 containing rolling 3-period averages.",
         """ts = np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28], dtype=float)
kernel = np.ones(3) / 3.0
sma = np.convolve(ts, kernel, mode='valid')
print("3-Period Simple Moving Average:", sma)""",
         "1D convolution slides the averaging kernel across the signal in compiled C.",
         "mode='valid' returns outputs only where the full kernel overlaps the signal."),

        (24, "Vectorization", "Running Maximum Drawdown",
         "Compute the maximum drawdown percentage in a wealth index time series.",
         "wealth = np.array([100, 105, 95, 90, 110, 102, 85, 120], dtype=float)",
         "Compute running peaks via np.maximum.accumulate, then (wealth - peak) / peak.",
         "Maximum negative drawdown percentage observed in the period.",
         """wealth = np.array([100, 105, 95, 90, 110, 102, 85, 120], dtype=float)
peaks = np.maximum.accumulate(wealth)
drawdowns = (wealth - peaks) / peaks
max_dd = np.min(drawdowns) * 100.0
print("Running Peaks :", peaks)
print(f"Max Drawdown  : {max_dd:.2f}%")""",
         "maximum.accumulate tracks running all-time highs in O(N) time.",
         "Maximum drawdown is the primary risk metric for quantitative hedge funds."),

        (25, "Vectorization", "Vectorized Sign and Threshold Step Function",
         "Convert a continuous signal into bipolar pulses (+1 for >=0, -1 for <0) using np.where.",
         "sig = np.array([-2.4, 0.0, 1.8, -0.5, 3.2])",
         "np.where(sig >= 0, 1, -1)",
         "Array: [ -1, 1, 1, -1, 1 ].",
         """sig = np.array([-2.4, 0.0, 1.8, -0.5, 3.2])
pulses = np.where(sig >= 0, 1, -1)
print("Bipolar Pulses:", pulses)""",
         "Vectorized ternary operation transforms continuous domain into binary discrete pulses.",
         "Do not use math.copysign in a Python loop for this."),

        (26, "Vectorization", "Cumulative Product Discounting",
         "Given monthly inflation rates [0.005, 0.008, 0.003, 0.006], compute the cumulative inflation multiplier over time.",
         "rates = np.array([0.005, 0.008, 0.003, 0.006])",
         "np.cumprod(1.0 + rates)",
         "Cumulative multipliers starting above 1.0.",
         """rates = np.array([0.005, 0.008, 0.003, 0.006])
multipliers = np.cumprod(1.0 + rates)
print("Cumulative Inflation Multipliers:", np.round(multipliers, 5))""",
         "cumprod chains running multiplications along an axis.",
         "Subtract 1.0 from final cumulative product to get total compounding inflation."),

        (27, "Vectorization", "Higher-Order Differencing for Stationarity",
         "Compute the 2nd-order discrete differences of quarterly GDP figures.",
         "gdp = np.array([100, 105, 112, 120, 131, 145])",
         "np.diff(gdp, n=2)",
         "Array of length 4 containing GDP acceleration.",
         """gdp = np.array([100, 105, 112, 120, 131, 145])
d2_gdp = np.diff(gdp, n=2)
print("2nd Difference (GDP Acceleration):", d2_gdp)""",
         "n=2 differences the first difference vector, reducing array length by 2.",
         "2nd-order differencing is required to make quadratic trend time-series stationary in ARIMA models."),

        (28, "Vectorization", "Vectorized One-Hot Encoding via np.eye",
         "Convert class labels [0, 2, 1, 2, 0] into a one-hot encoded matrix with 3 classes.",
         "labels = np.array([0, 2, 1, 2, 0])", "Index a 3x3 identity matrix with the labels array: np.eye(3)[labels].",
         "A 5x3 one-hot matrix of 1s and 0s.",
         """labels = np.array([0, 2, 1, 2, 0])
one_hot = np.eye(3)[labels]
print("One-Hot Encoded Matrix (Shape 5x3):\\n", one_hot)""",
         "Fancy indexing on identity matrix selects rows corresponding to class integers.",
         "This is the fastest one-hot encoding method in pure Python/NumPy."),

        (29, "Vectorization", "Polynomial Feature Expansion",
         "Given 1D feature x, create a feature matrix containing [1, x, x^2, x^3].",
         "x = np.array([2.0, 3.0, 4.0])",
         "Use column_stack or broadcasting: x[:, None] ** np.arange(4).",
         "Matrix of shape (3, 4) with powers 0 through 3.",
         """x = np.array([2.0, 3.0, 4.0])
powers = np.arange(4) # [0, 1, 2, 3]
poly_X = x[:, np.newaxis] ** powers
print("Polynomial Features Matrix (powers 0-3):\\n", poly_X)""",
         "Broadcasting (3, 1) ** (4,) generates the full Vandermonde polynomial matrix.",
         "This provides the basis for Polynomial Regression models."),

        (30, "Vectorization", "Vectorized Sigmoid Activation",
         "Implement the logistic sigmoid function s(z) = 1 / (1 + exp(-z)) with clipping to avoid overflow.",
         "z = np.array([-500.0, -2.0, 0.0, 2.0, 500.0])",
         "Clip z to [-100, 100] before computing exp.",
         "Sigmoid activations strictly bounded between 0.0 and 1.0.",
         """z = np.array([-500.0, -2.0, 0.0, 2.0, 500.0])
safe_z = np.clip(z, -100.0, 100.0)
sigmoid = 1.0 / (1.0 + np.exp(-safe_z))
print("Sigmoid Activations:", np.round(sigmoid, 4))""",
         "Clipping large negative inputs avoids RuntimeWarning overflow in exp.",
         "Numerical clipping is vital when implementing neural network backpropagation from scratch."),

        # Domain 4: Memory & Performance (31-35)
        (31, "Memory & Performance", "Inspecting Array Strides and Memory Offset",
         "Calculate the physical byte offset of element M[2, 3] in a 4x5 float64 matrix.",
         "M = np.ones((4, 5), dtype=np.float64)", "Byte offset = 2 * strides[0] + 3 * strides[1].",
         "Integer byte offset from base pointer.",
         """M = np.ones((4, 5), dtype=np.float64)
s0, s1 = M.strides
offset = 2 * s0 + 3 * s1
print(f"Strides: {M.strides} -> Offset for M[2, 3] = {offset} bytes")""",
         "In C-order float64, each column step is 8 bytes; each row step is 5*8 = 40 bytes.",
         "The CPU jumps directly to 2*40 + 3*8 = 104 bytes from the base pointer."),

        (32, "Memory & Performance", "Restoring Contiguity on Sliced Arrays",
         "Take a strided slice arr[::2, ::2] and restore its C-contiguity.",
         "arr = np.ones((10, 10))", "Check arr[::2, ::2].flags.c_contiguous, then call np.ascontiguousarray().",
         "Array with flags.c_contiguous = True.",
         """arr = np.ones((10, 10))
strided_slice = arr[::2, ::2]
print("Strided slice is C-contiguous? :", strided_slice.flags.c_contiguous)

contiguous_slice = np.ascontiguousarray(strided_slice)
print("Restored array is C-contiguous?:", contiguous_slice.flags.c_contiguous)""",
         "Strided slicing increases step size, breaking consecutive byte layout.",
         "ascontiguousarray copies elements into a fresh consecutive buffer when needed."),

        (33, "Memory & Performance", "Downcasting Features for 75% Memory Reduction",
         "Downcast an integer customer ID array (0 to 50,000) from int64 to int32 and float readings from float64 to float32.",
         "ids = np.arange(50_000, dtype=np.int64); readings = np.ones(50_000, dtype=np.float64)",
         "Use astype(np.int32) and astype(np.float32), then compare nbytes.",
         "Total memory drops by 50% for each array.",
         """ids = np.arange(50_000, dtype=np.int64)
readings = np.ones(50_000, dtype=np.float64)
mem_before = ids.nbytes + readings.nbytes

ids_small = ids.astype(np.int32)
readings_small = readings.astype(np.float32)
mem_after = ids_small.nbytes + readings_small.nbytes

print(f"Memory Before: {mem_before / 1024:.1f} KB -> After: {mem_after / 1024:.1f} KB (Saved {(1 - mem_after/mem_before)*100:.0f}%)")""",
         "int32 stores integers up to ~2.1 billion; float32 provides 7 decimal digits of precision.",
         "Downcasting is the easiest performance optimization in big data engineering."),

        (34, "Memory & Performance", "Verifying Memory Sharing via shares_memory",
         "Test whether reshaping a contiguous matrix creates a memory view using np.shares_memory.",
         "A = np.arange(12); B = A.reshape(3, 4)", "Call np.shares_memory(A, B).",
         "Boolean True.",
         """A = np.arange(12)
B = A.reshape(3, 4)
print("Do A and B share memory?", np.shares_memory(A, B))""",
         "Reshaping a contiguous array modifies shape metadata without moving buffer data.",
         "np.shares_memory performs deterministic memory boundary analysis."),

        (35, "Memory & Performance", "Pre-Allocating Mini-Batch Targets",
         "Pre-allocate a zero-filled prediction matrix for 100 batches of size 32 across 5 classes.",
         "n_batches, batch_size, n_classes = 100, 32, 5", "np.empty((n_batches * batch_size, n_classes), dtype=np.float32)",
         "Array of shape (3200, 5).",
         """n_batches, batch_size, n_classes = 100, 32, 5
total_records = n_batches * batch_size
pred_buffer = np.empty((total_records, n_classes), dtype=np.float32)
print("Pre-allocated Prediction Buffer Shape:", pred_buffer.shape)
print("Buffer Memory Footprint:", pred_buffer.nbytes, "bytes")""",
         "np.empty allocates buffer space instantly without writing zeros.",
         "Fill slices pred_buffer[start:end] = batch_preds inside training loops."),

        # Domain 5: Advanced Numerical & Einsum (36-40)
        (36, "Advanced Numerical", "Matrix Trace via einsum",
         "Compute the trace (sum of diagonal) of a 4x4 matrix using einsum.",
         "M = np.arange(16).reshape(4, 4)", "Use subscript 'ii->'.",
         "Scalar sum of diagonal elements: 0 + 5 + 10 + 15 = 30.",
         """M = np.arange(16).reshape(4, 4)
trace_val = np.einsum('ii->', M)
print("Matrix Trace via einsum:", trace_val)""",
         "Repeating the index 'ii' selects diagonal entries; omitting from output sums them.",
         "einsum trace executes at hardware C speeds."),

        (37, "Advanced Numerical", "Batched Matrix Multiplication via einsum",
         "Multiply a batch of 8 matrices of shape (8, 4, 3) by (8, 3, 5) to produce (8, 4, 5).",
         "A = rng.normal(size=(8, 4, 3)); B = rng.normal(size=(8, 3, 5))",
         "Use subscript 'bij,bjk->bik'.",
         "Tensor of shape (8, 4, 5).",
         """A = rng.normal(size=(8, 4, 3))
B = rng.normal(size=(8, 3, 5))
batched_prod = np.einsum('bij,bjk->bik', A, B)
print("Batched MatMul Shape (bij,bjk->bik):", batched_prod.shape)""",
         "'b' is batch axis; 'j' is contracted out; 'i' and 'k' are retained.",
         "This is the core mathematical operation of Multi-Head Attention in Transformers."),

        (38, "Advanced Numerical", "Matrix Diagonal Extraction via einsum",
         "Extract the diagonal elements of a 4x4 matrix into a 1D vector using einsum.",
         "M = np.array([[1, 2], [3, 4]])", "Use subscript 'ii->i'.",
         "1D array of diagonal elements.",
         """M = np.array([[10, 20], [30, 40]])
diag_vec = np.einsum('ii->i', M)
print("Extracted Diagonal via einsum:", diag_vec)""",
         "Including 'i' in the output retains the diagonal elements rather than summing them.",
         "einsum is the most expressive linear algebra operator in numerical computing."),

        (39, "Advanced Numerical", "Covariance Inner Contraction via einsum",
         "Compute X.T @ X for an (N=50, D=4) matrix using einsum without transposing.",
         "X = rng.normal(size=(50, 4))", "Use subscript 'ni,nj->ij'.",
         "Matrix of shape (4, 4).",
         """X = rng.normal(size=(50, 4))
cov_unnorm = np.einsum('ni,nj->ij', X, X)
print("X.T @ X via einsum Shape:", cov_unnorm.shape)
print("Matches X.T @ X exactly?", np.allclose(cov_unnorm, X.T @ X))""",
         "Index 'n' (observations) is summed out; feature indices 'i' and 'j' form the outer dimensions.",
         "Avoids materializing the intermediate transposed array."),

        (40, "Advanced Numerical", "Vectorized Binned Quantiles with np.percentile",
         "Compute the 10th, 50th, and 90th percentiles for all columns in a 100x5 feature matrix.",
         "X = rng.normal(loc=100, scale=20, size=(100, 5))",
         "Call np.percentile(X, q=[10, 50, 90], axis=0).",
         "Array of shape (3, 5).",
         """X = rng.normal(loc=100, scale=20, size=(100, 5))
quantiles = np.percentile(X, q=[10, 50, 90], axis=0)
print("Quantiles Shape (3 quantiles x 5 features):", quantiles.shape)
print("50th Percentiles (Medians):", np.round(quantiles[1], 2))""",
         "Passing a list of percentiles evaluates multiple quantiles along the designated axis in a single C pass.",
         "Use method='weibull' or 'linear' to adjust interpolation mode."),

        # Domain 6: ML Numerical Patterns (41-50)
        (41, "ML Patterns", "Zero-Variance Feature Detection",
         "Identify and remove constant columns from a feature matrix.",
         "X = np.array([[1, 2, 5], [1, 4, 5], [1, 6, 5]])",
         "Compute std(axis=0) == 0 to find constant features, then filter with boolean mask.",
         "Filtered matrix containing only non-constant features.",
         """X = np.array([[1.0, 2.0, 5.0], [1.0, 4.0, 5.0], [1.0, 6.0, 5.0]])
stds = np.std(X, axis=0)
non_zero_mask = stds > 0
X_filtered = X[:, non_zero_mask]
print("Removed constant columns. Remaining shape:", X_filtered.shape)
print("Cleaned Features:\\n", X_filtered)""",
         "Zero-variance features carry zero predictive information and break matrix inversions.",
         "Always apply this filter before computing correlation matrices or regression weights."),

        (42, "ML Patterns", "Vectorized Mean Squared Error Loss",
         "Compute MSE loss between predictions and true labels without loops.",
         "y_true = np.array([1.5, 2.0, 3.5, 4.0]); y_pred = np.array([1.4, 2.2, 3.2, 4.1])",
         "np.mean((y_true - y_pred) ** 2)",
         "Scalar float representing MSE.",
         """y_true = np.array([1.5, 2.0, 3.5, 4.0])
y_pred = np.array([1.4, 2.2, 3.2, 4.1])
mse_loss = np.mean((y_true - y_pred) ** 2)
print(f"Vectorized MSE Loss: {mse_loss:.4f}")""",
         "Subtractions and powers execute element-wise in C, followed by a parallel mean reduction.",
         "MSE is the canonical loss function for continuous regression models."),

        (43, "ML Patterns", "Vectorized Binary Cross-Entropy Loss",
         "Compute binary cross-entropy loss: -mean(y*log(p) + (1-y)*log(1-p)).",
         "y = np.array([1, 0, 1, 1]); p = np.array([0.9, 0.1, 0.8, 0.6])",
         "Use np.clip(p, 1e-15, 1 - 1e-15) to prevent log(0), then evaluate formula.",
         "Scalar float representing BCE loss.",
         """y = np.array([1, 0, 1, 1])
p = np.array([0.9, 0.1, 0.8, 0.6])
eps = 1e-15
p_safe = np.clip(p, eps, 1.0 - eps)
bce = -np.mean(y * np.log(p_safe) + (1.0 - y) * np.log(1.0 - p_safe))
print(f"Binary Cross-Entropy Loss: {bce:.4f}")""",
         "Clipping p to [1e-15, 1 - 1e-15] prevents log(0) which yields -inf.",
         "This numerical safety pattern is essential in logistic regression and binary classifiers."),

        (44, "ML Patterns", "Feature Clipping by Interquartile Range",
         "Clip outliers in a feature vector to [Q1 - 1.5*IQR, Q3 + 1.5*IQR].",
         "feat = np.array([10, 12, 11, 13, 100, 12, -50, 14])",
         "Compute Q1, Q3, IQR, calculate lower and upper bounds, and apply np.clip.",
         "Array with extreme values -50 and 100 clamped to IQR fences.",
         """feat = np.array([10.0, 12.0, 11.0, 13.0, 100.0, 12.0, -50.0, 14.0])
q1, q3 = np.percentile(feat, [25, 75])
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
feat_clipped = np.clip(feat, lower_fence, upper_fence)
print("IQR Fences:", lower_fence, "to", upper_fence)
print("Clipped Feature:", feat_clipped)""",
         "Tukey's IQR fence rule provides robust outlier bounding without assuming normality.",
         "Clipping preserves row count while eliminating extreme gradient spikes."),

        (45, "ML Patterns", "Vectorized Confusion Matrix",
         "Compute a 2x2 confusion matrix (TP, FP, FN, TN) in pure NumPy.",
         "y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0]); y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0])",
         "tp = sum((y_true==1) & (y_pred==1)), etc.",
         "2x2 confusion matrix array [[TN, FP], [FN, TP]].",
         """y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0])
y_pred = np.array([1, 1, 1, 0, 0, 1, 0, 0])
tn = np.sum((y_true == 0) & (y_pred == 0))
fp = np.sum((y_true == 0) & (y_pred == 1))
fn = np.sum((y_true == 1) & (y_pred == 0))
tp = np.sum((y_true == 1) & (y_pred == 1))
conf_matrix = np.array([[tn, fp], [fn, tp]])
print("Confusion Matrix [[TN, FP], [FN, TP]]:\\n", conf_matrix)""",
         "Boolean masks and vector sums count binary diagnostic outcomes instantly.",
         "Accuracy, Precision, Recall, and F1-score derive directly from this matrix."),

        (46, "ML Patterns", "Vectorized Analytical Linear Regression (Normal Equation)",
         "Compute weights w = (X^T X)^(-1) X^T y using np.linalg.solve.",
         "X = np.array([[1, 1], [1, 2], [1, 3]]); y = np.array([2, 4, 6])",
         "Use np.linalg.solve(X.T @ X, X.T @ y).",
         "Weight vector [0., 2.] (intercept 0, slope 2).",
         """X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]) # column 0 is bias
y = np.array([2.0, 4.0, 6.0])
w = np.linalg.solve(X.T @ X, X.T @ y)
print("Learned Weights (Bias, Slope):", np.round(w, 4))""",
         "Solves the normal equation without computing explicit matrix inverses.",
         "This is the exact mathematical closed-form solution of Ordinary Least Squares."),

        (47, "ML Patterns", "Batch Top-1 Classification Accuracy",
         "Compute classification accuracy from predicted class probabilities and ground truth labels.",
         "probs = np.array([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.3, 0.2, 0.5]]); y = np.array([1, 0, 2])",
         "preds = np.argmax(probs, axis=1); accuracy = np.mean(preds == y).",
         "Scalar float accuracy (e.g. 1.0 for 100%).",
         """probs = np.array([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.3, 0.2, 0.5]])
y_true = np.array([1, 0, 2])
y_preds = np.argmax(probs, axis=1)
acc = np.mean(y_preds == y_true) * 100.0
print(f"Top-1 Prediction Accuracy: {acc:.1f}%")""",
         "argmax converts softmax probability distributions into discrete predicted class labels.",
         "np.mean on boolean comparison computes accuracy in a single instruction."),

        (48, "ML Patterns", "Stratified Random Train/Test Split Indexing",
         "Split indices of class 0 and class 1 separately to preserve class balance.",
         "classes = np.array([0, 0, 0, 0, 1, 1, 1, 1])",
         "Find indices for each class, shuffle each with rng.permutation, and combine 75% train and 25% test.",
         "Balanced train and test index sets.",
         """classes = np.array([0, 0, 0, 0, 1, 1, 1, 1])
idx_0 = np.where(classes == 0)[0]
idx_1 = np.where(classes == 1)[0]

# Split 75/25
train_idx = np.concatenate([idx_0[:3], idx_1[:3]])
test_idx  = np.concatenate([idx_0[3:], idx_1[3:]])

print("Train Indices:", train_idx, "-> Class balance:", classes[train_idx])
print("Test Indices :", test_idx, "-> Class balance:", classes[test_idx])""",
         "Stratification ensures minority class proportions are identical across training and evaluation splits.",
         "Imbalanced classification fails catastrophically without stratified sampling."),

        (49, "ML Patterns", "Vectorized $k$-Nearest Neighbors Search",
         "Find the indices of the 3 nearest neighbors to query vector q among training points X.",
         "X = np.array([[1, 2], [2, 3], [5, 6], [8, 9]]); q = np.array([2, 2])",
         "Compute Euclidean distances to q, then call np.argpartition(dists, 3)[:3].",
         "The indices of the 3 closest points in X.",
         """X = np.array([[1, 2], [2, 3], [5, 6], [8, 9]], dtype=float)
q = np.array([2, 2], dtype=float)
dists = np.sqrt(np.sum((X - q)**2, axis=1))
knn_indices = np.argpartition(dists, 3)[:3]
print("Distances to query point:", dists)
print("3 Nearest Neighbor Indices:", knn_indices)""",
         "Broadcasting subtracts query vector q from all training points simultaneously.",
         "argpartition finds nearest neighbors in O(N) linear time without sorting."),

        (50, "ML Patterns", "Mini-Batch Gradient Descent Step",
         "Compute one gradient descent update step: w = w - lr * (2/B) * X_batch.T @ (X_batch @ w - y_batch).",
         "X_b = rng.normal(size=(16, 3)); y_b = rng.normal(size=16); w = np.zeros(3); lr = 0.01",
         "Compute error, gradient via X_b.T @ error, and update w.",
         "Updated weight vector of length 3.",
         """X_b = rng.normal(size=(16, 3))
y_b = rng.normal(size=16)
w = np.zeros(3)
lr = 0.01

# Prediction & Error
pred = X_b @ w
error = pred - y_b
grad = (2.0 / len(X_b)) * (X_b.T @ error)
w_updated = w - lr * grad
print("Gradient Vector:", grad)
print("Updated Weights:", w_updated)""",
         "Vectorized matrix-vector product X_b.T @ error computes all partial derivatives simultaneously.",
         "This is the fundamental parameter update equation of all neural network optimizers (SGD).")
    ]

    for num, domain, obj, prob, starter, hint, expected, sol, expl, note in ex_defs:
        md = f"""### Exercise {num} [{domain}]: {obj}
* **Problem:** {prob}
* **Starter Code:** `{starter}`
* **Hint:** {hint}
* **Expected Result:** {expected}
"""
        cells.append(('markdown', md))
        cells.append(('code', sol))
        cells.append(('markdown', f"**Explanation:** {expl}\n\n> **[Expert Note]** {note}\n"))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 06 loaded successfully with {len(cells)} cells.")
