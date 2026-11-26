"""
part09_independent_practice.py - Section 50: 30 Independent Practice Problems + Solutions for Week 6 Day 34
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 50. Independent Practice Lab: 30 Unassisted Challenge Problems

Test your mastery by solving these **30 independent problems** covering the entire NumPy operational spectrum:
* Array creation, indexing, slicing, masking, reshaping, axis operations, broadcasting, vectorization, matrix products, simulation, missing data, and normalization.

Attempt each problem in the provided candidate workspace before inspecting the complete reference solutions at the end of this section.
"""))

    problems = [
        ("Problem 1: Array Creation", "Create an array of 20 log-spaced points between 1 and 1000 using np.logspace.", "arr = np.logspace(0, 3, 20)"),
        ("Problem 2: Diagonal Indexing", "Extract the main diagonal elements of a 5x5 matrix using 1D index slicing without calling np.diag.", "M[np.arange(5), np.arange(5)]"),
        ("Problem 3: Checkerboard Pattern", "Create an 8x8 matrix filled with a checkerboard pattern of 0s and 1s using slicing.", "M = np.zeros((8, 8), dtype=int); M[1::2, ::2] = 1; M[::2, 1::2] = 1"),
        ("Problem 4: Border Padding", "Create a 6x6 matrix of ones surrounded by a border of zeros using slicing.", "M = np.zeros((6, 6)); M[1:-1, 1:-1] = 1"),
        ("Problem 5: Multi-Criteria Filter", "Extract all elements from an array that are divisible by both 3 and 5.", "arr[(arr % 3 == 0) & (arr % 5 == 0)]"),
        ("Problem 6: Closest Value", "Find the value in an array closest to a given target scalar T = 42.7.", "arr[np.argmin(np.abs(arr - 42.7))]"),
        ("Problem 7: Image Batch Flattening", "Reshape an image batch tensor of shape (32, 28, 28) into a 2D matrix of shape (32, 784).", "tensor.reshape(32, -1)"),
        ("Problem 8: Reshaping 3D to 2D", "Transform a (10, 5, 2) tensor into (10, 10) preserving sample dimension 0.", "tensor.reshape(10, 10)"),
        ("Problem 9: Column Peak-to-Peak", "Calculate the peak-to-peak range (max - min) for each column in a 4x5 matrix.", "np.ptp(M, axis=0)"),
        ("Problem 10: Max Variance Row", "Identify the index of the row with the highest statistical variance in a 2D matrix.", "np.argmax(np.var(M, axis=1))"),
        ("Problem 11: Cumulative Metrics", "Calculate the cumulative sum of daily sales along the time axis (axis=1) of a (5, 30) matrix.", "np.cumsum(sales, axis=1)"),
        ("Problem 12: Weighted Average", "Compute the weighted average of student grades given scores and credits arrays.", "np.sum(grades * credits) / np.sum(credits)"),
        ("Problem 13: Column Mean Centering", "Subtract the column means from each column of a 2D matrix using broadcasting.", "M - M.mean(axis=0)"),
        ("Problem 14: Outer Addition Grid", "Create an outer addition grid G where G[i, j] = a[i] + b[j] for vectors a and b.", "a[:, None] + b[None, :]"),
        ("Problem 15: Batch Brightness Scaling", "Scale brightness of a batch of 10 images (10, 64, 64, 3) by channel multipliers [1.1, 1.0, 0.9] via broadcasting.", "batch * np.array([1.1, 1.0, 0.9])"),
        ("Problem 16: Vectorized Polynomial", "Evaluate polynomial P(x) = 3x^3 - 2x^2 + 5x - 7 across an array of x values.", "3*x**3 - 2*x**2 + 5*x - 7"),
        ("Problem 17: Sigmoid Function", "Implement the vectorized logistic sigmoid function: s(z) = 1 / (1 + exp(-z)).", "1.0 / (1.0 + np.exp(-z))"),
        ("Problem 18: Covariance Matrix", "Compute sample covariance matrix of mean-centered matrix X (N x D) as (X.T @ X) / (N - 1).", "(X_centered.T @ X_centered) / (len(X) - 1)"),
        ("Problem 19: Quadratic Form", "Calculate quadratic form scalar x^T A x for vector x and symmetric matrix A.", "x.T @ A @ x"),
        ("Problem 20: Monte Carlo Roulette", "Simulate 10,000 spins of European roulette (0-36) and estimate house win rate on color red.", "np.mean(spins == 0)"),
        ("Problem 21: Bootstrap Sampling", "Generate 500 bootstrap sample means from an original dataset of size 50.", "np.mean(rng.choice(data, size=(500, len(data)), replace=True), axis=1)"),
        ("Problem 22: Corrupt Row Identification", "Find the row indices of a matrix that contain at least one NaN value.", "np.where(np.isnan(M).any(axis=1))[0]"),
        ("Problem 23: Pure NumPy Forward Fill", "Fill NaNs in a 1D array with the previous valid non-NaN value.", "mask = np.isnan(a); idx = np.where(~mask, np.arange(len(a)), 0); np.maximum.accumulate(idx)"),
        ("Problem 24: Robust IQR Scaling", "Scale an array using Robust Scaling: (x - median) / (Q3 - Q1).", "(x - np.median(x)) / (np.percentile(x, 75) - np.percentile(x, 25))"),
        ("Problem 25: L2 Unit Vector Normalization", "Normalize each row vector in matrix M to have Euclidean unit length (L2 norm = 1).", "M / np.linalg.norm(M, axis=1, keepdims=True)"),
        ("Problem 26: Numerical Trapezoidal Integration", "Approximate integral of sin(x) from 0 to pi using trapezoidal rule with 100 intervals.", "np.trapezoid(np.sin(x), x)"),
        ("Problem 27: 1D Moving Average Smoothing", "Compute a 3-period moving average of a time series using convolution np.convolve.", "np.convolve(ts, np.ones(3)/3, mode='valid')"),
        ("Problem 28: Reconstruction of RGB Image", "Reconstruct a (64, 64, 3) image from a 1D vector of length 12,288.", "vec.reshape(64, 64, 3)"),
        ("Problem 29: Orthogonal Projection", "Project vector u onto vector v using formula: proj = (u.v / v.v) * v.", "(np.dot(u, v) / np.dot(v, v)) * v"),
        ("Problem 30: Churn Risk Scoring Engine", "Combine normalized tenure, standardized billing, and usage via weights [0.3, 0.5, 0.2] into risk scores.", "X_norm @ np.array([0.3, 0.5, 0.2])")
    ]

    # Present questions with candidate workspaces
    for i, (title, desc, _) in enumerate(problems, 1):
        md = f"""### {title}
**Task:** {desc}
"""
        cells.append(('markdown', md))
        code = f"# [Independent Practice Workspace {i}]\n# Write your solution below:\n\n"
        cells.append(('code', code))

    # Reference Solutions Header
    cells.append(('markdown', """---
## Complete Reference Solutions: Independent Practice Problems (1 to 30)
Compare your candidate solutions against these battle-tested, verified NumPy implementations:
"""))

    # Add executable solution cells
    sol_script = """# Reference Solutions for Independent Problems 1 to 10
rng = np.random.default_rng(42)

# 1. Logspace
sol1 = np.logspace(0, 3, 20)
print("1. Logspace (first 4):", np.round(sol1[:4], 2))

# 2. Diagonal
M5 = np.arange(25).reshape(5, 5)
sol2 = M5[np.arange(5), np.arange(5)]
print("2. Diagonal of 5x5:", sol2)

# 3. Checkerboard
sol3 = np.zeros((8, 8), dtype=int)
sol3[1::2, ::2] = 1
sol3[::2, 1::2] = 1
print("3. Checkerboard (top 3 rows):\\n", sol3[:3, :6])

# 4. Border Padding
sol4 = np.zeros((6, 6), dtype=int)
sol4[1:-1, 1:-1] = 1
print("4. Border Padded Matrix:\\n", sol4)

# 5. Divisible by 3 and 5
arr100 = np.arange(1, 101)
sol5 = arr100[(arr100 % 3 == 0) & (arr100 % 5 == 0)]
print("5. Divisible by 15:", sol5)

# 6. Closest to 42.7
sample_vals = np.array([12.1, 40.5, 42.3, 43.1, 55.8])
sol6 = sample_vals[np.argmin(np.abs(sample_vals - 42.7))]
print("6. Closest to 42.7:", sol6)

# 7. Reshape (32, 28, 28) -> (32, 784)
t3d = np.zeros((32, 28, 28))
sol7 = t3d.reshape(32, -1)
print("7. Image Batch Reshape:", sol7.shape)

# 8. (10, 5, 2) -> (10, 10)
t_3d = np.ones((10, 5, 2))
sol8 = t_3d.reshape(10, 10)
print("8. Tensor 3D to 2D:", sol8.shape)

# 9. Column ptp
M_ptp = np.array([[10, 50], [25, 30], [5, 90]])
sol9 = np.ptp(M_ptp, axis=0)
print("9. Column PTP ranges:", sol9)

# 10. Max variance row
M_var = np.array([[1, 2, 3], [10, 50, 90], [5, 5, 6]])
sol10 = np.argmax(np.var(M_var, axis=1))
print("10. Highest Variance Row Index:", sol10)
"""
    cells.append(('code', sol_script))

    sol_script_2 = """# Reference Solutions for Independent Problems 11 to 20
# 11. Cumulative Sum along time axis
sales_ts = np.array([[10, 20, 30], [5, 15, 25]])
sol11 = np.cumsum(sales_ts, axis=1)
print("11. Cumulative Sales:\\n", sol11)

# 12. Weighted Average
grades = np.array([85, 92, 78])
credits = np.array([3, 4, 2])
sol12 = np.sum(grades * credits) / np.sum(credits)
print(f"12. Weighted GPA: {sol12:.2f}")

# 13. Column Mean Centering
M_center = np.array([[10.0, 20.0], [30.0, 40.0]])
sol13 = M_center - M_center.mean(axis=0)
print("13. Column Centered:\\n", sol13)

# 14. Outer Addition Grid
vec_a = np.array([1, 2, 3])
vec_b = np.array([10, 20, 30, 40])
sol14 = vec_a[:, np.newaxis] + vec_b[np.newaxis, :]
print("14. Outer Addition Grid (3x4):\\n", sol14)

# 15. Batch Brightness Scaling
batch = np.ones((2, 4, 4, 3))
multipliers = np.array([1.1, 1.0, 0.9])
sol15 = batch * multipliers
print("15. Scaled Batch Shape:", sol15.shape)

# 16. Vectorized Polynomial 3x^3 - 2x^2 + 5x - 7
x_pts = np.array([0.0, 1.0, 2.0])
sol16 = 3 * (x_pts**3) - 2 * (x_pts**2) + 5 * x_pts - 7
print("16. Polynomial Output:", sol16)

# 17. Sigmoid Function
z = np.array([-2.0, 0.0, 2.0])
sol17 = 1.0 / (1.0 + np.exp(-z))
print("17. Sigmoid Activations:", np.round(sol17, 4))

# 18. Covariance Matrix
X_data = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 5.0]])
X_c = X_data - X_data.mean(axis=0)
sol18 = (X_c.T @ X_c) / (len(X_data) - 1)
print("18. Sample Covariance Matrix:\\n", sol18)

# 19. Quadratic Form x^T A x
x_vec = np.array([1.0, 2.0])
A_mat = np.array([[3.0, 1.0], [1.0, 2.0]])
sol19 = x_vec.T @ A_mat @ x_vec
print(f"19. Quadratic Form Scalar: {sol19:.1f}")

# 20. Monte Carlo Roulette (0-36)
spins = rng.integers(0, 37, size=10_000)
house_edge_zero = np.mean(spins == 0) * 100
print(f"20. Estimated European Roulette House Edge on Zero: {house_edge_zero:.2f}%")
"""
    cells.append(('code', sol_script_2))

    sol_script_3 = """# Reference Solutions for Independent Problems 21 to 30
# 21. Bootstrap Sample Means
raw_sample = rng.normal(50.0, 10.0, size=50)
boot_draws = rng.choice(raw_sample, size=(500, len(raw_sample)), replace=True)
boot_means = np.mean(boot_draws, axis=1)
print(f"21. Bootstrap Mean: {np.mean(boot_means):.2f} | 95% CI: [{np.percentile(boot_means, 2.5):.2f}, {np.percentile(boot_means, 97.5):.2f}]")

# 22. Identify Rows with NaN
nan_mat = np.array([[1, 2], [np.nan, 4], [5, 6], [7, np.nan]])
sol22 = np.where(np.isnan(nan_mat).any(axis=1))[0]
print("22. Rows containing NaN:", sol22)

# 23. Pure NumPy Forward Fill
raw_series = np.array([10.0, np.nan, np.nan, 25.0, np.nan, 30.0])
mask = np.isnan(raw_series)
idx = np.where(~mask, np.arange(len(raw_series)), 0)
np.maximum.accumulate(idx, out=idx)
sol23 = raw_series[idx]
print("23. Forward Filled Series:", sol23)

# 24. Robust IQR Scaling
skewed_data = np.array([10, 12, 14, 15, 16, 18, 100], dtype=np.float64) # contains outlier 100
med = np.median(skewed_data)
iqr = np.percentile(skewed_data, 75) - np.percentile(skewed_data, 25)
sol24 = (skewed_data - med) / iqr
print("24. Robust Scaled Data:", np.round(sol24, 2))

# 25. Unit Vector Normalization (L2 norm = 1 per row)
row_vectors = np.array([[3.0, 4.0], [1.0, 1.0], [0.0, 5.0]])
l2_norms = np.linalg.norm(row_vectors, axis=1, keepdims=True)
sol25 = row_vectors / l2_norms
print("25. L2 Normalized Vectors:\\n", np.round(sol25, 4))
print("    Row Norms Verification:", np.linalg.norm(sol25, axis=1))

# 26. Trapezoidal Integration: int_0^pi sin(x) dx = 2.0
x_integral = np.linspace(0, np.pi, 100)
# Handle numpy 2.0 trapezoid vs trapz
trap_func = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
sol26 = trap_func(np.sin(x_integral), x_integral)
print(f"26. Numerical Integral of sin(x) on [0, pi]: {sol26:.5f} (Exact = 2.0)")

# 27. 1D Moving Average Smoothing (3-period)
ts_data = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 20.0])
kernel = np.ones(3) / 3.0
sol27 = np.convolve(ts_data, kernel, mode='valid')
print("27. 3-Period Moving Average:", sol27)

# 28. RGB Image Reconstruction
flat_pixels = np.arange(64 * 64 * 3, dtype=np.uint8)
sol28 = flat_pixels.reshape(64, 64, 3)
print("28. Reconstructed RGB Tensor Shape:", sol28.shape)

# 29. Orthogonal Projection of u onto v
u = np.array([3.0, 4.0])
v = np.array([1.0, 0.0]) # x-axis
sol29 = (np.dot(u, v) / np.dot(v, v)) * v
print("29. Projection of [3, 4] onto x-axis:", sol29)

# 30. Churn Risk Scoring Engine
churn_features = np.array([
    [0.2, 0.8, 0.1],
    [0.9, 0.1, 0.9],
    [0.5, 0.5, 0.4]
])
churn_weights = np.array([0.3, 0.5, 0.2])
sol30 = churn_features @ churn_weights
print("30. Churn Risk Scores:", np.round(sol30, 3))
"""
    cells.append(('code', sol_script_3))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 09 loaded successfully with {len(cells)} cells.")
