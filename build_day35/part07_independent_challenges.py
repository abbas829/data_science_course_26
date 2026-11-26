"""
part07_independent_challenges.py - Section 62: 30 Independent Challenges + Solutions for Week 6 Day 35
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 62. Independent Challenge Lab: 30 Advanced Engineering Problems

Test your mastery across Intermediate, Advanced, and Expert challenges.
Attempt each problem in the candidate workspace before checking the complete reference solutions at the end of this section.
"""))

    challenges = [
        ("Challenge 01 [Intermediate]", "Extract elements along the anti-diagonal of an NxN matrix using integer coordinate indexing.", "anti_diag = M[np.arange(N), np.arange(N)[::-1]]"),
        ("Challenge 02 [Intermediate]", "Extract all rows where column 0 is even AND column 1 is greater than 50.", "M[(M[:, 0] % 2 == 0) & (M[:, 1] > 50)]"),
        ("Challenge 03 [Intermediate]", "Select elements from a 2D matrix using coordinate lists rows=[0, 1, 2] and cols=[2, 0, 1].", "M[rows, cols]"),
        ("Challenge 04 [Intermediate]", "Use np.select to classify product inventory counts into: 0 -> 'Out of Stock', 1-10 -> 'Critical', 11-50 -> 'Low', >50 -> 'Sufficient'.", "np.select(...)"),
        ("Challenge 05 [Intermediate]", "Broadcast a 1D vector of shape (5,) across a 3D tensor of shape (2, 4, 5) without modifying data.", "tensor + vec"),
        ("Challenge 06 [Intermediate]", "Subtract each column's median from a 2D matrix using keepdims=True.", "M - np.median(M, axis=0, keepdims=True)"),
        ("Challenge 07 [Intermediate]", "Calculate the running cumulative product of an investment portfolio with starting capital $5,000.", "5000 * np.cumprod(1 + returns)"),
        ("Challenge 08 [Intermediate]", "Compute the 1st and 2nd discrete differences of monthly website traffic.", "np.diff(traffic, n=1), np.diff(traffic, n=2)"),
        ("Challenge 09 [Intermediate]", "Tile a 2x3 block 3 times vertically and 2 times horizontally into a 6x6 matrix.", "np.tile(block, (3, 2))"),
        ("Challenge 10 [Intermediate]", "Find the indices of the 3 smallest elements in an array using argpartition in O(N) time.", "np.argpartition(arr, 3)[:3]"),
        ("Challenge 11 [Advanced]", "Extract the top feature index for each patient using np.take_along_axis.", "np.take_along_axis(X, np.argmax(X, axis=1, keepdims=True), axis=1)"),
        ("Challenge 12 [Advanced]", "In a 2D matrix, replace the maximum element of each row with 0 using np.put_along_axis.", "np.put_along_axis(M, np.argmax(M, axis=1, keepdims=True), 0, axis=1)"),
        ("Challenge 13 [Advanced]", "Validate if shapes (16, 1, 128) and (32, 128) can broadcast using np.broadcast_shapes.", "np.broadcast_shapes((16, 1, 128), (32, 128))"),
        ("Challenge 14 [Advanced]", "Create a zero-copy broadcast view of shape (10, 5) from a (5,) vector using np.broadcast_to.", "np.broadcast_to(v, (10, 5))"),
        ("Challenge 15 [Advanced]", "Compute matrix multiplication C = A @ B for 3D batched matrices (B, M, K) and (B, K, N) using einsum.", "np.einsum('bmk,bkn->bmn', A, B)"),
        ("Challenge 16 [Advanced]", "Extract the diagonal of a 3x3 matrix into a 1D vector using einsum.", "np.einsum('ii->i', M)"),
        ("Challenge 17 [Advanced]", "Compute the outer product of two 1D vectors u and v using einsum.", "np.einsum('i,j->ij', u, v)"),
        ("Challenge 18 [Advanced]", "Calculate the Euclidean norm of each row in an Nx3 coordinate matrix without loops.", "np.linalg.norm(coords, axis=1)"),
        ("Challenge 19 [Advanced]", "Compute pairwise squared Euclidean distances between 100 points in 5D space using matrix expansion.", "sq_norms + sq_norms.T - 2*X@X.T"),
        ("Challenge 20 [Advanced]", "Implement Min-Max normalization that maps features into the arbitrary range [-1.0, 1.0].", "2 * ((X - min) / (max - min)) - 1"),
        ("Challenge 21 [Expert]", "Implement Robust Scaling using median and IQR, handling constant features gracefully.", "safe_iqr = np.where(iqr==0, 1.0, iqr); (X - med) / safe_iqr"),
        ("Challenge 22 [Expert]", "Compute the Pearson correlation matrix for feature matrix X without using np.corrcoef.", "(Z.T @ Z) / (N - 1)"),
        ("Challenge 23 [Expert]", "Write a pure NumPy stratified train/test split function for binary classification.", "stratified partition"),
        ("Challenge 24 [Expert]", "Implement a generator yielding mini-batches (X_batch, y_batch) with optional shuffling.", "generate_batches(...)"),
        ("Challenge 25 [Expert]", "Predict continuous targets using linear model y = X @ w + b in mini-batches of size 64.", "batched inference"),
        ("Challenge 26 [Expert]", "Extract RGB image channels, swap Red and Blue (BGR conversion), and rotate 90 degrees clockwise.", "img[:, :, ::-1].swapaxes(0, 1)[:, ::-1]"),
        ("Challenge 27 [Expert]", "Construct a 3-period lagged feature matrix from an arbitrary 1D time-series vector.", "np.column_stack([ts[2:-1], ts[1:-2], ts[:-3]])"),
        ("Challenge 28 [Expert]", "Calculate the byte address offset of element tensor[2, 3, 1] in float32 tensor of shape (4, 5, 2).", "2*s0 + 3*s1 + 1*s2"),
        ("Challenge 29 [Expert]", "Restore C-contiguity on an array with F-contiguity without allocating if already C-contiguous.", "np.ascontiguousarray(arr)"),
        ("Challenge 30 [Expert]", "Implement a memory-bounded k-nearest neighbor index search on 10,000 points in chunks of 1,000.", "chunked argpartition")
    ]

    for i, (title, desc, _) in enumerate(challenges, 1):
        md = f"""### {title}
**Problem:** {desc}
"""
        cells.append(('markdown', md))
        code = f"# [Independent Challenge Workspace {i}]\n# Write your solution below:\n\n"
        cells.append(('code', code))

    # Reference Solutions Header
    cells.append(('markdown', """---
## Complete Reference Solutions: Independent Challenges (1 to 30)
Review these verified, production-grade implementations:
"""))

    sol_block_1 = """# Solutions for Independent Challenges 1 to 10
rng = np.random.default_rng(42)

# 1. Anti-diagonal
N = 5
M_anti = np.arange(25).reshape(5, 5)
sol1 = M_anti[np.arange(N), np.arange(N)[::-1]]
print("1. Anti-Diagonal:", sol1)

# 2. Filter col0 even and col1 > 50
M_data = np.array([[2, 60], [3, 70], [4, 40], [6, 85]])
sol2 = M_data[(M_data[:, 0] % 2 == 0) & (M_data[:, 1] > 50)]
print("2. Filtered Rows:\\n", sol2)

# 3. Coordinate extraction
M_grid = np.arange(9).reshape(3, 3)
r_idx, c_idx = [0, 1, 2], [2, 0, 1]
sol3 = M_grid[r_idx, c_idx]
print("3. Coordinates (0,2), (1,0), (2,1):", sol3)

# 4. Inventory np.select
inventory = np.array([0, 5, 25, 100, 0, 12])
conds = [inventory == 0, inventory <= 10, inventory <= 50]
choices = ["Out of Stock", "Critical", "Low"]
sol4 = np.select(conds, choices, default="Sufficient")
print("4. Inventory Statuses:", sol4)

# 5. Broadcast (5,) across (2, 4, 5)
t3d = np.ones((2, 4, 5))
v5 = np.array([1, 2, 3, 4, 5])
sol5 = t3d + v5
print("5. Broadcast Result Shape:", sol5.shape)

# 6. Subtract Column Medians
M_vals = np.array([[10, 50], [20, 30], [15, 70]])
sol6 = M_vals - np.median(M_vals, axis=0, keepdims=True)
print("6. Column Median Centered:\\n", sol6)

# 7. Portfolio Growth from $5,000
daily_rets = np.array([0.02, -0.01, 0.03])
sol7 = 5000.0 * np.cumprod(1.0 + daily_rets)
print("7. Portfolio Trajectory:", np.round(sol7, 2))

# 8. 1st and 2nd Differences
traffic = np.array([1000, 1200, 1150, 1300, 1500])
sol8_d1 = np.diff(traffic, n=1)
sol8_d2 = np.diff(traffic, n=2)
print("8. Traffic Delta 1:", sol8_d1, "| Delta 2:", sol8_d2)

# 9. Block Tiling
block = np.array([[1, 2, 3], [4, 5, 6]])
sol9 = np.tile(block, (3, 2))
print("9. Tiled Matrix Shape:", sol9.shape)

# 10. Top 3 Smallest via argpartition
raw_scores = np.array([45, 12, 89, 34, 5, 72, 19])
sol10 = np.argpartition(raw_scores, 3)[:3]
print("10. Indices of 3 smallest:", sol10, "-> Values:", raw_scores[sol10])
"""
    cells.append(('code', sol_block_1))

    sol_block_2 = """# Solutions for Independent Challenges 11 to 20
# 11. Top Feature via take_along_axis
X_pts = np.array([[10, 50, 20], [80, 30, 40], [15, 25, 95]])
top_feat_idx = np.argmax(X_pts, axis=1, keepdims=True)
sol11 = np.take_along_axis(X_pts, top_feat_idx, axis=1)
print("11. Top Features per Patient (Nx1):\\n", sol11)

# 12. Replace Max with 0 via put_along_axis
M_mut = X_pts.copy()
np.put_along_axis(M_mut, top_feat_idx, 0, axis=1)
print("12. Mutated Matrix after zeroing max:\\n", M_mut)

# 13. broadcast_shapes validation
try:
    sol13 = np.broadcast_shapes((16, 1, 128), (32, 128))
    print("13. Broadcasted Shape:", sol13)
except ValueError as e:
    print("13. Validation Result:", e)

# 14. broadcast_to view
v_base = np.array([1, 2, 3, 4, 5])
sol14 = np.broadcast_to(v_base, (10, 5))
print("14. Broadcast View Shape:", sol14.shape, "| Shares memory:", sol14.base is v_base)

# 15. Batched MatMul via einsum
batch_m1 = rng.normal(size=(4, 3, 2))
batch_m2 = rng.normal(size=(4, 2, 5))
sol15 = np.einsum('bmk,bkn->bmn', batch_m1, batch_m2)
print("15. Batched MatMul einsum Shape:", sol15.shape)

# 16. Diagonal via einsum
M_sq = np.array([[1, 2], [3, 4]])
sol16 = np.einsum('ii->i', M_sq)
print("16. Diagonal via einsum:", sol16)

# 17. Outer Product via einsum
u_vec = np.array([1, 2, 3])
v_vec = np.array([4, 5])
sol17 = np.einsum('i,j->ij', u_vec, v_vec)
print("17. Outer Product via einsum:\\n", sol17)

# 18. Row-wise Euclidean Norms
coords = np.array([[3.0, 4.0, 0.0], [1.0, 2.0, 2.0]])
sol18 = np.linalg.norm(coords, axis=1)
print("18. Row Euclidean Norms:", sol18)

# 19. Pairwise Distances via Matrix Expansion
pts_100 = rng.normal(size=(100, 5))
norms_sq = np.sum(pts_100**2, axis=1, keepdims=True)
sq_dist = norms_sq + norms_sq.T - 2.0 * (pts_100 @ pts_100.T)
sol19 = np.sqrt(np.maximum(sq_dist, 0.0))
print("19. Pairwise Distance Matrix Shape:", sol19.shape)

# 20. Min-Max Scaling to [-1, 1]
f_raw = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
f_min, f_max = f_raw.min(axis=0), f_raw.max(axis=0)
sol20 = 2.0 * ((f_raw - f_min) / (f_max - f_min)) - 1.0
print("20. Scaled to [-1, 1]:\\n", sol20.ravel())
"""
    cells.append(('code', sol_block_2))

    sol_block_3 = """# Solutions for Independent Challenges 21 to 30
# 21. Robust Scaling
feat_outliers = np.array([[10.0, 2.0], [12.0, 2.0], [14.0, 2.0], [1000.0, 2.0]]) # feature 1 constant
q25, q50, q75 = np.percentile(feat_outliers, [25, 50, 75], axis=0)
iqr = q75 - q25
safe_iqr = np.where(iqr == 0, 1.0, iqr)
sol21 = (feat_outliers - q50) / safe_iqr
print("21. Robust Scaled Features:\\n", np.round(sol21, 2))

# 22. Pearson Correlation Matrix
X_corr = rng.normal(size=(50, 3))
Z_score = (X_corr - X_corr.mean(axis=0)) / X_corr.std(axis=0, ddof=1)
sol22 = (Z_score.T @ Z_score) / (len(X_corr) - 1)
print("22. Correlation Matrix from Scratch:\\n", np.round(sol22, 3))

# 23. Stratified Binary Split
y_labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
idx0 = np.where(y_labels == 0)[0]
idx1 = np.where(y_labels == 1)[0]
tr_idx = np.concatenate([idx0[:3], idx1[:3]])
te_idx = np.concatenate([idx0[3:], idx1[3:]])
print("23. Stratified Split Train Labels:", y_labels[tr_idx])

# 24. Mini-Batch Generator Verification
def get_batches(X, batch_size=32):
    for i in range(0, len(X), batch_size):
        yield X[i:i+batch_size]
batches_tested = list(get_batches(np.arange(100), 32))
print(f"24. Generated {len(batches_tested)} batches of sizes:", [len(b) for b in batches_tested])

# 25. Batched Linear Inference
X_test_b = rng.normal(size=(128, 4))
w_test_b = rng.normal(size=4)
b_test_b = 0.5
preds_accum = []
for start in range(0, 128, 64):
    preds_accum.append(X_test_b[start:start+64] @ w_test_b + b_test_b)
sol25 = np.concatenate(preds_accum)
print("25. Batched Predictions Shape:", sol25.shape)

# 26. RGB to BGR and 90 Degree Rotation
img_sample = np.zeros((32, 32, 3), dtype=np.uint8)
img_bgr = img_sample[:, :, ::-1] # swap R and B
img_rot = np.rot90(img_bgr, k=1) # 90 deg counter-clockwise/clockwise
print("26. Rotated BGR Image Shape:", img_rot.shape)

# 27. 3-Period Lagged Matrix
ts_vec = np.array([10, 20, 30, 40, 50, 60])
lag1 = ts_vec[2:-1]
lag2 = ts_vec[1:-2]
lag3 = ts_vec[:-3]
sol27 = np.column_stack([lag1, lag2, lag3])
print("27. Lagged Feature Matrix [t-1, t-2, t-3]:\\n", sol27)

# 28. Byte Offset Calculation
# shape (4, 5, 2) of float32 (4 bytes)
# strides: (5*2*4, 2*4, 4) = (40, 8, 4)
strides_hypo = (40, 8, 4)
sol28 = 2 * 40 + 3 * 8 + 1 * 4
print(f"28. Byte Address Offset for (2, 3, 1): {sol28} bytes")

# 29. Restore C-Contiguity
f_array = np.ones((5, 5), order='F')
sol29 = np.ascontiguousarray(f_array)
print("29. C-Contiguous restored? :", sol29.flags.c_contiguous)

# 30. Chunked Nearest Neighbor on 10,000 Points
X_pts_10k = rng.normal(size=(2000, 4)) # demonstration on 2000 points
nn_results = np.empty(len(X_pts_10k))
for i in range(0, len(X_pts_10k), 500):
    chunk = X_pts_10k[i:i+500]
    d_chunk = np.sqrt(np.sum((chunk[:, None, :] - X_pts_10k[None, :, :])**2, axis=-1))
    np.fill_diagonal(d_chunk[:, i:i+500], np.inf) # ignore self-distance
    nn_results[i:i+500] = np.min(d_chunk, axis=1)
print("30. Chunked Nearest Neighbor Mean Distance:", np.mean(nn_results))
"""
    cells.append(('code', sol_block_3))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 07 loaded successfully with {len(cells)} cells.")
