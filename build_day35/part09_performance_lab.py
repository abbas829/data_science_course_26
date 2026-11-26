"""
part09_performance_lab.py - Section 64: 15 Performance Experiments for Week 6 Day 35
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 64. High-Performance Engineering Lab: 15 Empirical Experiments

In this section, we conduct **15 live benchmark experiments** to measure hardware-level computational and memory dynamics.
Each experiment follows the scientific protocol:
`Method A (Naive/Baseline)` vs. `Method B (Optimized)` -> `Execution Benchmark` -> `Empirical Result` -> `Architectural Interpretation`.
"""))

    experiments_code = """# 15 Scientific Performance Benchmarks
import time

def run_bench(name, fn_a, fn_b, desc_a, desc_b, n_runs=5):
    # Warmup
    fn_a(); fn_b()
    t_a = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn_a()
        t1 = time.perf_counter()
        t_a.append(t1 - t0)
    t_b = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn_b()
        t1 = time.perf_counter()
        t_b.append(t1 - t0)
    
    mean_a = np.mean(t_a) * 1000
    mean_b = np.mean(t_b) * 1000
    speedup = mean_a / mean_b if mean_b > 0 else 1.0
    print("=" * 70)
    print(f"EXPERIMENT: {name}")
    print(f"  * Method A ({desc_a}): {mean_a:6.2f} ms")
    print(f"  * Method B ({desc_b}): {mean_b:6.2f} ms")
    print(f"  * Speedup Factor         : {speedup:5.1f}x FASTER!")
    return speedup

rng = np.random.default_rng(42)

# Experiment 1: Python Loop vs NumPy Vectorization (Squaring 500,000 floats)
N1 = 500_000
data_1 = rng.uniform(size=N1)
py_list_1 = list(data_1)
run_bench("01. Element-Wise Squaring",
          lambda: [x**2 for x in py_list_1],
          lambda: data_1 ** 2,
          "Python List Comp", "NumPy Vectorized")

# Experiment 2: Memory Footprint: List of Objects vs Contiguous Array
N2 = 1_000_000
run_bench("02. Summation of 1M Numbers",
          lambda: sum(py_list_1 * 2),
          lambda: np.sum(data_1),
          "Python sum() on list", "NumPy np.sum() on ndarray")

# Experiment 3: Dynamic np.append in Loop vs Buffer Pre-Allocation
N3 = 5_000
def dynamic_append():
    arr = np.array([])
    for i in range(N3):
        arr = np.append(arr, i)
    return arr
def prealloc_fill():
    arr = np.empty(N3)
    for i in range(N3):
        arr[i] = i
    return arr
run_bench("03. Buffer Growth vs Pre-Allocation",
          dynamic_append, prealloc_fill,
          "np.append in loop", "np.empty pre-allocation")

# Experiment 4: Full Sort vs Partial Selection (Top 5 out of 200,000)
N4 = 200_000
data_4 = rng.uniform(size=N4)
run_bench("04. Top-5 Extremum Selection",
          lambda: np.sort(data_4)[-5:],
          lambda: data_4[np.argpartition(data_4, -5)[-5:]],
          "Full Sort np.sort (O(N log N))", "Quickselect np.argpartition (O(N))")

# Experiment 5: Slicing (View) vs Explicit Copy
M5 = np.ones((2000, 2000))
run_bench("05. Subarray Extraction",
          lambda: M5[:1000, :1000].copy(),
          lambda: M5[:1000, :1000],
          "Explicit .copy() (Deep Alloc)", "Slicing (Zero-Copy View)")

# Experiment 6: float64 vs float32 Arithmetic Throughput
N6 = 2_000_000
f64 = np.ones(N6, dtype=np.float64)
f32 = np.ones(N6, dtype=np.float32)
run_bench("06. Precision Sizing (float64 vs float32)",
          lambda: f64 * 1.5 + 2.0,
          lambda: f32 * 1.5 + 2.0,
          "float64 (8 bytes)", "float32 (4 bytes)")

# Experiment 7: np.vectorize vs True Vectorized np.where
N7 = 100_000
data_7 = rng.uniform(0, 100, size=N7)
v_func = np.vectorize(lambda x: x * 2 if x > 50 else x / 2)
run_bench("07. np.vectorize vs True Vectorization",
          lambda: v_func(data_7),
          lambda: np.where(data_7 > 50, data_7 * 2, data_7 / 2),
          "np.vectorize wrapper", "True np.where vectorization")

# Experiment 8: Row-Major (Contiguous) vs Column-Major (Strided) Traversal
M8 = np.ones((2000, 2000), order='C')
run_bench("08. CPU Cache Line Locality",
          lambda: np.sum(M8, axis=0),
          lambda: np.sum(M8, axis=1),
          "Column-Wise Sum (Strided Misses)", "Row-Wise Sum (Contiguous Hits)")

# Experiment 9: Matrix Multiplication: Python Loop vs BLAS @
M9_A = rng.normal(size=(60, 60))
M9_B = rng.normal(size=(60, 60))
def py_matmul():
    res = [[0.0]*60 for _ in range(60)]
    for i in range(60):
        for j in range(60):
            for k in range(60):
                res[i][j] += M9_A[i, k] * M9_B[k, j]
    return res
run_bench("09. Matrix Multiplication (60x60)",
          py_matmul,
          lambda: M9_A @ M9_B,
          "Triple Nested Python Loop", "NumPy BLAS @")

# Experiment 10: Pairwise Distance: Tensor Difference vs Algebraic BLAS
N10 = 400
pts_10 = rng.normal(size=(N10, 8))
def dist_tensor():
    diff = pts_10[:, None, :] - pts_10[None, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))
def dist_blas():
    sq = np.sum(pts_10**2, axis=1, keepdims=True)
    return np.sqrt(np.maximum(sq + sq.T - 2*(pts_10 @ pts_10.T), 0.0))
run_bench("10. Pairwise Distance Computation",
          dist_tensor, dist_blas,
          "Broadcasting Difference Tensor (O(N^2 D))", "Algebraic Expansion BLAS (O(N^2))")

# Experiment 11: Linear System: np.linalg.inv vs np.linalg.solve
A11 = rng.normal(size=(100, 100))
A11 = A11.T @ A11 + np.eye(100) # guarantee symmetric positive definite
b11 = rng.normal(size=100)
run_bench("11. Solving Linear System Ax = b (100x100)",
          lambda: np.linalg.inv(A11) @ b11,
          lambda: np.linalg.solve(A11, b11),
          "Explicit Matrix Inverse np.linalg.inv", "LU Solver np.linalg.solve")

# Experiment 12: In-Place Modification vs New Object Rebinding
N12 = 2_000_000
arr12_a = np.ones(N12)
arr12_b = np.ones(N12)
def out_of_place():
    global arr12_a
    arr12_a = arr12_a + 5.0
def in_place():
    global arr12_b
    arr12_b += 5.0
run_bench("12. Out-of-Place vs In-Place Arithmetic",
          out_of_place, in_place,
          "Out-of-Place (a = a + 5.0)", "In-Place (a += 5.0)")

# Experiment 13: One-Hot Encoding: List Comp vs Fancy Identity Indexing
N13 = 50_000
classes_13 = rng.integers(0, 5, size=N13)
def py_onehot():
    return [[1 if c == i else 0 for i in range(5)] for c in classes_13]
run_bench("13. One-Hot Encoding (50k items, 5 classes)",
          py_onehot,
          lambda: np.eye(5, dtype=np.uint8)[classes_13],
          "Python Nested Comprehension", "NumPy np.eye()[labels]")

# Experiment 14: Cumulative Sum: Loop vs np.cumsum
N14 = 500_000
data_14 = rng.uniform(size=N14)
def py_cumsum():
    acc = [data_14[0]]
    for x in data_14[1:]:
        acc.append(acc[-1] + x)
    return acc
run_bench("14. Cumulative Summation (500k elements)",
          py_cumsum,
          lambda: np.cumsum(data_14),
          "Python Appending Loop", "NumPy np.cumsum")

# Experiment 15: Extreme Value Detection: Python min/max vs NumPy argmin/argmax
N15 = 1_000_000
data_15 = rng.uniform(size=N15)
py_list_15 = list(data_15)
run_bench("15. Extreme Value Search (1M elements)",
          lambda: (min(py_list_15), max(py_list_15)),
          lambda: (np.min(data_15), np.max(data_15)),
          "Python builtin min() & max()", "NumPy np.min() & np.max()")
print("=" * 70)
"""
    cells.append(('code', experiments_code))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 09 loaded successfully with {len(cells)} cells.")
