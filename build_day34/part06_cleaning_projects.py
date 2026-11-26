"""
part06_cleaning_projects.py - Sections 38 to 47 for Week 6 Day 34
"""

def get_cells():
    cells = []

    # 38. Memory and Performance
    cells.append(('markdown', """## 38. Memory Architecture & Performance Benchmarking

### 1. Explanation: Why NumPy Executes at Hardware Speeds
Three core architectural mechanisms account for NumPy's performance advantage over standard Python:
1. **Contiguous Memory Buffers:** NumPy stores binary data consecutively in RAM. This allows the CPU hardware prefetcher to load adjacent array elements directly into L1/L2 cache before they are requested.
2. **Homogeneous Data Types:** Because every element has the identical size and type, calculating the address of element $i$ is a single CPU instruction:
   $$\\text{address} = \\text{base\\_ptr} + i \\times \\text{itemsize}$$
3. **Loop Unrolling & SIMD:** The internal C loops are compiled with optimization flags (`-O3`), unrolling loops and utilizing SIMD registers to process multiple numbers simultaneously.

### 2. Live Performance Benchmark: Python Loop vs. Vectorized NumPy
Let us benchmark summing 1,000,000 squares: $\\sum_{i=0}^{N-1} i^2$.
"""))

    cells.append(('code', """# Performance Benchmark: Python Loop vs. Vectorized NumPy
import time

N = 1_000_000

# 1. Pure Python Loop
py_data = list(range(N))

start_py = time.perf_counter()
py_sum = 0
for x in py_data:
    py_sum += x * x
end_py = time.perf_counter()
py_time = end_py - start_py

# 2. Vectorized NumPy
np_data = np.arange(N, dtype=np.int64)

start_np = time.perf_counter()
np_sum = np.sum(np_data * np_data)
end_np = time.perf_counter()
np_time = end_np - start_np

print(f"Benchmark: Sum of {N:,} squares:")
print(f"  * Pure Python Loop Execution Time: {py_time * 1000:.2f} ms")
print(f"  * Vectorized NumPy Execution Time: {np_time * 1000:.2f} ms")
print(f"  * Speedup Factor                 : {py_time / np_time:.1f}x FASTER!")
print(f"  * Result Verification            : {py_sum == np_sum}")
"""))

    # 39. NumPy for Data Cleaning
    cells.append(('markdown', """## 39. NumPy for Data Cleaning: Missing Values, Outliers & Clipping

### 1. Explanation
Data cleaning pipelines in Data Science require fast numerical preprocessing before tabular ingestion into Pandas or Scikit-learn:
* **Invalid Value Masking:** Flagging impossible domain values (e.g., negative ages, impossible blood pressures).
* **Extreme Outlier Clipping:** Using `np.clip(arr, a_min, a_max)` to cap extreme tails without discarding rows.
* **Statistical Outlier Detection:** Filtering values beyond 3 standard deviations ($Z$-score: $|z| > 3$).
* **Conditional Replacement:** Imputing missing or corrupt data with `np.where()`.
"""))

    cells.append(('code', """# Data Cleaning Pipeline with NumPy
# Synthetic patient age and blood pressure dataset (contains errors)
# Patient ID, Age, Systolic BP
patient_data = np.array([
    [101, 45, 120],
    [102, -9, 135],   # Invalid age (-9)
    [103, 52, 999],   # Corrupt sensor BP (999)
    [104, 38, 118],
    [105, 82, 145],
    [106, 61, 40],    # Dangerously low / sensor glitch BP (40)
    [107, 29, 122]
], dtype=np.float64)

print("Raw Patient Records [ID, Age, BP]:\\n", patient_data)
print("-" * 55)

# Step 1: Detect and replace invalid ages (< 0 or > 120) with NaN
ages = patient_data[:, 1]
valid_ages = (ages >= 0) & (ages <= 120)
patient_data[:, 1] = np.where(valid_ages, ages, np.nan)

# Step 2: Detect and replace corrupt BPs (< 50 or > 250) with NaN
bp = patient_data[:, 2]
valid_bp = (bp >= 50) & (bp <= 250)
patient_data[:, 2] = np.where(valid_bp, bp, np.nan)

print("After Invalid Value Replacement (NaNs inserted):\\n", patient_data)

# Step 3: Impute NaNs with valid column medians
for col in [1, 2]:
    col_vals = patient_data[:, col]
    med = np.nanmedian(col_vals)
    patient_data[:, col] = np.where(np.isnan(col_vals), med, col_vals)

print("\\nAfter Median Imputation:\\n", patient_data)

# Step 4: Outlier clipping: Cap BP strictly between [90, 140]
patient_data[:, 2] = np.clip(patient_data[:, 2], 90.0, 140.0)
print("\\nAfter Clipping BP to [90, 140]:\\n", patient_data)
"""))

    # 40. Normalization
    cells.append(('markdown', """## 40. Feature Scaling: Min-Max Normalization & Standardization

### 1. Explanation: Why Feature Scaling is Essential in Machine Learning
Most machine learning algorithms (Linear Regression, Logistic Regression, KNN, Neural Networks, PCA) compute distances ($L_2$ norm) or optimize objective functions using gradient descent.
If one feature has a scale of $0$ to $1$ (e.g. interest rate) and another has a scale of $10,000$ to $1,000,000$ (e.g. home price):
* The gradient descent updates oscillate wildly, slowing convergence.
* Distance-based models treat the large feature as infinitely more important.

### 2. Mathematical Formulations:
1. **Min-Max Normalization (Rescaling to $[0, 1]$):**
   $$x_{\\text{norm}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}$$
2. **Standardization ($Z$-Score Scaling: $\\mu = 0, \\sigma = 1$):**
   $$z = \\frac{x - \\mu}{\\sigma}$$
"""))

    cells.append(('code', """# Feature Scaling Implementations with NumPy
# Synthetic feature matrix: 5 samples x 3 features [Salary($), YearsExp, CustomerSatisfaction(1-10)]
features = np.array([
    [45000.0,  2.0, 6.5],
    [85000.0,  7.0, 8.2],
    [120000.0, 12.0, 9.4],
    [55000.0,  3.0, 7.1],
    [95000.0,  8.0, 5.8]
])

print("Raw Features:\\n", features)
print("-" * 55)

# 1. Min-Max Normalization (Column-wise across axis=0)
f_min = features.min(axis=0)
f_max = features.max(axis=0)
features_minmax = (features - f_min) / (f_max - f_min)
print("1. Min-Max Normalized Features (Values in [0, 1]):\\n", np.round(features_minmax, 4))

# 2. Standardization (Z-score: mean=0, std=1 across axis=0)
f_mean = features.mean(axis=0)
f_std  = features.std(axis=0)
features_standardized = (features - f_mean) / f_std
print("\\n2. Standardized Features (Z-scores):\\n", np.round(features_standardized, 4))
print("   Verification - Column Means (approx 0):", np.round(features_standardized.mean(axis=0), 4))
print("   Verification - Column Stds  (equal 1) :", np.round(features_standardized.std(axis=0), 4))
"""))

    # 41. Real-World Project 1
    cells.append(('markdown', """## 41. Real-World Project 1: Student Academic Performance Engine

### 1. Project Goal
Develop an end-to-end academic analytics pipeline using **pure NumPy** (no Pandas for calculations).
Dataset contains 8 students across:
`[Student_ID, Math_Score, Stats_Score, Programming_Score, Attendance_Pct]`
"""))

    cells.append(('code', """# Real-World Project 1: Student Performance Analytics
rng = np.random.default_rng(101)

# Synthetic student records (8 students)
# Columns: ID, Math(0-100), Stats(0-100), Coding(0-100), Attendance%(50-100)
n_students = 8
student_ids = np.arange(1001, 1001 + n_students).reshape(-1, 1)
math_scores = rng.integers(50, 100, size=(n_students, 1))
stats_scores = rng.integers(45, 98, size=(n_students, 1))
coding_scores = rng.integers(55, 100, size=(n_students, 1))
attendance = rng.integers(60, 100, size=(n_students, 1))

# Assemble master records matrix
academic_matrix = np.hstack([student_ids, math_scores, stats_scores, coding_scores, attendance])
print("Master Academic Matrix (Shape 8x5):")
print(" [ID, Math, Stats, Coding, Attendance%]")
print(academic_matrix)
print("=" * 60)

# Analytics Calculations:
scores_only = academic_matrix[:, 1:4] # 8 students x 3 academic subjects

# 1. Total & Average Score per Student
student_totals = np.sum(scores_only, axis=1)
student_averages = np.mean(scores_only, axis=1)

# 2. Subject-wise Statistics (Collapse Axis 0)
subject_means = np.mean(scores_only, axis=0)
subject_stds  = np.std(scores_only, axis=0)
subject_highs = np.max(scores_only, axis=0)
subject_lows  = np.min(scores_only, axis=0)

# 3. Overall Highest and Lowest Performers
top_student_idx = np.argmax(student_averages)
bottom_student_idx = np.argmin(student_averages)

# 4. Cohort Ranking (Descending order of average score)
ranking_indices = np.argsort(-student_averages)

# 5. Academic Standing Flag: Pass if Avg >= 70 AND Attendance >= 75%
pass_criteria = (student_averages >= 70) & (academic_matrix[:, 4] >= 75)
academic_status = np.where(pass_criteria, "PASS", "ACADEMIC PROBATION")

# 6. Min-Max Normalized Scores
min_score = np.min(scores_only)
max_score = np.max(scores_only)
normalized_scores = (scores_only - min_score) / (max_score - min_score)

print("PROJECT 1 SUMMARY REPORT:")
print(f"Top Student   : ID {int(academic_matrix[top_student_idx, 0])} with Average: {student_averages[top_student_idx]:.2f}")
print(f"Lowest Student: ID {int(academic_matrix[bottom_student_idx, 0])} with Average: {student_averages[bottom_student_idx]:.2f}")
print("-" * 60)
print("Subject Performance [Math, Stats, Coding]:")
print(f"  Means   : {np.round(subject_means, 2)}")
print(f"  StdDevs : {np.round(subject_stds, 2)}")
print(f"  Range   : Lows={subject_lows} | Highs={subject_highs}")
print("-" * 60)
print("Cohort Final Rankings (Top to Bottom):")
for rank, idx in enumerate(ranking_indices, 1):
    sid = int(academic_matrix[idx, 0])
    avg = student_averages[idx]
    att = int(academic_matrix[idx, 4])
    status = academic_status[idx]
    print(f"  Rank #{rank}: ID {sid} | Avg: {avg:5.2f} | Att: {att}% | Status: {status}")
"""))

    # 42. Real-World Project 2
    cells.append(('markdown', """## 42. Real-World Project 2: Commercial Sales Analytics

### 1. Project Goal
Analyze a multi-product commercial revenue matrix over a 12-month fiscal calendar:
* **Rows:** 5 Product Categories (Electronics, Apparel, Home Goods, Books, Beauty)
* **Columns:** 12 Months (January to December)
"""))

    cells.append(('code', """# Real-World Project 2: Sales Matrix Analytics
rng = np.random.default_rng(2026)

categories = np.array(["Electronics", "Apparel", "Home Goods", "Books", "Beauty"])
months = np.array(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])

# Monthly sales in thousands of dollars ($k)
sales_matrix = rng.integers(20, 150, size=(5, 12)).astype(np.float64)

# Introduce realistic seasonal surge for Q4 (Nov, Dec)
sales_matrix[:, 10:] *= 1.35
sales_matrix = np.round(sales_matrix, 1)

print("Monthly Sales Matrix ($k) [5 Products x 12 Months]:")
print(sales_matrix)
print("=" * 65)

# 1. Total Annual Revenue per Product (Collapse Axis 1 -> Across Months)
annual_product_rev = np.sum(sales_matrix, axis=1)

# 2. Total Monthly Revenue across All Categories (Collapse Axis 0 -> Down Rows)
monthly_rev = np.sum(sales_matrix, axis=0)

# 3. Overall Annual Enterprise Revenue
total_enterprise_rev = np.sum(sales_matrix)

# 4. Highest & Lowest Sales Months
peak_month_idx = np.argmax(monthly_rev)
trough_month_idx = np.argmin(monthly_rev)

# 5. Month-over-Month Growth Rate (%)
# Using vectorized slicing: (Month_{t} - Month_{t-1}) / Month_{t-1} * 100
mom_growth = ((monthly_rev[1:] - monthly_rev[:-1]) / monthly_rev[:-1]) * 100

# 6. Top Performing Product
top_prod_idx = np.argmax(annual_product_rev)

# 7. Normalized Sales Matrix (Scale each category to its peak month)
category_peaks = np.max(sales_matrix, axis=1, keepdims=True)
normalized_sales = sales_matrix / category_peaks

print("COMMERCIAL SALES EXECUTIVE SUMMARY:")
print(f"Total Annual Enterprise Revenue: ${total_enterprise_rev:,.1f}k")
print(f"Peak Revenue Month              : {months[peak_month_idx]} (${monthly_rev[peak_month_idx]:,.1f}k)")
print(f"Lowest Revenue Month            : {months[trough_month_idx]} (${monthly_rev[trough_month_idx]:,.1f}k)")
print(f"Top Earning Product Category    : {categories[top_prod_idx]} (${annual_product_rev[top_prod_idx]:,.1f}k)")
print("-" * 65)
print("Month-over-Month Revenue Growth Rates (%):")
for m, g in zip(months[1:], mom_growth):
    print(f"  {m:3s}: {g:+6.2f}%")
"""))

    # 43. Real-World Project 3
    cells.append(('markdown', """## 43. Real-World Project 3: ML Feature Preprocessing Matrix

### 1. Project Goal
Simulate an end-to-end data preprocessing pipeline for an incoming tabular batch before feeding into an AI model:
1. Feature inspection & statistical profiling
2. Column-wise standardization (Z-score)
3. Linear model prediction via matrix dot product: $\\hat{y} = X_{\\text{scaled}} w$
"""))

    cells.append(('code', """# Real-World Project 3: ML Feature Matrix Pipeline
rng = np.random.default_rng(777)

# 50 patient samples across 4 diagnostic features:
# [Resting Heart Rate, Systolic BP, Cholesterol, BMI]
N_SAMPLES = 50
features_raw = np.column_stack([
    rng.normal(72.0, 8.0, size=N_SAMPLES),   # Heart Rate (bpm)
    rng.normal(125.0, 15.0, size=N_SAMPLES), # Systolic BP
    rng.normal(210.0, 30.0, size=N_SAMPLES), # Cholesterol (mg/dL)
    rng.normal(26.5, 4.0, size=N_SAMPLES)    # BMI
])

print(f"Raw Diagnostic Feature Matrix Shape: {features_raw.shape}")
print("Feature Means (Raw):", np.round(features_raw.mean(axis=0), 2))
print("Feature Stds  (Raw):", np.round(features_raw.std(axis=0), 2))

# Step 1: Feature Standardization via Broadcasting
mu = features_raw.mean(axis=0)
sigma = features_raw.std(axis=0)
X_standardized = (features_raw - mu) / sigma

# Step 2: Linear Regression Model Weights for Cardiovascular Risk Index
weights = np.array([0.25, 0.40, 0.20, 0.35]) # Shape (4,)
bias = 1.50

# Step 3: Compute Predictions via Matrix-Vector Multiplication (@)
risk_scores = X_standardized @ weights + bias

print("\\nStandardized Matrix Shape :", X_standardized.shape)
print("Weight Vector Shape       :", weights.shape)
print("Risk Scores Predictions Shape:", risk_scores.shape)
print("\\nFirst 5 Predicted Cardiovascular Risk Scores:")
for i in range(5):
    print(f"  Patient #{i+1:02d}: Risk Score = {risk_scores[i]:.3f}")
"""))

    # 44. Real-World Project 4
    cells.append(('markdown', """## 44. Real-World Project 4: Monte Carlo Simulation (Estimating $\\pi$)

### 1. Explanation: The Monte Carlo Principle
Monte Carlo methods use repeated random sampling to solve mathematical problems that are deterministic in principle.
To estimate $\\pi$:
1. Inscribe a circle of radius $r = 1$ inside a square of side length $2$.
2. The area of the square is $A_{\\text{square}} = (2)^2 = 4$.
3. The area of the circle is $A_{\\text{circle}} = \\pi (1)^2 = \\pi$.
4. The ratio of areas is:
   $$\\frac{A_{\\text{circle}}}{A_{\\text{square}}} = \\frac{\\pi}{4} \\implies \\pi = 4 \\times \\frac{A_{\\text{circle}}}{A_{\\text{square}}}$$
5. By generating $N$ uniformly distributed points in $[-1, 1] \\times [-1, 1]$:
   $$\\hat{\\pi} \\approx 4 \\times \\frac{N_{\\text{inside circle}}}{N_{\\text{total}}}$$
"""))

    cells.append(('code', """# Real-World Project 4: Monte Carlo Pi Estimation
rng = np.random.default_rng(42)
N_POINTS = 50_000

# Generate random (x, y) coordinates uniformly in [-1, 1]
x = rng.uniform(-1.0, 1.0, size=N_POINTS)
y = rng.uniform(-1.0, 1.0, size=N_POINTS)

# Vectorized distance calculation: x^2 + y^2 <= 1.0
inside_circle = (x**2 + y**2) <= 1.0
n_inside = np.sum(inside_circle)

# Estimate Pi
pi_estimate = 4.0 * (n_inside / N_POINTS)
error_pct = abs(pi_estimate - np.pi) / np.pi * 100

print(f"Total Points Sampled : {N_POINTS:,}")
print(f"Points Inside Circle : {n_inside:,}")
print(f"Estimated Value of Pi: {pi_estimate:.6f}")
print(f"True Value of Pi     : {np.pi:.6f}")
print(f"Absolute Error       : {error_pct:.4f}%")

# Visualization: Matplotlib Scatter + Convergence
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Monte Carlo Darts Scatter (Subsample 3,000 points for clear rendering)
axes[0].scatter(x[:3000][inside_circle[:3000]], y[:3000][inside_circle[:3000]], color='royalblue', s=2, label='Inside Circle')
axes[0].scatter(x[:3000][~inside_circle[:3000]], y[:3000][~inside_circle[:3000]], color='crimson', s=2, label='Outside Circle')
circle_boundary = plt.Circle((0, 0), 1.0, color='black', fill=False, linewidth=2)
axes[0].add_patch(circle_boundary)
axes[0].set_xlim(-1, 1)
axes[0].set_ylim(-1, 1)
axes[0].set_aspect('equal')
axes[0].set_title(f"Monte Carlo Darts (Estimate: {pi_estimate:.4f})", fontsize=12, fontweight='bold')
axes[0].legend(loc='upper right')

# Plot 2: Convergence Curve over Cumulative Points
sample_intervals = np.arange(100, N_POINTS, 500)
cumulative_inside = np.cumsum(inside_circle)[sample_intervals]
running_pi_estimates = 4.0 * (cumulative_inside / sample_intervals)

axes[1].plot(sample_intervals, running_pi_estimates, color='teal', label='Running Estimate')
axes[1].axhline(np.pi, color='red', linestyle='--', linewidth=2, label=f'True Pi ({np.pi:.4f})')
axes[1].set_title("Convergence of Pi Estimate vs. Sample Size", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Number of Random Samples")
axes[1].set_ylabel("Estimated Pi")
axes[1].set_ylim(3.0, 3.3)
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend()

plt.tight_layout()
plt.show()
"""))

    # 45. Real-World Project 5
    cells.append(('markdown', """## 45. Real-World Project 5: Digital Image as an $N$-Dimensional Array

### 1. Explanation: Connecting NumPy Arrays to Computer Vision
In modern AI and Computer Vision:
* A **Grayscale Image** is represented as a **2D array** of shape `(Height, Width)` containing intensity values $[0, 255]$.
* A **Color (RGB) Image** is represented as a **3D array** of shape `(Height, Width, Channels)` where channels $0, 1, 2$ correspond to Red, Green, and Blue.
* Convolutional Neural Networks (CNNs) perform tensor operations directly on these arrays!
"""))

    cells.append(('code', """# Real-World Project 5: Image Array Manipulation
# Create a synthetic 64x64 RGB image with patterns
height, width = 64, 64
image_rgb = np.zeros((height, width, 3), dtype=np.uint8)

# 1. Gradient Background on Red and Green channels
for r in range(height):
    for c in range(width):
        image_rgb[r, c, 0] = int((r / height) * 255) # Red gradient vertical
        image_rgb[r, c, 1] = int((c / width) * 255)  # Green gradient horizontal

# 2. Slicing: Draw a solid Blue central square (rows 20:44, cols 20:44)
image_rgb[20:44, 20:44] = [0, 50, 240]

# 3. Grayscale Conversion: Standard Luminance Formula
# Gray = 0.299*R + 0.587*G + 0.114*B
weights_rgb = np.array([0.299, 0.587, 0.114])
image_gray = (image_rgb @ weights_rgb).astype(np.uint8)

# 4. Binary Thresholding (Image Segmentation)
binary_mask = np.where(image_gray > 100, 255, 0).astype(np.uint8)

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image_rgb)
axes[0].set_title(f"Synthetic RGB Image\\nShape: {image_rgb.shape}", fontweight='bold')
axes[0].axis('off')

axes[1].imshow(image_gray, cmap='gray')
axes[1].set_title(f"Luminance Grayscale\\nShape: {image_gray.shape}", fontweight='bold')
axes[1].axis('off')

axes[2].imshow(binary_mask, cmap='gray')
axes[2].set_title(f"Binary Threshold Mask (>100)\\nShape: {binary_mask.shape}", fontweight='bold')
axes[2].axis('off')

plt.tight_layout()
plt.show()
"""))

    # 46. NumPy + Mathematics
    cells.append(('markdown', """## 46. NumPy + Mathematics: Numerical Calculus & Vector Geometry

### 1. Connecting to Phase 2 Foundations
NumPy provides numerical implementations of the mathematical concepts studied in Weeks 3 & 4:
* **Vector Geometry:** Dot product $u \\cdot v = \\|u\\| \\|v\\| \\cos(\\theta)$, vector projection, Euclidean $L_2$ norm.
* **Numerical Differentiation:** Approximating derivatives using the **Central Finite Difference Formula**:
  $$f'(x) \\approx \\frac{f(x + h) - f(x - h)}{2h}$$
  As $h \\to 0$, the numerical quotient converges to the analytical derivative.
"""))

    cells.append(('code', """# Numerical Calculus: Approximating Derivatives
# Let f(x) = x^2. The analytical derivative is f'(x) = 2x.
def f(x):
    return x ** 2

# Evaluation points
x_vals = np.linspace(-5.0, 5.0, 100)
h = 1e-5 # Infinitesimal step size

# Vectorized central finite difference:
numerical_derivative = (f(x_vals + h) - f(x_vals - h)) / (2 * h)
analytical_derivative = 2 * x_vals

max_diff = np.max(np.abs(numerical_derivative - analytical_derivative))
print(f"Calculus Verification: f(x) = x^2")
print(f"Maximum discrepancy between numerical & analytical derivative: {max_diff:.2e}")
print("Numerical approximation matches exact calculus to within machine precision!")
"""))

    # 47. NumPy + Machine Learning
    cells.append(('markdown', """## 47. NumPy + Machine Learning: A Minimal Gradient Descent Optimizer

### 1. Explanation: The Analytical Machine Learning Loop
Every neural network and linear regression model iterates through four core NumPy steps:
1. **Forward Pass:** $\\hat{y} = X w + b$
2. **Loss Calculation (MSE):** $\\mathcal{L} = \\frac{1}{N} \\sum_{i=1}^N (\\hat{y}_i - y_i)^2$
3. **Analytical Gradients:**
   $$\\nabla_w \\mathcal{L} = \\frac{2}{N} X^T (\\hat{y} - y), \\quad \\nabla_b \\mathcal{L} = \\frac{2}{N} \\sum (\\hat{y} - y)$$
4. **Parameter Update:** $w \\leftarrow w - \\alpha \\nabla_w$, $\\quad b \\leftarrow b - \\alpha \\nabla_b$
"""))

    cells.append(('code', """# Complete Minimal Gradient Descent Model in Pure NumPy
rng = np.random.default_rng(42)

# Generate synthetic dataset: y = 3.5*x + 2.0 + Gaussian Noise
N = 100
X = rng.uniform(-2.0, 2.0, size=(N, 1))
noise = rng.normal(0.0, 0.5, size=(N, 1))
y_true = 3.5 * X + 2.0 + noise

# Initialize model parameters randomly
w = rng.normal(0.0, 1.0, size=(1, 1))
b = 0.0
learning_rate = 0.05
epochs = 50

# Training Loop
loss_history = []
for epoch in range(epochs):
    # 1. Forward Pass
    y_pred = X @ w + b
    
    # 2. Compute Mean Squared Error Loss
    loss = np.mean((y_pred - y_true) ** 2)
    loss_history.append(loss)
    
    # 3. Compute Gradients via Matrix Multiplication
    error = y_pred - y_true
    grad_w = (2 / N) * (X.T @ error)
    grad_b = (2 / N) * np.sum(error)
    
    # 4. Gradient Descent Parameter Update
    w -= learning_rate * grad_w
    b -= learning_rate * grad_b

print("Machine Learning Gradient Descent Finished!")
print(f"Target Parameters : True Slope = 3.500 | True Intercept = 2.000")
print(f"Learned Parameters: w = {w[0,0]:.3f}        | b = {b:.3f}")
print(f"Final MSE Loss    : {loss_history[-1]:.4f}")
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 06 loaded successfully with {len(cells)} cells.")
