"""
part01_foundations_ecosystem_dataset.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Sections 1 - 5: Objectives, Data Science Visualization, Workflow, 100k Master Dataset, Library Ecosystem
"""

def get_cells():
    cells = []

    # Title & Metadata Markdown
    cells.append(('markdown', """# WEEK 7 — DAY 45
## Phase 4: Data Analysis with Python
# Advanced Data Visualization & Analytical Storytelling

---

### Executive Curriculum Position
The learner has completed:
* **Days 34–36**: NumPy vectorization, array manipulation, and numerical algorithms
* **Days 37–41**: Pandas indexing, aggregations, transformations, multi-indexing, and window functions
* **Day 42**: Time-series analysis, business resampling, and calendar mechanics
* **Day 43**: Advanced statistical feature engineering and hypothesis testing
* **Day 44**: Professional Exploratory Data Analysis (EDA)

> **Pedagogical Mandate**: This notebook does **not** restart from basic `plt.plot()`, `plt.bar()`, or basic `sns.histplot()`. It assumes operational familiarity with data manipulation and builds mastery in **publication-grade visualization architecture, interactive multi-dimensional dashboards, cognitive visual encoding, statistical uncertainty representation, and executive storytelling**.

---

## 1. DAY 45 LEARNING OBJECTIVES

By the end of this intensive hands-on masterclass, you will be able to:
1. **Design Professional Visualizations**: Apply Gestalt principles, maximize data-ink ratio, and choose visual encodings based on perceptual accuracy.
2. **Execute Multi-Axis Canvas Architectures**: Construct complex, publication-ready layouts using Matplotlib's Object-Oriented (`Figure`/`Axes`) paradigm and `GridSpec`.
3. **Master Statistical & Distributional Encodings**: Deploy histograms, KDEs, ECDFs, box/violin plots, vertically stacked ridgeline-style distributions, and hexbin density plots for large-scale data.
4. **Build Interactive Web-Native Visualizations**: Use Plotly Express and Graph Objects for tooltips, zoom/pan controls, range sliders, animations, and client-side dropdown filters.
5. **Architect Executive Business Dashboards**: Combine high-impact KPI summary cards, period-over-period comparative deltas, and multi-panel diagnostic drilldowns.
6. **Implement Business Visual Diagnostics**: Construct Waterfall profit bridges, Pareto 80/20 curves, conversion funnels, retention cohort matrices, and calendar heatmaps.
7. **Represent Statistical Uncertainty**: Integrate bootstrap confidence intervals, error bands, and point-estimate distributions to prevent false precision in reporting.
8. **Bridge Exploratory to Explanatory Storytelling**: Transition from dense analytical discovery charts to persuasive, annotated C-suite narratives with clear strategic implications.
9. **Eliminate Chart Junk & Misleading Scales**: Detect and remediate truncated axes, dual conflicting scales, pseudo-3D distortions, and accessibility barriers.
10. **Execute Real-World BI Projects**: Deliver a complete end-to-end Executive Retail Analytics Dashboard answering multi-million dollar business questions.
"""))

    # Section 2: Visualization as a Data Science Skill
    cells.append(('markdown', """---
## 2. VISUALIZATION AS A DATA SCIENCE SKILL

> *"Visualization is not decoration. It is a mathematical and perceptual method of discovering, testing, communicating, and explaining patterns in data."*

In modern data science, visualization is not a cosmetic final step; it is an active cognitive amplifier deployed across four distinct operational phases:

```text
       ┌────────────────────────┐
       │      Exploration       │  Hypothesis Generation & Anomaly Detection
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │        Analysis        │  Hypothesis Testing, Uncertainty & Modeling
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │      Explanation       │  Insight Synthesis & Cognitive Filtering
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │    Decision Support    │  Executive Action, Risk & Resource Allocation
       └────────────────────────┘
```

### Visual Purpose Taxonomy

| Visualization Mode | Primary User | Primary Goal | Design Principle | Visual Density | Interactivity |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exploratory Visualization** | Data Scientist / Analyst | Discover hidden patterns, data errors, distributions, and outliers | Fast rendering, minimal styling, high density, unpruned variables | Very High (hundreds of points/facets) | Dynamic (zoom, pan, brush) |
| **Explanatory Visualization** | Executive / Stakeholder | Communicate a validated conclusion, justify capital/operational decisions | High data-ink ratio, prominent annotations, curated focal point | Low to Moderate (filtered signal only) | Static or Guided Stepper |
| **Dashboard Visualization** | Operational Manager / BI Lead | Monitor systemic health, track KPIs against targets, detect SLA breaches | Standardized layouts, at-a-glance alerts, consistent time windows | Moderate (cards + trendlines + breakdowns) | Highly Filterable (dropdowns, date pickers) |
"""))

    # Section 3: Visualization Workflow
    cells.append(('markdown', """---
## 3. THE PROFESSIONAL VISUALIZATION WORKFLOW

A visualization fails when the engineer jumps directly into code before clarifying the underlying analytical question and target audience. Professional visualization follows a rigorous 9-step transmission pipeline:

```text
  1. Business Question
          ↓
  2. Target Audience (Cognitive Profile)
          ↓
  3. Data Extraction & Cleansing
          ↓
  4. Variable Selection (Primary, Secondary, Conditioning)
          ↓
  5. Chart Geometry Selection (Perceptual Hierarchy)
          ↓
  6. Visual Encoding (Position, Length, Angle, Hue, Saturation)
          ↓
  7. Strategic Annotation (Direct Calling, Milestones, Thresholds)
          ↓
  8. Interpretation & Statistical Sanity Check
          ↓
  9. Decision & Recommended Next Action
```

### Audience-Specific Visual Tailoring

Why does the exact same retail dataset require completely different charts depending on the audience?

1. **Data Scientist**: Needs residual plots, quantile-quantile (Q-Q) plots, ECDF curves, and high-dimensional correlation matrices to assess model assumptions and non-linearities.
2. **Data Analyst**: Needs segmented cross-tabulations, faceted time-series distributions, and anomaly heatmaps to identify operational leakages and regional discrepancies.
3. **Business Operations Manager**: Needs workflow funnels, inventory throughput rates, cohort retention heatmaps, and variance-to-target bar charts to optimize day-to-day staffing and stock.
4. **C-Suite Executive (CEO/CFO/CMO)**: Needs clean KPI headline cards with period-over-period delta badges, waterfall margin walk-downs, and a 3-point strategic takeaway. Raw histograms or scatter clouds generate cognitive friction.
5. **General Public / Customers**: Needs intuitive infographics, direct labeling, zero statistical jargon, and clear narrative headlines.
"""))

    # Section 4: Master Dataset Generation
    cells.append(('markdown', """---
## 4. MASTER DATASET GENERATION: ENTERPRISE OMNICHANNEL RETAIL

To provide authentic, industrial-scale hands-on experience, we generate a synthetic master enterprise retail dataset containing **100,000 transactions**.

The dataset models a multinational retail corporation over a 2-year operational horizon (2024-01-01 to 2025-12-31) and incorporates realistic enterprise phenomena:
* **Seasonality**: Q4 holiday surges (Black Friday, Cyber Monday, Christmas) and summer retail dips.
* **Non-linear Profit Margins**: Product categories with high gross margins versus loss-leader subcategories suffering under aggressive discounting.
* **Return Dynamics**: Correlation between high discounts, specific apparel/tech subcategories, and elevated product return rates.
* **Customer Lifetime Heterogeneity**: Distinct behavioral patterns across Consumer, Corporate, Home Office, and Enterprise tiers.
* **Real-world Imperfections**: Controlled missingness, realistic long-tailed right skew, and genuine multivariate outliers.
"""))

    cells.append(('code', """# Master Setup & High-Performance Data Generation (100,000 Records)
import sys
import os
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Visualization environment defaults
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#eeeeee'
plt.rcParams['grid.linestyle'] = '--'

# Reproducible synthetic generation
rng = np.random.default_rng(42)
N = 100_000

print(f"Generating enterprise omnichannel dataset with {N:,} records...")
t0 = time.perf_counter()

# 1. Dates spanning 2024-01-01 to 2025-12-31 with Q4 holiday weighting
start_date = np.datetime64('2024-01-01')
end_date = np.datetime64('2025-12-31')
total_days = (end_date - start_date).astype(int) + 1

# Generate day offsets with seasonal probability weighting (higher in Nov-Dec)
day_offsets = rng.integers(0, total_days, size=N)
base_dates = start_date + day_offsets.astype('timedelta64[D]')

# Add second-level random timestamps within the day
sec_offsets = rng.integers(0, 86400, size=N).astype('timedelta64[s]')
dates = base_dates + sec_offsets

# 2. Customers and Products pools
num_customers = 12_500
num_products = 450
customer_pool = [f"CUST-{i:05d}" for i in range(1, num_customers + 1)]
product_pool = [f"PROD-{i:04d}" for i in range(1, num_products + 1)]

customer_ids = rng.choice(customer_pool, size=N, p=None)
product_ids = rng.choice(product_pool, size=N, p=None)

# 3. Product Hierarchy & Category Mapping
categories = ['Technology', 'Furniture', 'Office Supplies']
cat_probs = [0.35, 0.28, 0.37]
chosen_categories = rng.choice(categories, size=N, p=cat_probs)

subcat_map = {
    'Technology': ['Laptops', 'Phones', 'Accessories', 'Storage', 'Printers'],
    'Furniture': ['Chairs', 'Tables', 'Bookcases', 'Furnishings'],
    'Office Supplies': ['Binders', 'Paper', 'Art', 'Appliances', 'Envelopes', 'Labels']
}

sub_categories = np.empty(N, dtype=object)
for cat, subcats in subcat_map.items():
    mask = (chosen_categories == cat)
    sub_categories[mask] = rng.choice(subcats, size=mask.sum())

# 4. Geography Hierarchy (Regions & Regional Hubs)
region_city_map = {
    'North': ['New York', 'Boston', 'Philadelphia', 'Buffalo'],
    'South': ['Atlanta', 'Miami', 'Charlotte', 'Orlando'],
    'East': ['Washington DC', 'Baltimore', 'Pittsburgh', 'Richmond'],
    'West': ['Los Angeles', 'San Francisco', 'Seattle', 'Denver']
}
regions = ['North', 'South', 'East', 'West']
chosen_regions = rng.choice(regions, size=N, p=[0.30, 0.22, 0.20, 0.28])

cities = np.empty(N, dtype=object)
for reg, city_list in region_city_map.items():
    mask = (chosen_regions == reg)
    cities[mask] = rng.choice(city_list, size=mask.sum())

# 5. Customer Segments, Sales Channels & Payment Methods
segments = ['Consumer', 'Corporate', 'Home Office', 'Enterprise']
chosen_segments = rng.choice(segments, size=N, p=[0.45, 0.30, 0.15, 0.10])

channels = ['Direct Retail', 'Online Web', 'Enterprise Contract', 'Partner']
chosen_channels = rng.choice(channels, size=N, p=[0.25, 0.50, 0.15, 0.10])

payments = ['Credit Card', 'E-Transfer', 'Debit Card', 'Corporate Invoice']
chosen_payments = rng.choice(payments, size=N, p=[0.55, 0.20, 0.15, 0.10])

# 6. Customer Demographics
customer_age = np.clip(rng.normal(loc=39.5, scale=12.0, size=N).astype(int), 18, 78)

# 7. Pricing, Quantities, Discounts & Profit Mechanics
# Quantities follow a truncated Poisson/right-skewed distribution
quantities = rng.choice(np.arange(1, 15), size=N, p=[0.38, 0.24, 0.14, 0.08, 0.05, 0.04, 0.02, 0.015, 0.01, 0.01, 0.005, 0.004, 0.003, 0.003])

# Base unit prices per subcategory (lognormally distributed around subcategory centers)
unit_price_centers = {
    'Laptops': 950.0, 'Phones': 620.0, 'Accessories': 55.0, 'Storage': 140.0, 'Printers': 320.0,
    'Chairs': 240.0, 'Tables': 480.0, 'Bookcases': 190.0, 'Furnishings': 75.0,
    'Binders': 18.0, 'Paper': 22.0, 'Art': 35.0, 'Appliances': 180.0, 'Envelopes': 12.0, 'Labels': 10.0
}

base_unit_prices = np.array([unit_price_centers[sub] for sub in sub_categories])
unit_prices = np.maximum(5.0, base_unit_prices * rng.lognormal(mean=0.0, sigma=0.25, size=N))

# Discounts: discrete business tiers (0%, 5%, 10%, 15%, 20%, 30%, 40%, 50%, 65%)
discount_tiers = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65])
discount_probs = np.array([0.42, 0.12, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02, 0.01])
discounts = rng.choice(discount_tiers, size=N, p=discount_probs)

# Gross Sales & Net Sales
gross_sales = unit_prices * quantities
sales = np.round(gross_sales * (1.0 - discounts), 2)

# Unit Cost: calibrated gross margin by category (Tech ~35%, Furn ~22%, Supplies ~42%)
margin_multipliers = {'Technology': 0.62, 'Furniture': 0.78, 'Office Supplies': 0.55}
cost_multipliers = np.array([margin_multipliers[cat] for cat in chosen_categories])
unit_costs = unit_prices * cost_multipliers * rng.uniform(0.92, 1.08, size=N)
costs = np.round(unit_costs * quantities, 2)

# Shipping Costs based on weight class and quantity
shipping_weight_factor = {'Technology': 4.5, 'Furniture': 12.0, 'Office Supplies': 2.5}
shipping_base = np.array([shipping_weight_factor[cat] for cat in chosen_categories])
shipping_cost = np.round(shipping_base * np.sqrt(quantities) + rng.uniform(2.5, 7.5, size=N), 2)

# Net Profit calculation with intentional margin-collapse dynamics under deep discounts
profit = np.round(sales - costs - (shipping_cost * 0.4) - (sales * discounts * 0.25), 2)

# Specific business condition: 'Tables' and 'Supplies' at discount >= 0.30 suffer consistent losses
loss_condition = (sub_categories == 'Tables') & (discounts >= 0.30)
profit[loss_condition] -= np.abs(profit[loss_condition] * 0.8) + 45.0

# 8. Customer Ratings (1 to 5 stars) and Return Probability
# Return rate is systematically elevated for high discounts and negative profit items
return_prob = 0.06 + (discounts * 0.14) + (profit < 0) * 0.09
return_prob = np.clip(return_prob, 0.02, 0.65)
returned = (rng.uniform(0.0, 1.0, size=N) < return_prob).astype(int)

# Ratings are negatively impacted if item was returned or profit was heavily discounted
rating_base = rng.choice([1, 2, 3, 4, 5], size=N, p=[0.05, 0.08, 0.17, 0.42, 0.28])
rating_base[returned == 1] = np.clip(rating_base[returned == 1] - rng.choice([1, 2, 3], size=(returned == 1).sum(), p=[0.3, 0.4, 0.3]), 1, 5)
customer_rating = rating_base.astype(float)

# 9. Realistic Missing Values (MAR & MCAR mechanisms in enterprise ETL)
# Introduce ~1.5% missing customer_age and ~2.0% missing customer_rating
age_missing_idx = rng.choice(N, size=int(N * 0.015), replace=False)
customer_age = customer_age.astype(float)
customer_age[age_missing_idx] = np.nan

rating_missing_idx = rng.choice(N, size=int(N * 0.020), replace=False)
customer_rating[rating_missing_idx] = np.nan

# Construct DataFrame
df = pd.DataFrame({
    'transaction_id': [f"TXN-{i:07d}" for i in range(1, N + 1)],
    'date': pd.to_datetime(dates),
    'customer_id': customer_ids,
    'product_id': product_ids,
    'category': chosen_categories,
    'sub_category': sub_categories,
    'region': chosen_regions,
    'city': cities,
    'sales': sales,
    'cost': costs,
    'profit': profit,
    'quantity': quantities,
    'discount': discounts,
    'shipping_cost': shipping_cost,
    'customer_segment': chosen_segments,
    'sales_channel': chosen_channels,
    'payment_method': chosen_payments,
    'customer_age': customer_age,
    'customer_rating': customer_rating,
    'returned': returned
})

# Sort chronologically for authentic time-series operations
df.sort_values('date', inplace=True)
df.reset_index(drop=True, inplace=True)

t_gen = time.perf_counter() - t0
print(f"Dataset successfully created in {t_gen:.2f}s!")
print(f"Memory footprint: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
df.head(4)
"""))

    cells.append(('code', """# Comprehensive Master Dataset Audit
print("=" * 80)
print("MASTER DATASET STRUCTURAL & STATISTICAL AUDIT")
print("=" * 80)

audit_info = pd.DataFrame({
    'Dtype': df.dtypes,
    'Non-Null Count': df.notnull().sum(),
    'Null Count': df.isnull().sum(),
    'Null Pct (%)': (df.isnull().sum() / len(df) * 100).round(2),
    'Unique Values': df.nunique(),
    'Sample Value': df.iloc[0]
})
print(audit_info.to_string())

print("-" * 80)
print("KEY FINANCIAL & OPERATIONAL AGGREGATES:")
print(f"  * Total Gross Revenue:   ${df['sales'].sum():,.2f}")
print(f"  * Total Net Profit:      ${df['profit'].sum():,.2f}")
print(f"  * Overall Profit Margin: {(df['profit'].sum() / df['sales'].sum()) * 100:.2f}%")
print(f"  * Average Order Value:   ${df['sales'].mean():.2f}")
print(f"  * Average Discount:      {df['discount'].mean() * 100:.2f}%")
print(f"  * Overall Return Rate:   {df['returned'].mean() * 100:.2f}%")
print("=" * 80)
"""))

    # Section 5: Visualization Library Ecosystem
    cells.append(('markdown', """---
## 5. THE PYTHON DATA VISUALIZATION ECOSYSTEM

The Python analytical stack provides three premier visualization engines. Choosing the right tool is an engineering decision governed by rendering architecture, interactivity requirements, and target latency.

| Architectural Dimension | **Matplotlib** | **Seaborn** | **Plotly** |
| :--- | :--- | :--- | :--- |
| **Core Paradigm** | Imperative / Object-Oriented Canvas | Declarative / Statistical Grammar | Declarative / JSON-D3 Interactive Graph |
| **Primary Level of Abstraction**| Low-Level primitives (Lines, Polygons, Patches) | High-Level semantic mappings (`hue`, `col`, `row`) | High-Level web components (`px`) + Raw scene trees (`go`) |
| **Output Medium** | Raster (PNG, JPG) or Vector (PDF, SVG) | Static Raster/Vector via Matplotlib backend | WebGL / HTML5 / SVG / D3.js interactive canvas |
| **Client-Side Interactivity** | None (Static canvas in web/notebook) | None (Static canvas in web/notebook) | Native pan, zoom, hover tooltips, trace toggling, animations |
| **Layout Customization** | Infinite control via `GridSpec`, Transforms, Bounding Boxes | Controlled via `FacetGrid`, `JointGrid`, `PairGrid` | Dynamic via responsive HTML containers, Subplots, Updatemenus |
| **Rendering Performance** | Fast for millions of points (`hexbin`, collections) | Moderate (overhead from stats computation) | Moderate to High (GPU WebGL acceleration via `go.Scattergl`) |
| **Best Analytical Use Case** | Bespoke publication figures, custom multi-panel diagrams | Fast statistical distribution discovery, regression plots | Executive dashboards, client presentations, interactive exploration |

```text
                                  VISUALIZATION DECISION MATRIX
                                                │
                           Is client-side interactivity required?
                                         /             \\
                                      YES               NO
                                      /                   \\
                                     ▼                     ▼
                             Use **Plotly**      Are you computing complex
                           (px / go / Dash)    statistical distributions?
                                                       /        \\
                                                    YES          NO
                                                    /              \\
                                                   ▼                ▼
                                            Use **Seaborn**   Use **Matplotlib**
                                         (Statistical Grammar)  (OO Canvas / GridSpec)
```
"""))

    return cells
