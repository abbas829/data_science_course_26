"""
part09_checklists_models_cheatsheet.py - Week 7 Day 45
Phase 4: Data Analysis with Python - Advanced Data Visualization & Analytical Storytelling
Sections 72 - 77: Professional Checklist, Decision Tree, Day 45 API Cheat Sheet,
                 10 Expert Mental Models, Mastery Checklist, Day 46 Preview
"""

def get_cells():
    cells = []

    # Section 72: Professional Checklist
    cells.append(('markdown', """---
# 72. PROFESSIONAL VISUALIZATION AUDIT CHECKLIST

Before deploying any visualization into an executive presentation, production report, or client dashboard, audit it against this **18-point verification framework**:

```text
[ ]  1. Business Question Defined: Does the chart answer an explicit commercial or analytical question?
[ ]  2. Target Audience Identified: Is the complexity tailored to the audience (Data Scientist vs. C-Suite)?
[ ]  3. Variable Encoding Accuracy: Are continuous variables mapped to position/length rather than area/color?
[ ]  4. Chart Geometry Validated: Is the chart type optimal for the underlying relationship (no 10-slice pies)?
[ ]  5. Honest Baselines: Are bar charts strictly anchored at zero to respect proportional area?
[ ]  6. Contextual Scale Limits: Are line chart Y-axes calibrated to reveal meaningful variance without distortion?
[ ]  7. Clear Units of Measure: Are dollar amounts, percentages, and volume units explicitly stated?
[ ]  8. Categorical Sorting Discipline: Are categorical bars sorted by magnitude rather than arbitrary order?
[ ]  9. Human-Centric Formatting: Are numeric values rounded ($1.2M, not 1248923.384)?
[ ] 10. Color Semantics Aligned: Are palettes used purposefully (sequential, diverging, categorical)?
[ ] 11. Colorblind Accessibility: Has the chart been checked for CVD accessibility (no pure red/green reliance)?
[ ] 12. Strategic Annotations: Are peak callouts, milestones, and inflection points highlighted with arrows?
[ ] 13. Statistical Uncertainty Displayed: Are confidence intervals or error bands shown where appropriate?
[ ] 14. Data-Ink Maximized: Have redundant borders, heavy gridlines, and decorative elements been eliminated?
[ ] 15. Zero Chart Junk: Are pseudo-3D effects, drop shadows, and noisy textures completely absent?
[ ] 16. Action-Oriented Title: Does the headline communicate the primary insight rather than just naming variables?
[ ] 17. Legend Directness: Has split-attention been minimized via direct terminal labeling where feasible?
[ ] 18. Audit Trail Documented: Are data sources, sample sizes, and temporal horizons documented in footnotes?
```
"""))

    # Section 73: Visualization Decision Tree
    cells.append(('markdown', """---
# 73. THE VISUALIZATION DECISION TREE

```text
                      WHAT RELATIONSHIP ARE YOU TRYING TO COMMUNICATE?
                                             │
      ┌──────────────────┬───────────────────┼───────────────────┬──────────────────┐
      ▼                  ▼                   ▼                   ▼                  ▼
 DISTRIBUTION       COMPARISON          RELATIONSHIP           TREND           COMPOSITION
      │                  │                   │                   │                  │
 Continuous         Categorical         Two Continuous      Continuous         Part-to-Whole
 Variable           Variables           Variables           Over Time          Shares
      │                  │                   │                   │                  │
 ├─ Single:         ├─ 1-15 Categories: ├─ Small Data:      ├─ Single Line:    ├─ 2-3 Parts:
 │  Histogram/KDE/  │  Sorted Bar Chart │  Scatter Plot     │  `ax.plot()`     │  100% Stacked Bar
 │  ECDF            │                   │  with Regression  │                  │  or Donut
 │                  ├─ 15+ Categories:  │                   ├─ 2-4 Series:     │
 ├─ Heavy Tails:    │  Horizontal Bar   ├─ Large Data:      │  Synchronized    ├─ Hierarchical:
 │  Boxenplot/Log   │  or Lollipop      │  `plt.hexbin` or  │  Subplots        │  Treemap or
 │                  │                   │  2D KDE Contours  │                  │  Sunburst
 └─ Multi-Group:    ├─ Multi-Factor:    │                   └─ 5+ Series:      │
    Stacked Ridge   │  Grouped Bar or   └─ 3-4 Variables:      Small Multiples └─ Flow Breakdown:
    or Split Violin │  Pointplot           Bubble Chart        Grid (Faceting)    Sankey Diagram
```
"""))

    # Section 74: Day 45 Comprehensive Cheat Sheet
    cells.append(('markdown', """---
# 74. DAY 45 COMPREHENSIVE VISUALIZATION API CHEAT SHEET

---

### Matplotlib Object-Oriented Reference

| Function / Method | Purpose | Key Parameters | Professional Use Case | Common Mistake |
| :--- | :--- | :--- | :--- | :--- |
| `plt.subplots(nrows, ncols)` | Instantiates canvas `Figure` and `Axes` grid | `figsize=(w,h)`, `dpi=100`, `sharex=True` | Production base container for multi-panel views | Relying on `plt.*` state machine instead of `ax` |
| `gridspec.GridSpec(r, c)` | Non-uniform grid layout solver | `width_ratios=[...]`, `height_ratios=[...]` | Dashboard layouts with hero panels | Forgetting `tight_layout()` or explicit `wspace` |
| `ax.plot(x, y)` | Renders connected line series | `color`, `lw`, `ls`, `marker`, `label`, `zorder` | Continuous time-series and trend trajectories | Using lines for unordered nominal categories |
| `ax.bar(x, h)` / `ax.barh(y, w)`| Renders vertical / horizontal bars | `color`, `width`, `height`, `edgecolor`, `bottom` | Categorical comparisons and discrete frequencies | Truncating the Y-axis baseline above zero |
| `ax.scatter(x, y)` | Renders discrete coordinate markers | `s` (size), `c` (color), `alpha`, `edgecolors` | Bivariate correlation and outlier inspection | Point saturation on large datasets ($N > 10k$) |
| `ax.hexbin(x, y)` | Computes 2D hexagonal density histogram| `gridsize=35`, `cmap='viridis'`, `bins='log'` | Dense 2D joint distributions ($N > 50k$) | Forgetting `mincnt=1`, causing empty background bins |
| `ax.annotate(text, xy, xytext)`| Contextual callout text with arrow | `arrowprops=dict(...)`, `bbox=dict(...)` | Highlighting inflection points and milestones | Over-annotating every point into clutter |
| `ax.fill_between(x, y1, y2)` | Shaded polygon between bounds | `where=...`, `color=...`, `alpha=0.2` | Confidence intervals and target breach zones | Missing `alpha`, creating opaque occluding fills |
| `ax.yaxis.set_major_formatter()`| Formats axis tick labels | `ticker.FuncFormatter(lambda x, p: ...)` | Currency (`$1.2M`) and percentage formatting | Leaving raw machine floats on presentation charts |

---

### Seaborn Statistical Reference

| Function | Purpose | Key Parameters | Professional Use Case | Common Mistake |
| :--- | :--- | :--- | :--- | :--- |
| `sns.histplot(data, x)` | Binned univariate frequency counts | `bins`, `kde=True`, `stat='density'`, `hue` | Distribution shape and outlier inspection | Bin width too wide or too narrow |
| `sns.kdeplot(data, x)` | Continuous kernel density estimation | `bw_adjust`, `fill=True`, `common_norm` | Smoothed probability density shapes | Over-smoothing multimodal peaks with high `bw_adjust` |
| `sns.ecdfplot(data, x)` | Empirical Cumulative Distribution Function | `hue`, `stat='proportion'`, `complementary` | Reading exact percentiles and tail value-at-risk | Non-technical stakeholders misinterpreting cumulative slopes |
| `sns.boxplot(data, x, y)` | Tukey 5-number quartile summary | `showfliers=False`, `width`, `hue`, `order` | Multi-group distribution comparison | Masks underlying bimodal distributions |
| `sns.boxenplot(data, x, y)`| Letter-value plot for large datasets | `showfliers=False`, `k_depth='proportion'` | Heavy-tailed distributions ($N > 10,000$) | Leaving thousands of outlier points rendered on top |
| `sns.violinplot(data, x, y)`| Combines boxplot with mirrored KDE | `split=True`, `inner='quartile'`, `cut=0` | Multi-group distribution comparison with mode visibility | Complex for executive audiences |
| `sns.heatmap(data)` | 2D color-encoded matrix display | `annot=True`, `fmt='.1f'`, `cmap`, `vmin`, `vmax`| Correlation matrices and normalized cross-tabs | Using raw counts biased by group size |
| `sns.relplot(...)` | Figure-level relational scatter/line | `kind='line'/'scatter'`, `col`, `row`, `hue` | Small multiples faceting across 2+ factors | Trying to pass `ax=` into a figure-level call |
| `sns.catplot(...)` | Figure-level categorical grid | `kind='bar'/'box'/'violin'`, `col_wrap=2` | Categorical comparisons across facets | Not sorting categories, forcing zig-zag scanning |

---

### Plotly Interactive Web Reference

| Function / Component | Purpose | Key Parameters | Professional Use Case | Common Mistake |
| :--- | :--- | :--- | :--- | :--- |
| `px.scatter(df, x, y)` | Interactive scatter plot with tooltips | `color`, `size`, `hover_data`, `facet_col` | Client-side data interrogation and filtering | Rendering >50k SVG markers without WebGL |
| `px.line(df, x, y)` | Interactive continuous time series | `markers=True`, `color`, `line_dash` | Time-series trends with dynamic tooltips | Forgetting range sliders on long time horizons |
| `px.bar(df, x, y)` | Interactive grouped/stacked bars | `barmode='group'/'stack'`, `text_auto` | Categorical comparisons with hover details | Unsorted categories causing visual clutter |
| `px.treemap(df, path, values)`| Hierarchical rectangular space-filler | `color`, `color_continuous_scale` | Catalog revenue and profitability drill-down | Passing negative values into the `values` sizing metric |
| `px.sunburst(df, path, values)`| Radial multi-level hierarchical rings | `path=[...]`, `values=...`, `color=...` | Click-to-zoom categorical exploration | Sizing slices with zero or negative numbers |
| `go.Sankey(node, link)` | Multi-stage volume flow ribbons | `node=dict(...)`, `link=dict(...)` | Customer conversion and fulfillment flow | Twisted flows caused by mismatched source/target IDs |
| `fig.update_xaxes(...)` | Axis behavior and control modification | `rangeslider_visible=True`, `rangeselector` | Financial time series with time-period buttons | Clashing ranges on secondary axes |
| `fig.update_traces(...)` | Trace-level graphical modification | `hovertemplate="<b>%{x}</b><extra></extra>"` | Bespoke branded tooltips without default box | Forgetting `<extra></extra>`, leaving default trace label |
"""))

    # Section 75: 10 Expert Mental Models
    cells.append(('markdown', """---
# 75. 10 EXPERT MENTAL MODELS IN ANALYTICAL VISUALIZATION

### Mental Model 1: Start with the Question, Not the Chart
Never choose a chart type because it looks visually appealing. Start with the core analytical inquiry: *Are we testing covariance, comparing magnitudes, evaluating distribution shape, or tracking temporal trajectory?* The question dictates the visual geometry.

### Mental Model 2: Every Visual Channel Must Encode Information
Position, length, area, angle, hue, saturation, line style, and marker shape are visual channels. If an attribute does not encode data, eliminate it. Decorative colors create false cognitive patterns.

### Mental Model 3: More Data Density Does Not Equal More Insight
An executive slide crammed with 24 metrics communicates nothing. Maximize signal-to-noise: prune non-essential variables, gray out background context, and emphasize the primary takeaway.

### Mental Model 4: Context Turns Numbers into Actionable Metrics
A number alone ($14.2M) lacks meaning. Numbers become actionable only when compared against: (1) historical baseline, (2) budget target, (3) competitor benchmark, or (4) operational tolerance limits.

### Mental Model 5: Highlight the Signal; Mute the Context
The most effective explanatory technique is contrast: render 90% of contextual lines, bars, and points in muted light gray, and render the single focal subject in a bold brand color.

### Mental Model 6: Exploration and Explanation Require Opposing Strategies
Exploratory charts are built for the analyst: dense, unfiltered, interactive, and unstyled. Explanatory charts are engineered for the stakeholder: curated, annotated, simplified, and action-oriented.

### Mental Model 7: Interactivity is Valuable Only When Exploration Demands It
Static charts provide consistent, immutable communication. Interactive tools (Plotly) shine when stakeholders need to interrogate specific data points, filter dimensions, or zoom into anomalies.

### Mental Model 8: Dashboards Must Support Decisions, Not Just Display Data
A dashboard that displays metrics without indicating what operational action to take is merely decoration. Every KPI should link to a decision threshold, an owner, and a remediation playbook.

### Mental Model 9: Great Charts Answer Questions Before They Are Asked
Anticipate executive cognitive friction: directly label line endpoints to prevent legend searching, annotate historical peaks with causal context, and print clear units on all axes.

### Mental Model 10: Data Storytelling is Context $\\rightarrow$ Evidence $\\rightarrow$ Action
Data storytelling is not decorative fluff. It is an analytical structure: establish the operational context, present visual evidence, articulate the business insight, and prescribe the recommended next step.
"""))

    # Section 76: Mastery Checklist
    cells.append(('markdown', """---
# 76. DAY 45 MASTERY SELF-ASSESSMENT CHECKLIST

Confirm your operational mastery across all 25 core Day 45 competencies:

```text
[ ]  1. I can explain the dual architecture of Matplotlib (State-machine vs. Object-Oriented API).
[ ]  2. I can build publication-grade asymmetrical dashboard layouts using matplotlib.gridspec.GridSpec.
[ ]  3. I understand how to despine charts and optimize gridlines behind data elements.
[ ]  4. I can configure custom domain axis tick formatters for currency ($K, $M) and percentages.
[ ]  5. I know when and why to apply logarithmic scales to expose skewed power-law distributions.
[ ]  6. I can execute clean date visualization using MonthLocators, DateFormatters, and event spans.
[ ]  7. I can add targeted annotations with directional vector arrows to highlight anomalies.
[ ]  8. I understand how to eliminate the split-attention effect using direct terminal labeling.
[ ]  9. I know the mathematical and cognitive difference between sequential, diverging, and categorical palettes.
[ ] 10. I can design CVD-safe visualizations that do not rely solely on red/green distinctions.
[ ] 11. I can configure global Seaborn styling themes via sns.set_theme().
[ ] 12. I can compare distributions using histograms, KDEs, ECDFs, boxplots, and violin plots.
[ ] 13. I can build vertically stacked ridgelike distribution plots using pure Matplotlib/Seaborn.
[ ] 14. I can build and interpret normalized cross-tabulation heatmaps that eliminate raw volume bias.
[ ] 15. I can resolve point saturation and overplotting on 100k records using hexagonal binning.
[ ] 16. I can construct and interpret four-dimensional bubble charts without area distortion.
[ ] 17. I can build a pure Matplotlib Waterfall P&L bridge chart without external dependencies.
[ ] 18. I can construct a dual-axis Pareto 80/20 analysis chart.
[ ] 19. I can build conversion funnel charts with stage-to-stage percentage drop-offs.
[ ] 20. I can construct customer cohort retention matrix heatmaps from transactional logs.
[ ] 21. I can build client-side interactive Plotly charts with custom HTML hovertemplates.
[ ] 22. I can build interactive Plotly dashboards with dropdown filters and range sliders.
[ ] 23. I can visualize statistical uncertainty using bootstrap confidence intervals and error bands.
[ ] 24. I can transform an exploratory chart into an executive explanatory storyboard.
[ ] 25. I can design and deploy an end-to-end Executive Retail Analytics Dashboard.
```
"""))

    # Section 77: Day 46 Preview
    cells.append(('markdown', """---
# 77. PREVIEW: DAY 46 — DATA PREPROCESSING FOUNDATIONS

With the completion of **Day 45 (Advanced Data Visualization & Analytical Storytelling)**, you have concluded the exploratory, analytical, and communication phases of the data science lifecycle.

Tomorrow, in **Week 7 — Day 46**, we transition from **Data Analysis** to the foundation of Machine Learning Engineering:

## Phase 5: Machine Learning Foundations
### Day 46: Data Preprocessing Foundations & Feature Pipelines

Tomorrow's curriculum will explore:
* **The Production Preprocessing Pipeline**: Establishing leak-proof transformation sequences.
* **Train/Test Splitting Protocols**: Stratified, temporal, and group-based validation splits.
* **Preventing Data Leakage**: Enforcing strict fit/transform isolation between train and test sets.
* **Advanced Imputation Strategies**: Median, mode, iterative MICE, and KNN-based missing value handling.
* **Categorical Feature Encoding**: One-Hot, Ordinal, Target Encoding, and Weight of Evidence.
* **Numerical Transformations**: Standard scaling, Min-Max scaling, Robust scaling, Box-Cox, and Yeo-Johnson.
* **Scikit-Learn Preprocessing Architecture**: Building composable `Pipeline` and `ColumnTransformer` workflows.

*Prepare your environment for Scikit-Learn feature pipelines tomorrow!*
"""))

    return cells
