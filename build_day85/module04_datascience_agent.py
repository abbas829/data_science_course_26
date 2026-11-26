"""
build_day85/module04_datascience_agent.py
Part 2: Building Real-World AI Agent Applications
Chapter 6: Building an AI Data Science Agent
"""

def get_cells():
    cells = []

    # Markdown Section: Chapter 6 Overview
    cells.append(('markdown', r"""---
## Chapter 6: Building an AI Data Science Agent

### 6.1 The Autonomous Data Science Lifecycle & The Data Leakage Trap
Data science workflows are notoriously vulnerable to subtle cognitive and procedural errors. When non-specialist AI agents are tasked with machine learning, they frequently make catastrophic methodological errors:
1. **Pervasive Data Leakage**: Fitting scalers, encoders, or imputers across the entire dataset prior to splitting, polluting validation and test partitions with future distribution statistics.
2. **Test Set Contamination (Over-Optimization)**: Allowing the agent to tune hyperparameters directly on the test partition or prune outliers from the test set.
3. **Hallucinated Performance Metrics**: Summarizing model quality with fabricated or rounded figures rather than mathematically computed scores.
4. **Blind Algorithm Bias**: Over-indexing on complex ensemble models or neural networks when regularized linear baselines provide superior interpretability and efficiency.

To build a trustworthy **AI Data Science Agent**, we design a 9-agent collaborative architecture enforcing strict statistical guardrails:
- **Strict Partition Isolation**: The dataset is split into `train` and `test` subsets *before* any feature transformation is fitted.
- **Leakage-Safe Pipelines**: All imputation, scaling, and one-hot encoding are encapsulated inside `sklearn.pipeline.Pipeline` and `ColumnTransformer`.
- **Untouchable Test Set**: Agents receive read-only access to evaluation statistics computed by an isolated `ModelEvaluationAgent`.
- **Dual Explainability**: Tree-based impurity reduction is cross-validated with **Permutation Importance** on unseen test data.

```mermaid
flowchart TD
    CSV["Raw Customer Churn CSV"] --> DUA["1. Data Understanding Agent<br/>(Schema, Dtypes & Target)"]
    DUA --> DCA["2. Data Cleaning Agent<br/>(Missing Values & Imputation Plan)"]
    DCA --> EDA["3. Exploratory Data Analysis Agent<br/>(Distributions & Outlier Bounds)"]
    EDA --> FEA["4. Feature Engineering Agent<br/>(ColumnTransformer Specification)"]
    FEA --> MSA["5. Model Selection Agent<br/>(Candidate Algorithms: LR, RF, GB)"]
    MSA --> MLA["6. Machine Learning Agent<br/>(Stratified Split & Pipeline Fitting)"]
    MLA --> MEA["7. Model Evaluation Agent<br/>(ROC-AUC, F1, Confusion Matrix)"]
    MEA --> XAI["8. Explainability Agent<br/>(Permutation & Tree Importances)"]
    XAI --> RWA["9. Report Writer Agent<br/>(Automated DS Report Dossier)"]
```

---

### 6.2 The 9 Specialized Data Science Sub-Agents
1. **Data Understanding Agent**: Discovers table dimensions, identifies numerical vs categorical features, and flags potential target candidates.
2. **Data Cleaning Agent**: Audits null rates, duplicate rows, and specifies imputation strategies (`median` for skewed numerics, `most_frequent` for categoricals).
3. **Exploratory Data Analysis Agent**: Computes summary statistics (mean, std, IQR bounds) and calculates bivariate correlations with the churn target.
4. **Feature Engineering Agent**: Configures leakage-proof `ColumnTransformer` pipelines ensuring transformers only learn parameters (`fit`) on the training partition.
5. **Model Selection Agent**: Selects diverse candidate inductive biases:
   - Baseline: `LogisticRegression(max_iter=1000)`
   - Non-linear Bagging: `RandomForestClassifier(n_estimators=100, random_state=42)`
   - Non-linear Boosting: `GradientBoostingClassifier(n_estimators=100, random_state=42)`
6. **Machine Learning Agent**: Orchestrates stratified train/test splitting (`test_size=0.20`, `random_state=42`) and trains all candidate pipelines.
7. **Model Evaluation Agent**: Evaluates models on the untouched test partition, computing Accuracy, Precision, Recall, F1, ROC-AUC, and the Confusion Matrix.
8. **Explainability Agent**: Extracts feature weights and runs permutation importance to explain model behavior.
9. **Report Writer Agent**: Compiles an executive-grade Data Science Audit Report.
"""))

    # Executable Code Cell: Complete AI Data Science Agent
    cells.append(('code', r'''# =====================================================================
# Chapter 6: Complete AI Data Science Agent Implementation
# Demonstrating: 9 Specialized Agents, Leakage-Safe Scikit-Learn Pipelines,
# Synthetic Churn Dataset, Real Metric Computation, and Dual Explainability.
# =====================================================================

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

# Set reproducible random seeds
RNG = np.random.default_rng(42)
SEED = 42

# ---------------------------------------------------------------------
# 1. Generate Synthetic Customer Churn Dataset
# ---------------------------------------------------------------------
def generate_customer_churn_dataset(n_samples: int = 1200) -> pd.DataFrame:
    """Creates a realistic customer churn dataset with mixed types and missingness."""
    tenure_months = RNG.integers(1, 72, size=n_samples)
    monthly_charges = RNG.uniform(20.0, 115.0, size=n_samples)
    total_charges = tenure_months * monthly_charges + RNG.normal(0, 25.0, size=n_samples)
    total_charges = np.clip(total_charges, 20.0, None)
    
    support_calls = RNG.poisson(lam=1.8, size=n_samples)
    login_frequency = RNG.integers(1, 30, size=n_samples)
    
    contract_choices = ['Month-to-month', 'One-year', 'Two-year']
    contract_probs = [0.55, 0.25, 0.20]
    contract_type = RNG.choice(contract_choices, size=n_samples, p=contract_probs)
    
    payment_choices = ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card']
    payment_method = RNG.choice(payment_choices, size=n_samples)
    
    internet_choices = ['Fiber optic', 'DSL', 'No']
    internet_service = RNG.choice(internet_choices, size=n_samples, p=[0.45, 0.35, 0.20])
    
    # Latent churn probability logit
    logit = (
        -1.5
        - 0.045 * tenure_months
        + 0.022 * monthly_charges
        + 0.45 * support_calls
        - 0.05 * login_frequency
        + np.where(contract_type == 'Month-to-month', 1.1, -0.8)
        + np.where(internet_service == 'Fiber optic', 0.6, -0.4)
    )
    prob_churn = 1.0 / (1.0 + np.exp(-logit))
    churn = RNG.binomial(1, prob_churn)
    
    df = pd.DataFrame({
        "customer_id": [f"CUST-{1000 + i}" for i in range(n_samples)],
        "tenure_months": tenure_months,
        "monthly_charges": np.round(monthly_charges, 2),
        "total_charges": np.round(total_charges, 2),
        "support_calls": support_calls,
        "login_frequency": login_frequency,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "churn": churn
    })
    
    # Inject 2.5% realistic missing values into total_charges and payment_method
    mask_missing_tc = RNG.random(size=n_samples) < 0.025
    df.loc[mask_missing_tc, "total_charges"] = np.nan
    mask_missing_pm = RNG.random(size=n_samples) < 0.015
    df.loc[mask_missing_pm, "payment_method"] = np.nan
    
    return df

# ---------------------------------------------------------------------
# 2. Specialized Data Science Sub-Agents
# ---------------------------------------------------------------------
class DataUnderstandingAgent:
    """Inspects dataset layout, dimensions, and determines feature types."""
    def inspect(self, df: pd.DataFrame, target_candidate: str = "churn") -> Dict[str, Any]:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in (target_candidate, "customer_id")]
        cat_cols = [c for c in df.columns if (pd.api.types.is_string_dtype(df[c]) or df[c].dtype.name == 'category') and c not in (target_candidate, "customer_id")]
            
        return {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "numerical_features": num_cols,
            "categorical_features": cat_cols,
            "target_variable": target_candidate,
            "target_distribution": df[target_candidate].value_counts(normalize=True).to_dict()
        }

class DataCleaningAgent:
    """Audits data quality and prescribes imputation strategies."""
    def audit(self, df: pd.DataFrame) -> Dict[str, Any]:
        missing_counts = df.isnull().sum()
        missing_dict = {col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0}
        duplicate_rows = int(df.duplicated().sum())
        
        return {
            "missing_values": missing_dict,
            "duplicate_records": duplicate_rows,
            "imputation_strategy": {
                "numerical": "median (robust to skewed outliers)",
                "categorical": "most_frequent"
            }
        }

class ExploratoryDataAnalysisAgent:
    """Calculates distribution statistics and feature-to-target correlations."""
    def analyze(self, df: pd.DataFrame, num_cols: List[str], target: str) -> Dict[str, Any]:
        stats = {}
        correlations = {}
        for col in num_cols:
            clean_series = df[col].dropna()
            q25, q75 = clean_series.quantile(0.25), clean_series.quantile(0.75)
            iqr = q75 - q25
            outliers = int(((clean_series < (q25 - 1.5 * iqr)) | (clean_series > (q75 + 1.5 * iqr))).sum())
            stats[col] = {
                "mean": round(float(clean_series.mean()), 2),
                "std": round(float(clean_series.std()), 2),
                "median": round(float(clean_series.median()), 2),
                "outlier_count_iqr": outliers
            }
            correlations[col] = round(float(df[col].corr(df[target])), 3)
            
        return {
            "feature_statistics": stats,
            "correlations_with_target": correlations
        }

class FeatureEngineeringAgent:
    """Constructs leakage-safe ColumnTransformer specifications."""
    def build_preprocessor(self, num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        preprocessor = ColumnTransformer(transformers=[
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ])
        return preprocessor

class ModelSelectionAgent:
    """Configures candidate machine learning algorithm pipelines."""
    def get_candidate_models(self) -> Dict[str, Any]:
        return {
            "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=SEED),
            "Random_Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=SEED),
            "Gradient_Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=SEED)
        }

class MachineLearningAgent:
    """Manages train/test splitting and executes pipeline training."""
    def train_candidates(
        self,
        df: pd.DataFrame,
        num_cols: List[str],
        cat_cols: List[str],
        target: str,
        preprocessor: ColumnTransformer,
        models: Dict[str, Any]
    ) -> Dict[str, Any]:
        X = df[num_cols + cat_cols]
        y = df[target]
        
        # STRICT LEAKAGE PREVENTION: Split before fitting any transformer
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=SEED, stratify=y
        )
        
        trained_pipelines = {}
        for name, clf in models.items():
            pipe = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', clf)
            ])
            # Fit pipeline strictly on training data
            pipe.fit(X_train, y_train)
            trained_pipelines[name] = pipe
            
        return {
            "trained_pipelines": trained_pipelines,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test
        }

class ModelEvaluationAgent:
    """Computes exact empirical evaluation metrics on the untouched test partition."""
    def evaluate(self, trained_pipelines: Dict[str, Pipeline], X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        metrics_table = {}
        confusion_matrices = {}
        
        for name, pipe in trained_pipelines.items():
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else y_pred
            
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)
            cm = confusion_matrix(y_test, y_pred).tolist()
            
            metrics_table[name] = {
                "Accuracy": round(float(acc), 4),
                "Precision": round(float(prec), 4),
                "Recall": round(float(rec), 4),
                "F1_Score": round(float(f1), 4),
                "ROC_AUC": round(float(auc), 4)
            }
            confusion_matrices[name] = cm
            
        # Select best model based on ROC-AUC
        best_model_name = max(metrics_table, key=lambda k: metrics_table[k]["ROC_AUC"])
        return {
            "metrics_table": metrics_table,
            "confusion_matrices": confusion_matrices,
            "best_model_name": best_model_name
        }

class ExplainabilityAgent:
    """Extracts feature importance and computes test-partition permutation importance."""
    def explain(self, pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, top_k: int = 6) -> Dict[str, Any]:
        # Extract transformed feature names
        preprocessor = pipeline.named_steps['preprocessor']
        ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
        cat_features = ohe.get_feature_names_out().tolist()
        num_features = preprocessor.transformers[0][2]
        all_features = num_features + cat_features
        
        clf = pipeline.named_steps['classifier']
        model_weights = {}
        if hasattr(clf, "feature_importances_"):
            for feat, imp in zip(all_features, clf.feature_importances_):
                model_weights[feat] = round(float(imp), 4)
        elif hasattr(clf, "coef_"):
            coefs = np.abs(clf.coef_[0])
            for feat, imp in zip(all_features, coefs):
                model_weights[feat] = round(float(imp), 4)
        top_weights = dict(sorted(model_weights.items(), key=lambda x: x[1], reverse=True)[:top_k])
            
        # Permutation Importance on Untouched Test Set
        r = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=SEED)
        perm_importances = {}
        for idx in r.importances_mean.argsort()[::-1][:top_k]:
            col_name = X_test.columns[idx]
            perm_importances[col_name] = round(float(r.importances_mean[idx]), 4)
            
        return {
            "model_weights": top_weights,
            "permutation_importances": perm_importances
        }

class ReportWriterAgent:
    """Compiles the complete Data Science Audit Dossier."""
    def compile_report(
        self,
        understanding: Dict[str, Any],
        cleaning: Dict[str, Any],
        eda: Dict[str, Any],
        eval_results: Dict[str, Any],
        explain_results: Dict[str, Any]
    ) -> str:
        lines = [
            "# EXECUTIVE DATA SCIENCE AUDIT REPORT",
            "**Domain Target:** Customer Churn Prediction | **Methodology:** Leakage-Free Scikit-Learn Pipelines\n",
            "## 1. Dataset Overview & Data Quality",
            f"- Total Observations: {understanding['total_rows']} rows across {understanding['total_columns']} features.",
            f"- Target Distribution: Churn=1 ({understanding['target_distribution'].get(1, 0.0):.1%}), Retained=0 ({understanding['target_distribution'].get(0, 0.0):.1%}).",
            f"- Missingness Detected: {cleaning['missing_values']}.",
            f"- Imputation Strategy: Numerical -> {cleaning['imputation_strategy']['numerical']}, Categorical -> {cleaning['imputation_strategy']['categorical']}.\n",
            "## 2. Key Exploratory Findings",
            "- Top Correlations with Churn:"
        ]
        for feat, corr in eda['correlations_with_target'].items():
            lines.append(f"  * `{feat}`: correlation = {corr:+.3f}")
            
        lines.append("\n## 3. Candidate Model Performance (Evaluated on Untouched Test Partition)")
        lines.append("| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for m_name, m_scores in eval_results['metrics_table'].items():
            lines.append(f"| {m_name} | {m_scores['Accuracy']:.4f} | {m_scores['Precision']:.4f} | {m_scores['Recall']:.4f} | {m_scores['F1_Score']:.4f} | {m_scores['ROC_AUC']:.4f} |")
            
        lines.append(f"\n**Champion Model Selected:** `{eval_results['best_model_name']}` (Based on highest hold-out ROC-AUC)\n")
        lines.append("## 4. Model Explainability & Driving Features")
        lines.append("Top Permutation Importances on Hold-out Test Data:")
        for feat, imp in explain_results['permutation_importances'].items():
            lines.append(f"- `{feat}`: Mean Accuracy Drop = {imp:.4f}")
            
        lines.append("\n## 5. Architectural Safeguards & Limitations")
        lines.append("- **Zero Data Leakage:** Preprocessors fitted solely on training partition via Scikit-Learn Pipelines.")
        lines.append("- **Verification Note:** Agent recommendations must be validated against real business constraints (e.g. inference latency, cost).")
        
        return "\n".join(lines)

# ---------------------------------------------------------------------
# 3. Master Data Science Coordinator & Execution
# ---------------------------------------------------------------------
class AutonomousDataScienceAgent:
    def __init__(self):
        self.understanding_agent = DataUnderstandingAgent()
        self.cleaning_agent = DataCleaningAgent()
        self.eda_agent = ExploratoryDataAnalysisAgent()
        self.fe_agent = FeatureEngineeringAgent()
        self.selector_agent = ModelSelectionAgent()
        self.ml_agent = MachineLearningAgent()
        self.eval_agent = ModelEvaluationAgent()
        self.explain_agent = ExplainabilityAgent()
        self.writer_agent = ReportWriterAgent()

    def run_pipeline(self, df: pd.DataFrame) -> Dict[str, Any]:
        print("[1/9 Data Understanding] Inspecting schema and feature types...")
        und = self.understanding_agent.inspect(df, target_candidate="churn")
        print(f"      -> Features: {len(und['numerical_features'])} numerical, {len(und['categorical_features'])} categorical.")

        print("\n[2/9 Data Cleaning] Auditing null counts and duplicate rows...")
        clean = self.cleaning_agent.audit(df)
        print(f"      -> Missing values: {clean['missing_values']}")

        print("\n[3/9 Exploratory Analysis] Computing distributions and correlations...")
        eda = self.eda_agent.analyze(df, und['numerical_features'], und['target_variable'])

        print("\n[4/9 Feature Engineering] Building leakage-safe ColumnTransformer...")
        preprocessor = self.fe_agent.build_preprocessor(und['numerical_features'], und['categorical_features'])

        print("\n[5/9 Model Selection] Instantiating candidate model suite...")
        models = self.selector_agent.get_candidate_models()

        print("\n[6/9 Machine Learning Agent] Executing stratified train/test split & fitting...")
        train_output = self.ml_agent.train_candidates(
            df, und['numerical_features'], und['categorical_features'],
            und['target_variable'], preprocessor, models
        )
        print(f"      -> Train size: {len(train_output['X_train'])}, Test size: {len(train_output['X_test'])}")

        print("\n[7/9 Model Evaluation] Scoring pipelines on untouched holdout test partition...")
        eval_res = self.eval_agent.evaluate(
            train_output['trained_pipelines'],
            train_output['X_test'],
            train_output['y_test']
        )
        for m_name, scores in eval_res['metrics_table'].items():
            print(f"      [{m_name}] ROC-AUC: {scores['ROC_AUC']:.4f} | F1: {scores['F1_Score']:.4f} | Recall: {scores['Recall']:.4f}")

        champion_pipe = train_output['trained_pipelines'][eval_res['best_model_name']]

        print(f"\n[8/9 Explainability Agent] Computing feature importances for champion: {eval_res['best_model_name']}...")
        explain_res = self.explain_agent.explain(champion_pipe, train_output['X_test'], train_output['y_test'])

        print("\n[9/9 Report Writer] Synthesizing executive dossier...")
        final_report = self.writer_agent.compile_report(und, clean, eda, eval_res, explain_res)

        return {
            "understanding": und,
            "evaluation": eval_res,
            "explainability": explain_res,
            "report_markdown": final_report,
            "train_output": train_output
        }

# ---------------------------------------------------------------------
# 4. Live Demonstration
# ---------------------------------------------------------------------
print("=" * 80)
print("GENERATING SYNTHETIC CUSTOMER CHURN DATASET (N=1,200)...")
print("=" * 80)
df_churn = generate_customer_churn_dataset(n_samples=1200)

ds_assistant = AutonomousDataScienceAgent()
ds_results = ds_assistant.run_pipeline(df_churn)

print("\n" + "=" * 80)
print("AUTOMATED DATA SCIENCE AUDIT REPORT:")
print("=" * 80)
print(ds_results["report_markdown"])

# ---------------------------------------------------------------------
# 5. Visual Diagnostics: Confusion Matrix & Permutation Importance
# ---------------------------------------------------------------------
best_model = ds_results["evaluation"]["best_model_name"]
cm = np.array(ds_results["evaluation"]["confusion_matrices"][best_model])
perm_data = ds_results["explainability"]["permutation_importances"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot Confusion Matrix
axes[0].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
axes[0].set_title(f"Confusion Matrix: {best_model} (Test Set)", fontsize=12)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        axes[0].text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2. else "black",
                     fontsize=14)
axes[0].set_ylabel('True Label', fontsize=11)
axes[0].set_xlabel('Predicted Label', fontsize=11)
axes[0].set_xticks([0, 1])
axes[0].set_yticks([0, 1])
axes[0].set_xticklabels(['Retained (0)', 'Churn (1)'])
axes[0].set_yticklabels(['Retained (0)', 'Churn (1)'])

# Plot Permutation Importance
features = list(perm_data.keys())
importances = list(perm_data.values())
axes[1].barh(range(len(features)), importances, color='teal', align='center')
axes[1].set_yticks(range(len(features)))
axes[1].set_yticklabels(features)
axes[1].invert_yaxis()
axes[1].set_xlabel('Mean Accuracy Drop Upon Feature Shuffling', fontsize=11)
axes[1].set_title('Permutation Feature Importance (Holdout Test Set)', fontsize=12)
axes[1].grid(axis='x', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()
'''))

    return cells
