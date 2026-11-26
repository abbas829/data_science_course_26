"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 8 Day 51
Phase 6: Feature Engineering — DAY 51: Advanced Numerical Feature Engineering,
Nonlinear Features, Ratios, Transformations & Interactions
"""
import sys
import os
import io
import time
import base64
import contextlib
import ast
import json
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy
from scipy import stats
import sklearn
from sklearn import set_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures, FunctionTransformer, PowerTransformer, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.feature_selection import mutual_info_classif
import joblib
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

# Top-level class definitions for pickle compatibility
def safe_divide(numerator, denominator, fill_value=0.0, eps=1e-7, clip_bounds=(None, None)):
    is_series = isinstance(numerator, pd.Series) or isinstance(denominator, pd.Series)
    idx = numerator.index if isinstance(numerator, pd.Series) else (denominator.index if isinstance(denominator, pd.Series) else None)
    name = numerator.name if isinstance(numerator, pd.Series) else None
    
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    
    if num.ndim == 0 and den.ndim == 0:
        if np.isnan(num) or np.isnan(den) or abs(den) <= eps:
            val = fill_value
        else:
            val = num / den
            if np.isinf(val) or np.isnan(val):
                val = fill_value
            c_min, c_max = clip_bounds
            if c_min is not None or c_max is not None:
                val = np.clip(val, c_min, c_max)
        return float(val)
        
    num, den = np.broadcast_arrays(num, den)
    result = np.full_like(num, fill_value=fill_value, dtype=float)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        valid_mask = (~np.isnan(num)) & (~np.isnan(den)) & (np.abs(den) > eps)
        result[valid_mask] = num[valid_mask] / den[valid_mask]
        result[np.isinf(result) | np.isnan(result)] = fill_value
        
        c_min, c_max = clip_bounds
        if c_min is not None or c_max is not None:
            result = np.clip(result, a_min=c_min, a_max=c_max)
            
    if is_series and idx is not None:
        return pd.Series(result, index=idx, name=name)
    return result

class GroupRelativeFeatureLearner(BaseEstimator, TransformerMixin):
    def __init__(self, group_col: str = 'customer_segment', target_cols: list = None):
        self.group_col = group_col
        self.target_cols = target_cols or ['annual_income', 'monthly_spend', 'credit_score']
        self.group_stats_ = {}
        self.global_fallbacks_ = {}
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in self.target_cols:
            if col in X_df.columns:
                self.global_fallbacks_[col] = float(X_df[col].mean())
                self.group_stats_[col] = X_df.groupby(self.group_col)[col].mean().to_dict()
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = pd.DataFrame(index=X_df.index)
        for col in self.target_cols:
            if col in X_df.columns and col in self.group_stats_:
                group_mean = X_df[self.group_col].map(self.group_stats_[col]).fillna(self.global_fallbacks_[col])
                out[f'{col}_minus_segment_mean'] = X_df[col] - group_mean
                out[f'{col}_ratio_to_segment_mean'] = safe_divide(X_df[col], group_mean, fill_value=1.0, clip_bounds=(0.0, 10.0))
        return out

class ArchetypeDistanceEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, feature_cols: list = None):
        self.feature_cols = feature_cols or ['annual_income', 'debt', 'credit_score', 'late_payments']
        self.means_ = {}
        self.stds_ = {}
        self.prime_archetype_ = np.array([2.0, -0.8, 1.8, -0.6])
        self.default_archetype_ = np.array([-1.2, 2.2, -2.0, 2.5])
        self.centroid_archetype_ = np.array([0.0, 0.0, 0.0, 0.0])
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in self.feature_cols:
            if col in X_df.columns:
                self.means_[col] = float(X_df[col].mean())
                self.stds_[col] = float(max(X_df[col].std(), 1e-5))
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        z_matrix = np.column_stack([
            (X_df[col].values - self.means_[col]) / self.stds_[col]
            for col in self.feature_cols
        ])
        feats = pd.DataFrame(index=X_df.index)
        feats['dist_euclidean_to_prime'] = np.linalg.norm(z_matrix - self.prime_archetype_, axis=1)
        feats['dist_euclidean_to_default'] = np.linalg.norm(z_matrix - self.default_archetype_, axis=1)
        feats['dist_euclidean_to_centroid'] = np.linalg.norm(z_matrix - self.centroid_archetype_, axis=1)
        feats['dist_manhattan_to_default'] = np.sum(np.abs(z_matrix - self.default_archetype_), axis=1)
        feats['default_proximity_ratio'] = safe_divide(
            feats['dist_euclidean_to_prime'],
            feats['dist_euclidean_to_prime'] + feats['dist_euclidean_to_default'],
            fill_value=0.5, clip_bounds=(0.0, 1.0)
        )
        return feats

class NumericalFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        add_ratios: bool = True,
        add_log_features: bool = True,
        add_interactions: bool = True,
        add_domain_features: bool = True,
        add_distances: bool = True,
        eps: float = 1e-7
    ):
        self.add_ratios = add_ratios
        self.add_log_features = add_log_features
        self.add_interactions = add_interactions
        self.add_domain_features = add_domain_features
        self.add_distances = add_distances
        self.eps = eps
        
        self.means_ = {}
        self.stds_ = {}
        self.prime_archetype_ = None
        self.default_archetype_ = None
        self.feature_names_out_ = None
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        dist_cols = ['annual_income', 'debt', 'credit_score', 'late_payments']
        for col in dist_cols:
            if col in X_df.columns:
                self.means_[col] = float(X_df[col].mean())
                self.stds_[col] = float(max(X_df[col].std(), 1e-5))
                
        self.prime_archetype_ = np.array([2.0, -0.8, 1.8, -0.6])
        self.default_archetype_ = np.array([-1.2, 2.2, -2.0, 2.5])
        return self
        
    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        out = X_df.copy()
        
        if self.add_ratios:
            if 'debt' in X_df.columns and 'annual_income' in X_df.columns:
                out['debt_to_income_ratio'] = safe_divide(X_df['debt'], X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 10.0))
            if 'monthly_spend' in X_df.columns and 'monthly_income' in X_df.columns:
                out['spend_to_income_ratio'] = safe_divide(X_df['monthly_spend'], X_df['monthly_income'], eps=self.eps, clip_bounds=(0.0, 5.0))
            if 'account_balance' in X_df.columns and 'debt' in X_df.columns:
                out['balance_to_debt_ratio'] = safe_divide(X_df['account_balance'], X_df['debt'], eps=self.eps, clip_bounds=(0.0, 20.0))
                
        if self.add_log_features:
            for col in ['annual_income', 'debt', 'monthly_spend', 'account_balance']:
                if col in X_df.columns:
                    out[f'log1p_{col}'] = np.log1p(np.maximum(X_df[col], 0.0))
                    
        if self.add_interactions:
            if 'annual_income' in X_df.columns and 'credit_score' in X_df.columns:
                out['interact_income_x_credit'] = (X_df['annual_income'] / 100000.0) * (X_df['credit_score'] / 100.0)
            if 'debt' in X_df.columns and 'late_payments' in X_df.columns:
                out['interact_debt_x_late_pmt'] = (X_df['debt'] / 100000.0) * X_df['late_payments']
                
        if self.add_domain_features:
            if 'debt' in X_df.columns and 'loan_amount' in X_df.columns and 'annual_income' in X_df.columns:
                out['financial_burden'] = safe_divide(X_df['debt'] + X_df['loan_amount'], X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 10.0))
            if 'late_payments' in X_df.columns and 'credit_score' in X_df.columns:
                cs_stress = np.exp(np.clip((650.0 - X_df['credit_score']) / 100.0, -3.0, 3.0))
                out['payment_pressure'] = X_df['late_payments'] * cs_stress
            if 'account_balance' in X_df.columns and 'annual_income' in X_df.columns and 'debt' in X_df.columns:
                out['financial_buffer'] = (X_df['account_balance'] + 0.10 * X_df['annual_income']) - (0.20 * X_df['debt'])
                
        if self.add_distances and self.means_:
            dist_cols = ['annual_income', 'debt', 'credit_score', 'late_payments']
            if all(c in X_df.columns for c in dist_cols):
                z_mat = np.column_stack([
                    (X_df[c].values - self.means_[c]) / self.stds_[c]
                    for c in dist_cols
                ])
                out['dist_to_prime_archetype'] = np.linalg.norm(z_mat - self.prime_archetype_, axis=1)
                out['dist_to_default_archetype'] = np.linalg.norm(z_mat - self.default_archetype_, axis=1)
                
        self.feature_names_out_ = out.columns.tolist()
        return out
        
    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)

class SaaSFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        out = X_df.copy()
        out['seat_utilization_ratio'] = safe_divide(out['active_daily_users'], out['licensed_seats'], clip_bounds=(0.0, 1.0))
        out['seat_capacity_strain'] = np.maximum(0.0, out['seat_utilization_ratio'] - 0.80)
        out['api_calls_per_user'] = safe_divide(out['api_calls_monthly'], out['active_daily_users'] * 30.0, clip_bounds=(0.0, 5000.0))
        out['log_api_intensity'] = np.log1p(out['api_calls_per_user'])
        out['mrr_per_seat'] = safe_divide(out['contract_mrr'], out['licensed_seats'], clip_bounds=(0.0, 1000.0))
        out['adoption_x_utilization'] = (out['feature_adoption_score'] / 100.0) * out['seat_utilization_ratio']
        out['tickets_per_seat'] = safe_divide(out['support_tickets'], out['licensed_seats'], clip_bounds=(0.0, 2.0))
        return out

import builtins
for cls_name in ['safe_divide', 'GroupRelativeFeatureLearner', 'ArchetypeDistanceEngineer', 'NumericalFeatureEngineer', 'SaaSFeatureEngineer']:
    setattr(builtins, cls_name, globals()[cls_name])
    setattr(sys.modules['__main__'], cls_name, globals()[cls_name])

# Import modular parts
import part01_foundations_mental_model
import part02_master_dataset_and_audit
import part03_ratios_differences_powers
import part04_transformations_and_ranks
import part05_group_interactions_polynomials
import part06_domain_stability_correlation
import part07_pipeline_transformer_automation
import part08_leakage_and_debugging_labs
import part09_exercises_batch1
import part10_exercises_batch2
import part11_case_studies_and_interviews
import part12_master_project_and_capstone

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 51 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations & Mental Model (Sec 1-2)", part01_foundations_mental_model),
        ("Part 02: Master Dataset, Audit & Baseline (Sec 3-5)", part02_master_dataset_and_audit),
        ("Part 03: Ratios, Differences, Powers & Roots (Sec 6-15)", part03_ratios_differences_powers),
        ("Part 04: Transformations, Ranks & Deviations (Sec 16-25)", part04_transformations_and_ranks),
        ("Part 05: Group Features, Interactions & Distances (Sec 26-34)", part05_group_interactions_polynomials),
        ("Part 06: Domain Features, Stability, Ablation & Scorecard (Sec 35-42)", part06_domain_stability_correlation),
        ("Part 07: Pipeline Transformers & Grid Search (Sec 43-45)", part07_pipeline_transformer_automation),
        ("Part 08: Leakage & Debugging Labs (Sec 46-47)", part08_leakage_and_debugging_labs),
        ("Part 09: 50 Practice Exercises Batch 1 (Ex 1-25) (Sec 48)", part09_exercises_batch1),
        ("Part 10: 50 Practice Exercises Batch 2 (Ex 26-50) (Sec 48)", part10_exercises_batch2),
        ("Part 11: 5 Case Studies & 40 Technical Interviews (Sec 49-50)", part11_case_studies_and_interviews),
        ("Part 12: Master Project, Checklist, Mastery Test & Progression (Sec 51-57)", part12_master_project_and_capstone)
    ]

    all_cells_def = []
    for name, mod in modules:
        cells = mod.get_cells()
        print(f"Loaded {len(cells):3d} cells from {name}")
        all_cells_def.extend(cells)

    print("-" * 80)
    print(f"Total raw cells to assemble: {len(all_cells_def)}")

    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.13.0"
        }
    }

    current_cell_outputs = []

    def custom_display(*objs):
        for obj in objs:
            if isinstance(obj, pd.DataFrame):
                html_repr = obj.to_html(max_rows=25, max_cols=25, notebook=True)
                text_repr = obj.to_string(max_rows=25, max_cols=25)
                current_cell_outputs.append(nbformat.v4.new_output(
                    output_type="display_data",
                    data={"text/html": html_repr, "text/plain": text_repr},
                    metadata={}
                ))
            elif isinstance(obj, pd.Series):
                html_repr = obj.to_frame().to_html(max_rows=25, max_cols=25, notebook=True)
                text_repr = obj.to_string(max_rows=25)
                current_cell_outputs.append(nbformat.v4.new_output(
                    output_type="display_data",
                    data={"text/html": html_repr, "text/plain": text_repr},
                    metadata={}
                ))
            elif hasattr(obj, '_repr_html_'):
                html_snippet = obj._repr_html_()
                current_cell_outputs.append(nbformat.v4.new_output(
                    output_type="display_data",
                    data={"text/html": html_snippet, "text/plain": repr(obj)},
                    metadata={}
                ))
            else:
                current_cell_outputs.append(nbformat.v4.new_output(
                    output_type="display_data",
                    data={"text/plain": repr(obj)},
                    metadata={}
                ))

    exec_globals = {
        'np': np,
        'pd': pd,
        'plt': plt,
        'scipy': scipy,
        'stats': stats,
        'sklearn': sklearn,
        'set_config': set_config,
        'train_test_split': train_test_split,
        'StratifiedKFold': StratifiedKFold,
        'cross_val_score': cross_val_score,
        'GridSearchCV': GridSearchCV,
        'StandardScaler': StandardScaler,
        'OneHotEncoder': OneHotEncoder,
        'PolynomialFeatures': PolynomialFeatures,
        'FunctionTransformer': FunctionTransformer,
        'PowerTransformer': PowerTransformer,
        'QuantileTransformer': QuantileTransformer,
        'SimpleImputer': SimpleImputer,
        'ColumnTransformer': ColumnTransformer,
        'Pipeline': Pipeline,
        'LogisticRegression': LogisticRegression,
        'HistGradientBoostingClassifier': HistGradientBoostingClassifier,
        'RandomForestClassifier': RandomForestClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'safe_divide': safe_divide,
        'GroupRelativeFeatureLearner': GroupRelativeFeatureLearner,
        'ArchetypeDistanceEngineer': ArchetypeDistanceEngineer,
        'NumericalFeatureEngineer': NumericalFeatureEngineer,
        'SaaSFeatureEngineer': SaaSFeatureEngineer,
        'accuracy_score': accuracy_score,
        'precision_score': precision_score,
        'recall_score': recall_score,
        'f1_score': f1_score,
        'roc_auc_score': roc_auc_score,
        'average_precision_score': average_precision_score,
        'confusion_matrix': confusion_matrix,
        'classification_report': classification_report,
        'roc_curve': roc_curve,
        'mutual_info_classif': mutual_info_classif,
        'joblib': joblib,
        'time': time,
        'sys': sys,
        'os': os,
        'json': json,
        'math': __import__('math'),
        'Path': Path,
        'datetime': datetime,
        'timedelta': timedelta,
        'display': custom_display,
        'RANDOM_STATE': 42
    }

    execution_count = 1
    code_cells_executed = 0
    t_start = time.perf_counter()

    for idx, (cell_type, content) in enumerate(all_cells_def):
        if cell_type == 'markdown':
            cell = nbformat.v4.new_markdown_cell(content)
            nb.cells.append(cell)
        elif cell_type == 'code':
            cell = nbformat.v4.new_code_cell(content)
            current_cell_outputs.clear()
            stdout_buf = io.StringIO()
            eval_result = None

            try:
                with contextlib.redirect_stdout(stdout_buf):
                    tree = ast.parse(content)
                    if tree.body and isinstance(tree.body[-1], ast.Expr):
                        last_expr = tree.body.pop()
                        if tree.body:
                            exec(compile(tree, filename="<ast>", mode="exec"), exec_globals)
                        eval_expr = ast.Expression(last_expr.value)
                        eval_result = eval(compile(eval_expr, filename="<ast>", mode="eval"), exec_globals)
                    else:
                        exec(content, exec_globals)

                for cls_name in ['safe_divide', 'GroupRelativeFeatureLearner', 'ArchetypeDistanceEngineer', 'NumericalFeatureEngineer', 'SaaSFeatureEngineer']:
                    if cls_name in exec_globals:
                        setattr(builtins, cls_name, exec_globals[cls_name])
                        setattr(sys.modules['__main__'], cls_name, exec_globals[cls_name])

                stdout_str = stdout_buf.getvalue()
                if stdout_str:
                    current_cell_outputs.insert(0, nbformat.v4.new_output(
                        output_type="stream",
                        name="stdout",
                        text=stdout_str
                    ))

                fig_nums = plt.get_fignums()
                if fig_nums:
                    for fnum in fig_nums:
                        fig = plt.figure(fnum)
                        img_buf = io.BytesIO()
                        fig.savefig(img_buf, format='png', bbox_inches='tight', dpi=100)
                        img_buf.seek(0)
                        b64_png = base64.b64encode(img_buf.getvalue()).decode('utf-8')
                        current_cell_outputs.append(nbformat.v4.new_output(
                            output_type="display_data",
                            data={
                                "image/png": b64_png,
                                "text/plain": f"<Figure size {fig.get_size_inches()[0]*100}x{fig.get_size_inches()[1]*100} with {len(fig.axes)} Axes>"
                            },
                            metadata={}
                        ))
                    plt.close('all')

                if eval_result is not None:
                    if isinstance(eval_result, pd.DataFrame):
                        html_repr = eval_result.to_html(max_rows=25, max_cols=25, notebook=True)
                        text_repr = eval_result.to_string(max_rows=25, max_cols=25)
                        current_cell_outputs.append(nbformat.v4.new_output(
                            output_type="execute_result",
                            execution_count=execution_count,
                            data={"text/html": html_repr, "text/plain": text_repr},
                            metadata={}
                        ))
                    elif isinstance(eval_result, pd.Series):
                        html_repr = eval_result.to_frame().to_html(max_rows=25, max_cols=25, notebook=True)
                        text_repr = eval_result.to_string(max_rows=25)
                        current_cell_outputs.append(nbformat.v4.new_output(
                            output_type="execute_result",
                            execution_count=execution_count,
                            data={"text/html": html_repr, "text/plain": text_repr},
                            metadata={}
                        ))
                    elif hasattr(eval_result, '_repr_html_'):
                        html_snippet = eval_result._repr_html_()
                        current_cell_outputs.append(nbformat.v4.new_output(
                            output_type="execute_result",
                            execution_count=execution_count,
                            data={"text/html": html_snippet, "text/plain": repr(eval_result)},
                            metadata={}
                        ))
                    else:
                        current_cell_outputs.append(nbformat.v4.new_output(
                            output_type="execute_result",
                            execution_count=execution_count,
                            data={"text/plain": repr(eval_result)},
                            metadata={}
                        ))

                cell.execution_count = execution_count
                cell.outputs = list(current_cell_outputs)
                execution_count += 1
                code_cells_executed += 1

            except Exception as e:
                print(f"\n[FATAL ERROR] Executing cell #{idx} failed: {e}")
                print("--- Cell Content Preview ---")
                try:
                    print(content[:500])
                except Exception:
                    print(content[:500].encode('ascii', errors='backslashreplace').decode('ascii'))
                print("----------------------------")
                raise e

            nb.cells.append(cell)

    t_elapsed = time.perf_counter() - t_start
    print("-" * 80)
    print(f"Assembly & Execution Complete in {t_elapsed:.2f}s:")
    print(f"  * Total Notebook Cells : {len(nb.cells)}")
    print(f"  * Executed Code Cells  : {code_cells_executed}")

    print("Validating notebook structure with nbformat...")
    nbformat.validate(nb)
    print("SUCCESS: Notebook passed nbformat schema validation!")

    out_paths = [
        r"d:\data_science_course_26\Week_8_Day_51_Advanced_Numerical_Feature_Engineering.ipynb",
        r"d:\data_science_course_26\week_08\Week_8_Day_51_Advanced_Numerical_Feature_Engineering.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 8 DAY 51 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
