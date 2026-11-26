"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 8 Day 50
Phase 6: Feature Engineering — DAY 50: Feature Engineering Fundamentals, Feature Creation & Domain-Based Features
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
import seaborn as sns
import scipy
from scipy import stats
import sklearn
from sklearn import set_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.inspection import permutation_importance
import joblib
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

# Top-level class definitions for pickle compatibility
def safe_ratio(numerator, denominator, fill_value=0.0, eps=1e-7, clip_bounds=(None, None)):
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    if num.ndim == 0 and den.ndim == 0:
        if np.isnan(num) or np.isnan(den) or abs(den) <= eps:
            val = fill_value
        else:
            val = num / den
            if np.isinf(val) or np.isnan(val):
                val = fill_value
            lower, upper = clip_bounds
            if lower is not None or upper is not None:
                val = np.clip(val, lower, upper)
        return float(val)
    num, den = np.broadcast_arrays(num, den)
    with np.errstate(divide='ignore', invalid='ignore'):
        valid_mask = (~np.isnan(num)) & (~np.isnan(den)) & (np.abs(den) > eps)
        result = np.full_like(num, fill_value=fill_value, dtype=float)
        result[valid_mask] = num[valid_mask] / den[valid_mask]
        result[np.isinf(result) | np.isnan(result)] = fill_value
        lower, upper = clip_bounds
        if lower is not None or upper is not None:
            result = np.clip(result, a_min=lower, a_max=upper)
    if isinstance(numerator, pd.Series):
        return pd.Series(result, index=numerator.index, name=numerator.name)
    return result

class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, reference_date='2026-09-30', eps=1e-7):
        self.reference_date = reference_date
        self.eps = eps
        self.feature_names_out_ = None
        self.city_freq_map_ = {}
        self.global_city_freq_ = 0.0

    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if 'city' in X_df.columns:
            counts = X_df['city'].value_counts(normalize=True)
            self.city_freq_map_ = counts.to_dict()
            self.global_city_freq_ = float(counts.min() if not counts.empty else 0.0)
        return self

    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        ref_dt = pd.to_datetime(self.reference_date)
        
        if 'debt' in X_df.columns and 'annual_income' in X_df.columns:
            X_df['debt_to_income_ratio'] = safe_ratio(X_df['debt'], X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 10.0))
            X_df['loan_to_income_ratio'] = safe_ratio(X_df.get('loan_amount', 0), X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 15.0))
            X_df['total_debt_exposure'] = X_df['debt'] + X_df.get('loan_amount', 0)
            
        if 'monthly_spend' in X_df.columns and 'annual_income' in X_df.columns:
            X_df['spend_to_income_ratio'] = safe_ratio(X_df['monthly_spend'] * 12.0, X_df['annual_income'], eps=self.eps, clip_bounds=(0.0, 5.0))
            
        if 'account_balance' in X_df.columns and 'monthly_spend' in X_df.columns:
            X_df['liquidity_runway_months'] = safe_ratio(X_df['account_balance'], X_df['monthly_spend'], eps=self.eps, clip_bounds=(0.0, 120.0))
            
        if 'account_age_months' in X_df.columns:
            tenure_yr = safe_ratio(X_df['account_age_months'], 12.0, fill_value=0.1, eps=self.eps)
            if 'num_transactions' in X_df.columns:
                X_df['transactions_per_month'] = safe_ratio(X_df['num_transactions'], X_df['account_age_months'], eps=self.eps, clip_bounds=(0.0, 50.0))
            if 'late_payments' in X_df.columns:
                X_df['late_payment_rate'] = safe_ratio(X_df['late_payments'], tenure_yr, eps=self.eps, clip_bounds=(0.0, 24.0))
            if 'support_calls' in X_df.columns:
                X_df['support_calls_per_month'] = safe_ratio(X_df['support_calls'], X_df['account_age_months'], eps=self.eps, clip_bounds=(0.0, 5.0))
                
        if 'late_payments' in X_df.columns:
            X_df['has_late_payment'] = (X_df['late_payments'] > 0).astype(int)
        if 'complaints' in X_df.columns:
            X_df['has_complaint'] = (X_df['complaints'] > 0).astype(int)
        if 'credit_score' in X_df.columns:
            X_df['low_credit_score_flag'] = (X_df['credit_score'] < 580).astype(int)
        if 'debt_to_income_ratio' in X_df.columns:
            X_df['high_debt_flag'] = (X_df['debt_to_income_ratio'] >= 0.43).astype(int)
            
        if 'signup_date' in X_df.columns:
            s_dates = pd.to_datetime(X_df['signup_date'], errors='coerce')
            tenure_days = (ref_dt - s_dates).dt.days.clip(lower=1)
            X_df['customer_tenure_days'] = tenure_days
            X_df['signup_year'] = s_dates.dt.year.fillna(2020).astype(int)
            
            if 'last_activity_date' in X_df.columns:
                l_dates = pd.to_datetime(X_df['last_activity_date'], errors='coerce')
                recency_days = (ref_dt - l_dates).dt.days.clip(lower=0)
                X_df['days_since_last_activity'] = recency_days
                X_df['activity_recency_ratio'] = safe_ratio(recency_days, tenure_days, eps=self.eps, clip_bounds=(0.0, 1.0))

        if 'city' in X_df.columns:
            X_df['city_frequency'] = X_df['city'].map(self.city_freq_map_).fillna(self.global_city_freq_)
            
        if 'annual_income' in X_df.columns and 'credit_score' in X_df.columns:
            X_df['income_x_credit_score'] = X_df['annual_income'] * X_df['credit_score']
            
        drop_cols = ['customer_id', 'signup_date', 'last_activity_date']
        X_df = X_df.drop(columns=[c for c in drop_cols if c in X_df.columns], errors='ignore')
        
        self.feature_names_out_ = np.array(X_df.columns, dtype=object)
        return X_df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

class SafeRatioFeatureCreator(BaseEstimator, TransformerMixin):
    def __init__(self, num_col_idx=0, den_col_idx=1, fill_val=0.0):
        self.num_col_idx = num_col_idx
        self.den_col_idx = den_col_idx
        self.fill_val = fill_val

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_mat = np.asarray(X, dtype=float)
        num = X_mat[:, self.num_col_idx]
        den = X_mat[:, self.den_col_idx]
        ratio = safe_ratio(num, den, fill_value=self.fill_val)
        return np.column_stack([X_mat, ratio])

class SaaSFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, ref_date='2026-09-30'):
        self.ref_date = pd.to_datetime(ref_date)
        self.feature_names_ = None

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()
        df['seat_utilization_ratio'] = safe_ratio(df['active_seats'], df['licensed_seats'], clip_bounds=(0.0, 2.0))
        df['unresolved_ticket_ratio'] = safe_ratio(df['unresolved_tickets'], df['support_tickets_raised'], clip_bounds=(0.0, 1.0))
        df['mrr_per_active_seat'] = safe_ratio(df['monthly_recurring_revenue'], df['active_seats'], clip_bounds=(0.0, 5000.0))
        df['api_calls_per_seat'] = safe_ratio(df['api_calls_last_30d'], df['active_seats'], clip_bounds=(0.0, 100000.0))
        
        last_log = pd.to_datetime(df['last_login_date'], errors='coerce')
        df['days_since_last_login'] = (self.ref_date - last_log).dt.days.clip(lower=0)
        df['severe_underutilization_flag'] = (df['seat_utilization_ratio'] < 0.40).astype(int)
        df['has_past_due_billing'] = (df['past_due_invoices'] > 0).astype(int)
        df['promoter_account_flag'] = (df['nps_score'] >= 8.5).astype(int)
        df['inactive_x_unresolved'] = df['days_since_last_login'] * df['unresolved_ticket_ratio']
        
        drop_cols = ['account_id', 'contract_start_date', 'last_login_date']
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
        self.feature_names_ = np.array(df.columns, dtype=object)
        return df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_

import part01_foundations_mental_model
import part02_master_dataset_and_baseline
import part03_mathematical_financial_behavioral
import part04_date_recency_frequency_group
import part05_interactions_pandas_quality
import part06_ablation_importance_redundancy
import part07_pipeline_transformer_automation
import part08_master_project
import part09_exercises_batch1
import part10_exercises_batch2
import part11_challenges_and_interviews
import part12_exam_mastery_capstone

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 50 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations & Mental Model (Sec 1-5)", part01_foundations_mental_model),
        ("Part 02: Master Dataset & Baseline Benchmark (Sec 6-7)", part02_master_dataset_and_baseline),
        ("Part 03: Mathematical, Financial & Behavioral Features (Sec 8-16)", part03_mathematical_financial_behavioral),
        ("Part 04: Date, Recency, Frequency & Group Aggregations (Sec 17-22)", part04_date_recency_frequency_group),
        ("Part 05: Interactions, Pandas Patterns & Quality (Sec 23-31)", part05_interactions_pandas_quality),
        ("Part 06: Model Lift, Ablation Study & Feature Importance (Sec 32-36)", part06_ablation_importance_redundancy),
        ("Part 07: Pipeline Transformers, Unit Tests & Debugging (Sec 37-45)", part07_pipeline_transformer_automation),
        ("Part 08: Master Project 12-Stage Pipeline (Sec 46)", part08_master_project),
        ("Part 09: 50 Practice Exercises Batch 1 (Ex 1-25) (Sec 47)", part09_exercises_batch1),
        ("Part 10: 50 Practice Exercises Batch 2 (Ex 26-50) (Sec 47)", part10_exercises_batch2),
        ("Part 11: 20 Challenges & 30 Technical Interviews (Sec 48-49)", part11_challenges_and_interviews),
        ("Part 12: SaaS Exam, Checklist, Mastery Test & Progression (Sec 50-55)", part12_exam_mastery_capstone)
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
        'sns': sns,
        'scipy': scipy,
        'stats': stats,
        'sklearn': sklearn,
        'set_config': set_config,
        'train_test_split': train_test_split,
        'StratifiedKFold': StratifiedKFold,
        'cross_val_score': cross_val_score,
        'StandardScaler': StandardScaler,
        'OneHotEncoder': OneHotEncoder,
        'PolynomialFeatures': PolynomialFeatures,
        'FunctionTransformer': FunctionTransformer,
        'SimpleImputer': SimpleImputer,
        'ColumnTransformer': ColumnTransformer,
        'Pipeline': Pipeline,
        'LogisticRegression': LogisticRegression,
        'HistGradientBoostingClassifier': HistGradientBoostingClassifier,
        'RandomForestClassifier': RandomForestClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'safe_ratio': safe_ratio,
        'CustomerFeatureEngineer': CustomerFeatureEngineer,
        'SafeRatioFeatureCreator': SafeRatioFeatureCreator,
        'SaaSFeatureEngineer': SaaSFeatureEngineer,
        'accuracy_score': accuracy_score,
        'precision_score': precision_score,
        'recall_score': recall_score,
        'f1_score': f1_score,
        'roc_auc_score': roc_auc_score,
        'confusion_matrix': confusion_matrix,
        'classification_report': classification_report,
        'roc_curve': roc_curve,
        'permutation_importance': permutation_importance,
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

    import builtins
    for cls_name in ['CustomerFeatureEngineer', 'SafeRatioFeatureCreator', 'SaaSFeatureEngineer', 'safe_ratio']:
        setattr(builtins, cls_name, exec_globals[cls_name])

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

                for cls_name in ['CustomerFeatureEngineer', 'SafeRatioFeatureCreator', 'SaaSFeatureEngineer', 'safe_ratio']:
                    if cls_name in exec_globals:
                        setattr(builtins, cls_name, exec_globals[cls_name])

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
        r"d:\data_science_course_26\Week_8_Day_50_Feature_Engineering_Fundamentals_and_Feature_Creation.ipynb",
        r"d:\data_science_course_26\week_08\Week_8_Day_50_Feature_Engineering_Fundamentals_and_Feature_Creation.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 8 DAY 50 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
