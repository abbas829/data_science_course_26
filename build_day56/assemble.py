"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 8 Day 56
Curriculum: Data Science and Machine Learning
Week 8, Day 56: Feature Selection & Complete Feature Engineering Capstone
"""
import sys
import os
import io
import time
import base64
import contextlib
import ast
import json
import math
import builtins
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Union, Any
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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    SelectPercentile,
    f_classif,
    chi2,
    mutual_info_classif,
    RFE,
    RFECV,
    SequentialFeatureSelector,
    SelectFromModel
)
from sklearn.linear_model import LogisticRegression, LinearRegression, ElasticNet
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    log_loss, brier_score_loss, precision_recall_curve, roc_curve
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import nbformat

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

# Top-level class definitions for pickle/scope compatibility
class CapstoneFeatureExpander(BaseEstimator, TransformerMixin):
    """
    Engineers domain ratios, cyclical temporal harmonics, and interactions.
    Strictly point-in-time correct; operates purely on inputs available at t_0.
    """
    def __init__(self, epsilon: float = 1e-4):
        self.epsilon = epsilon
        
    def fit(self, X: pd.DataFrame, y=None):
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input X must be a pandas DataFrame")
            
        X_out = X.copy()
        
        # 1. Domain Numerical Ratios
        X_out['amount_to_avg_ratio'] = (X_out['amount'] / (X_out['historical_avg_amount'] + self.epsilon)).round(3)
        X_out['amount_to_income_ratio'] = (X_out['amount'] / (X_out['customer_income'] / 12.0 + self.epsilon)).round(5)
        X_out['amount_deviation'] = (X_out['amount'] - X_out['historical_avg_amount']).round(2)
        
        # 2. Temporal Harmonics (Sine/Cosine Cyclical Encodings)
        hour = X_out['hour_of_day']
        X_out['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0).round(4)
        X_out['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0).round(4)
        X_out['is_night'] = ((hour >= 0) & (hour <= 5)).astype(int)
        
        # 3. High-Risk Velocity Interactions
        X_out['velocity_risk'] = (X_out['amount'] / (X_out['time_since_prev_txn_hours'] + 0.1)).round(3)
        X_out['night_amount_interaction'] = (X_out['amount'] * X_out['is_night']).round(2)
        X_out['night_ratio_interaction'] = (X_out['amount_to_avg_ratio'] * X_out['is_night']).round(3)
        
        # 4. Non-Linear Polynomial Terms
        X_out['log_amount'] = np.log1p(np.maximum(0, X_out['amount'])).round(3)
        X_out['log_tenure'] = np.log1p(np.maximum(0, X_out['account_tenure_days'])).round(3)
        
        return X_out

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.freq_maps_ = {col: X[col].value_counts(normalize=True).to_dict() for col in X.columns}
        return self
    def transform(self, X):
        X_out = X.copy()
        for col in X.columns:
            m = self.freq_maps_[col]
            X_out[col] = X_out[col].map(m).fillna(0.0)
        return X_out

class SimpleRatioTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        X_out = X.copy()
        X_out['ratio'] = X_out['num1'] / (X_out['num2'] + 1e-4)
        return X_out

# Import all 13 module builders
import part01_foundations_lifecycle_and_environment
import part02_dataset_and_feature_audit
import part03_filter_selection_variance_correlation
import part04_statistical_and_wrapper_selection
import part05_embedded_selection_and_mixed_data
import part06_staged_selection_and_leakage_safe_pipelines
import part07_model_benchmarking_and_thresholds
import part08_stability_and_end_to_end_capstone
import part09_debugging_lab_20_scenarios
import part10_practice_exercises_50
import part11_challenges_and_case_studies
import part12_interview_questions_40
import part13_best_practices_cheatsheets_mastery

def assemble_and_execute():
    print("=" * 80)
    print("STARTING CAPSTONE ASSEMBLY & EXECUTION: WEEK 8 DAY 56")
    print("=" * 80)
    t_start = time.perf_counter()

    modules = [
        ("Part 01: Foundations & Lifecycle", part01_foundations_lifecycle_and_environment),
        ("Part 02: Dataset & Feature Audit", part02_dataset_and_feature_audit),
        ("Part 03: Variance & Correlation Pruning", part03_filter_selection_variance_correlation),
        ("Part 04: Statistical & Wrapper Selection", part04_statistical_and_wrapper_selection),
        ("Part 05: Embedded Selection & Mixed Data", part05_embedded_selection_and_mixed_data),
        ("Part 06: Staged Selection & Pipelines", part06_staged_selection_and_leakage_safe_pipelines),
        ("Part 07: Benchmarks & Threshold Optimization", part07_model_benchmarking_and_thresholds),
        ("Part 08: Stability & End-to-End Capstone", part08_stability_and_end_to_end_capstone),
        ("Part 09: 20 Debugging & Leakage Scenarios", part09_debugging_lab_20_scenarios),
        ("Part 10: 50 Practice Exercises & Solutions", part10_practice_exercises_50),
        ("Part 11: 10 Challenges & 5 Case Studies", part11_challenges_and_case_studies),
        ("Part 12: 40 Technical Interview Q&A", part12_interview_questions_40),
        ("Part 13: Best Practices, Mastery & Cheat Sheet", part13_best_practices_cheatsheets_mastery)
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

    def custom_display(*args, **kwargs):
        for obj in args:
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
        'StandardScaler': StandardScaler,
        'RobustScaler': RobustScaler,
        'MinMaxScaler': MinMaxScaler,
        'PolynomialFeatures': PolynomialFeatures,
        'OneHotEncoder': OneHotEncoder,
        'SimpleImputer': SimpleImputer,
        'VarianceThreshold': VarianceThreshold,
        'SelectKBest': SelectKBest,
        'SelectPercentile': SelectPercentile,
        'f_classif': f_classif,
        'chi2': chi2,
        'mutual_info_classif': mutual_info_classif,
        'RFE': RFE,
        'RFECV': RFECV,
        'SequentialFeatureSelector': SequentialFeatureSelector,
        'SelectFromModel': SelectFromModel,
        'LogisticRegression': LogisticRegression,
        'LinearRegression': LinearRegression,
        'ElasticNet': ElasticNet,
        'HistGradientBoostingClassifier': HistGradientBoostingClassifier,
        'RandomForestClassifier': RandomForestClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'Pipeline': Pipeline,
        'ColumnTransformer': ColumnTransformer,
        'CapstoneFeatureExpander': CapstoneFeatureExpander,
        'FrequencyEncoder': FrequencyEncoder,
        'SimpleRatioTransformer': SimpleRatioTransformer,
        'StratifiedKFold': StratifiedKFold,
        'TimeSeriesSplit': TimeSeriesSplit,
        'train_test_split': train_test_split,
        'cross_val_score': cross_val_score,
        'permutation_importance': permutation_importance,
        'accuracy_score': accuracy_score,
        'precision_score': precision_score,
        'recall_score': recall_score,
        'f1_score': f1_score,
        'roc_auc_score': roc_auc_score,
        'average_precision_score': average_precision_score,
        'confusion_matrix': confusion_matrix,
        'classification_report': classification_report,
        'log_loss': log_loss,
        'brier_score_loss': brier_score_loss,
        'precision_recall_curve': precision_recall_curve,
        'roc_curve': roc_curve,
        'joblib': joblib,
        'time': time,
        'sys': sys,
        'os': os,
        'json': json,
        'math': math,
        'Path': Path,
        'datetime': datetime,
        'timedelta': timedelta,
        'display': custom_display,
        'GLOBAL_SEED': 42,
        'Any': Any,
        'Dict': Dict,
        'List': List,
        'Tuple': Tuple,
        'Optional': Optional,
        'Union': Union
    }

    setattr(builtins, 'CapstoneFeatureExpander', CapstoneFeatureExpander)
    setattr(sys.modules['__main__'], 'CapstoneFeatureExpander', CapstoneFeatureExpander)
    setattr(builtins, 'FrequencyEncoder', FrequencyEncoder)
    setattr(sys.modules['__main__'], 'FrequencyEncoder', FrequencyEncoder)
    setattr(builtins, 'SimpleRatioTransformer', SimpleRatioTransformer)
    setattr(sys.modules['__main__'], 'SimpleRatioTransformer', SimpleRatioTransformer)

    execution_count = 1
    code_cells_executed = 0

    print("Beginning notebook execution loop...")
    for idx, (cell_type, content) in enumerate(all_cells_def, start=1):
        if cell_type == "markdown":
            nb.cells.append(nbformat.v4.new_markdown_cell(content))
        elif cell_type == "code":
            cell = nbformat.v4.new_code_cell(content)
            current_cell_outputs = []
            stdout_buf = io.StringIO()
            print(f"Executing code cell #{code_cells_executed + 1} (total cell #{idx})...")

            try:
                parsed_ast = ast.parse(content)
                eval_result = None

                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stdout_buf):
                    if parsed_ast.body and isinstance(parsed_ast.body[-1], ast.Expr):
                        exec_body = ast.Module(body=parsed_ast.body[:-1], type_ignores=[])
                        exec(compile(exec_body, filename="<ast>", mode="exec"), exec_globals)
                        last_expr = parsed_ast.body[-1]
                        eval_expr = ast.Expression(last_expr.value)
                        eval_result = eval(compile(eval_expr, filename="<ast>", mode="eval"), exec_globals)
                    else:
                        exec(content, exec_globals)

                for cls_name in ['CapstoneFeatureExpander', 'FrequencyEncoder', 'SimpleRatioTransformer']:
                    if cls_name in exec_globals and isinstance(exec_globals[cls_name], type):
                        exec_globals[cls_name].__module__ = '__main__'
                        setattr(builtins, cls_name, exec_globals[cls_name])
                        setattr(sys.modules['__main__'], cls_name, exec_globals[cls_name])

                stdout_str = stdout_buf.getvalue()
                if stdout_str:
                    current_cell_outputs.insert(0, nbformat.v4.new_output(
                        output_type="stream",
                        name="stdout",
                        text=stdout_str
                    ))

                # Capture Matplotlib Figures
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
                print(f"\\n[FATAL ERROR] Executing cell #{idx} failed: {e}")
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
        r"d:\data_science_course_26\Week_8_Day_56_Feature_Selection_and_Complete_Feature_Engineering_Capstone.ipynb",
        r"d:\data_science_course_26\week_08\Week_8_Day_56_Feature_Selection_and_Complete_Feature_Engineering_Capstone.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 8 DAY 56 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
