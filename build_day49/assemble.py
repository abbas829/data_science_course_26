"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 7 Day 49
Phase 5: Data Preprocessing — FINAL DAY: Complete Preprocessing Architecture, Leakage Prevention & Production-Ready Pipelines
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
from scipy.stats import skew, kurtosis
import sklearn
from sklearn import set_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, KFold, cross_val_score, cross_validate,
    GridSearchCV, RandomizedSearchCV
)
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    OneHotEncoder, OrdinalEncoder, FunctionTransformer,
    PowerTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import joblib
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

# Module-level definitions for pickle compatibility
class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    def __init__(self, min_frequency=0.01, other_label='Other'):
        self.min_frequency = min_frequency
        self.other_label = other_label
        self.frequent_categories_ = {}
        self.feature_names_in_ = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
            cols = list(X.columns)
            X_mat = X.values
        else:
            X_mat = np.asarray(X, dtype=object)
            cols = [f"cat_{i}" for i in range(X_mat.shape[1])]
            self.feature_names_in_ = np.array(cols, dtype=object)
        for j, col in enumerate(cols):
            series = pd.Series(X_mat[:, j]).dropna().astype(str)
            counts = series.value_counts(normalize=True)
            frequent = set(counts[counts >= self.min_frequency].index)
            self.frequent_categories_[j] = frequent
            self.frequent_categories_[col] = frequent
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            X_mat = X.values
            cols = list(X.columns)
        else:
            X_mat = np.asarray(X, dtype=object)
            cols = list(self.feature_names_in_)
        out = np.empty_like(X_mat, dtype=object)
        for j in range(X_mat.shape[1]):
            frequent = self.frequent_categories_.get(j, set())
            col_data = np.asarray(X_mat[:, j], dtype=object).astype(str)
            out[:, j] = np.where(np.isin(col_data, list(frequent)), col_data, self.other_label)
        return pd.DataFrame(out, columns=cols)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_

class DataQualityGate:
    def __init__(self, expected_columns, required_ranges=None, max_missing_pct=15.0):
        self.expected_columns = set(expected_columns)
        self.required_ranges = required_ranges or {}
        self.max_missing_pct = max_missing_pct
        self.audit_log_ = []

    def evaluate(self, df):
        self.audit_log_ = []
        overall_status = "PASS"
        curr_cols = set(df.columns)
        missing_cols = self.expected_columns - curr_cols
        extra_cols = curr_cols - self.expected_columns
        
        if missing_cols:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Expected Columns Presence",
                                    "Status": "FAIL", "Details": f"Missing required columns: {missing_cols}"})
            overall_status = "FAIL"
        else:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Expected Columns Presence",
                                    "Status": "PASS", "Details": f"All {len(self.expected_columns)} expected columns present."})
            
        if extra_cols:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Unexpected Column Detection",
                                    "Status": "WARNING", "Details": f"Payload contains extra columns: {extra_cols}"})
            if overall_status != "FAIL": overall_status = "WARNING"
            
        if len(df) == 0:
            self.audit_log_.append({"Dimension": "Structural", "Rule": "Non-Empty Row Count",
                                    "Status": "FAIL", "Details": "Input dataframe contains 0 rows."})
            return "FAIL", pd.DataFrame(self.audit_log_)

        null_pcts = (df.isna().sum() / len(df)) * 100
        severe_nulls = null_pcts[null_pcts > self.max_missing_pct]
        if not severe_nulls.empty:
            self.audit_log_.append({"Dimension": "Completeness", "Rule": f"Missingness < {self.max_missing_pct}%",
                                    "Status": "FAIL", "Details": f"Columns exceed null threshold: {severe_nulls.to_dict()}"})
            overall_status = "FAIL"
        else:
            self.audit_log_.append({"Dimension": "Completeness", "Rule": f"Missingness < {self.max_missing_pct}%",
                                    "Status": "PASS", "Details": "All columns within acceptable missingness limits."})

        validity_issues = []
        for col, (min_v, max_v) in self.required_ranges.items():
            if col in df.columns:
                valid_series = df[col].dropna()
                out_of_bounds = (valid_series < min_v) | (valid_series > max_v)
                if out_of_bounds.any():
                    count = out_of_bounds.sum()
                    pct = count / len(df) * 100
                    validity_issues.append(f"{col}: {count} violations ({pct:.2f}%) outside [{min_v}, {max_v}]")
                    
        if validity_issues:
            self.audit_log_.append({"Dimension": "Validity", "Rule": "Numeric Domain Boundaries",
                                    "Status": "WARNING", "Details": "; ".join(validity_issues)})
            if overall_status != "FAIL": overall_status = "WARNING"
        else:
            self.audit_log_.append({"Dimension": "Validity", "Rule": "Numeric Domain Boundaries",
                                    "Status": "PASS", "Details": "All checked numerical columns conform to valid bounds."})

        if 'signup_date' in df.columns and 'last_activity_date' in df.columns:
            try:
                signups = pd.to_datetime(df['signup_date'], errors='coerce')
                last_acts = pd.to_datetime(df['last_activity_date'], errors='coerce')
                date_violations = (last_acts < signups).sum()
                if date_violations > 0:
                    self.audit_log_.append({"Dimension": "Consistency", "Rule": "Temporal Chronology",
                                            "Status": "WARNING", 
                                            "Details": f"{date_violations} records have last_activity_date < signup_date."})
                    if overall_status != "FAIL": overall_status = "WARNING"
                else:
                    self.audit_log_.append({"Dimension": "Consistency", "Rule": "Temporal Chronology",
                                            "Status": "PASS", "Details": "Temporal sequences strictly chronological."})
            except Exception as e:
                self.audit_log_.append({"Dimension": "Consistency", "Rule": "Date Parsing",
                                        "Status": "WARNING", "Details": f"Date parsing encountered errors: {e}"})

        exact_dups = df.duplicated().sum()
        if exact_dups > 0:
            self.audit_log_.append({"Dimension": "Uniqueness", "Rule": "Zero Exact Duplicates",
                                    "Status": "WARNING", "Details": f"Detected {exact_dups} exact duplicate rows."})
            if overall_status != "FAIL": overall_status = "WARNING"
        else:
            self.audit_log_.append({"Dimension": "Uniqueness", "Rule": "Zero Exact Duplicates",
                                    "Status": "PASS", "Details": "No duplicate rows detected."})
            
        return overall_status, pd.DataFrame(self.audit_log_)

import part01_foundations_dataset_audit
import part02_architecture_and_leakage
import part03_pipeline_construction
import part04_cv_tuning_comparison
import part05_production_engineering
import part06_master_project
import part07_exercises_batch1
import part08_exercises_batch2
import part09_labs_debugging
import part10_interviews_and_scenarios
import part11_exam_checklists_capstone

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 49 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations & 65k Dataset Audit (Sec 1-7)", part01_foundations_dataset_audit),
        ("Part 02: Architecture & Leakage Prevention (Sec 8-15)", part02_architecture_and_leakage),
        ("Part 03: Pipeline Construction (Sec 16-23)", part03_pipeline_construction),
        ("Part 04: Cross-Validation, Tuning & Comparison (Sec 24-31)", part04_cv_tuning_comparison),
        ("Part 05: Production Engineering & Persistence (Sec 32-43)", part05_production_engineering),
        ("Part 06: Master Project 16-Stage Pipeline (Sec 44-48)", part06_master_project),
        ("Part 07: Exercises Batch 1 (Ex 1-25) (Sec 49)", part07_exercises_batch1),
        ("Part 08: Exercises Batch 2 (Ex 26-50) (Sec 49)", part08_exercises_batch2),
        ("Part 09: Leakage & Debugging Labs (Sec 50 & 51)", part09_labs_debugging),
        ("Part 10: Advanced Interviews & Production Scenarios (Sec 52 & 53)", part10_interviews_and_scenarios),
        ("Part 11: Final Practical Exam, Capstone & Preview (Sec 54-60)", part11_exam_checklists_capstone)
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
        'skew': skew,
        'kurtosis': kurtosis,
        'sklearn': sklearn,
        'set_config': set_config,
        'train_test_split': train_test_split,
        'StratifiedKFold': StratifiedKFold,
        'KFold': KFold,
        'cross_val_score': cross_val_score,
        'cross_validate': cross_validate,
        'GridSearchCV': GridSearchCV,
        'RandomizedSearchCV': RandomizedSearchCV,
        'StandardScaler': StandardScaler,
        'MinMaxScaler': MinMaxScaler,
        'RobustScaler': RobustScaler,
        'OneHotEncoder': OneHotEncoder,
        'OrdinalEncoder': OrdinalEncoder,
        'FunctionTransformer': FunctionTransformer,
        'PowerTransformer': PowerTransformer,
        'SimpleImputer': SimpleImputer,
        'ColumnTransformer': ColumnTransformer,
        'Pipeline': Pipeline,
        'LogisticRegression': LogisticRegression,
        'RidgeClassifier': RidgeClassifier,
        'RandomForestClassifier': RandomForestClassifier,
        'HistGradientBoostingClassifier': HistGradientBoostingClassifier,
        'GradientBoostingClassifier': GradientBoostingClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'RareCategoryGrouper': RareCategoryGrouper,
        'DataQualityGate': DataQualityGate,
        'accuracy_score': accuracy_score,
        'precision_score': precision_score,
        'recall_score': recall_score,
        'f1_score': f1_score,
        'roc_auc_score': roc_auc_score,
        'confusion_matrix': confusion_matrix,
        'classification_report': classification_report,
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
        'RANDOM_STATE': 42,
        'rng': np.random.default_rng(42)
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

                import builtins
                for cls_name in ['RareCategoryGrouper', 'DataQualityGate']:
                    if cls_name in exec_globals:
                        setattr(builtins, cls_name, exec_globals[cls_name])

                # 1. Add stdout stream output
                stdout_str = stdout_buf.getvalue()
                if stdout_str:
                    current_cell_outputs.insert(0, nbformat.v4.new_output(
                        output_type="stream",
                        name="stdout",
                        text=stdout_str
                    ))

                # 2. Add Matplotlib/Seaborn plots if generated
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

                # 3. Add eval_result if returned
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
        r"d:\data_science_course_26\Week_7_Day_49_Complete_Data_Preprocessing_Architecture_and_Pipeline.ipynb",
        r"d:\data_science_course_26\week_07\Week_7_Day_49_Complete_Data_Preprocessing_Architecture_and_Pipeline.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 7 DAY 49 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
