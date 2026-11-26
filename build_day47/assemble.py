"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 7 Day 47
Phase 5: Advanced Missing Data, Outlier Treatment & Data Quality
"""
import sys
import os
import io
import time
import base64
import contextlib
import ast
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
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2, chi2_contingency, skew
import sklearn
from sklearn import set_config
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    OneHotEncoder, OrdinalEncoder, FunctionTransformer
)
from sklearn.impute import SimpleImputer, MissingIndicator, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression, BayesianRidge
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, roc_auc_score, classification_report

import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

import part01_objectives_missingness_theory
import part02_master_dataset_audit_patterns
import part03_deletion_and_imputation_techniques
import part04_outlier_detection_and_treatment
import part05_multivariate_outliers_data_quality
import part06_workflow_architecture_master_project
import part07_exercises_missing_data_imputation
import part08_exercises_outliers_data_validation
import part09_scenarios_challenges_debugging
import part10_interviews_decisions_exam_mental_models

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 47 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("=" * 80)

    modules = [
        ("Part 01: Objectives & Missingness Theory (Sec 1-3)", part01_objectives_missingness_theory),
        ("Part 02: Master 50k Dataset, Audit & Patterns (Sec 4-9)", part02_master_dataset_audit_patterns),
        ("Part 03: Deletion & Advanced Imputation (Sec 10-19)", part03_deletion_and_imputation_techniques),
        ("Part 04: Outlier Detection & Treatment (Sec 20-30)", part04_outlier_detection_and_treatment),
        ("Part 05: Multivariate Outliers & Data Quality (Sec 31-42)", part05_multivariate_outliers_data_quality),
        ("Part 06: Workflow Architecture & Master Project (Sec 43-51)", part06_workflow_architecture_master_project),
        ("Part 07: Exercises 1-18 (Missing & Imputation) (Sec 52)", part07_exercises_missing_data_imputation),
        ("Part 08: Exercises 19-45 (Outliers & Validation) (Sec 52)", part08_exercises_outliers_data_validation),
        ("Part 09: Scenarios, Challenges & Debugging (Sec 53-55)", part09_scenarios_challenges_debugging),
        ("Part 10: Interviews, Decisions, 50 Mistakes, Exam & Mental Models (Sec 56-65)", part10_interviews_decisions_exam_mental_models)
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
            "version": "3.11.0"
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
        'mahalanobis': mahalanobis,
        'chi2': chi2,
        'chi2_contingency': chi2_contingency,
        'skew': skew,
        'sklearn': sklearn,
        'set_config': set_config,
        'train_test_split': train_test_split,
        'StandardScaler': StandardScaler,
        'MinMaxScaler': MinMaxScaler,
        'RobustScaler': RobustScaler,
        'OneHotEncoder': OneHotEncoder,
        'OrdinalEncoder': OrdinalEncoder,
        'FunctionTransformer': FunctionTransformer,
        'SimpleImputer': SimpleImputer,
        'MissingIndicator': MissingIndicator,
        'KNNImputer': KNNImputer,
        'enable_iterative_imputer': enable_iterative_imputer,
        'IterativeImputer': IterativeImputer,
        'ColumnTransformer': ColumnTransformer,
        'Pipeline': Pipeline,
        'LogisticRegression': LogisticRegression,
        'LinearRegression': LinearRegression,
        'BayesianRidge': BayesianRidge,
        'IsolationForest': IsolationForest,
        'NearestNeighbors': NearestNeighbors,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'mean_absolute_error': mean_absolute_error,
        'root_mean_squared_error': root_mean_squared_error,
        'roc_auc_score': roc_auc_score,
        'classification_report': classification_report,
        'time': time,
        'sys': sys,
        'os': os,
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
        r"d:\data_science_course_26\Week_7_Day_47_Advanced_Missing_Data_Outliers_Data_Quality.ipynb",
        r"d:\data_science_course_26\week_07\Week_7_Day_47_Advanced_Missing_Data_Outliers_Data_Quality.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 7 DAY 47 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
