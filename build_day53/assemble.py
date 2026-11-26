"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 8 Day 53
Phase 6: Feature Engineering — DAY 53: Advanced Time-Based & Temporal Feature Engineering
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
from sklearn.model_selection import TimeSeriesSplit, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report, roc_curve
)
import joblib
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

# Top-level class definition for pickle and scope compatibility
class TemporalFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        datetime_col: str = 'transaction_datetime',
        registration_col: str = 'registration_date',
        include_calendar: bool = True,
        include_cyclical: bool = True,
        include_tenure: bool = True,
        include_intraday: bool = True
    ):
        self.datetime_col = datetime_col
        self.registration_col = registration_col
        self.include_calendar = include_calendar
        self.include_cyclical = include_cyclical
        self.include_tenure = include_tenure
        self.include_intraday = include_intraday
        self.fitted_max_date_ = None
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.datetime_col in X_df.columns:
            self.fitted_max_date_ = pd.to_datetime(X_df[self.datetime_col]).max()
        return self
        
    def transform(self, X):
        X_df = (X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)).copy()
        out_df = pd.DataFrame(index=X_df.index)
        
        if self.datetime_col not in X_df.columns:
            return out_df
            
        dt_series = pd.to_datetime(X_df[self.datetime_col])
        dt = dt_series.dt
        
        # 1. Calendar Components
        if self.include_calendar:
            out_df['year'] = dt.year.astype(np.int16)
            out_df['quarter'] = dt.quarter.astype(np.int8)
            out_df['month'] = dt.month.astype(np.int8)
            out_df['day'] = dt.day.astype(np.int8)
            out_df['dayofweek'] = dt.dayofweek.astype(np.int8)
            out_df['dayofyear'] = dt.dayofyear.astype(np.int16)
            out_df['is_weekend'] = (dt.dayofweek >= 5).astype(np.int8)
            out_df['is_month_end'] = dt.is_month_end.astype(np.int8)
            out_df['is_quarter_end'] = dt.is_quarter_end.astype(np.int8)
            out_df['month_progress'] = np.round((dt.day - 1) / (dt.days_in_month - 1).clip(lower=1), 4).astype(np.float32)
            
        # 2. Cyclical Encodings
        if self.include_cyclical:
            m_rad = 2 * np.pi * (dt.month - 1) / 12.0
            out_df['month_sin'] = np.round(np.sin(m_rad), 6).astype(np.float32)
            out_df['month_cos'] = np.round(np.cos(m_rad), 6).astype(np.float32)
            
            dow_rad = 2 * np.pi * dt.dayofweek / 7.0
            out_df['dayofweek_sin'] = np.round(np.sin(dow_rad), 6).astype(np.float32)
            out_df['dayofweek_cos'] = np.round(np.cos(dow_rad), 6).astype(np.float32)
            
        # 3. Intraday Dynamics
        if self.include_intraday:
            out_df['hour'] = dt.hour.astype(np.int8)
            out_df['is_business_hours'] = ((dt.dayofweek < 5) & (dt.hour >= 9) & (dt.hour < 17)).astype(np.int8)
            h_rad = 2 * np.pi * dt.hour / 24.0
            out_df['hour_sin'] = np.round(np.sin(h_rad), 6).astype(np.float32)
            out_df['hour_cos'] = np.round(np.cos(h_rad), 6).astype(np.float32)
            
        # 4. Point-in-Time Tenure
        if self.include_tenure and self.registration_col in X_df.columns:
            reg_series = pd.to_datetime(X_df[self.registration_col])
            tenure_days = np.maximum(0.0, (dt_series - reg_series).dt.total_seconds() / 86400.0)
            out_df['tenure_days'] = np.round(tenure_days, 1).astype(np.float32)
            out_df['tenure_months'] = np.round(tenure_days / 30.4375, 2).astype(np.float32)
            
        return out_df

# Import modular day parts
import part01_foundations_dataset_and_audit
import part02_calendar_cyclical_and_hours
import part03_durations_recency_and_lags
import part04_rolling_expanding_and_trends
import part05_frequency_rfm_and_sequences
import part06_resampling_timezones_and_quality
import part07_leakage_splits_and_validation
import part08_model_experiments_and_ablation
import part09_reusable_functions_and_transformer
import part10_debugging_and_leakage_labs
import part11_case_studies_and_interview_prep
import part12_practice_exercises_50
import part13_challenges_and_master_project
import part14_mistakes_mastery_test_cheatsheet

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 53 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("Week 8 — Day 53: Advanced Time-Based & Temporal Feature Engineering")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations, Dataset & Audit", part01_foundations_dataset_and_audit),
        ("Part 02: Calendar, Cyclical & Intraday", part02_calendar_cyclical_and_hours),
        ("Part 03: Durations, Tenure, Recency & Lags", part03_durations_recency_and_lags),
        ("Part 04: Rolling, Expanding, Trend & Volatility", part04_rolling_expanding_and_trends),
        ("Part 05: RFM System, Frequency & Sequences", part05_frequency_rfm_and_sequences),
        ("Part 06: Resampling, Timezones & Quality Audit", part06_resampling_timezones_and_quality),
        ("Part 07: Temporal Leakage, Splits & Validation", part07_leakage_splits_and_validation),
        ("Part 08: Model Experiments, Ablation & Importance", part08_model_experiments_and_ablation),
        ("Part 09: Reusable Transformer & Pipeline", part09_reusable_functions_and_transformer),
        ("Part 10: 20 Debugging Labs & 15 Leakage Scenarios", part10_debugging_and_leakage_labs),
        ("Part 11: 5 Case Studies & 40 Interview Questions", part11_case_studies_and_interview_prep),
        ("Part 12: 50 Graded Practice Exercises", part12_practice_exercises_50),
        ("Part 13: 10 Challenges, Master Project & Scorecard", part13_challenges_and_master_project),
        ("Part 14: 20 Mistakes, Mastery Test, Cheat Sheet & Preview", part14_mistakes_mastery_test_cheatsheet)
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
        'TimeSeriesSplit': TimeSeriesSplit,
        'KFold': KFold,
        'StandardScaler': StandardScaler,
        'LogisticRegression': LogisticRegression,
        'RandomForestClassifier': RandomForestClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'TemporalFeatureEngineer': TemporalFeatureEngineer,
        'accuracy_score': accuracy_score,
        'precision_score': precision_score,
        'recall_score': recall_score,
        'f1_score': f1_score,
        'roc_auc_score': roc_auc_score,
        'average_precision_score': average_precision_score,
        'confusion_matrix': confusion_matrix,
        'classification_report': classification_report,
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
        'SEED': 42
    }

    setattr(builtins, 'TemporalFeatureEngineer', TemporalFeatureEngineer)
    setattr(sys.modules['__main__'], 'TemporalFeatureEngineer', TemporalFeatureEngineer)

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

                if 'TemporalFeatureEngineer' in exec_globals:
                    setattr(builtins, 'TemporalFeatureEngineer', exec_globals['TemporalFeatureEngineer'])
                    setattr(sys.modules['__main__'], 'TemporalFeatureEngineer', exec_globals['TemporalFeatureEngineer'])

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
        r"d:\data_science_course_26\Week_8_Day_53_Advanced_Time_Based_Temporal_Feature_Engineering.ipynb",
        r"d:\data_science_course_26\week_08\Week_8_Day_53_Advanced_Time_Based_Temporal_Feature_Engineering.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 8 DAY 53 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
