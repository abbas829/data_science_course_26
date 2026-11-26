"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 8 Day 54
Phase 6: Feature Engineering — DAY 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report
)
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
class OutOfFoldGroupTargetEncoder(BaseEstimator, TransformerMixin):
    """Leakage-safe Out-of-Fold Group Target Encoder with Empirical Bayes Smoothing."""
    def __init__(
        self,
        group_cols: Union[str, List[str]],
        target_col: str = 'is_fraud',
        smoothing: float = 20.0,
        n_splits: int = 5,
        random_state: int = 42
    ):
        self.group_cols = [group_cols] if isinstance(group_cols, str) else group_cols
        self.target_col = target_col
        self.smoothing = float(smoothing)
        self.n_splits = n_splits
        self.random_state = random_state
        self.global_mean_: float = 0.0
        self.full_mapping_: Dict[Any, float] = {}

    def _compute_smoothed_rate(self, counts: pd.Series, sums: pd.Series, global_mean: float) -> pd.Series:
        return (sums + (self.smoothing * global_mean)) / (counts + self.smoothing)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OutOfFoldGroupTargetEncoder':
        X_df = X.copy()
        target = y if y is not None else X_df[self.target_col]
        X_df['_target_'] = target.values
        self.global_mean_ = float(target.mean())
        grouped = X_df.groupby(self.group_cols)['_target_']
        grp_counts = grouped.count()
        grp_sums = grouped.sum()
        smoothed_rates = self._compute_smoothed_rate(grp_counts, grp_sums, self.global_mean_)
        self.full_mapping_ = smoothed_rates.to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X.copy()
        out_col_name = f"oof_target_{'_'.join(self.group_cols)}"
        if len(self.group_cols) == 1:
            key_series = X_df[self.group_cols[0]]
            encoded_vals = key_series.map(self.full_mapping_).fillna(self.global_mean_)
        else:
            key_tuples = list(zip(*[X_df[c] for c in self.group_cols]))
            encoded_vals = pd.Series([self.full_mapping_.get(k, self.global_mean_) for k in key_tuples], index=X_df.index)
        return pd.DataFrame({out_col_name: encoded_vals.astype(np.float32)}, index=X_df.index)

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        X_df = X.copy()
        target = y if y is not None else X_df[self.target_col]
        X_df['_target_'] = target.values
        self.fit(X, y)
        out_col_name = f"oof_target_{'_'.join(self.group_cols)}"
        oof_encoded = np.zeros(len(X_df), dtype=np.float32)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for train_idx, val_idx in skf.split(X_df, target):
            fold_train = X_df.iloc[train_idx]
            fold_val = X_df.iloc[val_idx]
            fold_global_mean = float(fold_train['_target_'].mean())
            fold_grouped = fold_train.groupby(self.group_cols)['_target_']
            f_counts = fold_grouped.count()
            f_sums = fold_grouped.sum()
            f_smoothed = self._compute_smoothed_rate(f_counts, f_sums, fold_global_mean)
            f_map = f_smoothed.to_dict()
            if len(self.group_cols) == 1:
                val_keys = fold_val[self.group_cols[0]]
                oof_encoded[val_idx] = val_keys.map(f_map).fillna(fold_global_mean).values.astype(np.float32)
            else:
                val_tuples = list(zip(*[fold_val[c] for c in self.group_cols]))
                oof_encoded[val_idx] = np.array([f_map.get(k, fold_global_mean) for k in val_tuples], dtype=np.float32)
        return pd.DataFrame({out_col_name: oof_encoded}, index=X_df.index)

class EntityFeatureBuilder(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for entity-level aggregation and relative features."""
    def __init__(
        self,
        entity_key: str = 'customer_id',
        numeric_cols: Optional[List[str]] = None,
        agg_funcs: Optional[List[str]] = None,
        compute_relative_for: Optional[str] = 'transaction_amount',
        handle_cold_start: bool = True
    ):
        self.entity_key = entity_key
        self.numeric_cols = numeric_cols if numeric_cols is not None else ['transaction_amount']
        self.agg_funcs = agg_funcs if agg_funcs is not None else ['count', 'mean', 'std', 'max']
        self.compute_relative_for = compute_relative_for
        self.handle_cold_start = handle_cold_start
        self.fitted_entity_stats_: Optional[pd.DataFrame] = None
        self.global_fallbacks_: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y=None) -> 'EntityFeatureBuilder':
        X_df = X.copy()
        agg_dict = {col: self.agg_funcs for col in self.numeric_cols}
        grouped = X_df.groupby(self.entity_key).agg(agg_dict)
        grouped.columns = [f"{self.entity_key}_{c}_{f}" for c, f in grouped.columns]
        std_cols = [c for c in grouped.columns if c.endswith('_std')]
        for c in std_cols:
            grouped[c] = grouped[c].fillna(0.0)
        self.global_fallbacks_ = {}
        for c in grouped.columns:
            if c.endswith('_count'):
                self.global_fallbacks_[c] = 0.0
            elif c.endswith('_std'):
                self.global_fallbacks_[c] = 0.0
            else:
                self.global_fallbacks_[c] = float(grouped[c].mean())
        self.fitted_entity_stats_ = grouped.reset_index()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.fitted_entity_stats_ is None:
            raise RuntimeError("EntityFeatureBuilder must be fitted before calling transform!")
        X_df = X.copy()
        feature_cols = [c for c in self.fitted_entity_stats_.columns if c != self.entity_key]
        merged = X_df[[self.entity_key]].merge(self.fitted_entity_stats_, on=self.entity_key, how='left')
        out_features = pd.DataFrame(index=X_df.index)
        for c in feature_cols:
            fallback = self.global_fallbacks_[c]
            out_features[c] = merged[c].fillna(fallback).astype(np.float32)
        count_col = f"{self.entity_key}_{self.numeric_cols[0]}_count"
        out_features[f'is_unseen_{self.entity_key}'] = (merged[count_col].isna()).astype(np.int8)
        if self.compute_relative_for and self.compute_relative_for in X_df.columns:
            mean_col = f"{self.entity_key}_{self.compute_relative_for}_mean"
            if mean_col in out_features.columns:
                out_features[f'{self.compute_relative_for}_ratio_to_{self.entity_key}_mean'] = (
                    X_df[self.compute_relative_for].values / (out_features[mean_col].values + 1e-5)
                ).round(4).astype(np.float32)
        return out_features

# Import modular day parts
import part01_foundations_dataset_and_model
import part02_groupby_fundamentals_and_aggregations
import part03_group_normalization_and_robust_stats
import part04_entity_feature_tables_and_merging
import part05_target_aggregation_and_smoothing
import part06_point_in_time_and_temporal_aggregations
import part07_feature_store_and_reusable_transformer
import part08_machine_learning_experiments_and_ablation
import part09_debugging_and_leakage_labs
import part10_case_studies_and_interview_prep
import part11_practice_exercises_50
import part12_challenges_and_master_project
import part13_performance_mistakes_mastery_and_cheatsheet

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 54 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("Week 8 — Day 54: Advanced Aggregation, Group-Based & Entity-Level Feature Engineering")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations, Data Model & Dataset", part01_foundations_dataset_and_model),
        ("Part 02: Groupby Mechanics & Named Aggregations", part02_groupby_fundamentals_and_aggregations),
        ("Part 03: Normalization, Robust Moments & Multi-Key", part03_group_normalization_and_robust_stats),
        ("Part 04: Entity Master Tables & Safe Joins", part04_entity_feature_tables_and_merging),
        ("Part 05: Target Aggregation & Empirical Smoothing", part05_target_aggregation_and_smoothing),
        ("Part 06: Point-in-Time, Temporal Windows & Cold Start", part06_point_in_time_and_temporal_aggregations),
        ("Part 07: Feature Store, Transformer & Unit Tests", part07_feature_store_and_reusable_transformer),
        ("Part 08: ML Experiments, Ablation & 11 Visuals", part08_machine_learning_experiments_and_ablation),
        ("Part 09: 20 Debugging Problems & 15 Leakage Scenarios", part09_debugging_and_leakage_labs),
        ("Part 10: 5 Case Studies & 40 Interview Questions", part10_case_studies_and_interview_prep),
        ("Part 11: 50 Hands-On Exercises & Answer Key", part11_practice_exercises_50),
        ("Part 12: 10 Challenges & 22-Step Master Project", part12_challenges_and_master_project),
        ("Part 13: Scalability, Mistakes, Mastery & Cheat Sheet", part13_performance_mistakes_mastery_and_cheatsheet)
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
        'StratifiedKFold': StratifiedKFold,
        'StandardScaler': StandardScaler,
        'LogisticRegression': LogisticRegression,
        'RandomForestClassifier': RandomForestClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'OutOfFoldGroupTargetEncoder': OutOfFoldGroupTargetEncoder,
        'EntityFeatureBuilder': EntityFeatureBuilder,
        'accuracy_score': accuracy_score,
        'precision_score': precision_score,
        'recall_score': recall_score,
        'f1_score': f1_score,
        'roc_auc_score': roc_auc_score,
        'average_precision_score': average_precision_score,
        'confusion_matrix': confusion_matrix,
        'classification_report': classification_report,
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
        'SEED': 42,
        'Any': Any,
        'Dict': Dict,
        'List': List,
        'Tuple': Tuple,
        'Optional': Optional,
        'Union': Union
    }

    setattr(builtins, 'OutOfFoldGroupTargetEncoder', OutOfFoldGroupTargetEncoder)
    setattr(sys.modules['__main__'], 'OutOfFoldGroupTargetEncoder', OutOfFoldGroupTargetEncoder)
    setattr(builtins, 'EntityFeatureBuilder', EntityFeatureBuilder)
    setattr(sys.modules['__main__'], 'EntityFeatureBuilder', EntityFeatureBuilder)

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
        r"d:\data_science_course_26\Week_8_Day_54_Advanced_Aggregation_Group_Based_Entity_Feature_Engineering.ipynb",
        r"d:\data_science_course_26\week_08\Week_8_Day_54_Advanced_Aggregation_Group_Based_Entity_Feature_Engineering.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 8 DAY 54 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
