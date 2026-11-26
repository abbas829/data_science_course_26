"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 8 Day 52
Phase 6: Feature Engineering — DAY 52: Advanced Categorical Feature Engineering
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
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.feature_extraction import FeatureHasher
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report, roc_curve
)
import joblib
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

# Top-level class definitions for pickle compatibility and execution
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols: list = None, normalize: bool = True, fill_unseen: float = 0.0):
        self.cols = cols
        self.normalize = normalize
        self.fill_unseen = fill_unseen
        self.mappings_ = {}
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols_to_fit = self.cols if self.cols is not None else X_df.columns
        n_samples = len(X_df)
        for col in cols_to_fit:
            counts = X_df[col].value_counts(dropna=True)
            if self.normalize:
                self.mappings_[col] = (counts / n_samples).to_dict()
            else:
                self.mappings_[col] = counts.to_dict()
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        for col in self.mappings_:
            mapping = self.mappings_[col]
            col_suffix = 'freq' if self.normalize else 'count'
            X_out[f"{col}_{col_suffix}"] = X_df[col].map(mapping).fillna(self.fill_unseen).astype(np.float32)
        return X_out

class CrossFoldTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, cols: list = None, n_splits: int = 5, smoothing: float = 20.0, random_state: int = 42):
        self.cols = cols
        self.n_splits = n_splits
        self.smoothing = float(smoothing)
        self.random_state = random_state
        self.global_mean_ = 0.0
        self.learned_stats_ = {}
        
    def fit(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        cols_to_encode = self.cols if self.cols is not None else X_df.columns
        self.global_mean_ = float(np.mean(y_arr))
        self.learned_stats_ = {}
        for col in cols_to_encode:
            grouped = pd.DataFrame({'cat': X_df[col], 'target': y_arr}).groupby('cat')['target']
            counts = grouped.count()
            means = grouped.mean()
            smoothed_values = (counts * means + self.smoothing * self.global_mean_) / (counts + self.smoothing)
            self.learned_stats_[col] = smoothed_values.to_dict()
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        for col in self.learned_stats_:
            mapping = self.learned_stats_[col]
            X_out[f"{col}_te"] = X_df[col].map(mapping).fillna(self.global_mean_).astype(np.float32)
        return X_out
        
    def fit_transform(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        cols_to_encode = self.cols if self.cols is not None else X_df.columns
        self.fit(X_df, y_arr)
        X_out = pd.DataFrame(index=X_df.index)
        for col in cols_to_encode:
            X_out[f"{col}_te"] = np.nan
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for train_fold_idx, val_fold_idx in skf.split(X_df, y_arr):
            X_tr_fold = X_df.iloc[train_fold_idx]
            y_tr_fold = y_arr[train_fold_idx]
            X_val_fold = X_df.iloc[val_fold_idx]
            fold_global_mean = float(np.mean(y_tr_fold))
            for col in cols_to_encode:
                grouped = pd.DataFrame({'cat': X_tr_fold[col], 'target': y_tr_fold}).groupby('cat')['target']
                counts = grouped.count()
                means = grouped.mean()
                smoothed_map = ((counts * means + self.smoothing * fold_global_mean) / (counts + self.smoothing)).to_dict()
                X_out.iloc[val_fold_idx, X_out.columns.get_loc(f"{col}_te")] = (
                    X_val_fold[col].map(smoothed_map).fillna(fold_global_mean).values
                )
        return X_out.astype(np.float32)

class WOETransformer(BaseEstimator, TransformerMixin):
    def __init__(self, cols: list = None, laplace_adj: float = 0.5):
        self.cols = cols
        self.laplace_adj = laplace_adj
        self.woe_dicts_ = {}
        self.iv_summary_ = {}
        
    def fit(self, X, y):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        cols_to_fit = self.cols if self.cols is not None else X_df.columns
        n_good_total = np.sum(y_arr == 0)
        n_bad_total  = np.sum(y_arr == 1)
        adj = self.laplace_adj
        for col in cols_to_fit:
            stats_df = pd.DataFrame({'cat': X_df[col].fillna('Missing'), 'target': y_arr})
            grouped = stats_df.groupby('cat')['target']
            n_bad = grouped.sum()
            n_total = grouped.count()
            n_good = n_total - n_bad
            dist_good = (n_good + adj) / (n_good_total + 2 * adj)
            dist_bad  = (n_bad + adj) / (n_bad_total + 2 * adj)
            woe = np.log(dist_good / dist_bad)
            iv_components = (dist_good - dist_bad) * woe
            total_iv = float(iv_components.sum())
            self.woe_dicts_[col] = woe.to_dict()
            self.iv_summary_[col] = total_iv
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        for col in self.woe_dicts_:
            mapping = self.woe_dicts_[col]
            X_out[f"{col}_woe"] = X_df[col].fillna('Missing').map(mapping).fillna(0.0).astype(np.float32)
        return X_out

class CategoricalFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        rare_thresh: float = 0.01,
        rare_cols: list = None,
        freq_cols: list = None,
        target_cols: list = None,
        interaction_pairs: list = None,
        smoothing: float = 20.0,
        n_splits: int = 5,
        random_state: int = 42
    ):
        self.rare_thresh = rare_thresh
        self.rare_cols = rare_cols or []
        self.freq_cols = freq_cols or []
        self.target_cols = target_cols or []
        self.interaction_pairs = interaction_pairs or []
        self.smoothing = float(smoothing)
        self.n_splits = n_splits
        self.random_state = random_state
        self.frequent_cats_ = {}
        self.freq_maps_ = {}
        self.global_target_mean_ = 0.0
        self.target_maps_ = {}
        self.interaction_frequent_pairs_ = {}
        
    def fit(self, X, y=None):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        n_samples = len(X_df)
        for col in self.rare_cols:
            if col in X_df.columns:
                counts = X_df[col].value_counts(dropna=False)
                frequent = set(counts[counts / n_samples >= self.rare_thresh].index)
                if np.nan in frequent:
                    frequent.remove(np.nan)
                self.frequent_cats_[col] = frequent
        for col in self.freq_cols:
            if col in X_df.columns:
                self.freq_maps_[col] = (X_df[col].value_counts(dropna=True) / n_samples).to_dict()
        if y is not None and len(self.target_cols) > 0:
            y_arr = np.asarray(y)
            self.global_target_mean_ = float(np.mean(y_arr))
            for col in self.target_cols:
                if col in X_df.columns:
                    grouped = pd.DataFrame({'cat': X_df[col].fillna('Missing'), 'target': y_arr}).groupby('cat')['target']
                    counts = grouped.count()
                    means = grouped.mean()
                    smoothed = (counts * means + self.smoothing * self.global_target_mean_) / (counts + self.smoothing)
                    self.target_maps_[col] = smoothed.to_dict()
        for col1, col2 in self.interaction_pairs:
            if col1 in X_df.columns and col2 in X_df.columns:
                pairs = X_df[col1].astype(str) + "_" + X_df[col2].astype(str)
                pair_counts = pairs.value_counts()
                valid_pairs = set(pair_counts[pair_counts / n_samples >= self.rare_thresh].index)
                self.interaction_frequent_pairs_[(col1, col2)] = valid_pairs
        return self
        
    def transform(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        X_out = pd.DataFrame(index=X_df.index)
        for col in self.rare_cols:
            if col in X_df.columns:
                frequent = self.frequent_cats_.get(col, set())
                X_out[f"{col}_grouped"] = X_df[col].apply(lambda x: x if x in frequent else 'Other')
        for col in self.freq_cols:
            if col in X_df.columns:
                mapping = self.freq_maps_.get(col, {})
                X_out[f"{col}_freq"] = X_df[col].map(mapping).fillna(0.0).astype(np.float32)
        for col in self.target_cols:
            if col in X_df.columns:
                mapping = self.target_maps_.get(col, {})
                X_out[f"{col}_te"] = X_df[col].fillna('Missing').map(mapping).fillna(self.global_target_mean_).astype(np.float32)
        for col1, col2 in self.interaction_pairs:
            if col1 in X_df.columns and col2 in X_df.columns:
                valid_pairs = self.interaction_frequent_pairs_.get((col1, col2), set())
                pairs = X_df[col1].astype(str) + "_" + X_df[col2].astype(str)
                X_out[f"{col1}_{col2}_interaction"] = pairs.apply(lambda p: p if p in valid_pairs else 'Other_Pair')
        return X_out
        
    def fit_transform(self, X, y=None):
        if y is None or len(self.target_cols) == 0:
            return self.fit(X, y).transform(X)
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        self.fit(X_df, y_arr)
        X_out = self.transform(X_df)
        min_class_count = int(np.min(np.bincount(y_arr))) if len(np.unique(y_arr)) > 1 else 1
        splits = max(2, min(self.n_splits, min_class_count))
        if splits >= 2 and min_class_count >= 2:
            skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=self.random_state)
            for col in self.target_cols:
                if col in X_df.columns:
                    oof_arr = np.zeros(len(X_df), dtype=float)
                    for tr_idx, val_idx in skf.split(X_df, y_arr):
                        tr_cats = X_df.iloc[tr_idx][col].fillna('Missing')
                        tr_y    = y_arr[tr_idx]
                        val_cats = X_df.iloc[val_idx][col].fillna('Missing')
                        fold_mean = float(np.mean(tr_y))
                        grouped = pd.DataFrame({'cat': tr_cats, 'y': tr_y}).groupby('cat')['y']
                        counts = grouped.count()
                        means = grouped.mean()
                        smoothed = ((counts * means + self.smoothing * fold_mean) / (counts + self.smoothing)).to_dict()
                        oof_arr[val_idx] = val_cats.map(smoothed).fillna(fold_mean).values
                    X_out[f"{col}_te"] = oof_arr.astype(np.float32)
        else:
            for col in self.target_cols:
                if col in X_df.columns:
                    mapping = self.target_maps_.get(col, {})
                    X_out[f"{col}_te"] = X_df[col].fillna('Missing').map(mapping).fillna(self.global_target_mean_).astype(np.float32)
        return X_out

# Import all modular day parts
import part01_foundations_dataset_and_audit
import part02_taxonomy_missing_and_rare
import part03_classic_unsupervised_encodings
import part04_target_encoding_and_leakage_safety
import part05_woe_iv_and_specialized_encodings
import part06_combinations_hierarchies_drift
import part07_models_leakage_and_pipeline
import part08_custom_transformer_tests_and_memory
import part09_debugging_and_leakage_labs
import part10_case_studies_and_interview_prep
import part11_practice_exercises_50
import part12_challenges_master_project_and_ablation
import part13_mistakes_mastery_test_cheatsheet_preview

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 52 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("Week 8 — Day 52: Advanced Categorical Feature Engineering")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations & Dataset Generation (Sec 1-5)", part01_foundations_dataset_and_audit),
        ("Part 02: Taxonomy, Missing & Rare Categories (Sec 6-8)", part02_taxonomy_missing_and_rare),
        ("Part 03: Classic Unsupervised Encodings (Sec 9-13)", part03_classic_unsupervised_encodings),
        ("Part 04: Target Encoding & Leakage Safety (Sec 14-18)", part04_target_encoding_and_leakage_safety),
        ("Part 05: WOE, IV, Hashing & Binary Encoding (Sec 19-22)", part05_woe_iv_and_specialized_encodings),
        ("Part 06: Combinations, Hierarchies & Drift (Sec 23-27)", part06_combinations_hierarchies_drift),
        ("Part 07: Leakage Benchmark, Models & Pipeline (Sec 28-30)", part07_models_leakage_and_pipeline),
        ("Part 08: Custom Transformer, Tests & Memory (Sec 31-33)", part08_custom_transformer_tests_and_memory),
        ("Part 09: Debugging & Leakage Labs (Sec 34-35)", part09_debugging_and_leakage_labs),
        ("Part 10: 5 Case Studies & 40 Interview Qs (Sec 36-37)", part10_case_studies_and_interview_prep),
        ("Part 11: 50 Practice Exercises (Sec 38)", part11_practice_exercises_50),
        ("Part 12: 10 Challenges, Master Project & Ablation (Sec 39-42)", part12_challenges_master_project_and_ablation),
        ("Part 13: 20 Mistakes, Mastery Test, Cheat Sheet (Sec 43-49)", part13_mistakes_mastery_test_cheatsheet_preview)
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
        'train_test_split': train_test_split,
        'StratifiedKFold': StratifiedKFold,
        'cross_val_score': cross_val_score,
        'OneHotEncoder': OneHotEncoder,
        'OrdinalEncoder': OrdinalEncoder,
        'FeatureHasher': FeatureHasher,
        'SimpleImputer': SimpleImputer,
        'ColumnTransformer': ColumnTransformer,
        'Pipeline': Pipeline,
        'LogisticRegression': LogisticRegression,
        'RandomForestClassifier': RandomForestClassifier,
        'HistGradientBoostingClassifier': HistGradientBoostingClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'FrequencyEncoder': FrequencyEncoder,
        'CrossFoldTargetEncoder': CrossFoldTargetEncoder,
        'WOETransformer': WOETransformer,
        'CategoricalFeatureEngineer': CategoricalFeatureEngineer,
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

    for cls_name in ['FrequencyEncoder', 'CrossFoldTargetEncoder', 'WOETransformer', 'CategoricalFeatureEngineer']:
        setattr(builtins, cls_name, exec_globals[cls_name])
        setattr(sys.modules['__main__'], cls_name, exec_globals[cls_name])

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

                for cls_name in ['FrequencyEncoder', 'CrossFoldTargetEncoder', 'WOETransformer', 'CategoricalFeatureEngineer']:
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
        r"d:\data_science_course_26\Week_8_Day_52_Advanced_Categorical_Feature_Engineering.ipynb",
        r"d:\data_science_course_26\week_08\Week_8_Day_52_Advanced_Categorical_Feature_Engineering.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 8 DAY 52 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()
