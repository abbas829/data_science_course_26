"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 8 Day 55
Curriculum: Data Science and Machine Learning
Week 8, Day 55: Interaction, Polynomial & Automated Feature Engineering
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
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report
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

# Top-level class definitions for pickle/scope compatibility across execution
class AutomatedFeatureGenerator(BaseEstimator, TransformerMixin):
    """
    A robust, scikit-learn compatible Automated Feature Generator.
    Synthesizes pairwise products, ratios, powers, and categorical crosses
    under strict search-space and safety constraints.
    """
    def __init__(
        self,
        numerical_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        generate_products: bool = True,
        generate_ratios: bool = True,
        generate_powers: bool = True,
        generate_cat_crosses: bool = True,
        max_features: int = 50,
        max_depth: int = 1,
        epsilon: float = 1e-5,
        target_col_names: Optional[List[str]] = None
    ):
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols
        self.generate_products = generate_products
        self.generate_ratios = generate_ratios
        self.generate_powers = generate_powers
        self.generate_cat_crosses = generate_cat_crosses
        self.max_features = max_features
        self.max_depth = max_depth
        self.epsilon = epsilon
        self.target_col_names = target_col_names or ['is_fraud', 'target', 'label', 'y']
        
        self.fitted_num_cols_: List[str] = []
        self.fitted_cat_cols_: List[str] = []
        self.generated_feature_specs_: List[Dict[str, Any]] = []
        self.feature_names_out_: List[str] = []
        self.num_medians_: Dict[str, float] = {}

    def _validate_inputs(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"Input X must be a pandas DataFrame, got {type(X).__name__}")
        for col in X.columns:
            if col.lower() in [t.lower() for t in self.target_col_names]:
                raise ValueError(f"Target column '{col}' detected in feature matrix! Rejected to prevent data leakage.")

    def fit(self, X: pd.DataFrame, y=None) -> 'AutomatedFeatureGenerator':
        self._validate_inputs(X)
        if self.numerical_cols is None:
            self.fitted_num_cols_ = list(X.select_dtypes(include=[np.number]).columns)
        else:
            self.fitted_num_cols_ = [c for c in self.numerical_cols if c in X.columns]
            
        if self.categorical_cols is None:
            self.fitted_cat_cols_ = list(X.select_dtypes(include=['object', 'category']).columns)
        else:
            self.fitted_cat_cols_ = [c for c in self.categorical_cols if c in X.columns]
            
        self.num_medians_ = {c: float(X[c].median()) for c in self.fitted_num_cols_}
        
        candidate_specs: List[Dict[str, Any]] = []
        if self.generate_powers:
            for col in self.fitted_num_cols_:
                feat_name = f"afe_sq__{col}"
                candidate_specs.append({'name': feat_name, 'primitive': 'square', 'parents': (col,), 'depth': 1})
                
        if self.generate_products:
            num_cols = self.fitted_num_cols_
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    c1, c2 = num_cols[i], num_cols[j]
                    feat_name = f"afe_prod__{c1}__X__{c2}"
                    candidate_specs.append({'name': feat_name, 'primitive': 'product', 'parents': (c1, c2), 'depth': 1})
                    
        if self.generate_ratios:
            num_cols = self.fitted_num_cols_
            for i in range(len(num_cols)):
                for j in range(len(num_cols)):
                    if i != j:
                        c1, c2 = num_cols[i], num_cols[j]
                        feat_name = f"afe_ratio__{c1}__DIV__{c2}"
                        candidate_specs.append({'name': feat_name, 'primitive': 'ratio', 'parents': (c1, c2), 'depth': 1})
                        
        if self.generate_cat_crosses and len(self.fitted_cat_cols_) >= 2:
            cat_cols = self.fitted_cat_cols_
            for i in range(len(cat_cols)):
                for j in range(i + 1, len(cat_cols)):
                    c1, c2 = cat_cols[i], cat_cols[j]
                    feat_name = f"afe_cross__{c1}__X__{c2}"
                    candidate_specs.append({'name': feat_name, 'primitive': 'cat_cross', 'parents': (c1, c2), 'depth': 1})
                    
        self.generated_feature_specs_ = candidate_specs[:self.max_features]
        self.feature_names_out_ = [spec['name'] for spec in self.generated_feature_specs_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_inputs(X)
        if not self.generated_feature_specs_:
            return pd.DataFrame(index=X.index)
            
        out_dict = {}
        for spec in self.generated_feature_specs_:
            feat_name = spec['name']
            prim = spec['primitive']
            parents = spec['parents']
            for p in parents:
                if p not in X.columns:
                    raise KeyError(f"Expected input column '{p}' missing from DataFrame during transform!")
                    
            if prim == 'square':
                p_col = parents[0]
                vals = X[p_col].fillna(self.num_medians_[p_col]).values
                out_dict[feat_name] = (vals ** 2).astype(np.float32)
            elif prim == 'product':
                p1, p2 = parents
                v1 = X[p1].fillna(self.num_medians_[p1]).values
                v2 = X[p2].fillna(self.num_medians_[p2]).values
                out_dict[feat_name] = (v1 * v2).astype(np.float32)
            elif prim == 'ratio':
                p1, p2 = parents
                v1 = X[p1].fillna(self.num_medians_[p1]).values
                v2 = X[p2].fillna(self.num_medians_[p2]).values
                denom = np.where(np.abs(v2) < self.epsilon, np.sign(v2 + 1e-12) * self.epsilon, v2)
                ratio_vals = v1 / denom
                ratio_vals = np.nan_to_num(ratio_vals, nan=0.0, posinf=1e6, neginf=-1e6)
                out_dict[feat_name] = ratio_vals.astype(np.float32)
            elif prim == 'cat_cross':
                p1, p2 = parents
                c1 = X[p1].astype(str).values
                c2 = X[p2].astype(str).values
                out_dict[feat_name] = [f"{v1}_x_{v2}" for v1, v2 in zip(c1, c2)]
                
        return pd.DataFrame(out_dict, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return list(self.feature_names_out_)

    def get_feature_metadata(self) -> pd.DataFrame:
        records = []
        for spec in self.generated_feature_specs_:
            records.append({
                'FeatureName': spec['name'],
                'Primitive': spec['primitive'],
                'ParentColumns': ", ".join(spec['parents']),
                'Depth': spec['depth']
            })
        return pd.DataFrame(records)

class DomainInteractionTransformer(BaseEstimator, TransformerMixin):
    """Curated domain interaction transformer."""
    def __init__(self, epsilon: float = 1e-4):
        self.epsilon = epsilon
        self.feature_names_out_: List[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> 'DomainInteractionTransformer':
        self.feature_names_out_ = [
            'domain_amount_x_risk',
            'domain_amount_to_hist_ratio',
            'domain_log_amount_ratio'
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out_df = pd.DataFrame(index=X.index)
        amt = X['transaction_amount'].values
        rsk = X['customer_risk_score'].values
        hist = X['historical_average_amount'].values
        out_df['domain_amount_x_risk'] = (amt * rsk).astype(np.float32)
        out_df['domain_amount_to_hist_ratio'] = (amt / (hist + self.epsilon)).astype(np.float32)
        out_df['domain_log_amount_ratio'] = (np.log1p(amt) - np.log1p(hist)).astype(np.float32)
        return out_df

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return list(self.feature_names_out_)

# Import modular day parts
import part01_foundations_math_and_environment
import part02_realistic_dataset_and_audit
import part03_interaction_taxonomy_and_engineering
import part04_polynomial_features_and_hierarchy
import part05_automated_feature_generator
import part06_entity_synthesis_and_leakage_lab
import part07_feature_selection_and_ablation
import part08_model_experiments_and_visualizations
import part09_debugging_and_code_quality_lab
import part10_case_studies_and_interview_questions
import part11_practice_exercises_50
import part12_challenges_and_master_project
import part13_architecture_mistakes_mastery_cheatsheet

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 55 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("Week 8 — Day 55: Interaction, Polynomial & Automated Feature Engineering")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations & Environment Setup", part01_foundations_math_and_environment),
        ("Part 02: Realistic Dataset & Chronological Audit", part02_realistic_dataset_and_audit),
        ("Part 03: Interaction Feature Taxonomy", part03_interaction_taxonomy_and_engineering),
        ("Part 04: Polynomial Features & Interaction Hierarchy", part04_polynomial_features_and_hierarchy),
        ("Part 05: Automated Feature Generator & 10 Unit Tests", part05_automated_feature_generator),
        ("Part 06: Entity Synthesis & 15 Leakage Scenarios", part06_entity_synthesis_and_leakage_lab),
        ("Part 07: Feature Selection & Structured Ablation", part07_feature_selection_and_ablation),
        ("Part 08: Model Benchmarks & 7 Visualizations", part08_model_experiments_and_visualizations),
        ("Part 09: 20 Debugging & Code Quality Exercises", part09_debugging_and_code_quality_lab),
        ("Part 10: 5 Case Studies & 40 Technical Interview Q&A", part10_case_studies_and_interview_questions),
        ("Part 11: 50 Hands-On Practice Exercises & Solutions", part11_practice_exercises_50),
        ("Part 12: 10 Challenges & 17-Step Master Capstone", part12_challenges_and_master_project),
        ("Part 13: Reusable Code, 20 Mistakes, Mastery & Cheat Sheet", part13_architecture_mistakes_mastery_cheatsheet)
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
        'PolynomialFeatures': PolynomialFeatures,
        'OneHotEncoder': OneHotEncoder,
        'LogisticRegression': LogisticRegression,
        'LinearRegression': LinearRegression,
        'HistGradientBoostingClassifier': HistGradientBoostingClassifier,
        'RandomForestClassifier': RandomForestClassifier,
        'BaseEstimator': BaseEstimator,
        'TransformerMixin': TransformerMixin,
        'Pipeline': Pipeline,
        'ColumnTransformer': ColumnTransformer,
        'AutomatedFeatureGenerator': AutomatedFeatureGenerator,
        'DomainInteractionTransformer': DomainInteractionTransformer,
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
        'GLOBAL_SEED': 42,
        'Any': Any,
        'Dict': Dict,
        'List': List,
        'Tuple': Tuple,
        'Optional': Optional,
        'Union': Union
    }

    setattr(builtins, 'AutomatedFeatureGenerator', AutomatedFeatureGenerator)
    setattr(sys.modules['__main__'], 'AutomatedFeatureGenerator', AutomatedFeatureGenerator)
    setattr(builtins, 'DomainInteractionTransformer', DomainInteractionTransformer)
    setattr(sys.modules['__main__'], 'DomainInteractionTransformer', DomainInteractionTransformer)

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

                for cls_name in ['AutomatedFeatureGenerator', 'DomainInteractionTransformer', 'NumericalCategoricalInteractionTransformer', 'SafeCategoricalCrossTransformer']:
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
        r"d:\data_science_course_26\Week_8_Day_55_Interaction_Polynomial_Automated_Feature_Engineering.ipynb",
        r"d:\data_science_course_26\week_08\Week_8_Day_55_Interaction_Polynomial_Automated_Feature_Engineering.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("WEEK 8 DAY 55 NOTEBOOK CREATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    assemble_and_execute()

