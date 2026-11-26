"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 7 Day 44
Phase 4: Data Analysis with Python - Professional Exploratory Data Analysis (EDA)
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
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

import part01_foundations_methodology_audit
import part02_univariate_distributions
import part03_bivariate_multivariate_relationships
import part04_outliers_leakage_targets_automation
import part05_master_eda_project
import part06a_practice_exercises_1_to_25
import part06b_practice_exercises_26_to_50
import part07a_challenges_and_debugging
import part07b_business_cases_and_expert
import part08a_final_assessment_100
import part08b_exam_mistakes_interviews
import part09_checklists_models_cheatsheet

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 44 PROFESSIONAL EXPLORATORY DATA ANALYSIS (EDA) ASSEMBLY")
    print("=" * 80)

    modules = [
        ("Part 01: Methodology, Business Question & Data Audit (Sec 1-11)", part01_foundations_methodology_audit),
        ("Part 02: Univariate Analysis, Distributions & Transformations (Sec 12-19, 38-40)", part02_univariate_distributions),
        ("Part 03: Bivariate & Multivariate Analysis (Sec 20-35)", part03_bivariate_multivariate_relationships),
        ("Part 04: Outliers, Leakage, Targets & Automation (Sec 36-37, 41-52)", part04_outliers_leakage_targets_automation),
        ("Part 05: Master Retail Business EDA Project (Sec 53-57)", part05_master_eda_project),
        ("Part 06a: Practice Exercises 1 to 25 (Sec 58)", part06a_practice_exercises_1_to_25),
        ("Part 06b: Practice Exercises 26 to 50 (Sec 58)", part06b_practice_exercises_26_to_50),
        ("Part 07a: 25 Viz Challenges & 20 Debugging Labs (Sec 59-60)", part07a_challenges_and_debugging),
        ("Part 07b: 20 Business Cases & 10 Expert Challenges (Sec 61-62)", part07b_business_cases_and_expert),
        ("Part 08a: Final Assessment - 100 Questions (Sec 63)", part08a_final_assessment_100),
        ("Part 08b: Practical Exam, Mistakes & Interviews (Sec 64-66)", part08b_exam_mistakes_interviews),
        ("Part 09: Checklists, Mental Models & Cheat Sheet (Sec 67-72)", part09_checklists_models_cheatsheet)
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
        'time': time,
        'sys': sys,
        'os': os,
        'math': __import__('math'),
        'Path': Path,
        'datetime': datetime,
        'timedelta': timedelta,
        'display': custom_display,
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
        r"d:\data_science_course_26\Week_7_Day_44_Professional_EDA.ipynb",
        r"d:\data_science_course_26\week_07\Week_7_Day_44_Professional_EDA.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("DAY 44 PROFESSIONAL EDA NOTEBOOK CREATION SUCCESSFUL!")
    print("=" * 80)

if __name__ == "__main__":
    assemble_and_execute()
