"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 6 Day 42
Advanced Pandas: DateTime, Time Series, Resampling, Rolling Windows & Time-Based Feature Engineering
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
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

import part01_foundations_datetime_parsing
import part02_indexing_selection_offsets
import part03_resampling_aggregation_grouper
import part04_rolling_expanding_ewm_windows
import part05_shifts_lags_growth_and_rates
import part06_feature_engineering_customer_timezones
import part07_case_studies_retail_web_iot
import part08_practice_exercises_60
import part09_debugging_lab_and_challenges
import part10_master_project_and_production
import part11_interview_assessment_wrapup

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 42 ADVANCED PANDAS DATETIME & TIME SERIES ASSEMBLY & EXECUTION")
    print("=" * 80)

    modules = [
        ("Part 01: Foundations & DateTime Parsing (Sec 1-9)", part01_foundations_datetime_parsing),
        ("Part 02: Indexing, Selection & Offsets (Sec 10-15)", part02_indexing_selection_offsets),
        ("Part 03: Resampling, Aggregation & Grouper (Sec 16-24)", part03_resampling_aggregation_grouper),
        ("Part 04: Rolling, Expanding & EWM Windows (Sec 25-35)", part04_rolling_expanding_ewm_windows),
        ("Part 05: Shifts, Lags, Growth & Rates (Sec 36-45)", part05_shifts_lags_growth_and_rates),
        ("Part 06: Feature Engineering, Customer & Timezones (Sec 46-57)", part06_feature_engineering_customer_timezones),
        ("Part 07: Industrial Case Studies (Sec 58-62)", part07_case_studies_retail_web_iot),
        ("Part 08: 60 Practice Exercises (Sec 63)", part08_practice_exercises_60),
        ("Part 09: Debugging Lab & 20 Challenges (Sec 64-65)", part09_debugging_lab_and_challenges),
        ("Part 10: Master Project & Production (Sec 66-72)", part10_master_project_and_production),
        ("Part 11: Interview, Assessment & Wrapup (Sec 73-82)", part11_interview_assessment_wrapup)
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
        'time': time,
        'sys': sys,
        'os': os,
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

                # 2. Add Matplotlib plots if generated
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
        r"d:\data_science_course_26\Week_6_Day_42_Advanced_Pandas_DateTime_TimeSeries.ipynb",
        r"d:\data_science_course_26\week_06\Week_6_Day_42_Advanced_Pandas_DateTime_TimeSeries.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("DAY 42 ADVANCED PANDAS DATETIME & TIME SERIES NOTEBOOK CREATION SUCCESSFUL!")
    print("=" * 80)

if __name__ == "__main__":
    assemble_and_execute()
