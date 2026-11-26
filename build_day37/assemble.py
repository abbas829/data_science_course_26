"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 6 Day 37
Pandas Foundations — Series, DataFrames, Indexing, Selection, Filtering & Dataset Exploration
"""
import sys
import os
import io
import time
import base64
import contextlib
import ast
from pathlib import Path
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

import part01_foundations_series
import part02_dataframe_structure_dataset
import part03_indexing_selection_filtering
import part04_sorting_indexing_mutation
import part05_types_stats_io_workflow
import part06_guided_practice_50
import part07_independent_challenges_20
import part08_debugging_lab_25
import part09_case_study_and_projects
import part10_interview_mistakes_cheatsheet
import part11_assessment_exam_wrapup

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 37 PANDAS NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("=" * 80)

    # List of modules
    modules = [
        ("Part 01: Core Concepts & Series (Sec 1-9)", part01_foundations_series),
        ("Part 02: DataFrame Structure & Dataset (Sec 10-14)", part02_dataframe_structure_dataset),
        ("Part 03: Indexing, Selection & Filtering (Sec 15-26)", part03_indexing_selection_filtering),
        ("Part 04: Sorting, Indexing & Mutation (Sec 27-35)", part04_sorting_indexing_mutation),
        ("Part 05: Types, Stats, I/O & Exploration (Sec 36-54)", part05_types_stats_io_workflow),
        ("Part 06: Guided Practice (50 Exercises) (Sec 55)", part06_guided_practice_50),
        ("Part 07: Independent Challenges (20 Problems) (Sec 56)", part07_independent_challenges_20),
        ("Part 08: Debugging Lab (25 Cases) (Sec 57)", part08_debugging_lab_25),
        ("Part 09: Case Study & Projects (Sec 58-60)", part09_case_study_and_projects),
        ("Part 10: Interview, Mistakes & Cheatsheet (Sec 61-63)", part10_interview_mistakes_cheatsheet),
        ("Part 11: Assessment, Exam & Wrap-Up (Sec 64-70)", part11_assessment_exam_wrapup)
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

    # Custom display collector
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

    # Global execution namespace
    exec_globals = {
        'np': np,
        'pd': pd,
        'plt': plt,
        'time': time,
        'sys': sys,
        'os': os,
        'Path': Path,
        'display': custom_display,
        'rng': np.random.default_rng(42)
    }

    execution_count = 1
    code_cells_executed = 0
    skipped_workspace_cells = 0

    t_start = time.perf_counter()

    for idx, (cell_type, content) in enumerate(all_cells_def):
        if cell_type == 'markdown':
            cell = nbformat.v4.new_markdown_cell(content)
            nb.cells.append(cell)
        elif cell_type == 'code':
            cell = nbformat.v4.new_code_cell(content)

            # Check if this is an unassisted student challenge workspace cell
            is_unassisted = (
                content.strip().startswith("# [Independent Challenge Workspace")
            )

            if is_unassisted:
                cell.execution_count = None
                cell.outputs = []
                skipped_workspace_cells += 1
            else:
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
                    print(content[:500])
                    print("----------------------------")
                    raise e

            nb.cells.append(cell)

    t_elapsed = time.perf_counter() - t_start
    print("-" * 80)
    print(f"Assembly & Execution Complete in {t_elapsed:.2f}s:")
    print(f"  * Total Notebook Cells : {len(nb.cells)}")
    print(f"  * Executed Code Cells  : {code_cells_executed}")
    print(f"  * Blank Workspaces     : {skipped_workspace_cells}")

    # Schema Validation
    print("Validating notebook structure with nbformat...")
    nbformat.validate(nb)
    print("SUCCESS: Notebook passed nbformat schema validation!")

    # Output paths
    out_paths = [
        r"d:\data_science_course_26\Week_6_Day_37_Pandas_Foundations.ipynb",
        r"d:\data_science_course_26\week_06\Week_6_Day_37_Pandas_Foundations.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("DAY 37 PANDAS FOUNDATIONS NOTEBOOK CREATION SUCCESSFUL!")
    print("=" * 80)

if __name__ == "__main__":
    assemble_and_execute()
