"""
assemble.py - Master Assembly, Execution, and Validation Pipeline for Week 6 Day 35
Advanced NumPy — Advanced Indexing, Broadcasting, Vectorization, Memory, Performance & ML Numerical Patterns
"""
import sys
import os
import io
import time
import base64
import contextlib
import ast
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat

build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

import part01_foundations_indexing
import part02_broadcasting_vectorization
import part03_array_manipulation_memory
import part04_performance_einsum_distances
import part05_ml_preprocessing_pipelines
import part06_guided_practice
import part07_independent_challenges
import part08_debugging_lab
import part09_performance_lab
import part10_interview_questions
import part11_mistakes_cheatsheet
import part12_master_project_challenge
import part13_assessment_exam_wrapup

def assemble_and_execute():
    print("=" * 80)
    print("STARTING DAY 35 NOTEBOOK ASSEMBLY & EXECUTION PIPELINE")
    print("=" * 80)

    # Global execution namespace
    exec_globals = {
        'np': np,
        'pd': pd,
        'plt': plt,
        'time': time,
        'sys': sys,
        'rng': np.random.default_rng(42)
    }

    modules = [
        ("Part 01: Foundations & Advanced Indexing", part01_foundations_indexing),
        ("Part 02: Broadcasting & Vectorization", part02_broadcasting_vectorization),
        ("Part 03: Array Manipulation & Memory", part03_array_manipulation_memory),
        ("Part 04: Performance, einsum & Distances", part04_performance_einsum_distances),
        ("Part 05: ML Preprocessing Pipelines", part05_ml_preprocessing_pipelines),
        ("Part 06: Guided Practice (50 Exercises)", part06_guided_practice),
        ("Part 07: Independent Challenges (30 Problems)", part07_independent_challenges),
        ("Part 08: Debugging Lab (30 Cases)", part08_debugging_lab),
        ("Part 09: Performance Lab (15 Benchmarks)", part09_performance_lab),
        ("Part 10: Technical Interview Questions (125 Q&A)", part10_interview_questions),
        ("Part 11: Mistakes & Industrial Cheat Sheet", part11_mistakes_cheatsheet),
        ("Part 12: Master Project & Expert Challenge", part12_master_project_challenge),
        ("Part 13: Final Assessment, Exam & Wrap-Up", part13_assessment_exam_wrapup)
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

            # Check if this is an unassisted student practice workspace cell
            is_unassisted = (
                content.strip().startswith("# [Independent Challenge Workspace") or
                content.strip().startswith("# [90-MINUTE PRACTICAL EXAM WORKSPACE")
            )

            if is_unassisted:
                cell.execution_count = None
                cell.outputs = []
                skipped_workspace_cells += 1
            else:
                stdout_buf = io.StringIO()
                eval_result = None
                outputs = []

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

                    # Capture stdout
                    stdout_str = stdout_buf.getvalue()
                    if stdout_str:
                        outputs.append(nbformat.v4.new_output(
                            output_type="stream",
                            name="stdout",
                            text=stdout_str
                        ))

                    # Capture Matplotlib plots if generated
                    fig_nums = plt.get_fignums()
                    if fig_nums:
                        for fnum in fig_nums:
                            fig = plt.figure(fnum)
                            img_buf = io.BytesIO()
                            fig.savefig(img_buf, format='png', bbox_inches='tight', dpi=100)
                            img_buf.seek(0)
                            b64_png = base64.b64encode(img_buf.getvalue()).decode('utf-8')
                            outputs.append(nbformat.v4.new_output(
                                output_type="display_data",
                                data={
                                    "image/png": b64_png,
                                    "text/plain": f"<Figure size {fig.get_size_inches()[0]*100}x{fig.get_size_inches()[1]*100} with {len(fig.axes)} Axes>"
                                },
                                metadata={}
                            ))
                        plt.close('all')

                    # Capture eval_result if returned
                    if eval_result is not None:
                        if isinstance(eval_result, pd.DataFrame):
                            html_repr = eval_result.to_html(max_rows=20, max_cols=25, notebook=True)
                            text_repr = eval_result.to_string(max_rows=20, max_cols=25)
                            outputs.append(nbformat.v4.new_output(
                                output_type="execute_result",
                                execution_count=execution_count,
                                data={"text/html": html_repr, "text/plain": text_repr},
                                metadata={}
                            ))
                        else:
                            outputs.append(nbformat.v4.new_output(
                                output_type="execute_result",
                                execution_count=execution_count,
                                data={"text/plain": repr(eval_result)},
                                metadata={}
                            ))

                    cell.execution_count = execution_count
                    cell.outputs = outputs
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
        r"d:\data_science_course_26\Week_6_Day_35_Advanced_NumPy_Vectorization_Performance.ipynb",
        r"d:\data_science_course_26\week_06\Week_6_Day_35_Advanced_NumPy_Vectorization_Performance.ipynb"
    ]

    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"Saved: {p} ({size_mb:.2f} MB)")

    print("=" * 80)
    print("DAY 35 ADVANCED NUMPY NOTEBOOK CREATION SUCCESSFUL!")
    print("=" * 80)

if __name__ == "__main__":
    assemble_and_execute()
