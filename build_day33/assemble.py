"""
assemble.py
Assembles the complete Day 33 Jupyter Notebook from modular parts,
executes code cells against the live in-memory SQLite database,
attaches cell outputs, validates the nbformat structure,
and writes the final .ipynb file.
"""
import sys
import os
import io
import contextlib
import json
import sqlite3
import pandas as pd
import numpy as np
import nbformat

# Ensure build directory is in sys.path
build_dir = os.path.dirname(os.path.abspath(__file__))
if build_dir not in sys.path:
    sys.path.insert(0, build_dir)

import generate_data
import part01_foundations
import part02_recursive_practice
import part03_data_quality
import part04_anomaly_detection
import part05_optimization
import part06_case_studies
import part07_guided_practice
import part08_independent_practice
import part09_debugging_refactoring
import part10_workflows_interview
import part11_master_project
import part12_mental_models_mistakes
import part13_assessment_exam_wrapup

def assemble_and_execute():
    print("Initializing execution environment...")
    conn = generate_data.init_database()
    
    # Configure pandas display formatting
    pd.set_option('display.max_columns', 30)
    pd.set_option('display.max_rows', 50)
    pd.set_option('display.width', 1000)
    pd.set_option('display.float_format', lambda x: f'{x:,.2f}')

    exec_globals = {
        'sqlite3': sqlite3,
        'pd': pd,
        'np': np,
        'conn': conn,
        'rng': np.random.default_rng(42)
    }

    # Define run_query in execution namespace
    def run_query(query: str, limit: int = None) -> pd.DataFrame:
        df = pd.read_sql_query(query, conn)
        if limit is not None:
            df = df.head(limit)
        return df

    def display_func(*args):
        for a in args:
            if isinstance(a, pd.DataFrame):
                print(a.to_string())
            else:
                print(a)

    exec_globals['run_query'] = run_query
    exec_globals['display'] = display_func

    # Collect cells from all parts
    all_cell_defs = []
    modules = [
        ("Part 1: Foundations", part01_foundations),
        ("Part 2: Recursive Practice", part02_recursive_practice),
        ("Part 3: Data Quality", part03_data_quality),
        ("Part 4: Anomaly Detection", part04_anomaly_detection),
        ("Part 5: Optimization", part05_optimization),
        ("Part 6: Case Studies", part06_case_studies),
        ("Part 7: Guided Practice", part07_guided_practice),
        ("Part 8: Independent Practice", part08_independent_practice),
        ("Part 9: Debugging & Refactoring", part09_debugging_refactoring),
        ("Part 10: Workflows & Interview Questions", part10_workflows_interview),
        ("Part 11: Master Project & Challenge", part11_master_project),
        ("Part 12: Mental Models & Mistakes", part12_mental_models_mistakes),
        ("Part 13: Assessment, Exam & Wrap-up", part13_assessment_exam_wrapup)
    ]

    for name, mod in modules:
        mod_cells = mod.get_cells()
        print(f"Loaded {len(mod_cells):3d} cells from {name}")
        all_cell_defs.extend(mod_cells)

    print(f"Total raw cells to assemble: {len(all_cell_defs)}")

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

    for idx, (cell_type, content) in enumerate(all_cell_defs):
        if cell_type == 'markdown':
            cell = nbformat.v4.new_markdown_cell(content)
            nb.cells.append(cell)
        elif cell_type == 'code':
            cell = nbformat.v4.new_code_cell(content)
            
            # Check if this is a blank workspace cell
            is_blank = content.strip().startswith("--") and ("Blank" in content or "Workspace" in content or "Write your" in content or "Test your" in content)
            
            if is_blank or not content.strip():
                # Blank candidate workspace cell: leave unexecuted
                cell.execution_count = None
                cell.outputs = []
            else:
                # Executable cell
                stdout_capture = io.StringIO()
                eval_result = None
                try:
                    with contextlib.redirect_stdout(stdout_capture):
                        import ast
                        tree = ast.parse(content)
                        if tree.body and isinstance(tree.body[-1], ast.Expr):
                            last_expr = tree.body.pop()
                            if tree.body:
                                exec(compile(tree, filename="<ast>", mode="exec"), exec_globals)
                            eval_expr = ast.Expression(last_expr.value)
                            eval_result = eval(compile(eval_expr, filename="<ast>", mode="eval"), exec_globals)
                        else:
                            exec(content, exec_globals)
                    
                    stdout_str = stdout_capture.getvalue()
                    outputs = []
                    
                    if stdout_str:
                        outputs.append(nbformat.v4.new_output(
                            output_type="stream",
                            name="stdout",
                            text=stdout_str
                        ))
                        
                    if eval_result is not None:
                        if isinstance(eval_result, pd.DataFrame):
                            html_repr = eval_result.to_html(max_rows=20, max_cols=25, notebook=True)
                            text_repr = eval_result.to_string(max_rows=20, max_cols=25)
                            outputs.append(nbformat.v4.new_output(
                                output_type="execute_result",
                                execution_count=execution_count,
                                data={
                                    "text/html": html_repr,
                                    "text/plain": text_repr
                                },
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
                    print(f"Error executing cell {idx}: {e}")
                    print("Cell content preview:")
                    print(content[:300])
                    raise e
            nb.cells.append(cell)

    print(f"Successfully processed {len(nb.cells)} cells ({code_cells_executed} code cells executed).")

    # Validate notebook schema
    nbformat.validate(nb)
    print("Notebook passed nbformat schema validation.")

    # Target destinations
    target_files = [
        r"d:\data_science_course_26\week_05\Week_5_Day_33_Advanced_SQL_Recursive_CTE_Data_Quality_Optimization.ipynb",
        r"d:\data_science_course_26\Week_5_Day_33_Advanced_SQL_Recursive_CTE_Data_Quality_Optimization.ipynb"
    ]

    for target_path in target_files:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        with open(target_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        file_size_kb = os.path.getsize(target_path) / 1024
        print(f"Saved: {target_path} ({file_size_kb:,.1f} KB)")

    return nb

if __name__ == "__main__":
    assemble_and_execute()
