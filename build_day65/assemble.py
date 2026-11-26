"""assemble.py

Executes all parts (01 through 10) in sequential order in a clean in-memory environment,
captures stdout/stderr and matplotlib plots, builds a validated Jupyter notebook,
and saves the completed .ipynb to both root and week_10 directory.
"""

import os
import sys
import io
import base64
import contextlib
import time
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell, new_output

import part01_fundamentals_and_dataset
import part02_numerical_and_categorical
import part03_multicollinearity_and_redundancy
import part04_feature_selection_methods
import part05_leakage_safe_pipelines
import part06_capstone_project
import part07_toolkit_and_unit_tests
import part08_debugging_lab
import part09_exercises_and_challenges
import part10_interview_and_mastery

def assemble_and_run():
    print("=== Assembling Week 10 Day 65 Notebook ===")
    
    parts = [
        ("Part 01: Fundamentals and Dataset", part01_fundamentals_and_dataset.get_cells()),
        ("Part 02: Numerical and Categorical Engineering", part02_numerical_and_categorical.get_cells()),
        ("Part 03: Multicollinearity and Redundancy", part03_multicollinearity_and_redundancy.get_cells()),
        ("Part 04: Feature Selection Methods", part04_feature_selection_methods.get_cells()),
        ("Part 05: Leakage-Safe Pipelines", part05_leakage_safe_pipelines.get_cells()),
        ("Part 06: Capstone Project (23 Steps)", part06_capstone_project.get_cells()),
        ("Part 07: Reusable Toolkit and Unit Tests", part07_toolkit_and_unit_tests.get_cells()),
        ("Part 08: Diagnostic & Debugging Lab", part08_debugging_lab.get_cells()),
        ("Part 09: Exercises & Challenge Problems", part09_exercises_and_challenges.get_cells()),
        ("Part 10: Interview Prep & Mastery Exam", part10_interview_and_mastery.get_cells()),
    ]
    
    all_cells = []
    for part_name, cells in parts:
        print(f"Loaded {part_name}: {len(cells)} cells")
        all_cells.extend(cells)
        
    print(f"\nTotal cells to assemble and execute: {len(all_cells)}")
    
    # Setup execution environment
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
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
    
    global_env = {}
    
    # Configure matplotlib non-interactive backend
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    # Intercept show() to capture figures
    captured_figures = []
    def custom_show(*args, **kwargs):
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode('utf-8')
            captured_figures.append(img_b64)
            plt.close(fig)
            
    plt.show = custom_show
    global_env['plt'] = plt
    global_env['custom_show'] = custom_show

    def custom_display(*args, **kwargs):
        import pandas as pd
        for arg in args:
            if isinstance(arg, pd.DataFrame):
                print(arg.to_string())
            elif isinstance(arg, pd.Series):
                print(arg.to_string())
            else:
                print(arg)
    global_env['display'] = custom_display

    start_time = time.time()
    code_cell_count = 0
    
    for idx, (cell_type, cell_content) in enumerate(all_cells):
        if cell_type == "markdown":
            nb_cell = new_markdown_cell(source=cell_content)
            nb.cells.append(nb_cell)
        elif cell_type == "code":
            code_cell_count += 1
            print(f"Executing Code Cell {code_cell_count}...", end=" ", flush=True)
            t_cell = time.time()
            
            captured_figures.clear()
            stdout_io = io.StringIO()
            stderr_io = io.StringIO()
            
            try:
                with contextlib.redirect_stdout(stdout_io), contextlib.redirect_stderr(stderr_io):
                    exec(cell_content, global_env)
                    # Also capture any remaining open figures
                    if plt.get_fignums():
                        custom_show()
            except Exception as e:
                print(f"FAILED!\nError in Code Cell {code_cell_count}:\n{e}", file=sys.__stderr__)
                import traceback
                traceback.print_exc(file=sys.__stderr__)
                sys.exit(1)
                    
            out_str = stdout_io.getvalue()
            err_str = stderr_io.getvalue()
            
            outputs = []
            if out_str:
                outputs.append(new_output(output_type="stream", name="stdout", text=out_str))
            if err_str:
                # If warnings or stderr, include as stream
                outputs.append(new_output(output_type="stream", name="stderr", text=err_str))
                
            for b64_img in captured_figures:
                outputs.append(new_output(
                    output_type="display_data",
                    data={"image/png": b64_img, "text/plain": "<Figure size ...>"},
                    metadata={}
                ))
                
            nb_cell = new_code_cell(source=cell_content, execution_count=code_cell_count, outputs=outputs)
            nb.cells.append(nb_cell)
            print(f"Done in {time.time() - t_cell:.2f}s")
            
    total_time = time.time() - start_time
    print(f"\nAll {code_cell_count} code cells executed successfully in {total_time:.2f} seconds!")
    
    # Validate notebook schema
    nbformat.validate(nb)
    print("Notebook schema validation PASSED!")
    
    # Output file paths
    filename = "Week_10_Day_65_Feature_Selection_Feature_Engineering_and_Multicollinearity.ipynb"
    root_path = os.path.join("d:\\data_science_course_26", filename)
    week10_dir = os.path.join("d:\\data_science_course_26", "week_10")
    os.makedirs(week10_dir, exist_ok=True)
    week10_path = os.path.join(week10_dir, filename)
    
    # Write to root
    with open(root_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    size_root = os.path.getsize(root_path)
    print(f"Saved notebook to: {root_path} ({size_root:,} bytes)")
    
    # Write to week_10
    with open(week10_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    size_week10 = os.path.getsize(week10_path)
    print(f"Saved notebook to: {week10_path} ({size_week10:,} bytes)")
    
if __name__ == "__main__":
    assemble_and_run()
