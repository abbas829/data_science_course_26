"""assemble.py

Executes all parts (01 through 11) in sequential order in a clean in-memory environment,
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

def load_all_parts():
    import part01_foundations_and_math
    import part02_bagging_and_bootstrap
    import part03_random_forests_and_oob
    import part04_extra_trees_and_boosting
    import part05_pipelines_tuning_importance
    import part06_voting_and_stacking
    import part07_capstone_projects
    import part08_debugging_clinic
    import part09_reusable_toolkit
    import part10_exercises_and_challenges
    import part11_interview_and_mastery

    parts = [
        ("Part 01: Foundations & Mathematics (Sections A-B)", part01_foundations_and_math.get_cells()),
        ("Part 02: Bootstrap Sampling & Bagging (Section C)", part02_bagging_and_bootstrap.get_cells()),
        ("Part 03: Random Forests & OOB Evaluation (Sections D-E)", part03_random_forests_and_oob.get_cells()),
        ("Part 04: Extra Trees & Boosting (Sections F-H)", part04_extra_trees_and_boosting.get_cells()),
        ("Part 05: Pipelines, Tuning & Importance (Sections I-L)", part05_pipelines_tuning_importance.get_cells()),
        ("Part 06: Voting & Stacking (Section M)", part06_voting_and_stacking.get_cells()),
        ("Part 07: Comprehensive Capstones (Sections N-O)", part07_capstone_projects.get_cells()),
        ("Part 08: Debugging Clinic (Section P)", part08_debugging_clinic.get_cells()),
        ("Part 09: Reusable Toolkit (Section Q)", part09_reusable_toolkit.get_cells()),
        ("Part 10: 50 Exercises & 10 Challenges (Sections R-S)", part10_exercises_and_challenges.get_cells()),
        ("Part 11: Interview Prep, Guides & Exam (Sections T-W)", part11_interview_and_mastery.get_cells()),
    ]
    return parts

def assemble_and_run():
    print("=== Assembling Week 10 Day 67 Notebook ===")
    parts = load_all_parts()
    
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
    filename = "Week_10_Day_67_Ensemble_Learning_Bagging_Random_Forests_and_Boosting.ipynb"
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
