"""assemble.py
Executes all Day 72 parts (01 through 14) in sequential order in a clean in-memory environment,
captures stdout/stderr and matplotlib plots, builds a validated Jupyter notebook,
and saves the completed .ipynb to both root and week_11 directory.
"""

import os
import sys
import io
import base64
import contextlib
import time
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell, new_output

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load_all_parts():
    import part01_structure_and_datasets
    import part02_fundamentals_and_leakage
    import part03_numerical_feature_engineering
    import part04_interactions_and_splines
    import part05_categorical_feature_engineering
    import part06_feature_selection_methods
    import part07_dimensionality_reduction
    import part08_leakage_safe_pipelines
    import part09_advanced_practical_experiments
    import part10_reusable_toolkit
    import part11_debugging_clinic
    import part12_exercises_and_solutions
    import part13_challenges_and_interviews
    import part14_cheatsheets_exam_and_project

    parts = [
        ("Part 01: Structure & Datasets (Sections 1-2)", part01_structure_and_datasets.get_cells()),
        ("Part 02: Fundamentals & Leakage (Section 3)", part02_fundamentals_and_leakage.get_cells()),
        ("Part 03: Numerical Feature Engineering (Section 4)", part03_numerical_feature_engineering.get_cells()),
        ("Part 04: Interactions & Splines (Section 5)", part04_interactions_and_splines.get_cells()),
        ("Part 05: Categorical Feature Engineering (Section 6)", part05_categorical_feature_engineering.get_cells()),
        ("Part 06: Feature Selection Methods (Section 7)", part06_feature_selection_methods.get_cells()),
        ("Part 07: Dimensionality Reduction (Section 8)", part07_dimensionality_reduction.get_cells()),
        ("Part 08: Leakage-Safe Pipelines (Section 9)", part08_leakage_safe_pipelines.get_cells()),
        ("Part 09: Advanced Practical Experiments (Section 10)", part09_advanced_practical_experiments.get_cells()),
        ("Part 10: Reusable Feature Engineering Toolkit (Section 11)", part10_reusable_toolkit.get_cells()),
        ("Part 11: 25 Debugging Clinic Scenarios (Section 12)", part11_debugging_clinic.get_cells()),
        ("Part 12: 50 Exercises & Solutions (Sections 13-14)", part12_exercises_and_solutions.get_cells()),
        ("Part 13: 10 Challenges & 40 Senior Interview Q&As (Sections 15-16)", part13_challenges_and_interviews.get_cells()),
        ("Part 14: Cheat Sheets, Exam, Final Project & Summary (Sections 17-20)", part14_cheatsheets_exam_and_project.get_cells()),
    ]
    return parts

def assemble_and_run():
    print("=" * 85)
    print("ASSEMBLING WEEK 11 DAY 72 MASTER NOTEBOOK")
    print("=" * 85)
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
    
    global_env = {
        "GLOBAL_SEED": 42
    }
    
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
            print(f"Executing Code Cell {code_cell_count:02d}...", end=" ", flush=True)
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
    filename = "Week_11_Day_72_Advanced_Feature_Engineering_Selection_Interactions_Encoding_Dimensionality_Reduction.ipynb"
    root_path = os.path.join("d:\\data_science_course_26", filename)
    week11_dir = os.path.join("d:\\data_science_course_26", "week_11")
    os.makedirs(week11_dir, exist_ok=True)
    week11_path = os.path.join(week11_dir, filename)
    
    # Write to root
    with open(root_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    size_root = os.path.getsize(root_path)
    print(f"Saved notebook to: {root_path} ({size_root:,} bytes)")
    
    # Write to week_11
    with open(week11_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    size_week11 = os.path.getsize(week11_path)
    print(f"Saved notebook to: {week11_path} ({size_week11:,} bytes)")

if __name__ == "__main__":
    assemble_and_run()
