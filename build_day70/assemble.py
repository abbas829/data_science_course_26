"""assemble.py
Executes all Day 70 parts (01 through 15) in sequential order in a clean in-memory environment,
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

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load_all_parts():
    import part01_foundations_and_math
    import part02_histogram_learning
    import part03_level_vs_leaf_wise
    import part04_lightgbm_architecture
    import part05_catboost_architecture
    import part06_categorical_comparison_and_missing_values
    import part07_guarded_lightgbm_catboost
    import part08_regression_capstone
    import part09_classification_capstone
    import part10_tuning_importance_interpretability
    import part11_speed_latency_decision_framework
    import part12_reusable_toolkit
    import part13_debugging_clinic
    import part14_exercises_and_challenges
    import part15_interviews_cheatsheets_exam_notes

    parts = [
        ("Part 01: Foundations & Revision (Section 1)", part01_foundations_and_math.get_cells()),
        ("Part 02: Histogram Learning (Section 2)", part02_histogram_learning.get_cells()),
        ("Part 03: Level-Wise vs Leaf-Wise Growth (Section 3)", part03_level_vs_leaf_wise.get_cells()),
        ("Part 04: LightGBM Architecture & Concepts (Section 4)", part04_lightgbm_architecture.get_cells()),
        ("Part 05: CatBoost Architecture & Categoricals (Section 5)", part05_catboost_architecture.get_cells()),
        ("Part 06: Categorical Comparison & Missing Values (Sections 6-7)", part06_categorical_comparison_and_missing_values.get_cells()),
        ("Part 07: Guarded LightGBM & CatBoost Practical Demo (Section 8)", part07_guarded_lightgbm_catboost.get_cells()),
        ("Part 08: End-to-End Regression Capstone (Section 9)", part08_regression_capstone.get_cells()),
        ("Part 09: End-to-End Classification Capstone (Section 10)", part09_classification_capstone.get_cells()),
        ("Part 10: Hyperparameter Tuning & Feature Importance (Sections 11-12)", part10_tuning_importance_interpretability.get_cells()),
        ("Part 11: Speed & Latency Benchmarks & Decision Matrix (Sections 13-14)", part11_speed_latency_decision_framework.get_cells()),
        ("Part 12: Reusable Python Toolkit & Unit Tests (Section 15)", part12_reusable_toolkit.get_cells()),
        ("Part 13: 20 Debugging Scenarios (Section 16)", part13_debugging_clinic.get_cells()),
        ("Part 14: 50 Exercises, Solutions & 10 Challenges (Sections 17-18)", part14_exercises_and_challenges.get_cells()),
        ("Part 15: 40 Interviews, Cheat Sheets, Final Exam & Revision (Sections 19-22)", part15_interviews_cheatsheets_exam_notes.get_cells()),
    ]
    return parts

def assemble_and_run():
    print("=== Assembling Week 10 Day 70 Notebook ===")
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
    filename = "Week_10_Day_70_LightGBM_CatBoost_Histogram_Learning_Categorical_Features.ipynb"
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
