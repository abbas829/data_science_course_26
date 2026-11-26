"""assemble.py
Executes all Day 71 parts (01 through 14) in sequential order in a clean in-memory environment,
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
    import part01_workflow_and_leakage
    import part02_cv_strategies
    import part03_model_benchmarking
    import part04_stacking_mathematics_and_classifier
    import part05_stacking_regressor_and_design
    import part06_probability_calibration
    import part07_threshold_optimization_and_cost
    import part08_classification_capstone
    import part09_regression_capstone
    import part10_reusable_toolkit
    import part11_debugging_clinic
    import part12_exercises_and_solutions
    import part13_challenges_and_interviews
    import part14_cheatsheets_exam_and_notes

    parts = [
        ("Part 01: 16-Step Lifecycle & Leakage Prevention (Sections 1-2)", part01_workflow_and_leakage.get_cells()),
        ("Part 02: Cross-Validation Schemes (Section 3)", part02_cv_strategies.get_cells()),
        ("Part 03: Model Benchmarking & Ensemble Matrix (Sections 4-5)", part03_model_benchmarking.get_cells()),
        ("Part 04: Stacking Mathematics & Stacking Classifier (Sections 6-7)", part04_stacking_mathematics_and_classifier.get_cells()),
        ("Part 05: Stacking Regressor & Design Decisions (Sections 8-9)", part05_stacking_regressor_and_design.get_cells()),
        ("Part 06: Probability Calibration (Sections 10-11)", part06_probability_calibration.get_cells()),
        ("Part 07: Decision Threshold Optimization & Costs (Sections 12-15)", part07_threshold_optimization_and_cost.get_cells()),
        ("Part 08: Credit Default Underwriting Capstone (Section 16)", part08_classification_capstone.get_cells()),
        ("Part 09: Chemical Process Yield Capstone (Section 17)", part09_regression_capstone.get_cells()),
        ("Part 10: Reusable 18-Function Toolkit & Unit Tests (Section 18)", part10_reusable_toolkit.get_cells()),
        ("Part 11: 20 Debugging Clinic Scenarios (Section 19)", part11_debugging_clinic.get_cells()),
        ("Part 12: 50 Exercises & Solutions (Section 20)", part12_exercises_and_solutions.get_cells()),
        ("Part 13: 10 Challenges & 40 Senior Interview Q&As (Sections 21-22)", part13_challenges_and_interviews.get_cells()),
        ("Part 14: Cheat Sheets, Final Exam, Checklists & Day 72 Preview (Sections 23-25)", part14_cheatsheets_exam_and_notes.get_cells()),
    ]
    return parts

def assemble_and_run():
    print("=" * 85)
    print("ASSEMBLING WEEK 11 DAY 71 MASTER NOTEBOOK")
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
    filename = "Week_11_Day_71_Advanced_Model_Selection_Stacking_Calibration_Threshold_Optimization.ipynb"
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
