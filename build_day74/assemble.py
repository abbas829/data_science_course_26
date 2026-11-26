"""assemble.py
Executes all Day 74 parts (01 through 11) in sequential order in a clean in-memory environment,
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
    import part01_intro_and_datasets
    import part02_baselines_and_coefficients
    import part03_permutation_pdp_ice
    import part04_shap_foundations_and_tabular
    import part05_lime_and_counterfactuals
    import part06_diagnostics_and_responsibility
    import part07_reusable_toolkit_and_unit_tests
    import part08_debugging_clinic
    import part09_exercises_and_solutions
    import part10_challenges_and_interviews
    import part11_cheatsheets_exam_and_capstones

    parts = [
        ("Part 01: Intro & Datasets (Sections 1-3)", part01_intro_and_datasets.get_cells()),
        ("Part 02: Baselines & Coefficients (Sections 4-5)", part02_baselines_and_coefficients.get_cells()),
        ("Part 03: Permutation, PDP & ICE (Sections 6-8)", part03_permutation_pdp_ice.get_cells()),
        ("Part 04: SHAP Foundations & Tabular (Section 9)", part04_shap_foundations_and_tabular.get_cells()),
        ("Part 05: LIME & Counterfactuals (Sections 10-12)", part05_lime_and_counterfactuals.get_cells()),
        ("Part 06: Diagnostics & Responsibility (Sections 13-14)", part06_diagnostics_and_responsibility.get_cells()),
        ("Part 07: Reusable Toolkit & Unit Tests (Section 15)", part07_reusable_toolkit_and_unit_tests.get_cells()),
        ("Part 08: Debugging Clinic (Section 16)", part08_debugging_clinic.get_cells()),
        ("Part 09: 50 Exercises & Solutions (Sections 17-18)", part09_exercises_and_solutions.get_cells()),
        ("Part 10: 10 Challenges & 40 Senior Interview Q&As (Sections 19-20)", part10_challenges_and_interviews.get_cells()),
        ("Part 11: Cheat Sheets, Exam, Capstones & Summary (Sections 21-24)", part11_cheatsheets_exam_and_capstones.get_cells()),
    ]
    return parts

def assemble_and_run():
    print("=" * 85)
    print("ASSEMBLING WEEK 11 DAY 74 MASTER NOTEBOOK")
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
    filename = "Week_11_Day_74_Advanced_Model_Interpretability_Explainable_AI_SHAP_LIME_Diagnostics.ipynb"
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
