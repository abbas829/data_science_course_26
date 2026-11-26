"""assemble.py
Executes all Day 75 parts (01 through 12) in sequential order in a clean in-memory environment,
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
    import part01_foundations_and_patterns
    import part02_datasets_and_pipelines
    import part03_serialization_and_inference
    import part04_modular_code_and_apis
    import part05_testing_logging_monitoring
    import part06_drift_and_governance
    import part07_devops_docker_cloud
    import part08_capstone_projects
    import part09_debugging_laboratory
    import part10_exercises_and_solutions
    import part11_challenges_and_interviews
    import part12_cheatsheets_exam_and_capstones

    parts = [
        ("Part 01: Foundations & Patterns (Sections 1-3)", part01_foundations_and_patterns.get_cells()),
        ("Part 02: Datasets & Pipelines (Sections 4-6)", part02_datasets_and_pipelines.get_cells()),
        ("Part 03: Serialization & Inference (Sections 7-10)", part03_serialization_and_inference.get_cells()),
        ("Part 04: Modular Code & APIs (Sections 11-13)", part04_modular_code_and_apis.get_cells()),
        ("Part 05: Testing, Logging & Monitoring (Sections 14-16)", part05_testing_logging_monitoring.get_cells()),
        ("Part 06: Drift & Governance (Sections 17-20)", part06_drift_and_governance.get_cells()),
        ("Part 07: DevOps, Docker & Cloud (Sections 21-27)", part07_devops_docker_cloud.get_cells()),
        ("Part 08: Capstone Projects A & B (Sections 28-29)", part08_capstone_projects.get_cells()),
        ("Part 09: Debugging Laboratory (Section 30)", part09_debugging_laboratory.get_cells()),
        ("Part 10: 50 Exercises & Solutions (Section 31)", part10_exercises_and_solutions.get_cells()),
        ("Part 11: 10 Challenges & 40 Interviews (Sections 32-33)", part11_challenges_and_interviews.get_cells()),
        ("Part 12: Cheat Sheets, Exam & Reflections (Sections 34-37)", part12_cheatsheets_exam_and_capstones.get_cells()),
    ]
    return parts

def assemble_and_run():
    print("=" * 85)
    print("ASSEMBLING WEEK 11 DAY 75 MASTER NOTEBOOK")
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
        "RANDOM_STATE": 42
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
    filename = "Week_11_Day_75_Model_Deployment_MLOps_Model_Serialization_Monitoring.ipynb"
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
