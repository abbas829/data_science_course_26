"""assemble.py
Executes all Day 77 parts (01 through 13) in sequential order in a clean in-memory environment,
captures stdout/stderr and matplotlib plots, builds a validated Jupyter notebook,
and saves the completed .ipynb to both root and week_11 directory.
"""

import os
import sys
import io
import base64
import contextlib
import time
import shutil
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell, new_output

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load_all_parts():
    import part01_foundations_and_requirements
    import part02_data_and_storage_architecture
    import part03_features_training_and_selection
    import part04_evaluation_serving_deployment
    import part05_distributed_perf_reliability_monitoring
    import part06_mlops_security_cost_adrs
    import part07_real_world_case_studies
    import part08_capstone_project
    import part09_architecture_exercises_20
    import part10_debugging_laboratory_30
    import part11_practical_exercises_50
    import part12_challenges_and_interviews
    import part13_cheatsheets_exam_preview

    parts = [
        ("Part 01: Foundations & Requirements (Sections 1-4)", part01_foundations_and_requirements.get_cells()),
        ("Part 02: Data & Storage Architecture (Sections 5-7)", part02_data_and_storage_architecture.get_cells()),
        ("Part 03: Features, Training & Selection (Sections 8-10)", part03_features_training_and_selection.get_cells()),
        ("Part 04: Evaluation, Serving & Deployment (Sections 11-13)", part04_evaluation_serving_deployment.get_cells()),
        ("Part 05: Distributed, Perf, Reliability & Monitoring (Sections 14-17)", part05_distributed_perf_reliability_monitoring.get_cells()),
        ("Part 06: MLOps, Security, Cost & ADRs (Sections 18-21)", part06_mlops_security_cost_adrs.get_cells()),
        ("Part 07: Real-World Case Studies (Sections 22-25)", part07_real_world_case_studies.get_cells()),
        ("Part 08: Capstone Project (Section 26)", part08_capstone_project.get_cells()),
        ("Part 09: 20 Architecture Exercises (Section 27)", part09_architecture_exercises_20.get_cells()),
        ("Part 10: 30 Debugging Incidents (Section 28)", part10_debugging_laboratory_30.get_cells()),
        ("Part 11: 50 Practical Exercises (Section 29)", part11_practical_exercises_50.get_cells()),
        ("Part 12: 10 Challenges & 50 Interviews (Sections 30-31)", part12_challenges_and_interviews.get_cells()),
        ("Part 13: Cheat Sheets, Exam & Preview (Sections 32-35)", part13_cheatsheets_exam_preview.get_cells()),
    ]
    return parts

def assemble_and_run():
    print("=" * 85)
    print("ASSEMBLING WEEK 11 DAY 77 MASTER NOTEBOOK")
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
    
    import numpy as np
    import __main__
    global_env = __main__.__dict__
    global_env["RANDOM_STATE"] = 42
    global_env["rng"] = np.random.default_rng(42)
    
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

    # Clean up any leftover artifacts from prior runs to guarantee fresh deterministic execution
    for clean_target in ["simulated_data_architecture", "capstone_production_system", "benchmark_housing_pipeline.joblib"]:
        target_path = os.path.join(os.getcwd(), clean_target)
        if os.path.exists(target_path):
            if os.path.isdir(target_path):
                shutil.rmtree(target_path, ignore_errors=True)
            else:
                try:
                    os.remove(target_path)
                except Exception:
                    pass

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
    filename = "Week_11_Day_77_End_to_End_Machine_Learning_System_Design_Architecture.ipynb"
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
