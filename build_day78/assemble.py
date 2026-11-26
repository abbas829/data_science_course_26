"""assemble.py
Master Notebook Assembler, Live Executor, and Validator for Week 12, Day 78.
"""
import sys
import os
import io
import time
import base64
import contextlib
import traceback

# Ensure working directory and modules can be resolved
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nbformat
from nbformat import v4 as nbf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import all 11 curriculum modules
import part01_dl_architecture_and_training
import part02_hardware_and_foundations
import part03_cnn_and_benchmarking
import part04_optimization_transfer_serialization
import part05_serving_scale_monitoring_edge_llm
import part06_capstone_project
import part07_engineering_toolkit
import part08_debugging_laboratory
import part09_practical_exercises_50
import part10_challenges_and_interviews
import part11_cheatsheets_exam_preview

modules = [
    ("Part 01: DL Lifecycle & Training Dynamics", part01_dl_architecture_and_training),
    ("Part 02: Hardware Foundations & MLP", part02_hardware_and_foundations),
    ("Part 03: CNN Architecture & Benchmarking", part03_cnn_and_benchmarking),
    ("Part 04: Optimization, Distillation & Serialization", part04_optimization_transfer_serialization),
    ("Part 05: Serving, Monitoring, Edge & LLMs", part05_serving_scale_monitoring_edge_llm),
    ("Part 06: Capstone Project (25 Steps)", part06_capstone_project),
    ("Part 07: Enterprise Engineering Toolkit", part07_engineering_toolkit),
    ("Part 08: Production Debugging Laboratory", part08_debugging_laboratory),
    ("Part 09: 50 Practical Exercises & Solutions", part09_practical_exercises_50),
    ("Part 10: 10 Challenges & 50 Interview Q&A", part10_challenges_and_interviews),
    ("Part 11: Cheat Sheets, Mastery Exam & Preview", part11_cheatsheets_exam_preview)
]

def capture_figures():
    """Capture all active matplotlib figures as base64 PNG output objects."""
    outputs = []
    fig_nums = plt.get_fignums()
    for num in fig_nums:
        fig = plt.figure(num)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode('utf-8')
        outputs.append(nbf.new_output(
            output_type='display_data',
            data={'image/png': img_b64}
        ))
        plt.close(fig)
    return outputs

def main():
    print("=" * 80)
    print("WEEK 12, DAY 78: NOTEBOOK ASSEMBLY & LIVE EXECUTION PIPELINE")
    print("=" * 80)
    
    nb = nbf.new_notebook()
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

    import __main__
    exec_env = __main__.__dict__
    exec_env.update({
        '__name__': '__main__',
        '__file__': 'Week_12_Day_78_Advanced_AI_Deep_Learning_System_Architecture.ipynb',
    })

    execution_count = 0
    total_cells = 0
    code_cells_count = 0
    start_total_time = time.time()

    for mod_title, mod in modules:
        print(f"\n--- Processing {mod_title} ---")
        cells = mod.get_cells()
        for idx, (cell_type, source) in enumerate(cells):
            total_cells += 1
            if cell_type == "markdown":
                nb.cells.append(nbf.new_markdown_cell(source))
            elif cell_type == "code":
                code_cells_count += 1
                execution_count += 1
                print(f"  [Code Cell {execution_count:02d}] Executing...", end="", flush=True)
                t_cell_start = time.time()
                
                stdout_buf = io.StringIO()
                stderr_buf = io.StringIO()
                
                cell_outputs = []
                try:
                    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                        exec(source, exec_env)
                    
                    elapsed = time.time() - t_cell_start
                    
                    # Capture stdout
                    stdout_str = stdout_buf.getvalue()
                    if stdout_str:
                        cell_outputs.append(nbf.new_output(
                            output_type='stream',
                            name='stdout',
                            text=stdout_str
                        ))
                        
                    # Capture plots
                    fig_outputs = capture_figures()
                    cell_outputs.extend(fig_outputs)
                    
                    nb.cells.append(nbf.new_code_cell(
                        source=source,
                        execution_count=execution_count,
                        outputs=cell_outputs
                    ))
                    
                    first_line = stdout_str.strip().split('\n')[0] if stdout_str.strip() else "Completed"
                    print(f" SUCCESS in {elapsed:.2f}s | {first_line[:50]}")
                    
                except Exception as e:
                    elapsed = time.time() - t_cell_start
                    print(f" FAILED in {elapsed:.2f}s")
                    traceback.print_exc()
                    
                    stderr_str = stderr_buf.getvalue()
                    error_trace = traceback.format_exc()
                    cell_outputs.append(nbf.new_output(
                        output_type='error',
                        ename=type(e).__name__,
                        evalue=str(e),
                        traceback=error_trace.splitlines()
                    ))
                    nb.cells.append(nbf.new_code_cell(
                        source=source,
                        execution_count=execution_count,
                        outputs=cell_outputs
                    ))
                    print(f"\nFATAL: Code execution error in {mod_title}, cell {idx}!")
                    sys.exit(1)

    # Validate notebook schema
    print("\n" + "=" * 80)
    print("VALIDATING JUPYTER NOTEBOOK FORMAT SCHEMA...")
    try:
        nbformat.validate(nb)
        print("Schema Validation: PASSED! (Compliant with nbformat v4)")
    except Exception as e:
        print(f"Schema Validation: FAILED: {e}")
        sys.exit(1)

    # Target delivery paths
    target_root = "d:/data_science_course_26/Week_12_Day_78_Advanced_AI_Deep_Learning_System_Architecture.ipynb"
    target_week12 = "d:/data_science_course_26/week_12/Week_12_Day_78_Advanced_AI_Deep_Learning_System_Architecture.ipynb"

    os.makedirs(os.path.dirname(target_week12), exist_ok=True)

    print(f"\nWriting notebook to:")
    print(f"  1. {target_root}")
    with open(target_root, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
        
    print(f"  2. {target_week12}")
    with open(target_week12, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    file_size_mb_root = os.path.getsize(target_root) / (1024.0 * 1024.0)
    file_size_mb_w12 = os.path.getsize(target_week12) / (1024.0 * 1024.0)
    total_time = time.time() - start_total_time

    print("=" * 80)
    print(f"BUILD COMPLETE in {total_time:.2f} seconds!")
    print(f"Total Cells:        {total_cells} ({code_cells_count} executable code, {total_cells - code_cells_count} markdown)")
    print(f"Root Notebook:      {target_root} ({file_size_mb_root:.2f} MB)")
    print(f"Week 12 Notebook:   {target_week12} ({file_size_mb_w12:.2f} MB)")
    print("=" * 80)

if __name__ == "__main__":
    main()
