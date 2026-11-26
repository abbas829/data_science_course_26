"""
assemble.py
Master Notebook Assembler, Live Executor, and Schema Validator for Week 13, Day 86.
Notebook: Week_13_Day_86_Advanced_Agentic_AI_Deployment_Scaling_Production_MLOps.ipynb
"""
import sys
import os
import io
import time
import base64
import contextlib
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nbformat
from nbformat import v4 as nbf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import module01_production_foundations_arch
import module02_backend_fastapi_async_db
import module03_docker_containerization
import module04_cloud_kubernetes
import module05_scaling_distributed_reliability
import module06_model_serving_rag
import module07_monitoring_reliability_slo
import module08_cicd_automated_testing
import module09_security_governance
import module10_cost_engineering
import module11_complete_capstone
import module12_toolkit_reusable
import module13_debugging_scenarios
import module14_exercises_and_solutions
import module15_challenges
import module16_interviews_cheatsheets_exam

modules = [
    ("Module 01: Foundations & Architecture (Ch 1 - 2)", module01_production_foundations_arch),
    ("Module 02: Backend, FastAPI & Persistence (Ch 3 - 5)", module02_backend_fastapi_async_db),
    ("Module 03: Docker & Containerization (Ch 6 - 7)", module03_docker_containerization),
    ("Module 04: Cloud Architecture & Kubernetes (Ch 8 - 10)", module04_cloud_kubernetes),
    ("Module 05: Scalability & Distributed Reliability (Ch 11 - 12)", module05_scaling_distributed_reliability),
    ("Module 06: Model Serving & RAG Infrastructure (Ch 13 - 14)", module06_model_serving_rag),
    ("Module 07: Observability, Metrics & SLOs (Ch 15 - 16)", module07_monitoring_reliability_slo),
    ("Module 08: CI/CD & Automated Testing (Ch 17 - 18)", module08_cicd_automated_testing),
    ("Module 09: Security & Production Governance (Ch 19 - 20)", module09_security_governance),
    ("Module 10: Cost Engineering & Optimization (Ch 21)", module10_cost_engineering),
    ("Module 11: Complete Production Capstone (Ch 22)", module11_complete_capstone),
    ("Module 12: Reusable Engineering Toolkit (Ch 23)", module12_toolkit_reusable),
    ("Module 13: 42 Debugging Scenarios (Ch 24)", module13_debugging_scenarios),
    ("Module 14: 52 Hands-On Exercises & Solutions (Ch 25)", module14_exercises_and_solutions),
    ("Module 15: 10 Advanced Engineering Challenges (Ch 26)", module15_challenges),
    ("Module 16: 60 Q&As, 14 Cheat Sheets & Final Exam (Ch 27 - 29)", module16_interviews_cheatsheets_exam)
]

def capture_figures():
    """Captures open Matplotlib figures as Base64 PNG display outputs."""
    outputs = []
    for num in plt.get_fignums():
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
    print("=" * 85)
    print("WEEK 13, DAY 86: NOTEBOOK ASSEMBLY & LIVE EXECUTION PIPELINE")
    print("=" * 85)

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

    output_filename = "Week_13_Day_86_Advanced_Agentic_AI_Deployment_Scaling_Production_MLOps.ipynb"
    output_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), output_filename)

    exec_env = {
        '__name__': '__main__',
        '__file__': output_filename,
    }

    execution_count = 0
    total_cells = 0
    code_cells_count = 0
    total_plots = 0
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
                    stdout_str = stdout_buf.getvalue()
                    if stdout_str:
                        cell_outputs.append(nbf.new_output(
                            output_type='stream',
                            name='stdout',
                            text=stdout_str
                        ))

                    fig_outputs = capture_figures()
                    total_plots += len(fig_outputs)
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

    print("\n" + "=" * 85)
    print("VALIDATING JUPYTER NOTEBOOK FORMAT SCHEMA...")
    print("=" * 85)
    try:
        nbformat.validate(nb)
        print("Schema Validation: PASS (Valid Jupyter Notebook Format v4)")
    except Exception as e:
        print(f"Schema Validation: FAIL ({e})")
        sys.exit(1)

    print(f"\nWriting notebook to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    file_size_bytes = os.path.getsize(output_path)
    file_size_kb = file_size_bytes / 1024.0
    total_elapsed = time.time() - start_total_time

    print("=" * 85)
    print("ASSEMBLY & EXECUTION SUMMARY")
    print("=" * 85)
    print(f"Total Notebook Cells:      {total_cells}")
    print(f"Markdown Documentation:    {total_cells - code_cells_count} cells")
    print(f"Live Executed Code Cells:  {code_cells_count} cells")
    print(f"Captured Visual Plots:     {total_plots}")
    print(f"Total Pipeline Runtime:    {total_elapsed:.2f} seconds")
    print(f"Generated File Size:       {file_size_kb:.2f} KB ({file_size_bytes:,} bytes)")
    print(f"Destination Path:          {output_path}")
    print("=" * 85)
    print("WEEK 13, DAY 86 NOTEBOOK GENERATION COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
