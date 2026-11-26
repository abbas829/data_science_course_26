"""
assemble.py
Master Notebook Assembler, Live Executor, and Validator for Week 13, Day 85.
Notebook: Week_13_Day_85_Advanced_Agentic_AI_Applications_Real_World_Autonomous_AI_Products.ipynb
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

import module01_foundations_product_arch
import module02_research_assistant
import module03_coding_agent
import module04_datascience_agent
import module05_business_automation
import module06_orchestration_patterns
import module07_memory_tools_ui_security
import module08_evaluation_framework
import module09_complete_capstone
import module10_deployment_cost_portfolio
import module11_reusable_toolkit
import module12_debugging_scenarios
import module13_exercises_and_solutions
import module14_challenges_and_guidance
import module15_interviews_cheatsheets_exam

modules = [
    ("Module 01: Foundations & Architecture (Ch 1 - 3)", module01_foundations_product_arch),
    ("Module 02: Research Assistant (Ch 4)", module02_research_assistant),
    ("Module 03: Coding Agent (Ch 5)", module03_coding_agent),
    ("Module 04: Data Science Agent (Ch 6)", module04_datascience_agent),
    ("Module 05: Business Automation Agent (Ch 7)", module05_business_automation),
    ("Module 06: Advanced Orchestration Patterns (Ch 8)", module06_orchestration_patterns),
    ("Module 07: Memory, Tools, UI, and Security (Ch 9 - 12)", module07_memory_tools_ui_security),
    ("Module 08: Evaluation Framework (Ch 13)", module08_evaluation_framework),
    ("Module 09: Complete Product Capstone Studio (Ch 14)", module09_complete_capstone),
    ("Module 10: Deployment, Cost & Portfolio Projects (Ch 15 - 17)", module10_deployment_cost_portfolio),
    ("Module 11: 20-Class Reusable Toolkit (Ch 18)", module11_reusable_toolkit),
    ("Module 12: 42 Debugging Scenarios (Ch 19)", module12_debugging_scenarios),
    ("Module 13: 52 Hands-On Exercises & Solutions (Ch 20)", module13_exercises_and_solutions),
    ("Module 14: 10 Advanced Real-World Challenges (Ch 21)", module14_challenges_and_guidance),
    ("Module 15: 60 Q&As, 10 Cheat Sheets, Exam & Rubric (Ch 22 - 24)", module15_interviews_cheatsheets_exam)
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
    print("WEEK 13, DAY 85: NOTEBOOK ASSEMBLY & LIVE EXECUTION PIPELINE")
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

    output_filename = "Week_13_Day_85_Advanced_Agentic_AI_Applications_Real_World_Autonomous_AI_Products.ipynb"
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
    print("WEEK 13, DAY 85 NOTEBOOK GENERATION COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
