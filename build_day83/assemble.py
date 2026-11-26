"""assemble.py
Master Notebook Assembler, Live Executor, and Validator for Week 12, Day 83.
Notebook: Week_12_Day_83_Advanced_LLM_Evaluation_Guardrails_AI_Safety_Observability.ipynb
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

import part01_foundations_eval_dataset
import part02_evaluation_metrics
import part03_rag_evaluation
import part04_tool_agent_evaluation
import part05_guardrails_responsible_ai
import part06_red_teaming_observability
import part07_reliability_engineering
import part08_complete_capstone
import part09_reusable_toolkit
import part10_debugging_exercises_challenges
import part11_interviews_cheatsheets_exam

modules = [
    ("Mod 01: Foundations, Framework & 52-Case Eval Dataset", part01_foundations_eval_dataset),
    ("Mod 02: Evaluation Metrics (EM/F1/BLEU/ROUGE/Cosine/Judge)", part02_evaluation_metrics),
    ("Mod 03: RAG Evaluation (Precision@K, Recall@K, MRR, NDCG)", part03_rag_evaluation),
    ("Mod 04: Tool-Calling (22 Cases) & Agent Workflow Eval", part04_tool_agent_evaluation),
    ("Mod 05: Guardrails (Input/Output/PII/Injection) & Fairness", part05_guardrails_responsible_ai),
    ("Mod 06: Red Teaming (32 Cases) & Observability/Tracing/P99", part06_red_teaming_observability),
    ("Mod 07: Reliability Engineering (Retry/CB/Cache/Drift)", part07_reliability_engineering),
    ("Mod 08: Complete 20-Scenario Enterprise Capstone", part08_complete_capstone),
    ("Mod 09: 20-Class Reusable Production Engineering Toolkit", part09_reusable_toolkit),
    ("Mod 10: 35 Debugging Scenarios, 50 Exercises & 10 Challenges", part10_debugging_exercises_challenges),
    ("Mod 11: 60 Interview Q&As, 20 Cheat Sheets, Exam & Preview", part11_interviews_cheatsheets_exam)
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
    print("WEEK 12, DAY 83: NOTEBOOK ASSEMBLY & LIVE EXECUTION PIPELINE")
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

    exec_env = {
        '__name__': '__main__',
        '__file__': 'Week_12_Day_83_Advanced_LLM_Evaluation_Guardrails_AI_Safety_Observability.ipynb',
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
    nbformat.validate(nb)
    print("Schema Validation: PASSED! (Compliant with nbformat v4)")

    target_root = "d:/data_science_course_26/Week_12_Day_83_Advanced_LLM_Evaluation_Guardrails_AI_Safety_Observability.ipynb"
    target_week12 = "d:/data_science_course_26/week_12/Week_12_Day_83_Advanced_LLM_Evaluation_Guardrails_AI_Safety_Observability.ipynb"
    os.makedirs(os.path.dirname(target_week12), exist_ok=True)

    with open(target_root, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    with open(target_week12, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    size_mb = os.path.getsize(target_root) / (1024.0 * 1024.0)
    total_time = time.time() - start_total_time

    print("=" * 85)
    print(f"BUILD COMPLETE in {total_time:.2f} seconds!")
    print(f"Total Cells:        {total_cells} ({code_cells_count} code, {total_cells - code_cells_count} markdown)")
    print(f"Embedded Plots:     {total_plots}")
    print(f"Root Notebook:      {target_root} ({size_mb:.2f} MB)")
    print(f"Week 12 Notebook:   {target_week12} ({size_mb:.2f} MB)")
    print("=" * 85)

if __name__ == "__main__":
    main()
