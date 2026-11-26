"""
assemble.py
Master Notebook Assembler, Live Executor, and Schema Validator for Week 13, Day 88.
Notebook: Week_13_Day_88_Advanced_AI_Marketplaces_Platforms_API_Monetization_Enterprise_AI.ipynb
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

import module01_platform_ecosystems_arch
import module02_multiproduct_marketplace_dev
import module03_api_platform_gateway_monetization_sdk
import module04_whitelabel_enterprise_rag_gov
import module05_microservices_events_analytics
import module06_capstone_innovation_hub
import module07_deployment_docs_strategy
import module08_toolkit_debugging
import module09_exercises_challenges
import module10_interviews_cheatsheets_exam

modules = [
    ("Module 01: AI Platforms, Business Models & Architecture (Ch 1 - 3)", module01_platform_ecosystems_arch),
    ("Module 02: Multi-Product Platform, Marketplace & Developer Portal (Ch 4 - 6)", module02_multiproduct_marketplace_dev),
    ("Module 03: API Platform, Gateway, Monetization & SDK (Ch 7 - 10)", module03_api_platform_gateway_monetization_sdk),
    ("Module 04: White-Label AI & Enterprise Org/RAG/Governance (Ch 11 - 17)", module04_whitelabel_enterprise_rag_gov),
    ("Module 05: Microservices, Event-Driven Bus & Platform Analytics (Ch 18 - 20)", module05_microservices_events_analytics),
    ("Module 06: Complete AI Innovation Hub Capstone (Ch 21)", module06_capstone_innovation_hub),
    ("Module 07: Deployment, Developer Docs & Commercial Strategy (Ch 22 - 24)", module07_deployment_docs_strategy),
    ("Module 08: Reusable Toolkit & 42 Debugging Scenarios (Ch 25 - 26)", module08_toolkit_debugging),
    ("Module 09: 52 Exercises + Solutions & 10 Challenges (Ch 27 - 28)", module09_exercises_challenges),
    ("Module 10: 62 Interview Q&As, 13 Cheat Sheets & Final Exam (Ch 29 - 31)", module10_interviews_cheatsheets_exam),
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
    print("WEEK 13, DAY 88: NOTEBOOK ASSEMBLY & LIVE EXECUTION PIPELINE")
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

    output_filename = "Week_13_Day_88_Advanced_AI_Marketplaces_Platforms_API_Monetization_Enterprise_AI.ipynb"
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
                    stderr_str = stderr_buf.getvalue()
                    combined_out = stdout_str + (f"\n[stderr]\n{stderr_str}" if stderr_str and "Ran " in stderr_str else "")
                    if combined_out:
                        cell_outputs.append(nbf.new_output(
                            output_type='stream',
                            name='stdout',
                            text=combined_out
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
                    print(f" SUCCESS in {elapsed:.2f}s | {first_line[:55]}")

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

if __name__ == "__main__":
    main()
