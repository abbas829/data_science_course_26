"""
assemble.py
Master Notebook Assembler, Live Executor, and Schema Validator for Week 13, Day 87.
Notebook: Week_13_Day_87_Advanced_AI_SaaS_Product_Engineering_Multi_Tenant_Monetization.ipynb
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

import module01_saas_foundations_strategy
import module02_multitenancy_auth_db
import module03_subscriptions_usage_payments_invoices
import module04_ai_economics_pricing
import module05_backend_frontend_admin
import module06_doc_rag_and_ds_saas
import module07_security_compliance_deployment
import module08_capstone_platform
import module09_toolkit_debugging
import module10_exercises_challenges
import module11_interviews_cheatsheets_exam

modules = [
    ("Module 01: SaaS Business Models, Product Discovery & Architecture (Ch 1 - 3)", module01_saas_foundations_strategy),
    ("Module 02: Multi-Tenancy, Auth & Database Architecture (Ch 4 - 6)", module02_multitenancy_auth_db),
    ("Module 03: Subscriptions, Usage Quotas, Payments & Invoices (Ch 7 - 10)", module03_subscriptions_usage_payments_invoices),
    ("Module 04: AI Cost Control, Unit Economics & Pricing (Ch 11 - 13)", module04_ai_economics_pricing),
    ("Module 05: SaaS Backend, Frontend & Admin Dashboard (Ch 14 - 16)", module05_backend_frontend_admin),
    ("Module 06: Commercial AI Document & Data Science SaaS (Ch 17 - 18)", module06_doc_rag_and_ds_saas),
    ("Module 07: Security, Compliance, Deployment & BI (Ch 19 - 24)", module07_security_compliance_deployment),
    ("Module 08: Complete Multi-Tenant AI SaaS Capstone (Ch 25)", module08_capstone_platform),
    ("Module 09: Reusable SaaS Toolkit & 42 Debugging Scenarios (Ch 26 - 27)", module09_toolkit_debugging),
    ("Module 10: 52 Exercises + Solutions & 10 Challenges (Ch 28 - 29)", module10_exercises_challenges),
    ("Module 11: 62 Interview Q&As, 12 Cheat Sheets & Final Exam (Ch 30 - 32)", module11_interviews_cheatsheets_exam),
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
    print("WEEK 13, DAY 87: NOTEBOOK ASSEMBLY & LIVE EXECUTION PIPELINE")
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

    output_filename = "Week_13_Day_87_Advanced_AI_SaaS_Product_Engineering_Multi_Tenant_Monetization.ipynb"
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
