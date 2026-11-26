"""assemble.py
Master Notebook Assembler, Live Executor, and Validator for Week 12, Day 82.
Notebook: Week_12_Day_82_Advanced_LLM_Application_Engineering_Function_Calling_Multimodal_AI.ipynb
"""
import sys
import os
import io
import time
import base64
import contextlib
import traceback

# Ensure build directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nbformat
from nbformat import v4 as nbf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import all 10 modules
import part01_to_02_architecture_patterns_conversations
import part03_to_04_structured_outputs_function_calling
import part05_to_06_api_integration_multimodal_ai
import part07_to_08_assistants_evaluation_observability
import part09_production_app_design
import part10_complete_capstone
import part11_reusable_toolkit
import part12_debugging_and_exercises
import part13_interview_preparation
import part14_cheatsheets_exam_summary_preview

modules = [
    ("Mod 01: Architecture Patterns & Prompt Engineering", part01_to_02_architecture_patterns_conversations),
    ("Mod 02: Structured Outputs & Function Calling", part03_to_04_structured_outputs_function_calling),
    ("Mod 03: API Integration & Multimodal AI", part05_to_06_api_integration_multimodal_ai),
    ("Mod 04: ReAct Assistants, Eval & Observability", part07_to_08_assistants_evaluation_observability),
    ("Mod 05: Production AI Architecture & Token Economics", part09_production_app_design),
    ("Mod 06: Complete 18-Stage Enterprise Capstone", part10_complete_capstone),
    ("Mod 07: 14-Tool Reusable Enterprise Toolkit", part11_reusable_toolkit),
    ("Mod 08: 30 Debugging Scenarios & 50 Exercises", part12_debugging_and_exercises),
    ("Mod 09: 50 Deep Interview Q&A", part13_interview_preparation),
    ("Mod 10: Cheat Sheets, 30-Q Mastery Exam & Preview", part14_cheatsheets_exam_summary_preview)
]

def capture_figures():
    """Captures any open matplotlib figures as base64 PNG display outputs."""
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
    print("WEEK 12, DAY 82: NOTEBOOK ASSEMBLY & LIVE EXECUTION PIPELINE")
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
        '__file__': 'Week_12_Day_82_Advanced_LLM_Application_Engineering_Function_Calling_Multimodal_AI.ipynb',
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
                    
                    stdout_str = stdout_buf.getvalue()
                    if stdout_str:
                        cell_outputs.append(nbf.new_output(
                            output_type='stream',
                            name='stdout',
                            text=stdout_str
                        ))
                        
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

    # Validate schema
    print("\n" + "=" * 80)
    print("VALIDATING JUPYTER NOTEBOOK FORMAT SCHEMA...")
    try:
        nbformat.validate(nb)
        print("Schema Validation: PASSED! (Compliant with nbformat v4)")
    except Exception as e:
        print(f"Schema Validation: FAILED: {e}")
        sys.exit(1)

    # Target delivery paths
    target_root = "d:/data_science_course_26/Week_12_Day_82_Advanced_LLM_Application_Engineering_Function_Calling_Multimodal_AI.ipynb"
    target_week12 = "d:/data_science_course_26/week_12/Week_12_Day_82_Advanced_LLM_Application_Engineering_Function_Calling_Multimodal_AI.ipynb"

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
