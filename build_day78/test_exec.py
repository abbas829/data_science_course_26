"""test_exec.py
Test executing all code cells sequentially to ensure zero runtime errors.
"""
import sys
import time
import io
import contextlib
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, 'd:/data_science_course_26/build_day78')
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
    ('Part 01', part01_dl_architecture_and_training),
    ('Part 02', part02_hardware_and_foundations),
    ('Part 03', part03_cnn_and_benchmarking),
    ('Part 04', part04_optimization_transfer_serialization),
    ('Part 05', part05_serving_scale_monitoring_edge_llm),
    ('Part 06', part06_capstone_project),
    ('Part 07', part07_engineering_toolkit),
    ('Part 08', part08_debugging_laboratory),
    ('Part 09', part09_practical_exercises_50),
    ('Part 10', part10_challenges_and_interviews),
    ('Part 11', part11_cheatsheets_exam_preview)
]

import __main__
exec_env = __main__.__dict__
exec_env.update({
    '__name__': '__main__',
    '__file__': 'Week_12_Day_78_Advanced_AI_Deep_Learning_System_Architecture.ipynb',
})

code_cell_index = 0
total_start = time.time()

for mod_name, mod in modules:
    cells = mod.get_cells()
    for idx, (cell_type, source) in enumerate(cells):
        if cell_type == "code":
            code_cell_index += 1
            print(f"[{code_cell_index:02d}] Executing code cell from {mod_name} (cell {idx})...", end="", flush=True)
            cell_start = time.time()
            try:
                # Capture stdout
                stdout_buf = io.StringIO()
                with contextlib.redirect_stdout(stdout_buf):
                    exec(source, exec_env)
                plt.close('all')
                elapsed = time.time() - cell_start
                out_snippet = stdout_buf.getvalue().strip()
                first_line = out_snippet.split('\n')[0] if out_snippet else "Done (no stdout)"
                print(f" SUCCESS in {elapsed:.2f}s | Output: {first_line[:60]}")
            except Exception as e:
                elapsed = time.time() - cell_start
                print(f" FAILED in {elapsed:.2f}s")
                import traceback
                traceback.print_exc()
                sys.exit(1)

total_elapsed = time.time() - total_start
print(f"\nAll {code_cell_index} code cells executed successfully in {total_elapsed:.2f}s!")
