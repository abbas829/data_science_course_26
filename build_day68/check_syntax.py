import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assemble import load_all_parts

parts = load_all_parts()
code_cell_idx = 0
errors = 0

for part_name, cells in parts:
    for cell_type, content in cells:
        if cell_type == "code":
            code_cell_idx += 1
            try:
                compile(content, f"Cell_{code_cell_idx}", "exec")
            except Exception as e:
                print(f"Syntax Error in {part_name} - Code Cell {code_cell_idx}: {e}")
                errors += 1

if errors == 0:
    print(f"All {code_cell_idx} code cells compiled with ZERO syntax errors!")
else:
    print(f"Found {errors} syntax errors.")
