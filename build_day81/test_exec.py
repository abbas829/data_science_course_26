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

sys.path.insert(0, 'd:/data_science_course_26/build_day81')

import part01_to_04_foundations_sft_math
import part05_to_08_datasets_tokenization_tiny_model
import part09_to_14_full_ft_peft_lora_qlora_adapters
import part15_to_19_hyperparams_eval_chat_alignment
import part20_to_23_quality_hf_versioning_decision
import part24_complete_capstone
import part25_reusable_toolkit
import part26_debugging_laboratory
import part27_50_exercises
import part28_to_29_challenges_and_interviews
import part30_to_32_cheatsheets_exam_preview

modules = [
    ("Mod 01", part01_to_04_foundations_sft_math),
    ("Mod 02", part05_to_08_datasets_tokenization_tiny_model),
    ("Mod 03", part09_to_14_full_ft_peft_lora_qlora_adapters),
    ("Mod 04", part15_to_19_hyperparams_eval_chat_alignment),
    ("Mod 05", part20_to_23_quality_hf_versioning_decision),
    ("Mod 06", part24_complete_capstone),
    ("Mod 07", part25_reusable_toolkit),
    ("Mod 08", part26_debugging_laboratory),
    ("Mod 09", part27_50_exercises),
    ("Mod 10", part28_to_29_challenges_and_interviews),
    ("Mod 11", part30_to_32_cheatsheets_exam_preview)
]

import __main__
exec_env = __main__.__dict__
exec_env.update({
    '__name__': '__main__',
    '__file__': 'Week_12_Day_81_LLM_Fine_Tuning_LoRA_QLoRA_Supervised_Training.ipynb',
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
