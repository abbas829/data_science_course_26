import sys
import os
import io
import contextlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

build_dir = 'd:/data_science_course_26/build_day44'
sys.path.insert(0, build_dir)

import part01_foundations_methodology_audit
import part02_univariate_distributions
import part03_bivariate_multivariate_relationships
import part04_outliers_leakage_targets_automation
import part05_master_eda_project
import part06a_practice_exercises_1_to_25
import part06b_practice_exercises_26_to_50
import part07a_challenges_and_debugging
import part07b_business_cases_and_expert
import part08a_final_assessment_100
import part08b_exam_mistakes_interviews
import part09_checklists_models_cheatsheet

exec_globals = {
    'np': np, 'pd': pd, 'plt': plt, 'sns': sns,
    'time': __import__('time'), 'os': os, 'sys': sys,
    'rng': np.random.default_rng(42),
    'display': lambda *args: None
}

modules = [
    ("Part 01", part01_foundations_methodology_audit),
    ("Part 02", part02_univariate_distributions),
    ("Part 03", part03_bivariate_multivariate_relationships),
    ("Part 04", part04_outliers_leakage_targets_automation),
    ("Part 05", part05_master_eda_project),
    ("Part 06a", part06a_practice_exercises_1_to_25),
    ("Part 06b", part06b_practice_exercises_26_to_50),
    ("Part 07a", part07a_challenges_and_debugging),
    ("Part 07b", part07b_business_cases_and_expert),
    ("Part 08a", part08a_final_assessment_100),
    ("Part 08b", part08b_exam_mistakes_interviews),
    ("Part 09", part09_checklists_models_cheatsheet)
]

for name, mod in modules:
    cells = mod.get_cells()
    for idx, (ctype, ctext) in enumerate(cells):
        if ctype == 'code':
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(ctext, exec_globals)
                plt.close('all')
            except Exception as e:
                print(f"[FAIL] {name} cell #{idx}: {e}")
                print("Code snippet:\n", ctext[:300])
                sys.exit(1)
    print(f"[PASS] {name} passed all code cells!")

print("\nSUCCESS! All code cells executed without any errors!")
