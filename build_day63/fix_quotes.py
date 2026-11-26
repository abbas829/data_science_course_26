"""fix_quotes.py"""
import os

target_files = [
    'part01_workflow_and_metrics.py',
    'part02_baselines_and_residuals.py',
    'part05_model_comparison_and_subgroups.py',
    'part06_uncertainty_and_costs.py',
    'part08_toolkit_and_unit_tests.py'
]

build_dir = os.path.dirname(os.path.abspath(__file__))

for fname in target_files:
    fpath = os.path.join(build_dir, fname)
    with open(fpath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split on code cell start
    marker = 'cells.append(("code", r"""'
    parts = content.split(marker)
    new_parts = [parts[0]]
    for p in parts[1:]:
        # Find where this code cell ends: '"""))'
        idx = p.find('"""))')
        if idx != -1:
            code_body = p[:idx]
            rest = p[idx:]
            # Replace internal triple double quotes with triple single quotes
            code_body_clean = code_body.replace('"""', "'''")
            new_parts.append(code_body_clean + rest)
        else:
            new_parts.append(p)

    new_content = marker.join(new_parts)
    with open(fpath, 'w', encoding='utf-8') as f:
        f.write(new_content)
    print(f"Cleaned {fname}")
