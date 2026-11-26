"""
fix_syntax.py
Replaces outer r\"\"\"...\"\"\" with r'''...''' for code cells containing docstrings.
"""

import py_compile
import re

files_to_fix = [
    'part04_advanced_numerical_transforms.py',
    'part05_high_cardinality_categoricals.py',
    'part06_interactions_and_domain_features.py',
    'part07_temporal_and_entity_representations.py',
    'part08_text_representations_and_sparse.py',
    'part10_custom_transformers_and_pipelines.py',
    'part11_representation_comparison_and_drift.py',
    'part14_challenges_and_master_project.py'
]

for filename in files_to_fix:
    print(f"\nProcessing {filename}...")
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    new_lines = []
    in_code_cell = False
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Check if line starts a code cell with r"""
        if line.strip().startswith('cells.append(("code", r"""'):
            # Replace start with r'''
            new_lines.append(line.replace('r"""', "r'''"))
            in_code_cell = True
            i += 1
            continue
            
        # If in a code cell and line is the closing delimiter
        if in_code_cell and line.rstrip().endswith('"""))'):
            # Check if this closes the cell
            new_lines.append(line.replace('"""))', "'''))"))
            in_code_cell = False
            i += 1
            continue
            
        new_lines.append(line)
        i += 1
        
    with open(filename, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
        
    try:
        py_compile.compile(filename, doraise=True)
        print(f" -> {filename} COMPILED SUCCESSFULLY!")
    except Exception as e:
        print(f" -> {filename} ERROR: {e}")
