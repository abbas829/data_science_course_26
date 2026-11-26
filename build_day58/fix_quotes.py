"""
fix_quotes.py
Inspect and fix triple-double-quote string encapsulation in modular part scripts.
"""

import py_compile
import re

files_to_check = [
    'part04_advanced_numerical_transforms.py',
    'part05_high_cardinality_categoricals.py',
    'part06_interactions_and_domain_features.py',
    'part07_temporal_and_entity_representations.py',
    'part08_text_representations_and_sparse.py',
    'part10_custom_transformers_and_pipelines.py',
    'part11_representation_comparison_and_drift.py',
    'part14_challenges_and_master_project.py'
]

for filename in files_to_check:
    print(f"Checking {filename}...")
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # We want to replace cells.append(("code", r"""...""")) with cells.append(("code", r'''...'''))
    # But ONLY for code cells where docstrings with """ exist inside.
    # Let's find each cells.append(("code", ...))
    # A safe way: split by 'cells.append(("code", '
    parts = content.split('cells.append(("code", ')
    new_parts = [parts[0]]
    
    for p in parts[1:]:
        if p.startswith('r"""'):
            # The code cell starts with r"""
            # Find the closing """))
            # Notice that """ in docstrings broke it.
            # If we change the opening r""" to r''' and the corresponding closing """)) to '''))
            # Wait: how to find the closing """))?
            # It's at the end of this cell, right before the next cells.append or return cells
            # Let's inspect where it ends:
            # Typically right before \n\n    # or \n\n    return cells
            # Let's see: we can match r'"""\)\)\s*$' or similar.
            pass

print("Inspection tool ready.")
