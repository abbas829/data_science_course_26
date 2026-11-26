import sys

with open('build_day66/part01_tree_fundamentals.py', encoding='utf-8') as f:
    lines = f.readlines()

for idx, line in enumerate(lines):
    if '"""' in line:
        print(f"Line {idx+1}: {repr(line)}")
