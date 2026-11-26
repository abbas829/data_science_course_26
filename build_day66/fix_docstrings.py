import glob
import re

files = glob.glob('build_day66/part*.py')
for f in sorted(files):
    with open(f, 'r', encoding='utf-8') as fp:
        lines = fp.readlines()
        
    new_lines = []
    in_code_block = False
    
    for idx, line in enumerate(lines):
        # Check if line starts a code cell
        if 'cells.append(("code", r"""' in line or 'cells.append(("code", """' in line:
            in_code_block = True
            new_lines.append(line)
            continue
        elif in_code_block and line.strip() == '"""))':
            in_code_block = False
            new_lines.append(line)
            continue
            
        if in_code_block:
            # Replace triple quotes that are not the end of the cell
            # If line has """ but is not cell delimiter, replace """ with \"\"\"
            if '"""' in line:
                line = line.replace('"""', r'\"\"\"')
        new_lines.append(line)
        
    with open(f, 'w', encoding='utf-8') as fp:
        fp.writelines(new_lines)

print("Replaced internal docstrings in all parts.")
