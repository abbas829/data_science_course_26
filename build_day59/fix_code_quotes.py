"""
fix_code_quotes.py
Converts outer r\"\"\"...\"\"\" to r'''...''' for code cells so that inner triple double quotes
used in Python docstrings do not cause syntax errors.
"""

import glob
import py_compile

def fix_file(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split lines
    lines = content.split('\n')
    new_lines = []
    in_code_block = False

    for line in lines:
        if line.strip().startswith('cells.append(("code", r"""'):
            new_lines.append(line.replace('r"""', "r'''", 1))
            in_code_block = True
        elif in_code_block and line.rstrip().endswith('"""))'):
            # replace last occurrence of """)) with '''))
            idx = line.rfind('"""))')
            new_line = line[:idx] + "'''))" + line[idx+5:]
            new_lines.append(new_line)
            in_code_block = False
        else:
            new_lines.append(line)

    fixed_content = '\n'.join(new_lines)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(fixed_content)

for fn in sorted(glob.glob("part*.py")):
    try:
        py_compile.compile(fn, doraise=True)
        print(f"{fn}: already valid syntax")
    except Exception:
        print(f"Fixing {fn}...")
        fix_file(fn)
        try:
            py_compile.compile(fn, doraise=True)
            print(f" -> {fn}: FIXED and compiled successfully!")
        except Exception as e:
            print(f" -> {fn}: Still error: {e}")
