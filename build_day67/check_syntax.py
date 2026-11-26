import glob
import ast

files = glob.glob('build_day67/part*.py')
all_ok = True
for f in sorted(files):
    print(f"Testing {f}...")
    try:
        with open(f, 'r', encoding='utf-8') as fp:
            content = fp.read()
        ast.parse(content)
        print(f"  OK: {f}")
    except SyntaxError as e:
        print(f"  SYNTAX ERROR in {f} line {e.lineno}: {e.msg}")
        all_ok = False

if all_ok:
    print("\nALL FILES PASSED SYNTAX CHECK!")
else:
    print("\nSOME FILES FAILED SYNTAX CHECK.")
