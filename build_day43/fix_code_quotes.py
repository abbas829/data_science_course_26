import glob
import ast
import importlib.util

files = sorted(glob.glob('d:/data_science_course_26/build_day43/part*.py'))

for f in files:
    with open(f, 'r', encoding='utf-8') as fp:
        txt = fp.read()
    if r'\"\"\"' in txt:
        txt = txt.replace(r'\"\"\"', "'''")
        with open(f, 'w', encoding='utf-8') as fp:
            fp.write(txt)
        print(f"Replaced \\\"\\\"\\\" with ''' in {f}")

print("\nNow testing ast.parse on all cells across all modules...")
error_count = 0
for f in files:
    spec = importlib.util.spec_from_file_location('mod', f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cells = mod.get_cells()
    for idx, (ctype, ctext) in enumerate(cells):
        if ctype == 'code':
            try:
                ast.parse(ctext)
            except SyntaxError as e:
                print(f"{f} cell {idx} SyntaxError: {e}")
                error_count += 1

print(f"\nCompleted check. Total remaining SyntaxErrors: {error_count}")
