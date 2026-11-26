import glob
import importlib.util
import ast

files = sorted(glob.glob('d:/data_science_course_26/build_day44/part*.py'))

for f in files:
    with open(f, 'r', encoding='utf-8') as fp:
        content = fp.read()
    
    orig = content
    # Replace literal print("\n with print("\\n
    content = content.replace('print("\\n', 'print("\\\\n')
    content = content.replace("print('\\n", "print('\\\\n")
    content = content.replace('print(f"\\n', 'print(f"\\\\n')
    
    # Specific fix for part06b
    bad_part06b = 'print(f"Categories Driving Severe Losses:\\n{losses[\'category\'].value_counts()}")'
    good_part06b = 'print("Categories Driving Severe Losses:"); print(losses[\'category\'].value_counts())'
    content = content.replace(bad_part06b, good_part06b)

    if content != orig:
        with open(f, 'w', encoding='utf-8') as fp:
            fp.write(content)
        print(f"Updated {f}")

print("\nVerifying AST parsing across all code cells...")
errors = 0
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
                print(f"ERROR in {f} cell {idx}: {e}")
                errors += 1

print(f"\nVerification complete. Total Syntax Errors remaining: {errors}")
