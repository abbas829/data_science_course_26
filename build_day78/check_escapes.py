import glob
import sys

for fname in sorted(glob.glob('d:/data_science_course_26/build_day78/part*.py')):
    with open(fname, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line_idx, line in enumerate(lines, 1):
        if 'print("\\n' in line or 'print(f"\\n' in line or 'print(\'\\n' in line:
            print(f"{fname}:{line_idx}: {line.strip()}")
        elif '\\n' in line and 'cells.append(("code"' in "".join(lines[max(0, line_idx-30):line_idx]):
            # Check if this line has unescaped backslash-n in python code
            if '"\\n"' in line or '"\\n' in line or "'\\n" in line:
                print(f"[POTENTIAL] {fname}:{line_idx}: {line.strip()}")
