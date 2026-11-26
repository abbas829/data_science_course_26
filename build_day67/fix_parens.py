import glob
import re

files = glob.glob('build_day67/part*.py')
for f in sorted(files):
    with open(f, 'r', encoding='utf-8') as fp:
        content = fp.read()
    
    # Replace any line that is exactly '""")' with '"""))'
    fixed = re.sub(r'^\s*\"\"\"\)\s*$', '"""))', content, flags=re.MULTILINE)
    
    with open(f, 'w', encoding='utf-8') as fp:
        fp.write(fixed)
    print(f"Processed {f}")
