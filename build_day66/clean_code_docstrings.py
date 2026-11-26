import glob
import re

files = glob.glob('build_day66/part*.py')
for f in sorted(files):
    with open(f, 'r', encoding='utf-8') as fp:
        content = fp.read()
    
    # Replace any \"\"\" with '''
    fixed = content.replace(r'\"\"\"', "'''")
    
    with open(f, 'w', encoding='utf-8') as fp:
        fp.write(fixed)
    print(f"Replaced \\\"\\\"\\\" with ''' in {f}")
