import glob

for py_file in glob.glob(r'd:\data_science_course_26\build_day68\*.py'):
    with open(py_file, 'r', encoding='utf-8') as f:
        content = f.read()
    if r''''' in content:
        content = content.replace(r''''', "'''")
        with open(py_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Fixed {py_file}")
