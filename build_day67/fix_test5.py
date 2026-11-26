with open('build_day67/part09_reusable_toolkit.py', 'r', encoding='utf-8') as f:
    content = f.read()

target = "pipe_test = build_leakage_safe_pipeline(rf_c, numeric_cols=['feat_0', 'feat_1'], categorical_cols=[])"
replacement = "pipe_test = build_leakage_safe_pipeline(clone(rf_c), numeric_cols=['feat_0', 'feat_1'], categorical_cols=[])"

if target in content:
    content = content.replace(target, replacement)
    with open('build_day67/part09_reusable_toolkit.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Fixed Test 5 clone in part09.")
else:
    print("Target not found!")
