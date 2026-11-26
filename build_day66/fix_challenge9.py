with open('build_day66/part10_exercises_and_challenges.py', 'r', encoding='utf-8') as f:
    content = f.read()

target = """reg_c9 = DecisionTreeRegressor(max_depth=4, random_state=42).fit(X_train, y_train)
prof = profile_regression_tree(reg_c9, X_val, y_val)
print("Challenge 9 Diagnostic Profile:")"""

replacement = """rng_c9 = np.random.default_rng(42)
x_c9 = rng_c9.uniform(-4, 4, size=(400, 1))
y_c9 = 2.0 * np.sin(x_c9.ravel()) + rng_c9.normal(0, 0.4, size=400)
x_c9_tr, x_c9_val = x_c9[:250], x_c9[250:]
y_c9_tr, y_c9_val = y_c9[:250], y_c9[250:]

reg_c9 = DecisionTreeRegressor(max_depth=4, random_state=42).fit(x_c9_tr, y_c9_tr)
prof = profile_regression_tree(reg_c9, x_c9_val, y_c9_val)
print("Challenge 9 Diagnostic Profile:")"""

if target in content:
    content = content.replace(target, replacement)
    with open('build_day66/part10_exercises_and_challenges.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print("Successfully replaced Challenge 9 dataset in part10.")
else:
    # Try normalizing newlines
    content_norm = content.replace('\r\n', '\n')
    target_norm = target.replace('\r\n', '\n')
    replacement_norm = replacement.replace('\r\n', '\n')
    if target_norm in content_norm:
        content_norm = content_norm.replace(target_norm, replacement_norm)
        with open('build_day66/part10_exercises_and_challenges.py', 'w', encoding='utf-8') as f:
            f.write(content_norm)
        print("Successfully replaced Challenge 9 dataset in part10 (normalized newlines).")
    else:
        print("Target NOT FOUND in content!")
