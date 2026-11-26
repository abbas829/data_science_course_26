with open('build_day66/part02_classification_fundamentals.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
print("part02 around line 89:")
for i in range(max(0, 80), min(len(lines), 95)):
    print(f"{i+1}: {repr(lines[i])}")

with open('build_day66/part03_scratch_split_search.py', 'r', encoding='utf-8') as f:
    lines3 = f.readlines()
print("\npart03 around line 230:")
for i in range(max(0, 220), min(len(lines3), 240)):
    print(f"{i+1}: {repr(lines3[i])}")
