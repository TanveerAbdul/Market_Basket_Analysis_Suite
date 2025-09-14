import os, re

imports = set()

for root, _, files in os.walk("."):
    for f in files:
        if f.endswith(".py"):
            path = os.path.join(root, f)
            with open(path, encoding="utf-8") as file:
                for line in file:
                    m = re.match(r'^\s*(?:from|import)\s+([a-zA-Z0-9_\.]+)', line)
                    if m:
                        # only take the first part (before dot) to get the base module
                        imports.add(m.group(1).split(".")[0])

print("\n".join(sorted(imports)))
