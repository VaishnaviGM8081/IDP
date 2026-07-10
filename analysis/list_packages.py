import pkgutil, sys
print(f"Python: {sys.executable}")
print(f"Version: {sys.version.split()[0]}")
print()
print("Installed packages:")
for m in sorted(pkgutil.iter_modules(), key=lambda x: x.name):
    print(m.name)
