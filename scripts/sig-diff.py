import importlib.util, sys, pathlib

def load(path, name, parent):
    # load a single module file standalone
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# Repo root (parent of this scripts/ dir). No hardcoded absolute paths —
# the script must be portable so it can ship in a public repo.
import os
base = pathlib.Path(os.environ.get(
    "GRADROOT",
    pathlib.Path(__file__).resolve().parents[2],
))

# load rag.guard
rag_g = load(base/"rag/rag/guard.py", "rag_guard", base/"rag")
# load shared-lib guard (needs 'gw_shared_lib' importable? it's standalone file)
sl_g = load(base/"shared-lib/gw_shared_lib/guard.py", "sl_guard", base/"shared-lib")

print("=== SIGNATURE DIFF ===")
r = list(rag_g.INJECTION_SIGNATURES)
s = list(sl_g.INJECTION_SIGNATURES)
print("rag count:", len(r), " shared count:", len(s))
if r == s:
    print("SIGNATURES IDENTICAL")
else:
    print("SIGNATURES DIFFER:")
    for i in range(max(len(r), len(s))):
        rv = r[i] if i < len(r) else "<none>"
        sv = s[i] if i < len(s) else "<none>"
        mark = "" if rv == sv else "  <<< DIFF"
        if mark:
            print(f"  [{i:>2}] rag     = {rv!r}")
            print(f"       shared= {sv!r}{mark}")

print("\n=== CATEGORY DIFF ===")
rc = list(rag_g.INJECTION_CATEGORIES); sc = list(sl_g.INJECTION_CATEGORIES)
print("rag cat:", len(rc), " shared cat:", len(sc))
if rc == sc:
    print("CATEGORIES IDENTICAL")
else:
    for i in range(max(len(rc), len(sc))):
        rv = rc[i] if i < len(rc) else "<none>"
        sv = sc[i] if i < len(sc) else "<none>"
        if rv != sv:
            print(f"  [{i:>2}] rag={rv!r}  shared={sv!r}  <<<")

# check names rag uses that shared-lib must provide
print("\n=== rag names -> shared-lib availability ===")
for n in ["INJECTION_SIGNATURES","INJECTION_CATEGORIES","InjectionFinding",
          "AnalysisResult","analyse_prompt_injection","detect_prompt_injection"]:
    has = n in [x for x in dir(sl_g)]
    print(f"  {n:<28} in shared-lib: {has}")
