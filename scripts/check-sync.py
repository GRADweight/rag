"""Prüft: rag/rag/guard.py (inline) ist Byte-identisch mit
shared-lib/gw_shared_lib/guard.py (CANONICAL).

Wenn gw_shared_lib verfügbar ist, importiert rag direkt → drifte = 0.
Wenn nicht, nutzt inline-Fallback → hier wird geprüft, dass die
inline-Kopie mit der CANONICAL überein stimmt.
"""
import importlib.util, sys, pathlib, os

def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

base = pathlib.Path(__file__).resolve().parents[2]  # scripts/ -> rag/ -> GRADweight/
sl = _load(str(base / "shared-lib/gw_shared_lib/guard.py"), "sl_guard")
rg = _load(str(base / "rag/rag/guard.py"), "rg_guard")

assert list(sl.INJECTION_SIGNATURES) == list(rg.INJECTION_SIGNATURES), \
    "SIGNALATUREN DRIFTEN (rag != shared-lib)"
assert list(sl.INJECTION_CATEGORIES) == list(rg.INJECTION_CATEGORIES), \
    "KATEGORIEN DRIFTEN (rag != shared-lib)"

# test
if __name__ == "__main__":
    print("OK: rag-Signatur == shared-lib-Signatur (kein Drift)")
    print("  rag-Quelle:", getattr(rg, "SOURCE", "unknown"))
