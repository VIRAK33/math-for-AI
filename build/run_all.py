#!/usr/bin/env python3
"""Run every sheet's build check. Usage: python run_all.py [01 06 ...]"""
import importlib, sys, traceback

def main(argv):
    mods = ([f"checks.s{n}" for n in argv[1:]] if len(argv) > 1 else
            [f"checks.s{i:02d}" for i in range(1, 32)])
    ok = 0
    for name in mods:
        try:
            m = importlib.import_module(name)
            fn = getattr(m, "run_all", getattr(m, "run"))
            fn()
            print(f"PASS  {m.NAME}")
            ok += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
    print(f"\n{ok}/{len(mods)} passed")
    return 0 if ok == len(mods) else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv))
