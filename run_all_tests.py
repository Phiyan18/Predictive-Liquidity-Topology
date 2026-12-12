"""Run every self-test.  Do this after any code change and before trusting real-data results."""
import subprocess, sys
ok = True
for t in ("test_replay.py", "test_tda.py", "test_cross.py", "test_audit.py"):
    print(f"\n######## {t}")
    r = subprocess.run([sys.executable, t])
    ok &= r.returncode == 0
print("\nALL GREEN" if ok else "\nSOME TESTS FAILED")
sys.exit(0 if ok else 1)
