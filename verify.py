"""Run the offline checks from any working directory."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        digest, name = entry.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected file contents: {name}")
    print(f"Verified {len(entries)} file digests.", flush=True)
    for args in (
        ["-m", "coordination.reconcile_revision"],
        ["-I", "coordination/check_paper_numbers.py"],
    ):
        subprocess.run([sys.executable, "-B", "-S", *args], cwd=ROOT, check=True)
    if sys.argv[1:] == ["--tests"]:
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover",
                        "-s", "certification", "-t", ".", "-p", "test_*.py"],
                       cwd=ROOT, check=True)
    elif sys.argv[1:]:
        raise SystemExit("Usage: python -B verify.py [--tests]")
    print("All checks passed")


if __name__ == "__main__":
    main()
