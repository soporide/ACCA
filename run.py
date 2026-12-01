"""Recompute the public ACCA results from the packaged Sample data."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def verify_inputs():
    paths = (ROOT / "INPUTS.sha256").read_text(encoding="utf-8").splitlines()
    for entry in paths:
        expected, relative_path = entry.split("  ", 1)
        with (ROOT / relative_path).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Checksum mismatch for {relative_path}")
    print(f"Verified {len(paths)} inputs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="Only verify the data and model files")
    parser.add_argument("--refit", action="store_true", help="Also refit the link-loss models")
    args = parser.parse_args()
    verify_inputs()
    if args.check_inputs:
        return
    with tempfile.TemporaryDirectory() as directory:
        env = dict(os.environ, MPLCONFIGDIR=directory, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
        def run(path, *options):
            subprocess.run([sys.executable, "-B", str(ROOT / path), *options],
                           check=True, cwd=ROOT, env=env)

        for profile in ("smoke", "pilot"):
            options = ["--profile", profile]
            if args.refit:
                options.append("--refit")
            run("link_loss/run.py", *options)
        run("comparisons/run.py")
        run("standby/run.py")
        run("report.py")
    print("Results are ready in result.html.")


if __name__ == "__main__":
    main()
