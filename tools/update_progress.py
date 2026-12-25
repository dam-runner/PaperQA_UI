"""Validate with the hub's contract checker, then atomically publish progress.json.

CLI: pipe a proposed report as UTF-8 JSON to this command with --validator PATH.
No registration, collection, or coordinator database access is performed.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "paperqa-ui"
WRITER = "paperqa-ui-coordinator"


def publish_report(report, validator, *, root=ROOT):
    target = Path(root) / "progress.json"
    previous = target.read_bytes() if target.exists() else None
    if previous is not None and json.loads(previous.decode("utf-8-sig")) == report:
        return False
    raw = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    candidate = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".progress-", suffix=".tmp", dir=root, delete=False) as output:
            candidate = Path(output.name)
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        command = [sys.executable, str(validator), str(candidate), "--project", PROJECT, "--writer", WRITER]
        if previous is not None:
            command.extend(["--previous", str(target)])
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            raise ValueError(result.stderr.strip() or result.stdout.strip() or "Report validation failed")
        current = target.read_bytes() if target.exists() else None
        if current != previous:
            raise ValueError("Report changed during validation; reread it before publishing")
        os.replace(candidate, target)
        return True
    finally:
        if candidate is not None and candidate.exists():
            candidate.unlink()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validator", required=True, type=Path, help="Authorized hub tools/validate_report.py path")
    args = parser.parse_args()
    try:
        report = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"), object_pairs_hook=unique_keys, parse_constant=reject_constant)
        changed = publish_report(report, args.validator)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Report not published: {error}\n")
    print("Published progress.json" if changed else "Report unchanged")


if __name__ == "__main__":
    main()
