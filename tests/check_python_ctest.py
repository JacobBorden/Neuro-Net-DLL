"""Check the default CI build's Python tests from the CTest build directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


REQUIRED = (
    "pyneuronet_python",
    "pyneuronet_reference",
    "pyneuronet_reference_runner",
    "pyneuronet_dense_exchange",
    "doxygen_namespace_links",
)


def verify(tests, results, interpreter):
    # A successful CTest exit can include disabled and skipped tests. Keep
    # duplicate names visible in both inputs instead of indexing by name.
    for name in REQUIRED:
        entries = [test for test in tests if test["name"] == name]
        if len(entries) != 1:
            raise ValueError(f"{name}: expected one registration, found {len(entries)}")
        command = entries[0].get("command")
        if not command or not os.path.samefile(command[0], interpreter):
            raise ValueError(f"{name}: expected {interpreter}, got {command}")

        cases = [case for case in results.iter("testcase") if case.get("name") == name]
        if len(cases) != 1:
            raise ValueError(f"{name}: expected one result, found {len(cases)}")
        case = cases[0]
        if case.get("status") != "run" or any(
            child.tag in ("skipped", "failure", "error") for child in case
        ):
            raise ValueError(f"{name}: did not pass (status={case.get('status')})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    cache = Path("CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    interpreter = next((line.partition("=")[2] for line in cache
                        if line.startswith("NEURONET_PYTHON_EXECUTABLE:")), "")
    if not Path(interpreter).is_file():
        raise SystemExit("Missing NEURONET_PYTHON_EXECUTABLE in CMake cache")
    inventory = subprocess.check_output(["ctest", "-C", args.config, "--show-only=json-v1"])
    verify(json.loads(inventory)["tests"], ET.parse(args.results), interpreter)
    print(f"Verified {len(REQUIRED)} Python CTests passed once each with {interpreter}")


if __name__ == "__main__":
    main()
