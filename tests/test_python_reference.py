"""Execute the reference's Python blocks against the matching built extension."""
import argparse
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES, PathFinder
import os
from pathlib import Path
import re
import site
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("--site-root", type=Path,
                    help="Search only system site directories mirrored under a Linux package root")
args = parser.parse_args()
expected_dir = Path(os.environ["PYNEURONET_BUILD_DIR"]).resolve()
if args.site_root is None:
    search_dirs = [str(expected_dir)]
else:
    # The expected directory is an assertion only. Derive the search order
    # independently of CMake and sysconfig's selected install destination.
    root = args.site_root.resolve()
    if root not in expected_dir.parents:
        raise RuntimeError(f"Extension directory is outside the package root: {expected_dir}")
    search_dirs = [str(root / Path(path).relative_to("/")) for path in site.getsitepackages()]
    print(f"Searching packaged Python site directories: {search_dirs}")

spec = PathFinder.find_spec("pyneuronet", search_dirs)
if (spec is None or spec.origin is None
        or Path(spec.origin).resolve().parent != expected_dir
        or not any(spec.origin.endswith(suffix) for suffix in EXTENSION_SUFFIXES)):
    if args.site_root is not None:
        raise RuntimeError(f"Expected packaged pyneuronet in {expected_dir}, found {spec}")
    raise RuntimeError("Matching build-tree pyneuronet extension is required")
sys.path[:0] = search_dirs
# Startup hooks can preload modules before this script runs. Verify the module
# Python actually imports as well as the candidate discovered on disk.
module = import_module("pyneuronet")
module_origin = getattr(module, "__file__", None)
if module_origin is None or Path(module_origin).resolve() != Path(spec.origin).resolve():
    raise RuntimeError("Imported pyneuronet does not match the selected extension")
reference = args.reference
blocks = re.findall(r"^```python\n(.*?)^```", reference.read_text(encoding="utf-8"), re.M | re.S)
if not blocks:
    raise RuntimeError("No Python examples found in binding reference")
# compile(..., optimize=0) preserves documented assertions even under python -O.
namespace = {"__name__": "__main__"}
for index, block in enumerate(blocks, 1):
    exec(compile(block, f"{reference}:block{index}", "exec", optimize=0), namespace)
print(f"Passed {len(blocks)} Python reference block(s)")
