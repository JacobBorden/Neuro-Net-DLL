"""Run the reference with CPython's own site initialization in a private DEB root."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    prefix = args.root.resolve() / "usr"
    stdlib = Path(sysconfig.get_path("stdlib"))
    target = prefix / stdlib.relative_to(sys.base_prefix)
    target.mkdir(parents=True, exist_ok=True)

    # A symlink to the interpreter would lead Python back to its original
    # prefix. Copy it and provide the stdlib landmarks for prefix discovery.
    with tempfile.TemporaryDirectory(dir=prefix) as directory, ExitStack() as links:
        python = shutil.copy2(sys.executable, directory)
        for entry in stdlib.iterdir():
            if entry.name in {"site-packages", "dist-packages", "__pycache__"}:
                continue
            link = target / entry.name
            link.symlink_to(entry)
            links.callback(link.unlink)

        runner = Path(__file__).with_name("test_python_reference.py")
        subprocess.run([python, "-I", "-B", "-O", runner, args.reference,
                        "--startup-prefix", prefix], check=True)


if __name__ == "__main__":
    main()
