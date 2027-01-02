"""Check that the Doxygen artifact survives a Windows download intact."""

import argparse
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path


MANIFEST = "doxygen-manifest.json"
NAMESPACE_PAGES = {
    "namespace_utilities.html": "Utilities",
    "namespaceutilities.html": "utilities",
}


def inventory(root):
    hashes = {}
    by_casefold = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        folded = name.casefold()
        if folded in by_casefold:
            raise SystemExit(f"Case-insensitive path collision: {by_casefold[folded]} and {name}")
        by_casefold[folded] = name
        if path.is_file() and name != MANIFEST:
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


class NamespaceIndex(HTMLParser):
    """Collect destinations by visible label, preserving namespace case."""

    def __init__(self):
        super().__init__()
        self.targets = {}
        self.href = None
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs).get("href")
            self.text = []

    def handle_data(self, data):
        if self.href is not None:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href is not None:
            label = "".join(self.text).strip()
            self.targets.setdefault(label, set()).add(self.href)
            self.href = None


def check_namespace_links(root):
    index = NamespaceIndex()
    index.feed((root / "namespaces.html").read_text(encoding="utf-8"))
    index.close()
    for filename, namespace in NAMESPACE_PAGES.items():
        page = (root / filename).read_text(encoding="utf-8")
        if index.targets.get(namespace) != {filename} or f"{namespace} Namespace Reference</title>" not in page:
            raise SystemExit(f"Missing or incorrect namespace index link or page: {namespace}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()

    hashes = inventory(args.root)
    check_namespace_links(args.root)
    manifest = args.root / MANIFEST
    if args.mode == "record":
        manifest.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
        print(f"Recorded {len(hashes)} Doxygen files")
    else:
        expected = json.loads(manifest.read_text(encoding="utf-8"))
        changed = sorted(name for name in expected.keys() & hashes.keys() if expected[name] != hashes[name])
        if expected != hashes:
            raise SystemExit(
                f"Doxygen files differ from the upload manifest: "
                f"missing={sorted(expected.keys() - hashes.keys())}, "
                f"extra={sorted(hashes.keys() - expected.keys())}, changed={changed}"
            )
        print(f"Verified {len(hashes)} Doxygen files and both namespace links")


if __name__ == "__main__":
    main()
