"""Apply the reviewed D-FINE empty-target fix before importing KerasHub.

Run as a separate setup process. Original dependency sources are backed up under
artifacts; inference wrappers and serialized native model classes are unchanged.
"""

import argparse
import hashlib
from importlib import metadata
import tempfile

from klygo import files


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_source(path):
    with files.path(path).open(encoding="utf-8") as stream:
        return stream.read()


def patch_sources(root, version, backup):
    """Patch only verified source revisions; keep originals and roll back failures."""
    spec = files.load(
        files.path(__file__).parent / "patches/keras_hub_dfine.json", verbose=False
    )
    if version not in spec["versions"]:
        raise RuntimeError(f"Unverified keras-hub version: {version}")
    root, backup = files.path(root), files.path(backup)
    expected = spec["versions"][version]
    original = {name: read_source(root / name) for name in spec["files"]}
    if all(digest(text) == expected[name]["after"] for name, text in original.items()):
        return False
    if any(digest(text) != expected[name]["before"] for name, text in original.items()):
        raise RuntimeError(
            "Unrecognized or partially patched KerasHub sources; no files changed"
        )
    patched = {}
    for name, text in original.items():
        for change in spec["files"][name]["replacements"]:
            if text.count(change["before"]) != change["count"]:
                raise RuntimeError(f"Patch context mismatch: {name}")
            text = text.replace(change["before"], change["after"])
        if digest(text) != expected[name]["after"]:
            raise RuntimeError(f"Patched source checksum mismatch: {name}")
        patched[name] = text
    files.mkdir(backup)
    for name in original:
        saved = backup / name
        if files.exists(saved):
            if digest(read_source(saved)) != expected[name]["before"]:
                raise RuntimeError(f"Backup does not match original source: {saved}")
        else:
            files.copy(root / name, saved)
    changed = []
    try:
        for name, text in patched.items():
            with tempfile.TemporaryDirectory(dir=root) as directory:
                temporary = files.path(directory) / "source.txt"
                files.save(temporary, text, verbose=False)
                changed.append(name)
                files.move(temporary, root / name, overwrite=True)
    except Exception:
        for name in changed:
            files.copy(backup / name, root / name, overwrite=True)
        raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", default="artifacts/compat/keras-hub-dfine")
    args = parser.parse_args()
    distribution = metadata.distribution("keras-hub")
    root = distribution.locate_file("keras_hub/src/models/d_fine")
    changed = patch_sources(
        root, distribution.version, files.path(args.backup_dir) / distribution.version
    )
    print(
        "D-FINE dependency patched" if changed else "D-FINE dependency already patched"
    )
    print("Use a fresh training worker.")
    backup = files.path(args.backup_dir) / distribution.version
    if files.exists(backup):
        print("Original sources:", backup)


if __name__ == "__main__":
    main()
