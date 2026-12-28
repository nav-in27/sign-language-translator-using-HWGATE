"""Transfer one run to/from an already mounted private volume, verifying every byte."""

import argparse, hashlib, json, os, shutil, tempfile
from pathlib import Path

ALLOW = {
    "best.pt",
    "last.pt",
    "ctc.pt",
    "resume.pt",
    "model.onnx",
    "prototypes.npy",
    "registry.json",
    "sequence.json",
    "metrics.json",
    "val.json",
    "test.json",
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sync(source, dest, restore=False):
    if dest.exists():
        raise ValueError("Choose an unused version directory")
    if restore:
        expected = json.loads((source / "checksums.json").read_text())
    else:
        expected = {
            p.name: digest(p) for p in source.iterdir() if not p.is_symlink() and p.name in ALLOW
        }
    if not expected or set(expected) - ALLOW:
        raise ValueError("Missing or unexpected artifact")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "artifacts"
        staging.mkdir()
        for name, sha in expected.items():
            if (source / name).is_symlink():
                raise ValueError("Refusing linked artifact")
            shutil.copyfile(source / name, staging / name)
            if digest(staging / name) != sha:
                raise ValueError("Artifact changed during transfer")
        (staging / "checksums.json").write_text(json.dumps(expected, indent=2))
        staging.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["snapshot", "restore"])
    parser.add_argument("run", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    if not args.version.isascii() or not args.version.replace("-", "").replace("_", "").isalnum():
        parser.error("Choose an alphanumeric version with no path separators")
    volume = Path(os.environ["ISL_PRIVATE_VOLUME"]).resolve(strict=True)
    run = args.run.resolve()
    if not run.is_relative_to(Path("runs").resolve()):
        parser.error("Run must be inside runs/")
    remote = volume / args.version
    if args.operation == "restore":
        sync(remote, run, True)
    else:
        sync(run, remote)
