"""Stage a private loopback research build from an explicit allowlist. Never publish it."""

import hashlib
import json
import shutil
import sys
import subprocess
from pathlib import Path


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(dest):
    if dest.exists():
        raise FileExistsError("Use an unused release directory")
    dest.mkdir(parents=True)
    root = Path.cwd().resolve()
    files = set()

    def add(directory, *names):
        for name in names:
            path = Path(directory, name)
            if (
                not path.is_file()
                or path.resolve() != root / path
                or not path.resolve().is_relative_to(root)
            ):
                raise ValueError(f"Unexpected release file {path}")
            files.add(path)

    add("", "requirements-research.txt", "DATA_SOURCES.md", "RESULTS.md", "ACCURACY.md")
    add("backend", "app.py", "inference.py", "events.py", "catalog.py", "review.py", "translator.py")
    add(
        "training",
        "aligned_ctc.py",
        "trajectory.py",
        "decoder_audit.py",
        "feature_extractor.py",
        "spelling.py",
        "translation.py",
        "continuous.py",
        "experiment.py",
        "metrics.py",
        "temporal.py",
        "motion.py",
    )
    add("training/models", "ac_hwgate.py", "__init__.py")
    deployed = json.loads(Path("configs/deployed.json").read_text())
    base = deployed["profiles"][deployed["default"]]
    add("configs", "include_clip.json", "deployed.json", "calibration.json", base["manifest"])
    add("backend/models", base["onnx"], base["prototypes"])
    add("", base["labels"])
    add("checkpoints", base["checkpoint"])
    add(
        "reports",
        base["report"],
        "vocabulary_registry.json",
        "onnx_baseline.json",
        "decoder_audit.json",
        "sequence_api.json",
        "include_models.json",
        "ensemble_clips.json",
        "ensemble_http.json",
        "clip_signers.json",
        "clip_activities.json",
        "ensemble_events.json",
        "ensemble_stream_validation.json",
        "gesture_study.json",
        "signers_models.json",
        "include_events.json",
        "include_clips.json",
        "spelling.json",
        "active_vocabulary.json",
        "sequence_comparison.json",
    )
    for folder in ["runs/include/selected", "runs/include/ensemble", "runs/signers/tcn"]:
        add(folder, "registry.json", "model.onnx", "best.pt", "prototypes.npy", "test.json")
    add("runs/spelling", "best.pt", "metrics.json")
    add("runs/sequence-v5", "ctc.pt", "sequence.json")
    add("frontend/dist", "index.html")
    for file in Path("frontend/dist").rglob("*"):
        if file.is_file():
            add("", file)
    hashes = {}
    for file in sorted(files):
        path = dest / file
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, path)
        hashes[file.as_posix()] = hash_file(file)
        if hash_file(path) != hashes[file.as_posix()]:
            raise ValueError(f"Copy mismatch {file}")
    (dest / "checksums.json").write_text(json.dumps(hashes, indent=2))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from backend.app import model_status; s=model_status(); "
            "assert s['ready'] and s['spelling_available'] and s['continuous_available']; "
            "assert s['clip_overrides']['extended']['version'] != s['profiles']['extended']['version']; "
            "assert set(s['profiles'])=={'default','extended','signers'}; "
            "print('Checked packaged profiles', {k:len(v) for k,v in s['catalog'].items()})",
        ],
        cwd=dest,
        check=True,
    )
    print(len(files), "verified files", dest)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].replace("-", "").isalnum():
        raise SystemExit("Usage: python -m tools.bundle VERSION")
    package(Path("runs/releases", sys.argv[1]))
