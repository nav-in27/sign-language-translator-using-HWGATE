"""Consented independent recording trials. Never count frames as examples."""

import argparse, tempfile, re, zipfile
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from training.replay import replay

FIELDS = {
    "file",
    "recording",
    "signer",
    "session",
    "expected",
    "lighting",
    "background",
    "speed",
    "camera_angle",
    "hands",
    "expression",
    "activity",
    "consent",
}


def validate(rows, root):
    seen = set()
    trials = []
    for r in rows:
        if not FIELDS.issubset(r) or r["consent"] is not True or not r["recording"]:
            raise ValueError("Incomplete trial or no consent")
        path = (root / r["file"]).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError("Recording outside private trial directory or missing")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = (r["signer"], r["session"], r["recording"])
        if key in seen or digest in seen:
            raise ValueError("Repeated recording")
        seen.update([digest, key])
        trials.append((r, path, digest))
    return trials


def unpack(path, root):
    with zipfile.ZipFile(path) as archive:
        files = archive.infolist()
        if len(files) > 31 or len({f.filename for f in files}) != len(files):
            raise ValueError("Duplicate entries or too many files")
        for f in files:
            if f.filename == "manifest.json":
                if f.file_size > 131072:
                    raise ValueError("Manifest too large")
            elif not re.fullmatch(r"[0-9a-f-]{36}\.webm", f.filename) or f.file_size > 8 * 1024**2:
                raise ValueError("Unexpected trial file")
        manifest = json.loads(archive.read("manifest.json"))
        if (
            not manifest
            or len(manifest) != len(files) - 1
            or {r["file"] for r in manifest} != {f.filename for f in files} - {"manifest.json"}
        ):
            raise ValueError("Manifest mismatch")
        for f in files:
            (root / f.filename).write_bytes(archive.read(f))
    return root / "manifest.json"


def evaluate(manifest, output):
    from backend.app import profiles, entries

    if manifest.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as d:
            return evaluate(unpack(manifest, Path(d)), output)
    records = validate(json.loads(manifest.read_text(encoding="utf-8-sig")), manifest.parent)
    counts = defaultdict(Counter)
    results = []
    for row, path, digest in records:
        profile = row.get("profile", "default")
        if profile not in profiles:
            raise ValueError("Model unavailable")
        model = profiles[profile]
        if row["expected"].lower() not in {
            "idle",
            "unknown",
            *[r["gloss"].lower() for r in entries[profile]],
        }:
            raise ValueError("Label outside model vocabulary")
        trial = replay(path, profile)
        trial["model_hash"] = model.loaded_artifact_sha256
        if trial["frames"] < 1:
            raise ValueError("Unreadable trial")
        events = [e["sign"].lower() for e in trial["events"]]
        expected = row["expected"].lower()
        negative = expected in ("unknown", "idle")
        count = counts[expected if profile == "default" else profile + "/" + expected]
        count["trials"] += 1
        count["correct"] += int(not events if negative else events == [expected])
        whole = trial["whole_sign"]["gloss"].lower()
        count["whole_correct"] += int(not whole if negative else whole == expected)
        count["whole_silent"] += int(not whole)
        count["whole_wrong"] += int(bool(whole) and (negative or whole != expected))
        count["silent"] += int(not events)
        count["wrong_events"] += sum(negative or event != expected for event in events)
        results.append(
            {
                **{k: v for k, v in row.items() if k in FIELDS - {"file"} | {"profile"}},
                "capture_s": row.get("duration_s"),
                "sha256": digest,
                **trial,
            }
        )
    output.write_text(json.dumps(dict(per_class=counts, trials=results), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    evaluate(args.manifest, args.output)
