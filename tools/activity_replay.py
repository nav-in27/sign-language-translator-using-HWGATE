"""One held-out activity per trial. Use the whole-sign API on both INCLUDE checkpoints."""

from pathlib import Path
import json
import numpy as np
from backend.app import IsolatedClip, isolated_clip, clip_overrides, profiles


def activities():
    root = Path("data/gesture-v1")
    for row in json.loads((root / "manifest.json").read_text()):
        if row["source"] == "KTH" and row["split"] == "test":
            with np.load(root / (row["sha256"] + ".npz")) as sample:
                yield row["action"], row["sha256"], sample["x"]
    for row in json.loads(Path("reports/nonsigning.json").read_text()):
        with np.load(Path("data/nonsigning", row["sha"] + ".npz")) as sample:
            yield row["file"], row["sha"], sample["x"]


def compare():
    original = clip_overrides["extended"]
    report = {}
    try:
        for engine in [profiles["extended"], original]:
            clip_overrides["extended"] = engine
            results = []
            for activity, sha, x in activities():
                # Try each disjoint interval, then count any false accept once per source.
                commits = []
                for begin in range(0, len(x), 90):
                    clip = x[begin : begin + 90]
                    out = isolated_clip(IsolatedClip(frames=clip.tolist(), profile="extended"))
                    if out.get("glosses"):
                        commits.append(out["glosses"])
                results.append(
                    dict(
                        action=activity,
                        sha256=sha,
                        hand_frames=int(x[:, 33:75].any((1, 2)).sum()),
                        events=commits,
                    )
                )
            report[engine.loaded_artifact_sha256] = dict(
                trials=len(results),
                any_false=sum(bool(r["events"]) for r in results),
                tracked_8_or_more=sum(r["hand_frames"] >= 8 for r in results),
                rows=results,
            )
            print(engine.engine_type, len(results), [r["events"] for r in results if r["events"]])
    finally:
        clip_overrides["extended"] = original
    Path("reports/clip_activities.json").write_text(json.dumps(report, indent=1))


def compare_signers():
    root = Path("data/gesture-v1")
    previous = clip_overrides.get("signers")
    results = {}
    try:
        for key in ("tcn", "ensemble"):
            model = type(profiles["signers"])(bundle="runs/signers/" + key)
            clip_overrides["signers"] = model
            trials = []
            for row in json.loads((root / "manifest.json").read_text()):
                if row["split"] != "test":
                    continue
                with np.load(root / (row["sha256"] + ".npz")) as raw:
                    pred = isolated_clip(IsolatedClip(profile="signers", frames=raw["x"].tolist()))
                trials.append(
                    dict(sha=row["sha256"], reference=row["label"], guess=pred["glosses"].lower())
                )
            signed = [t for t in trials if t["reference"] != "__activity__"]
            stats = dict(
                correct=sum(t["reference"] == t["guess"] for t in signed),
                accepted=sum(bool(t["guess"]) for t in signed),
                signed=len(signed),
                negative_count=len(trials) - len(signed),
                false_accepts=sum(
                    t["reference"] == "__activity__" and bool(t["guess"]) for t in trials
                ),
            )
            print(key, stats)
            results[model.loaded_artifact_sha256] = dict(**stats, trials=trials)
    finally:
        if previous is None:
            clip_overrides.pop("signers", None)
        else:
            clip_overrides["signers"] = previous
    Path("reports/clip_signers.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    compare()
    compare_signers()
