"""Quarantine ambiguous source files and split ISL-CSLTR by capture conditions."""

import json
from collections import Counter
from pathlib import Path
import numpy as np
from training.metrics import sha


def capture_group(shape, scene):
    if shape == [1920, 1080]:
        return "train", "wide"
    if shape == [240, 320]:
        level = float(scene[10:15, 5:11].mean())
        if level < 80:
            return "val", "portrait-dark"
        if level > 95:
            return "test", "portrait-light"
    return None, None


def prepare(root=Path("data/csltr")):
    inventory = json.loads((root / "inventory.json").read_text())
    from scripts.corpus_features import mapped

    allrows = mapped(json.loads((root / "videos.json").read_text()))
    assert len(allrows) == sum(k.lower().endswith(".mp4") for k in inventory)
    counts = Counter(r.get("sha256") for r in allrows)
    rows, excluded, seen = [], [], set()
    for r in allrows:

        def skip(reason):
            excluded.append(dict(path=r["source"], reason=reason))

        if r.get("error") or not r.get("glosses"):
            skip("unavailable or unmatched label")
            continue
        if counts[r["sha256"]] > 1:
            skip("duplicate or conflicting video")
            continue
        name = Path(r["video"]).stem + ".npy"
        path = root / name
        if not path.exists() or not (root / "scenes" / name).exists():
            skip("insufficient tracking")
            continue
        h = sha(path)
        if h in seen:
            skip("duplicate pose")
            continue
        seen.add(h)
        split, group = capture_group(r["shape"], np.load(root / "scenes" / name))
        x = np.load(path)
        if not split or not np.isfinite(x).all() or x.shape != (20, 133, 2):
            skip("capture group or shape")
            continue
        # Keep punctuation in the source record, never absorb it into a sign label.
        target = [g.strip(".,").upper() for g in r["glosses"]]
        rows.append(
            dict(
                **{k: v for k, v in r.items() if k != "glosses"},
                glosses=target,
                source_glosses=r["glosses"],
                language="ins",
                verified=True,
                verification="CSV match and file checks only",
                file=name,
                split=split,
                recording=r["sha256"],
                capture_group=group,
                feature_hash=h,
            )
        )
    vocab = {g for r in rows if r["split"] == "train" for g in r["glosses"]}
    for r in rows[:]:
        if set(r["glosses"]) - vocab:
            skip("unseen token")
            rows.remove(r)
    for filename, items in [("grouped", rows), ("quarantine", excluded)]:
        (root / (filename + ".json")).write_text(json.dumps(items, indent=1))
    print(Counter(r["split"] for r in rows), len(vocab), Counter(r["reason"] for r in excluded))


if __name__ == "__main__":
    prepare()
