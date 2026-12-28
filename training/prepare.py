"""Rebuild live-compatible sequences from raw local Holistic landmarks."""

import hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from training.feature_extractor import FeatureExtractor


def digest(b):
    return hashlib.sha256(b).hexdigest()


def group(name):
    return re.sub(r"_(left|right)_tilt$", "", re.sub(r"^[a-f0-9]{10}_", "", name))


def prepare(root=Path("data/additional_landmarks"), out=Path("data/holistic-v1")):
    out.mkdir(exist_ok=True, parents=True)
    extractor = FeatureExtractor()
    groups, hashes, rejected = defaultdict(dict), {}, []
    for p in sorted(root.glob("*/*.npz")):
        try:
            with np.load(p) as z:
                x = z["keypoints"].astype("float32")
                label = str(z["label"])
            if label != p.parent.name or x.shape != (32, 133, 2) or not np.isfinite(x).all():
                raise ValueError("schema or label")
            if np.any(x[:, 33:75], axis=(1, 2)).sum() < 8:
                raise ValueError("missing hands")
            h = digest(x.tobytes())
            if h in hashes:
                raise ValueError("duplicate of " + hashes[h])
            hashes[h] = str(p)
            g = group(p.stem)
            if g != re.sub(r"^[a-f0-9]{10}_", "", p.stem):
                raise ValueError("tilt excluded")
            groups[label][g] = (p, h, extractor.process_sequence_np(x))
        except (KeyError, ValueError) as e:
            rejected.append([p.as_posix(), str(e)])
    rows, features, assigned = [], [], {}
    for label, items in sorted(groups.items()):
        if len(items) < 8:
            continue
        n = max(2, round(0.15 * len(items)))
        for i, g in enumerate(sorted(items, key=lambda g: digest(("v1" + g).encode()))):
            p, h, x = items[g]
            split = assigned.setdefault(g, "test" if i < n else "val" if i < 2 * n else "train")
            rows.append(dict(path=p.as_posix(), sha256=h, label=label, recording=g, split=split))
            features.append(x)
    np.save(out / "features.npy", np.stack(features))
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))
    (out / "excluded.json").write_text(json.dumps(rejected))
    print(
        len(groups),
        len(set(r["label"] for r in rows)),
        Counter(r["split"] for r in rows),
        Counter(e for _, e in rejected).most_common(4),
    )


if __name__ == "__main__":
    prepare()
