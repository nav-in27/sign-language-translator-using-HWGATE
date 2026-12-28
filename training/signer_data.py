"""Research-only ISL500 cache audit. Discard legacy XYZ/velocity packing and split by user."""

import json, hashlib
from pathlib import Path
import numpy as np
from training.feature_extractor import feature_extractor


def prepare():
    out = Path("data/signer-v1")
    out.mkdir(exist_ok=True)
    rows, values, skipped = [], [], []
    seen = {}
    for p in sorted(Path("data/isl500_landmarks").glob("*/*.npz")):
        with np.load(p) as z:
            word = str(z["word"])
            signer = str(z["signer"])
            session = str(z["session"])
            x = z["features"][:, :, :2].copy()
        if word in ("me", "home", "thank_you") or word != p.parent.name or not np.isfinite(x).all():
            skipped.append([str(p), "unverified alias or invalid"])
            continue
        x[:, :33] = 0
        x[:, 75:] = 0
        active = np.where(np.any(x[:, 33:75] != 0, axis=(1, 2)))[0]
        if len(active) < 5:
            skipped.append([str(p), "missing hands"])
            continue
        raw = x[active[0] : active[-1] + 1]
        h = hashlib.sha256(raw.tobytes()).hexdigest()
        if h in seen:
            skipped.append([str(p), "duplicate " + seen[h]])
            continue
        seen[h] = str(p)
        user = int(signer[-3:])
        split = "test" if user in (3, 8, 13) else "val" if user in (5, 7, 14) else "train"
        rows.append(
            dict(
                path=p.as_posix(),
                source="ISL500 hand subset",
                sha256=h,
                signer=signer,
                session=session,
                recording=signer + "_" + session,
                label=word,
                split=split,
                reference="https://huggingface.co/datasets/ISL500/ISL-DATA",
            )
        )
        values.append(feature_extractor.process_sequence_np(raw))
    for name, d in [("manifest", rows), ("excluded", skipped)]:
        (out / (name + ".json")).write_text(json.dumps(d, indent=1))
    np.save(out / "features.npy", np.stack(values))
    print(len(rows), len(skipped), len(set(r["label"] for r in rows)))


if __name__ == "__main__":
    prepare()
