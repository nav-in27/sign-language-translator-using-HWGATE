"""Audit auxiliary alphabet sources separately from word signs and spelling sequences."""

import hashlib, json, zipfile
from pathlib import Path
from collections import Counter, defaultdict
import cv2, numpy as np
from training.archive import read
from scripts.openhands import ROOT, SOURCES, verify


def audit():
    folder = Path("data/isl-fs")
    images = folder / "RealSign.zip"
    assert (
        hashlib.file_digest(images.open("rb"), "sha256").hexdigest()
        == "008cae248e346b8c31fbbea057fcc3f69c6909d29a88e6bb1fb0369f528de2b5"
    )
    seen = defaultdict(list)
    split_counts = Counter()
    labels = Counter()
    invalid = []
    with zipfile.ZipFile(images) as z, (folder / "images.jsonl").open("w") as records:
        for name in z.namelist():
            if not name.endswith(".jpg"):
                continue
            b = z.read(name)
            a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if a is None:
                invalid.append(name)
                continue
            h = hashlib.sha256(b).hexdigest()
            parts = Path(name).parts
            split_counts[parts[0]] += 1
            if len(parts) == 3:
                labels[parts[1]] += 1
            seen[h].append(parts[0])
            print(json.dumps(dict(source=name, sha256=h, shape=a.shape)), file=records)
    image_report = dict(
        invalid=invalid,
        count=sum(split_counts.values()),
        source_splits=split_counts,
        labels=labels,
        unique=len(seen),
        cross_split_duplicates=sum(len(set(s)) > 1 for s in seen.values()),
    )
    archive = ROOT / "Indian.zip"
    assert verify(archive, *SOURCES["Indian"][1:])
    rows = []
    with zipfile.ZipFile(archive) as z:
        vocab = z.read("Indian/glosses.csv").decode().split()
        for k in z.namelist():
            if not k.endswith(".mp4"):
                continue
            p = Path(k.replace("videos", "pkl_poses")).with_suffix(".pkl")
            x = read(z.read(p.as_posix()))["keypoints"]
            assert x.shape[1:] == (75, 3) and np.isfinite(x).all() and p.parent.name in vocab
            rows.append(
                dict(
                    source=k,
                    sha256=hashlib.sha256(z.read(k)).hexdigest(),
                    frames=len(x),
                    split=p.parts[2],
                    label=p.parent.name,
                )
            )
    (ROOT / "alphabet.json").write_text(json.dumps(rows, indent=1))
    indian = dict(
        count=len(rows),
        unique=len(set(r["sha256"] for r in rows)),
        labels=Counter(r["label"] for r in rows),
        source_splits=Counter(r["split"] for r in rows),
    )
    Path("reports/auxiliary.json").write_text(
        json.dumps(dict(realsign=image_report, indian=indian), indent=2)
    )


if __name__ == "__main__":
    audit()
