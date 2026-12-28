"""Prepare OpenHands INCLUDE poses without relabeling or mixing linguistic sources."""

import shutil, tempfile
import csv, json, hashlib, re, io, zipfile
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from training.archive import read
from scripts.openhands import ROOT, SOURCES, verify
from training.feature_extractor import feature_extractor

OUT = Path("data/include-v1")


def annotation_key(path):
    category, word, *_, name = Path(path).parts
    return (category.replace("_", " "), word, Path(name).stem)


def assign(rows):
    # Adjacent takes of the same word stay together. Original split interleaves them.
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["label"]].append(r)
    rng = np.random.default_rng(13)
    for word, clips in sorted(buckets.items()):
        groups = []
        previous = -99
        for row in sorted(clips, key=lambda v: v["take"]):
            if row["take"] > previous + 2:
                groups.append([])
            previous = row["take"]
            groups[-1].append(row)
        rng.shuffle(groups)
        for i, group in enumerate(groups):
            s = "train"
            if len(groups) > 2 and i < 2:
                s = ["val", "test"][i]
            elif len(groups) == 2 and i == 0:
                s = rng.choice(["val", "test"]).item()
            for r in group:
                r.update(split=s, recording=f"{word}/{group[0]['take']}")


def prepare():
    source = ROOT / "INCLUDE.zip"
    if not verify(source, *SOURCES["INCLUDE"][1:]):
        raise ValueError("Obtain the pinned archive using scripts.openhands first")
    OUT.mkdir(exist_ok=True)
    skipped, rows, values, positions = [], [], [], []
    seen = {}
    with zipfile.ZipFile(source) as outer:
        paths = {}
        with zipfile.ZipFile(io.BytesIO(outer.read("INCLUDE/Train_Test_Split.zip"))) as ann:
            for split in ["train", "test"]:
                buf = ann.read("Train_Test_Split/" + split + "_include.csv").decode()
                for item in csv.DictReader(io.StringIO(buf)):
                    paths[annotation_key(item["FilePath"])] = split
        with tempfile.TemporaryFile(dir=OUT) as inner:
            with outer.open("INCLUDE/Pose_Signs.zip") as stream:
                shutil.copyfileobj(stream, inner)
            inner.seek(0)
            z = zipfile.ZipFile(inner)
            for name in sorted(z.namelist()):
                if not name.endswith(".pkl"):
                    continue
                k = annotation_key(name.split("/", 1)[1])
                category, word, stem = k
                take = re.match(r"MVI_(\d+)", stem)
                if not take or k not in paths:
                    skipped.append([name, "unmatched annotation"])
                    continue
                data = read(z.read(name))
                xy = np.asarray(data["keypoints"], dtype="float32")[:, :, :2]
                # OpenHands serializes normalized x * height, y * width.
                xy /= np.array(data["vid_shape"], dtype="float32")
                if xy.shape[1:] != (75, 2) or not np.isfinite(xy).all():
                    skipped.append([name, "shape or invalid"])
                    continue
                mask = np.any(xy[:, 33:] != 0, axis=(1, 2))
                present = np.where(mask)[0]
                if len(present) < 6:
                    skipped.append([name, "missing hands"])
                    continue
                xy = xy[present[0] : present[-1] + 1]
                h = hashlib.sha256(xy.tobytes()).hexdigest()
                if h in seen:
                    skipped.append([name, "duplicate", seen[h]])
                    continue
                seen[h] = name
                label = re.sub(r"^\d+\.\s*", "", word).strip().lower().replace(" ", "_")
                raw = np.zeros((len(xy), 133, 2), np.float32)
                raw[:, :75] = xy
                for j, w in [(33, 15), (54, 16)]:
                    tracked = xy[xy[:, j, 0] != 0]
                    if len(tracked):
                        positions.append(
                            [
                                np.median(np.linalg.norm(tracked[:, j] - tracked[:, i], axis=1))
                                for i in [w, 31 - w]
                            ]
                        )
                rows.append(
                    dict(
                        source="OpenHands INCLUDE",
                        path=name,
                        original=word,
                        category=category,
                        label=label,
                        take=int(take[1]),
                        sha256=h,
                        source_split=paths[k],
                        reference="https://zenodo.org/records/6674324",
                    )
                )
                values.append(feature_extractor.process_sequence_np(raw))
                if len(values) % 500 == 0:
                    print(len(values), flush=True)
    if len({(r["category"], r["original"]) for r in rows}) != len({r["label"] for r in rows}):
        raise ValueError("label collision")
    assign(rows)
    for key, data in [("manifest", rows), ("excluded", skipped)]:
        (OUT / (key + ".json")).write_text(json.dumps(data, indent=1))
    np.save(OUT / "features.npy", np.stack(values))
    print(
        len(rows),
        len(skipped),
        len(set(r["label"] for r in rows)),
        Counter(r["split"] for r in rows),
        "same/opposite wrist distances",
        np.median(positions, axis=0),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
