"""Landmarks for a separate sensor study. Preserve historical input contracts."""

from pathlib import Path
import json, hashlib, csv, threading, re
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import mediapipe as mp

ROOT = Path("data/gesture-v1")
SOURCE = Path("data/raw_40words")
FACE = [
    1,
    168,
    10,
    152,
    234,
    454,
    33,
    133,
    159,
    145,
    160,
    144,
    158,
    153,
    263,
    362,
    386,
    374,
    387,
    373,
    385,
    380,
    70,
    63,
    105,
    66,
    107,
    336,
    296,
    334,
    293,
    300,
    61,
    291,
    0,
    17,
    13,
    14,
    78,
    308,
    37,
    267,
    84,
    314,
    40,
    270,
    91,
    321,
    82,
    312,
    87,
    317,
    93,
    323,
    132,
    361,
    205,
    425,
]
cv2.setNumThreads(1)
local = threading.local()


def extract(path, sha, negative=False):
    dest = ROOT / (sha + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(str(path))
    if dest.is_file():
        with np.load(dest) as a:
            if a["face"].tolist() != FACE or str(a["sha"]) != sha:
                raise ValueError("Rebuild changed features")
            return a["x"]
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(7))
    # One complete clip or one contiguous 3 s negative interval. Never split a recording.
    if n < 12:
        raise ValueError("Too short")
    width = min(n, round(3 * cap.get(5))) if negative else n
    start = (n - width) // 2
    indices = set(np.linspace(start, start + width - 1, min(24, width), dtype=int))
    images = []
    for i in range(max(indices) + 1):
        if not cap.grab():
            break
        if i in indices:
            ok, frame = cap.retrieve()
            if not ok:
                break
            images.append(frame)
    cap.release()
    if len(images) != len(indices):
        raise ValueError("Failed decode")
    if negative:
        # Estimate the motion region before resizing low-resolution action footage.
        gray = np.stack([cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) for a in images])
        yy, xx = np.where(np.std(gray, axis=0) > 17)
        if len(xx) > 150:
            h, w = gray.shape[1:]
            xc, yc = int(np.median(xx)), int(np.median(yy))
            half = max(33, int(np.quantile(np.maximum(abs(xx - xc), abs(yy - yc)), 0.96) * 1.35))
            images = [
                a[max(0, yc - half) : min(h, yc + half), max(0, xc - half) : min(w, xc + half)]
                for a in images
            ]
    if not hasattr(local, "detector"):
        local.detector = mp.solutions.holistic.Holistic(
            model_complexity=1,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
            smooth_landmarks=True,
        )
    detector = local.detector
    detector.reset()
    x = np.zeros((len(images), 133, 2), np.float32)
    visibility = np.zeros((len(images), 133), np.float32)
    for t, img in enumerate(images):
        h, w = img.shape[:2]
        small = cv2.resize(img, (512, round(h * 512 / w)))
        r = detector.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        for base, landmarks in [
            (0, r.pose_landmarks),
            (33, r.left_hand_landmarks),
            (54, r.right_hand_landmarks),
            (75, r.face_landmarks),
        ]:
            if not landmarks:
                continue
            pts = landmarks.landmark
            for j, k in enumerate(FACE if base == 75 else range(len(pts))):
                point = pts[k]
                x[t, base + j] = [point.x, point.y]
                visibility[t, base + j] = point.visibility if base == 0 else 1.0
    np.savez_compressed(dest, x=x, visibility=visibility, face=FACE, sha=sha, ids=sorted(indices))
    return x


def sources():
    for item in csv.DictReader((SOURCE / "metadata.csv").open()):
        if (
            item["dataset"] != "ISL500"
            or item["review_status"] != "accepted"
            or item["word"] == "thank you"
        ):
            continue
        actor = int(item["signer"][-3:])
        split = "test" if actor in (3, 8, 13) else "val" if actor in (5, 7, 14) else "train"
        yield dict(
            label=item["word"],
            sha256=item["sha256"],
            signer="ISL500-" + str(actor),
            split=split,
            path=(SOURCE / item["video_path"]).as_posix(),
            source="ISL500",
        )
    for path in sorted(Path("data/activities").glob("*.json")):
        for item in json.loads(path.read_text()):
            yield dict(
                label="__activity__",
                sha256=item["sha256"],
                signer="KTH-" + str(item["actor"]),
                split=item["split"],
                path=(path.parent / (item["sha256"] + ".avi")).as_posix(),
                action=item["action"],
                source="KTH",
            )


def run():
    ROOT.mkdir(exist_ok=True, parents=True)

    def process(row):
        try:
            x = extract(Path(row["path"]), row["sha256"], row["source"] == "KTH")
            row.update(
                hands=int(x[:, 33:75].any((1, 2)).sum()),
                pose=int(x[:, :33].any((1, 2)).sum()),
                face=int(x[:, 75:].any((1, 2)).sum()),
            )
        except Exception as e:
            row["error"] = str(e)[:160]
        return row

    rows = list(sources())
    if len(set(r["sha256"] for r in rows)) != len(rows):
        raise ValueError("Duplicate source")
    with ThreadPoolExecutor(3) as pool:
        done = []
        for r in pool.map(process, rows):
            done.append(r)
            if len(done) % 20 == 0 or len(done) == len(rows):
                print(
                    len(done),
                    len(rows),
                    sum("error" in k for k in done),
                    r.get("error", "ok"),
                    flush=True,
                )
                (ROOT / "pending.json").write_text(json.dumps(done, indent=1))
                (ROOT / "pending.json").replace(ROOT / "manifest.json")


if __name__ == "__main__":
    run()
