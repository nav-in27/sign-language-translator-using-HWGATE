"""Bounded ISL-CSLTR research subset. CC BY-SA 4.0, see project research notes."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv, hashlib, json, requests, urllib.parse
import cv2, mediapipe as mp
import numpy as np
from training.feature_extractor import feature_extractor

ROOT = Path("data/csltr")
URL = (
    "https://www.kaggle.com/api/v1/datasets/download/drblack00/isl-csltr-indian-sign-language-dataset/"
)
PHRASES = [
    "are you free today",
    "bring water for me",
    "can i help you",
    "help me",
    "how can i help you",
    "hi how are you",
    "i am hungry",
    "what are you doing",
    "who are you",
    "why are you crying",
]


def fetch(item):
    key, size = item
    path = ROOT / (hashlib.sha256(key.encode()).hexdigest()[:18] + Path(key).suffix)
    if not path.exists() or path.stat().st_size != size:
        for _ in range(3):
            try:
                r = requests.get(URL + urllib.parse.quote(key, safe=""), timeout=45)
                data = r.content
                if r.ok and data.startswith(b"PK"):
                    import zipfile, io

                    with zipfile.ZipFile(io.BytesIO(data)) as archive:
                        info = archive.getinfo(Path(key).name)
                        if info.file_size != size:
                            continue
                        data = archive.read(info)
                if r.ok and len(data) == size:
                    path.write_bytes(data)
                    break
            except requests.RequestException:
                continue
        else:
            print("unavailable", key, flush=True)
            return
    return path


def extract(path):
    dest = path.with_suffix(".npy")
    if dest.exists():
        return dest
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    points = set(np.linspace(0, n - 1, min(n, 20), dtype=int))
    frames = []
    with mp.solutions.holistic.Holistic(model_complexity=1) as tracker:
        for i in range(n):
            if not cap.grab():
                break
            if i in points:
                ok, img = cap.retrieve()
                if ok:
                    img = cv2.resize(img, (512, round(512 * img.shape[0] / img.shape[1])))
                    frames.append(
                        feature_extractor.extract_landmarks_from_holistic(
                            tracker.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                        )
                    )
    cap.release()
    x = np.asarray(frames)
    if len(x) >= 10 and np.any(x[:, 33:75], axis=(1, 2)).sum() >= 4:
        np.save(dest, x)
        return dest


def prepare():
    inventory = json.loads((ROOT / "inventory.json").read_text())
    src = fetch(next(item for item in inventory.items() if item[0].endswith(".csv")))
    with src.open() as f:
        pairs = {a: b.split() for a, b in list(csv.reader(f))[1:]}
    items = [
        (k, v)
        for k, v in inventory.items()
        if k.lower().endswith(".mp4") and Path(k).parent.name in PHRASES
    ]
    rows = []
    seen = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (k, _), p in zip(items, pool.map(fetch, items)):
            if not p:
                continue
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if sha in seen:
                continue
            seen.add(sha)
            dest = extract(p)
            if dest:
                label = Path(k).parent.name
                rows.append(
                    dict(
                        file=dest.name,
                        source=k,
                        recording=sha,
                        language="ins",
                        glosses=pairs[label],
                        english=label,
                        verified=True,
                        verification="exact corpus key, no linguistic review",
                    )
                )
            print(len(rows), label if dest else "missing", flush=True)
    selected = []
    for label in PHRASES:
        clips = sorted([r for r in rows if r["english"] == label], key=lambda r: r["recording"])
        if len(clips) >= 5:
            for i, r in enumerate(clips):
                r["split"] = "test" if i == 0 else "val" if i == 1 else "train"
                selected.append(r)
    (ROOT / "manifest.json").write_text(json.dumps(selected, indent=1))


if __name__ == "__main__":
    prepare()
