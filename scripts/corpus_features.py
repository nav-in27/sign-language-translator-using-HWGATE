"""Prepare video features and capture-condition descriptors for group auditing."""

import json, time, hashlib
from concurrent.futures import ThreadPoolExecutor
from scripts.csltr_sample import ROOT, extract
import numpy as np
import cv2

cv2.setNumThreads(1)
OUT = ROOT / "scenes"


def mapped(rows):
    """Reviewable folder typo. Require a unique CSV match differing only by spacing."""
    import csv
    import io

    inventory = json.loads((ROOT / "inventory.json").read_text())
    key = next(k for k in inventory if k.endswith(".csv"))
    file = ROOT / (hashlib.sha256(key.encode()).hexdigest()[:18] + ".csv")
    pairs = list(csv.reader(io.StringIO(file.read_text())))[1:]
    for row in rows:
        if row["glosses"] or row["english"].casefold() != "which collegeschool are you from":
            continue
        matches = [
            (s, g)
            for s, g in pairs
            if "".join(s.casefold().split()) == "".join(row["english"].casefold().split())
        ]
        if len(matches) == 1:
            row["source_english"] = row["english"]
            row["english"] = matches[0][0]
            row["glosses"] = matches[0][1].split()
    return rows


def run(r):
    if "error" in r or not r["glosses"]:
        return False
    p = ROOT / r["video"]
    dest = OUT / (p.stem + ".npy")
    if not dest.exists():
        cap = cv2.VideoCapture(str(p))
        stack = []
        for t in (0, 0.5, 0.95):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * r["frames"]))
            ok, img = cap.read()
            if ok:
                stack.append(cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA))
        cap.release()
        if not stack:
            return False
        np.save(dest, np.median(stack, axis=0).astype("uint8"))
    return extract(p) is not None


def process():
    OUT.mkdir(exist_ok=True)
    attempted = set()
    empty = 0
    inv = json.loads((ROOT / "inventory.json").read_text())
    total = sum(k.lower().endswith(".mp4") for k in inv)
    with ThreadPoolExecutor(2) as pool:
        while len(attempted) < total and empty < 60:
            rows = mapped(json.loads((ROOT / "videos.json").read_text()))
            batch = [r for r in rows if r["source"] not in attempted]
            if not batch:
                empty += 1
                time.sleep(5)
                continue
            empty = 0
            for r, status in zip(batch, pool.map(run, batch)):
                attempted.add(r["source"])
                if len(attempted) % 10 == 0 or not status:
                    print(len(attempted), status, r["source"], flush=True)


if __name__ == "__main__":
    process()
