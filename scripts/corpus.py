"""Download ISL-CSLTR video inventory with resumable source and content checks."""

from scripts.csltr_sample import ROOT, fetch
import hashlib, json, cv2, time, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def get(item):
    key, size = item
    for attempt in range(3):
        try:
            p = fetch(item)
            if not p:
                raise ValueError("unavailable")
            cap = cv2.VideoCapture(str(p))
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            wh = [int(cap.get(k)) for k in (3, 4)]
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, length // 2))
            ok, img = cap.read()
            cap.release()
            if not ok or length < 5 or fps <= 0:
                raise ValueError("undecodable")
            return dict(
                source=key,
                video=p.name,
                bytes=size,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                frames=length,
                fps=fps,
                shape=wh,
            )
        except Exception as e:
            error = type(e).__name__
            time.sleep(1 + attempt)
    return dict(source=key, error=error)


def collect():
    inv = json.loads((ROOT / "inventory.json").read_text())
    items = [(k, size) for k, size in inv.items() if k.lower().endswith(".mp4")]
    src = fetch(next(t for t in inv.items() if t[0].endswith(".csv")))
    with src.open() as f:
        pairs = {a.strip().casefold(): b.split() for a, b in list(csv.reader(f))[1:]}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(get, t) for t in items]
        rows = []
        for job in as_completed(jobs):
            r = job.result()
            label = Path(r["source"]).parent.name
            r.update(english=label, glosses=pairs.get(label.strip().casefold()))
            rows.append(r)
            if len(rows) % 20 == 0 or len(rows) == len(items):
                print(len(rows), sum("error" in t for t in rows), flush=True)
                (ROOT / "progress.tmp").write_text(
                    json.dumps(sorted(rows, key=lambda t: t["source"]), indent=1)
                )
                (ROOT / "progress.tmp").replace(ROOT / "videos.json")


if __name__ == "__main__":
    collect()
