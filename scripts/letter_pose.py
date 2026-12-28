"""Prepare only unique RealSign alphabet stills for a separate cross-source evaluation."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import zipfile, json
from pathlib import Path
from scripts.fs_pose import cv2, mp, local, ROOT, np


def group(entries):
    if not hasattr(local, "hands"):
        local.hands = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.4
        )
        local.images = zipfile.ZipFile(ROOT / "RealSign.zip")
    data = []
    for r in entries:
        pixels = local.images.read(r["source"])
        image = cv2.imdecode(np.frombuffer(pixels, np.uint8), cv2.IMREAD_COLOR)
        result = local.hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        x = np.zeros((2, 21, 2), np.float32)
        for points, side in zip(result.multi_hand_landmarks or [], result.multi_handedness or []):
            index = int(side.classification[0].label != "Right")
            if x[index].any():
                index = 1 - index
            x[index] = [(p.x, p.y) for p in points.landmark]
        data.append(x)
    return np.stack(data)


def run():
    out = ROOT / "letters"
    out.mkdir(exist_ok=True)
    rows = defaultdict(list)
    for line in (ROOT / "images.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r["source"].startswith("Letters/"):
            rows[r["sha256"]].append(r)
    dataset = [v[0] for v in rows.values() if len({Path(r["source"]).parent.name for r in v}) == 1]

    def batch(i):
        items = dataset[i : i + 250]
        path = out / f"{i:05d}.npz"
        if not path.exists():
            np.savez_compressed(
                path,
                x=group(items),
                paths=[t["source"] for t in items],
                sha=[t["sha256"] for t in items],
                labels=[Path(t["source"]).parent.name.lower() for t in items],
            )
        return i

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in pool.map(batch, range(0, len(dataset), 250)):
            if i % 1000 == 0:
                print(i, len(dataset), flush=True)


if __name__ == "__main__":
    run()
