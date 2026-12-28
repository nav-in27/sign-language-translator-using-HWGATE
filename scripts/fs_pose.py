"""Extract signer-independent ISL-FS landmarks. Anatomical sides from unmirrored video."""

import cv2, threading, time, json, hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import mediapipe as mp
from scripts.fs_collect import ROOT

local = threading.local()
OUT = ROOT / "hands"
cv2.setNumThreads(1)


def process(p):
    dest = OUT / (p.stem + ".npz")
    if dest.exists():
        return True
    if not hasattr(local, "detector"):
        local.detector = mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.4
        )
    cap = cv2.VideoCapture(str(p))
    frames = []
    n = int(cap.get(7))
    for i in range(n):
        if not cap.grab():
            break
        if i % 4:
            continue
        ok, img = cap.retrieve()
        if not ok:
            break
        h, w = img.shape[:2]
        if max(w, h) > 448:
            img = cv2.resize(img, (round(w * 448 / max(w, h)), round(h * 448 / max(w, h))))
        r = local.detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        x = np.zeros((2, 21, 2), "float32")
        for lms, side in zip(r.multi_hand_landmarks or [], r.multi_handedness or []):
            j = 0 if side.classification[0].label == "Right" else 1
            if x[j].any():
                j = 1 - j
            x[j] = [(lm.x, lm.y) for lm in lms.landmark]
        frames.append(x)
    cap.release()
    if len(frames) != (n + 3) // 4 or n == 0:
        return False
    np.savez(dest, x=np.stack(frames), frames=n, sha=hashlib.sha256(p.read_bytes()).hexdigest())
    return True


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    expected = sum(r["path"].endswith(".mp4") for r in json.loads((ROOT / "files.json").read_text()))
    attempted = set()
    empty = 0
    with ThreadPoolExecutor(3) as pool:
        while len(attempted) < expected and empty < 40:
            batch = sorted(set((ROOT / "videos").glob("*.mp4")) - attempted)
            if not batch:
                time.sleep(5)
                empty += 1
                continue
            empty = 0
            for p, ok in zip(batch, pool.map(process, batch)):
                attempted.add(p)
                if not ok or len(attempted) % 25 == 0:
                    print(len(attempted), ok, p.name, flush=True)
