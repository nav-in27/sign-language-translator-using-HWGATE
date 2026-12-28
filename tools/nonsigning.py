"""Replay complete licensed ordinary activities without labeling frames as trials."""

from pathlib import Path
import hashlib, json, requests, cv2, numpy as np, time
import mediapipe as mp
from training.feature_extractor import feature_extractor

SOURCES = {
    "HandWaveExample.webm": "NMu11er",
    "Donna_Shaw_speaks_about_Wikipedia.webm": "Gr3524a",
    "Wikimania_2017_Gabriel_Thullen_education.webm": "Bluerasberry",
}
ROOT = Path("data/nonsigning")


def collect(name, author):
    path = ROOT / name
    key = hashlib.md5(name.encode()).hexdigest()
    url = "https://upload.wikimedia.org/wikipedia/commons/" + key[0] + "/" + key[:2] + "/" + name
    if not path.exists():
        r = requests.get(url, headers={"User-Agent": "ISL-Research/1.0 (local evaluation)"}, timeout=75)
        r.raise_for_status()
        if not r.content.startswith(bytes.fromhex("1a45dfa3")):
            raise ValueError("Invalid WebM")
        path.write_bytes(r.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dest = ROOT / (digest + ".npz")
    if not dest.exists():
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(5)
        stride = max(1, round(fps / 15))
        frames, confs, times = [], [], []
        with mp.solutions.holistic.Holistic(
            min_detection_confidence=0.45, min_tracking_confidence=0.45
        ) as tracker:
            i = -1
            while cap.grab():
                i += 1
                if i % stride:
                    continue
                ok, img = cap.retrieve()
                if not ok:
                    raise ValueError("decode failed")
                h, w = img.shape[:2]
                t = time.perf_counter()
                res = tracker.process(
                    cv2.cvtColor(cv2.resize(img, (512, round(512 * h / w))), cv2.COLOR_BGR2RGB)
                )
                x = feature_extractor.extract_landmarks_from_holistic(res)
                conf = np.any(x != 0, axis=1).astype(float)
                if res.pose_landmarks:
                    conf[:33] = [p.visibility for p in res.pose_landmarks.landmark]
                frames.append(x)
                confs.append(conf)
                times.append(1000 * (time.perf_counter() - t))
        cap.release()
        if not frames:
            raise ValueError("empty video")
        np.savez(dest, x=frames, c=confs, fps=fps / stride, ms=times)
    return dict(
        file=name,
        url="https://commons.wikimedia.org/wiki/File:" + name,
        license="CC BY-SA 4.0",
        author=author,
        sha=digest,
    )


def replay(rows):
    from backend.app import Stream, KeypointData, profiles

    result = []
    for row in rows:
        with np.load(ROOT / (row["sha"] + ".npz")) as z:
            x, c, fps = z["x"], z["c"], float(z["fps"])
        stats = dict(
            **row,
            seconds=len(x) / fps,
            frames=len(x),
            tracked_hands=int(np.any(x[:, 33:75], axis=(1, 2)).sum()),
        )
        for profile in profiles:
            for policy in ("legacy", "event") if profile == "default" else ("event",):
                session = Stream()
                session.policy = policy
                events = {}
                for i, (frame, conf) in enumerate(zip(x, c)):
                    d = session.process(
                        KeypointData(
                            keypoints=frame.tolist(),
                            confidences=conf.tolist(),
                            profile=profile,
                            seq_id=i + 1,
                            timestamp=(i + 1) / fps,
                            mode="isolated",
                        )
                    )
                    if d["confirmed_sign"] and not d["is_unknown"]:
                        events.setdefault(d["event_id"], dict(at_s=i / fps, sign=d["confirmed_sign"]))
                stats[profile + "_" + policy] = list(events.values())
        print(
            row["file"],
            stats["seconds"],
            stats["tracked_hands"],
            len(stats["default_event"]),
            flush=True,
        )
        result.append(stats)
    Path("reports/nonsigning.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    rows = []
    for name, author in SOURCES.items():
        for i in range(3):
            try:
                rows.append(collect(name, author))
                print(name, rows[-1]["sha"], flush=True)
                break
            except (requests.RequestException, ValueError) as error:
                print(name, str(error)[:100], flush=True)
                if getattr(getattr(error, "response", None), "status_code", None) == 429:
                    break
                time.sleep(2**i)
    if rows:
        replay(rows)
