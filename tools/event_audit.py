"""Independent source-video trials, raw landmark caches and temporal diagnostics."""

import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import cv2
from training.feature_extractor import feature_extractor

D = Path("data/replay-v3")


def extract(sources=None):
    import mediapipe as mp

    D.mkdir(parents=True, exist_ok=True)
    for r in (
        sources if sources is not None else json.loads(Path("reports/external_legacy.json").read_text())
    ):
        dest = D / (r["sha256"] + ".npz")
        if dest.exists():
            continue
        p = Path(r["path"])
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(p)
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(5)
        frames, confs, times = [], [], []
        with mp.solutions.holistic.Holistic(
            min_detection_confidence=0.45, min_tracking_confidence=0.45
        ) as tracker:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                t = time.perf_counter()
                res = tracker.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                x = feature_extractor.extract_landmarks_from_holistic(res)
                confidence = np.any(x != 0, axis=1).astype(float)
                if res.pose_landmarks:
                    confidence[:33] = [p.visibility for p in res.pose_landmarks.landmark]
                frames.append(x)
                confs.append(confidence)
                times.append(1000 * (time.perf_counter() - t))
        cap.release()
        if frames:
            np.savez(dest, x=frames, c=confs, fps=fps, ms=times)
        print(r["label"], len(frames), flush=True)


def evaluate(sources=None, suffix=""):
    from backend.app import Stream, KeypointData

    for policy in ("legacy", "event"):
        rows = []
        for r in (
            sources
            if sources is not None
            else json.loads(Path("reports/external_legacy.json").read_text())
        ):
            dest = D / (r["sha256"] + ".npz")
            if not dest.exists():
                continue
            with np.load(dest) as z:
                x, c, fps, ms = z["x"], z["c"], float(z["fps"]), z["ms"]
            stream = Stream()
            stream.policy = policy
            events = {}
            trace = []
            for i, (frame, conf) in enumerate(zip(x, c)):
                d = stream.process(
                    KeypointData(
                        keypoints=frame.tolist(),
                        confidences=conf.tolist(),
                        seq_id=i + 1,
                        timestamp=(i + 1) / fps,
                        mode="isolated",
                    )
                )
                if d["confirmed_sign"] and not d["is_unknown"]:
                    events.setdefault(
                        d["event_id"],
                        dict(frame=i + 1, sign=d["confirmed_sign"], english=d["sentence_translation"]),
                    )
                trace.append(
                    dict(
                        frame=i + 1,
                        state=d["state"],
                        candidate=d["provisional_sign"],
                        prob=d["confidence"],
                        hands=[int(np.count_nonzero(conf[j : j + 21])) for j in (33, 54)],
                        top=d["top_predictions"][:3],
                        reason=d["rejection_reason"],
                        ms=d["recognition_ms"],
                    )
                )
            rows.append(
                dict(
                    reference=r["label"],
                    known=r["known"],
                    sha=r["sha256"],
                    events=list(events.values()),
                    frames=len(x),
                    fps=fps,
                    extract_ms=float(np.median(ms)),
                    trace=trace,
                )
            )
        Path("runs", policy + suffix + "_trace.json").write_text(json.dumps(rows))
        for a in ("hello", "drink", "unknown"):
            group = [t for t in rows if (t["reference"] if t["known"] else "unknown") == a]
            print(
                policy,
                a,
                len(group),
                sum(bool(t["events"]) for t in group),
                sum([e["sign"].lower() for e in t["events"]] == [a] for t in group),
                flush=True,
            )
        for row in rows:
            del row["trace"]
        Path("reports", policy + suffix + "_events.json").write_text(json.dumps(rows, indent=1))


def challenge():
    import csv

    root = Path("data/raw_40words")
    seen = {r["sha256"] for r in json.loads(Path("reports/external_legacy.json").read_text())}
    rows = []
    for r in csv.DictReader((root / "metadata.csv").open()):
        if (
            r["sha256"] in seen
            or r["dataset"] not in ("INCLUDE", "ISL500")
            or r["word"] not in ("hello", "drink", "hospital", "okay")
            or r["review_status"] != "accepted"
        ):
            continue
        rows.append(
            dict(
                path=str(root / r["video_path"]),
                sha256=r["sha256"],
                label=r["word"],
                known=r["word"] in ("hello", "drink"),
            )
        )
        seen.add(r["sha256"])
    print("Additional trials", len(rows), flush=True)
    extract(rows)
    evaluate(rows, "_challenge")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--challenge", action="store_true")
    args = parser.parse_args()
    if args.challenge:
        challenge()
    elif args.extract:
        extract()
    else:
        evaluate()
