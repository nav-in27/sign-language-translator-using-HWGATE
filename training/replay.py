"""Run the deployed event state machine on original videos, one trial per clip."""

import json, time
from pathlib import Path
import cv2, mediapipe as mp
import numpy as np
from backend.app import Stream, KeypointData, IsolatedClip, isolated_clip, clip_overrides, profiles
from training.feature_extractor import feature_extractor
from training.external import clips


def replay(path, profile="default"):
    stream = Stream()
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    # Chrome's variable-frame-rate WebM can advertise a 1000 Hz time base as FPS.
    webm = Path(path).suffix.lower() == ".webm"
    times = []
    stamps = []
    frames = []
    events = {}
    if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video unavailable or invalid frame rate")
    with mp.solutions.holistic.Holistic(
        min_detection_confidence=0.45, min_tracking_confidence=0.45
    ) as tracker:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 if webm else len(times) / fps
            if not np.isfinite(stamp) or (stamps and stamp <= stamps[-1]):
                capture.release()
                raise ValueError("Missing or unordered frame timestamps")
            stamps.append(stamp)
            start = time.perf_counter()
            result = tracker.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            x = feature_extractor.extract_landmarks_from_holistic(result)
            frames.append(x.tolist())
            confidence = np.any(x != 0, axis=1).astype(float)
            if result.pose_landmarks:
                confidence[:33] = [p.visibility for p in result.pose_landmarks.landmark]
            extracted = time.perf_counter()
            n = len(times) + 1
            data = stream.process(
                KeypointData(
                    keypoints=x.tolist(),
                    confidences=confidence.tolist(),
                    seq_id=n,
                    timestamp=1 + stamp - stamps[0],
                    profile=profile,
                    mode="isolated",
                )
            )
            times.append([(extracted - start) * 1000, (time.perf_counter() - start) * 1000])
            if data.get("confirmed_sign"):
                events.setdefault(
                    data["event_id"],
                    dict(frame=n, sign=data["confirmed_sign"], english=data["sentence_translation"]),
                )
    capture.release()
    if not times:
        raise ValueError("No decoded video frames")
    ids = np.linspace(0, len(frames) - 1, min(300, len(frames)), dtype=int)
    clip = isolated_clip(
        IsolatedClip(
            frames=[frames[i] for i in ids], timestamps=[stamps[i] for i in ids], profile=profile
        )
    )
    return dict(
        whole_sign=dict(
            model=clip_overrides.get(profile, profiles[profile]).loaded_artifact_sha256,
            gloss=clip.get("glosses", ""),
            recognition_ms=clip.get("recognition_ms"),
        ),
        frames=len(times),
        duration_s=(
            stamps[-1] - stamps[0] + float(np.median(np.diff(stamps)))
            if webm and len(stamps) > 1
            else len(times) / fps
        ),
        events=list(events.values()),
        median_extract_total_ms=np.median(times, 0).tolist(),
    )


if __name__ == "__main__":
    rows = []
    for path, label, h in clips():
        if "shard2" not in path.parts and label not in ("hello", "drink"):
            continue
        if sum(r["label"] == label for r in rows) >= 3:
            continue
        rows.append(dict(label=label, sha256=h, **replay(path)))
        Path("reports/event_replay.json").write_text(json.dumps(rows, indent=2))
