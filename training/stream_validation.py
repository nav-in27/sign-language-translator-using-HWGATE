"""Fit a streaming policy on validation recordings only. A clip is one trial."""

import json, shutil, tempfile, zipfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from training.archive import read
from backend.inference import isl_model
from backend.events import EventTracker


def select(traces, reference, base):
    results = []
    for minimum in [20, 24, 28, 32]:
        for support in [3, 4, 5]:
            for confidence in sorted(set([base, 0.95, 0.97, 0.98, 0.99])):
                if confidence < base:
                    continue
                correct = wrong = 0
                for rec, truth in zip(traces, reference):
                    for n, k, p, label in rec:
                        if n >= minimum and k >= support and p >= confidence:
                            correct += int(label == truth)
                            wrong += int(label != truth)
                            break
                accepted = correct + wrong
                results.append(
                    dict(
                        minimum=minimum,
                        support=support,
                        confidence=confidence,
                        accepted=accepted,
                        correct=correct,
                        wrong=wrong,
                        error=wrong / max(accepted, 1),
                    )
                )
    adequate = [r for r in results if r["accepted"] >= 100 and r["error"] <= 0.05]
    return dict(
        selected=max(adequate, key=lambda a: (a["correct"], -a["wrong"]), default=None), grid=results
    )


def run():
    model = type(isl_model)(bundle="runs/include/ensemble")
    rows = [
        r for r in json.loads(Path("data/include-v1/manifest.json").read_text()) if r["split"] == "val"
    ]
    traces = []
    with tempfile.TemporaryFile() as f:
        with (
            zipfile.ZipFile("data/openhands/INCLUDE.zip") as archive,
            archive.open("INCLUDE/Pose_Signs.zip") as source,
        ):
            shutil.copyfileobj(source, f)
        f.seek(0)
        z = zipfile.ZipFile(f)
        for r in rows:
            item = read(z.read(r["path"]))
            pos = item["keypoints"][:, :, :2] / np.asarray(item["vid_shape"])
            trace = []
            tracker = EventTracker(model.new_stream())
            tracker.stream_policy = None
            for i, frame in enumerate(pos):
                x = np.zeros((133, 2), "f")
                x[:75] = frame
                pred = tracker.step(
                    SimpleNamespace(
                        keypoints=x,
                        confidences=x.any(1),
                        timestamp=(i + 1) / 25,
                        seq_id=i + 1,
                        session_id="validation",
                    )
                )
                if pred.confirmed_sign:
                    k = 0
                    for h in reversed(tracker.history):
                        if h != tracker.history[-1]:
                            break
                        k += 1
                    trace.append(
                        (len(tracker.frames), k, float(pred.confidence), pred.confirmed_sign.lower())
                    )
                    tracker.held = None
            traces.append(trace)
            if len(traces) % 100 == 0:
                print(len(traces), flush=True)
    result = select(traces, [r["label"] for r in rows], model.min_confidence)
    result.update(n=len(rows), sha256=model.loaded_artifact_sha256)
    Path("reports/ensemble_stream_validation.json").write_text(json.dumps(result, indent=2))
    print(result["grid"][0], result["selected"], flush=True)


if __name__ == "__main__":
    run()
