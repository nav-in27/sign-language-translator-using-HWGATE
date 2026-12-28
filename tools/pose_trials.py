"""Compare complete events and abstention on held-out INCLUDE pose recordings."""

import json, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np
from training.archive import read
from backend.app import Stream, KeypointData, profiles, clip_overrides


def evaluate(clip=False, candidate=None):
    prefix = "include"
    if candidate:
        if candidate not in ("ensemble", "motion", "tcn", "graph", "ac", "fusion"):
            raise ValueError("Invalid candidate")
        profiles["extended"] = type(profiles["default"])(bundle="runs/include/" + candidate)
        prefix = candidate
    rows = json.loads(Path("data/include-v1/manifest.json").read_text())
    model = profiles.get("extended", profiles["default"])
    if clip and candidate:
        clip_overrides["extended"] = model
    if clip and not candidate and "extended" in clip_overrides:
        model = clip_overrides["extended"]
        prefix = "deployed"
        candidate = "ensemble"
    if candidate == "ensemble" and not clip and getattr(model, "stream_policy", None):
        prefix = "ensemble_calibrated"
    assert model.entries[0]["source"] == "OpenHands INCLUDE"
    trials = []
    times = []
    with tempfile.TemporaryFile() as f:
        with (
            zipfile.ZipFile("data/openhands/INCLUDE.zip") as archive,
            archive.open("INCLUDE/Pose_Signs.zip") as source,
        ):
            shutil.copyfileobj(source, f)
        f.seek(0)
        z = zipfile.ZipFile(f)
        for r in rows:
            if r["split"] != "test":
                continue
            item = read(z.read(r["path"]))
            pos = item["keypoints"][:, :, :2] / np.asarray(item["vid_shape"])
            if clip:
                from backend.app import isolated_clip, IsolatedClip

                frames = np.pad(pos, ((0, 0), (0, 58), (0, 0)))[:300]
                d = isolated_clip(
                    IsolatedClip(
                        frames=frames.tolist(),
                        profile="extended" if "extended" in profiles else "default",
                    )
                )
                events = [dict(gloss=d["glosses"].lower())] if d["glosses"] else []
                if d.get("recognition_ms") is not None:
                    times.append(d["recognition_ms"])
                trials.append(
                    dict(
                        path=r["path"],
                        reference=r["label"],
                        events=events,
                        exact=[e["gloss"] for e in events] == [r["label"]],
                    )
                )
                continue
            stream = Stream()
            events = []
            for i, pose in enumerate(pos):
                x = np.zeros((133, 2), "f")
                x[:75] = pose
                d = stream.process(
                    KeypointData(
                        keypoints=x.tolist(),
                        confidences=np.any(x, 1).astype(float).tolist(),
                        profile="extended" if "extended" in profiles else "default",
                        mode="isolated",
                        timestamp=(i + 1) / 25,
                        seq_id=i + 1,
                    )
                )
                times.append(d["recognition_ms"])
                if d["confirmed_sign"]:
                    events.append(dict(gloss=d["confirmed_sign"].lower(), frame=i + 1))
            trials.append(
                dict(
                    path=r["path"],
                    reference=r["label"],
                    events=events,
                    exact=[e["gloss"] for e in events] == [r["label"]],
                )
            )
            if len(trials) % 100 == 0:
                print(len(trials), flush=True)
    (
        Path("runs/include")
        / (candidate or "")
        / (
            "clip_trials.json"
            if clip
            else prefix + "_trials.json"
            if prefix == "ensemble_calibrated"
            else "event_trials.json"
        )
    ).write_text(json.dumps(trials, indent=1))

    def summarize(a):
        return dict(
            trials=len(a),
            any_event=sum(bool(t["events"]) for t in a),
            exact=sum(t["exact"] for t in a),
            multiple=sum(len(t["events"]) > 1 for t in a),
        )

    report = dict(
        model=model.loaded_artifact_sha256,
        **summarize(trials),
        timed_units=len(times),
        recognition_p95_ms=float(np.percentile(times, 95)),
        per_class={
            g: summarize([t for t in trials if t["reference"] == g])
            for g in sorted(set(r["label"] for r in rows))
        },
    )
    Path("reports", prefix + ("_clips.json" if clip else "_events.json")).write_text(
        json.dumps(report, indent=2)
    )
    print(summarize(trials))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--candidate")
    p.add_argument("--clip", action="store_true")
    evaluate(**vars(p.parse_args()))
