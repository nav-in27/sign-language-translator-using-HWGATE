"""Replay all INCLUDE test recordings against the running loopback service."""

import json, shutil, tempfile, time, zipfile
from pathlib import Path
import numpy as np
import requests
from training.archive import read


def run():
    base = "http://127.0.0.1:8000"
    session = requests.Session()
    session.trust_env = False
    status = session.get(base + "/model/status", timeout=10).json()
    version = status["clip_overrides"]["extended"]["version"]
    assert version == json.loads(Path("configs/include_clip.json").read_text())["model"]
    trials = json.loads(Path("runs/include/ensemble/clip_trials.json").read_text())
    manifest = json.loads(Path("data/include-v1/manifest.json").read_text())
    assert [r["path"] for r in manifest if r["split"] == "test"] == [t["path"] for t in trials]
    times = []
    with tempfile.TemporaryFile() as f:
        with (
            zipfile.ZipFile("data/openhands/INCLUDE.zip") as source,
            source.open("INCLUDE/Pose_Signs.zip") as stream,
        ):
            shutil.copyfileobj(stream, f)
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            for trial in trials:
                pose = read(z.read(trial["path"]))
                x = pose["keypoints"][:300, :, :2] / np.asarray(pose["vid_shape"])
                frames = np.pad(x, ((0, 0), (0, 58), (0, 0))).tolist()
                begin = time.perf_counter()
                r = session.post(
                    base + "/isolated", json=dict(profile="extended", frames=frames), timeout=30
                )
                r.raise_for_status()
                d = r.json()
                times.append((time.perf_counter() - begin) * 1000)
                if (
                    d.get("model_version", version) != version
                    or d["glosses"].lower() != (trial["events"] or [{"gloss": ""}])[0]["gloss"]
                ):
                    raise ValueError("Mismatched HTTP replay " + trial["path"])
                if len(times) % 200 == 0:
                    print(len(times), flush=True)
    result = dict(
        version=version,
        recordings=len(times),
        matches=len(times),
        correct=sum(t["exact"] for t in trials),
        accepted=sum(bool(t["events"]) for t in trials),
        median_request_ms=float(np.median(times)),
        p95_request_ms=float(np.percentile(times, 95)),
    )
    Path("reports/ensemble_http.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    run()
