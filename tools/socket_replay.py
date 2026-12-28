"""Real Uvicorn/WebSocket replay of cached recordings. Includes client serialization and wire time."""

import argparse, json, time, asyncio
from pathlib import Path
import websockets
import requests
import numpy as np


async def run(port):
    root = f"127.0.0.1:{port}"
    status = requests.get(f"http://{root}/model/status", timeout=10).json()
    versions = {k: v["version"] for k, v in status["profiles"].items()}
    out = {}
    sources = json.loads(Path("reports/external_legacy.json").read_text())
    for profile, version in versions.items():
        elapsed, inference, translation, extract, recordings = [], [], [], [], []
        vocab = {v["gloss"] for v in status["catalog"][profile]}
        async with websockets.connect(f"ws://{root}/ws/predict") as ws:
            for r in sources:
                with np.load(Path("data/replay-v3") / (r["sha256"] + ".npz")) as z:
                    x, c, fps, ms = z["x"], z["c"], float(z["fps"]), z["ms"]
                events = []
                await ws.send(json.dumps({"reset": True}))
                for i, (frame, confidence) in enumerate(zip(x, c)):
                    begin = time.perf_counter()
                    packet = dict(
                        seq_id=i + 1,
                        mode="isolated",
                        profile=profile,
                        timestamp=(i + 1) / fps,
                        keypoints=frame.tolist(),
                        confidences=confidence.tolist(),
                        session_id=r["sha256"],
                    )
                    await ws.send(json.dumps(packet))
                    d = json.loads(await ws.recv())
                    elapsed.append(1000 * (time.perf_counter() - begin))
                    assert (
                        d["seq_id"] == i + 1
                        and d["model_version"] == version
                        and d["speech_action"] == "none"
                    )
                    inference.append(d["recognition_ms"])
                    translation.append(d["translation_ms"])
                    extract.append(float(ms[i]))
                    if d.get("confirmed_sign"):
                        events.append(
                            dict(
                                gloss=d["confirmed_sign"],
                                at=(i + 1) / fps,
                                english=d["sentence_translation"],
                            )
                        )
                recordings.append(
                    dict(
                        source=r["sha256"],
                        reference=r["label"],
                        label_in_catalog=r["label"].lower() in vocab,
                        events=events,
                    )
                )

        def latency(arr):
            return dict(median=float(np.median(arr)), p95=float(np.percentile(arr, 95)))

        out[profile] = dict(
            version=version,
            trial_count=len(recordings),
            frames=len(elapsed),
            extraction_ms=latency(extract),
            socket_ms=latency(elapsed),
            recognition_ms=latency(inference),
            translation_ms=latency(translation),
            serial_socket_fps=1000 / np.mean(elapsed),
            recordings=recordings,
        )
        print(profile, len(recordings), len(elapsed), out[profile]["socket_ms"], flush=True)
    Path("reports/socket_replay.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    asyncio.run(run(p.parse_args().port))
