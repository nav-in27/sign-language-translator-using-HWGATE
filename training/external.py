"""Score external clips individually. No adjacent-frame trials."""

from pathlib import Path
import json, time, hashlib
import numpy as np
import onnxruntime as ort
import cv2
from training.feature_extractor import feature_extractor


def clips():
    seen = set()
    for p in sorted(Path("data/bridgeconn").rglob("*.mp4")):
        if not p.with_suffix(".json").exists():
            continue
        meta = json.loads(p.with_suffix(".json").read_text())
        cap = cv2.VideoCapture(str(p))
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, length - 1))
        ok, _ = cap.read()
        cap.release()
        if not ok:
            continue
        if length != meta["total_frames"] or length < 1:
            continue
        label = meta["transcript"]["text"]
        key = hashlib.sha256(p.read_bytes()).hexdigest()
        if key not in seen and meta["language"]["ISO639-3"] == "ins":
            seen.add(key)
            yield p, label, key
    for label in ["hello", "drink"]:
        for p in sorted(Path("data/raw_40words", label).glob("*.mp4"))[:10]:
            yield p, label, hashlib.sha256(p.read_bytes()).hexdigest()


def extract():
    out = Path("data/external")
    out.mkdir(exist_ok=True)
    rows = []
    for p, label, key in clips():
        dest = out / (key + ".npy")
        start = time.monotonic()
        if not dest.exists():
            np.save(dest, feature_extractor.extract_from_video(str(p)))
        rows.append(dict(label=label, path=p.as_posix(), sha256=key))
        print(label, time.monotonic() - start, flush=True)
    (out / "manifest.json").write_text(json.dumps(rows))


def score():
    rows = json.loads(Path("data/external/manifest.json").read_text())
    for model in ["legacy", "legacy136", "fusion", "no_face", "ac"]:
        d = Path("runs/v1", model)
        if model == "legacy136":
            names = json.loads(Path("configs/authoritative_136_classes_manifest.json").read_text())[
                "classes"
            ]
            cal = dict(temperature=1.0, confidence=0.7, margin=0.5)
            weights = Path("backend/models/ac_hwgate_136class.onnx")
            proto = np.load("backend/models/class_prototypes_136class.npy")
        elif model == "legacy":
            d = Path("backend/models")
            names = json.loads((d / "class_names.json").read_text())
            cal = json.loads(Path("reports/onnx_baseline.json").read_text())["calibration"]
            weights = d / "ac_hwgate.onnx"
            proto = np.load(d / "class_prototypes.npy")
        else:
            meta = json.loads((d / "registry.json").read_text())
            names = [r["gloss"] for r in meta["vocabulary"]]
            cal = meta["calibration"]
            weights = d / "model.onnx"
            proto = np.load(d / "prototypes.npy")
        session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
        results = []
        for r in rows:
            x = np.load(Path("data/external", r["sha256"] + ".npy"))
            z, e = session.run(None, {"input": x[None]})
            p = np.exp((z[0] - z.max()) / cal["temperature"])
            p /= p.sum()
            i = p.argmax()
            sim = float(e[0] @ proto[i] / (np.linalg.norm(e) * np.linalg.norm(proto[i]) + 1e-9))
            floor = cal.get("prototype_min", [0.35] * len(names))[i]
            keep = sim >= floor and p[i] >= cal["confidence"] and p[i] - np.sort(p)[-2] >= cal["margin"]
            results.append(
                dict(
                    **r,
                    candidate=names[i],
                    prediction=names[i] if keep else None,
                    confidence=float(p[i]),
                    similarity=sim,
                    known=r["label"] in names,
                )
            )
        Path(f"reports/external_{model}.json").write_text(json.dumps(results, indent=1))
        print(
            model,
            [
                (
                    kind,
                    len(a),
                    sum(bool(i["prediction"]) for i in a),
                    sum(i["prediction"] == i["label"] for i in a),
                )
                for kind in [True, False]
                for a in [[i for i in results if i["known"] == kind]]
            ],
        )


if __name__ == "__main__":
    extract()
    score()
