import hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.metrics import classification_report, confusion_matrix


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calibrate(z, y):
    def loss(t):
        return -np.log(softmax(z / t, axis=1)[np.arange(len(y)), y].clip(1e-12)).mean()

    t = float(min(np.arange(0.5, 4.01, 0.05), key=loss))
    p = softmax(z / t, axis=1)
    correct = p.argmax(1) == y
    margin = p.max(1) - np.partition(p, -2, axis=1)[:, -2]
    choices = []
    for c in np.arange(0.50, 0.99, 0.02):
        for m in [0.1, 0.2, 0.3, 0.4, 0.5]:
            keep = (p.max(1) >= c) & (margin >= m)
            if keep.sum() >= 20 and correct[keep].mean() >= 0.95:
                choices.append((int(keep.sum()), -float(c), -m))
    count, c, m = max(choices, default=(0, -1.0, -1.0))
    return dict(
        temperature=t,
        confidence=-c,
        margin=-m,
        validation_kept=count,
        nll_before=float(loss(1)),
        nll_after=float(loss(t)),
    )


def evaluate(z, y, names, cal, gate=None):
    p = softmax(z / cal["temperature"], axis=1)
    best = p.argmax(1)
    labels = np.arange(len(names))
    keep = (p.max(1) >= cal["confidence"]) & (
        (p.max(1) - np.partition(p, -2, axis=1)[:, -2]) >= cal["margin"]
    )
    if gate is not None:
        keep &= gate
    report = classification_report(
        y, best, labels=labels, target_names=names, output_dict=True, zero_division=0
    )
    return dict(
        n=len(y),
        top1=float((best == y).mean()),
        top5=float((p.argsort(1)[:, -5:] == y[:, None]).any(1).mean()),
        macro_f1=report["macro avg"]["f1-score"],
        coverage=float(keep.mean()),
        wrong_accepted=int(((best != y) & keep).sum()),
        accepted=int(keep.sum()),
        report=report,
        classes=names,
        confusion=confusion_matrix(y, best, labels=labels).tolist(),
    )


if __name__ == "__main__":
    import onnxruntime as ort

    d = Path("data/unified_50class")
    model = Path("backend/models/ac_hwgate.onnx")
    labels = model.with_name("label_map.json")
    mapping = json.loads(labels.read_text())
    assert mapping == json.loads((d / "label_map.json").read_text())
    names = sorted(mapping, key=mapping.get)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), opt, providers=["CPUExecutionProvider"])
    result = dict(model=sha(model), labels=sha(labels))
    for split in ["val", "test"]:
        x, y = [np.load(d / f"{k}_{split}.npy") for k in "Xy"]
        times = []

        def predict(a):
            start = time.perf_counter()
            z, e = session.run(None, {"input": a[None]})
            times.append((time.perf_counter() - start) * 1000)
            return z[0], e[0]

        z, e = map(np.stack, zip(*(predict(a) for a in x)))
        if split == "val":
            cal = calibrate(z, y)
            result["calibration"] = cal
        proto = np.load("backend/models/class_prototypes.npy")[z.argmax(1)]
        similarity = (proto * e).sum(1) / np.maximum(
            np.linalg.norm(proto, axis=1) * np.linalg.norm(e, axis=1), 1e-8
        )
        gate = similarity >= 0.35
        if split == "val":
            # Use a low quantile of correctly identified validation clips per class.
            cal["prototype_min"] = [
                float(np.quantile(scores, 0.05)) if len(scores) >= 3 else 0.35
                for i in range(len(names))
                for scores in [similarity[(y == i) & (z.argmax(1) == i)]]
            ]
        thresholds = np.array(cal["prototype_min"])[z.argmax(1)]
        result[split + "_distance"] = evaluate(z, y, names, cal, similarity >= thresholds)
        result[split] = evaluate(z, y, names, cal, gate)
        result[split]["original"] = {
            k: v
            for k, v in evaluate(
                z, y, names, dict(temperature=1, confidence=0.35, margin=0.04), gate
            ).items()
            if not isinstance(v, (list, dict))
        }
        result[split]["cpu_ms_p50_p95"] = np.percentile(times, [50, 95]).tolist()
        result[split]["velocity_contract_failures"] = int(
            (np.abs(np.diff(x[:, :, :, :2], axis=1) - x[:, 1:, :, 2:4]).max((1, 2, 3)) > 1e-4).sum()
        )
    Path("reports/onnx_baseline.json").write_text(json.dumps(result, indent=2))
    print(cal, result["test"]["original"])
