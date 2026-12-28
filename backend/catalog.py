"""Join only the active inference indices with matching experiment metadata."""

from pathlib import Path
import json
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def catalog(model):
    entries = model.entries
    if not entries:
        stats = ROOT / "reports/onnx_baseline.json"
        snapshot = ROOT / "reports/vocabulary_registry.json"
        if stats.exists() and snapshot.exists():
            baseline = json.loads(stats.read_text())
            old = json.loads(snapshot.read_text())["legacy"]
            if old["version"] == model.loaded_artifact_sha256 == baseline["model"]:
                entries = [
                    dict(v, source="Local aggregate", validation=baseline["val"]["report"][v["gloss"]])
                    for v in old["entries"]
                ]
    table = {v["index"]: v for v in entries}
    out = []
    for i in range(model.num_classes):
        gloss = model.reverse_map[i]
        v = table.get(i, {})
        if v.get("gloss", gloss) != gloss:
            raise ValueError("Vocabulary mismatch")
        report = v.get("validation") or {}
        recall = report.get("recall") if report.get("support") else None
        out.append(
            dict(
                index=i,
                gloss=gloss,
                english=v.get("english", gloss.replace("_", " ")),
                original=v.get("original", gloss),
                train_count=v.get("train_count"),
                recall=recall,
                validation_n=report.get("support", 0),
                source=v.get("source") or "Local archive",
                status="Experimental" if model.bundle else "Trained",
                verified=v.get("verified", False),
                reference=v.get("reference"),
                alternatives=v.get("alternatives", []),
            )
        )
    return out


def checkpoint_vocab(vocab, counts, source, url):
    return [
        dict(
            gloss=g,
            train_count=counts.get(g),
            index=i + 1,
            source=source,
            reference=url,
            english=g if g != " " else "Space",
            status="Experimental",
            verified=False,
        )
        for i, g in enumerate(vocab)
    ]


class SpellService:
    def __init__(self, path):
        from training.spelling import Speller

        data = torch.load(path, map_location="cpu", weights_only=True)
        self.vocab = data["vocabulary"]
        self.model = Speller(len(self.vocab))
        self.model.load_state_dict(data["weights"])
        self.model.eval()
        self.penalty = data["penalty"]
        self.entries = checkpoint_vocab(
            self.vocab, data["counts"], "ISL-FS", "https://kirandevraj.github.io/ISL-Fingerspelling/"
        )

    @torch.inference_mode()
    def predict(self, frames, timestamps):
        from training.spelling import encode, transcript

        x = np.asarray(frames, dtype="float32")
        t = np.asarray(timestamps, dtype="float64")
        if (
            x.shape != (len(t), 133, 2)
            or not 4 <= len(t) <= 300
            or not np.isfinite(x).all()
            or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0)
            or np.diff(t).max() > 0.65
        ):
            raise ValueError("Capture a short uninterrupted spelling at a steady frame rate.")
        # Match the 4-frame training stride on 30 Hz video without padding repeated frames.
        times = np.arange(t[0], t[-1] + 1e-7, 4 / 30)
        ids = np.unique(np.abs(t[:, None] - times).argmin(0))
        hands = x[ids, 33:75].reshape(-1, 2, 21, 2)
        text, spans = "", []
        if len(ids) >= 3 and (np.any(hands != 0, axis=(1, 2, 3))).mean() >= 0.65:
            z, _ = self.model(encode(hands)[None], torch.tensor([len(ids)]))
            text, spans = transcript(z[0], self.vocab, self.penalty)
        return dict(
            glosses=text,
            spans=spans,
            translation="",
            experimental=True,
            state="REVIEW" if text.strip() else "UNCERTAIN",
            speech_action="none",
        )
