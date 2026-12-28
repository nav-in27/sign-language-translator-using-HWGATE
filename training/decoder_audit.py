"""Audit prediction collapse and accepted retrieval risk on the validation partition."""

from collections import Counter
from pathlib import Path
import hashlib, json, time
import numpy as np
import torch
from training.continuous import decode, distance, features, Fusion
from training.trajectory import inputs, TrajectoryCTC
from training.aligned_ctc import predict
from backend.review import translate_reviewed


def make_network(ck):
    cls = TrajectoryCTC if ck.get("architecture", "").startswith("trajectory") else Fusion
    model = cls(len(ck["vocabulary"]) + 1)
    model.load_state_dict(ck["weights"])
    return model.eval()


def forward(raw, aspect, net, ck):
    architecture = ck.get("architecture")
    if architecture in ("trajectory", "trajectory-aligned"):
        x = inputs(raw, aspect)
        if architecture == "trajectory-aligned":
            return predict(x, net, ck)
    else:
        x = features(raw, aspect if ck.get("geometry") else None)
    return net(x, continuous=True)[0]


def summarize(trials):
    hypotheses = Counter(" ".join(t["hypothesis"]) for t in trials)
    exact = sum(t["reference"] == t["hypothesis"] for t in trials)
    return dict(
        n=len(trials),
        exact=exact,
        unique=len(hypotheses),
        modal_count=max(hypotheses.values()),
        wer=sum(distance(t["reference"], t["hypothesis"]) for t in trials)
        / sum(len(t["reference"]) for t in trials),
    )


@torch.inference_mode()
def audit():
    torch.set_num_threads(2)
    path = Path("data/csltr/grouped.json")
    rows = json.loads(path.read_text())
    manifest = hashlib.sha256(path.read_bytes()).hexdigest()
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    candidates = {}
    for name in ["ctc-base", "ctc-aligned", "ctc-geometry", "ctc-trajectory", "ctc-retrieval"]:
        source = Path("runs", name)
        ck = torch.load(source / "ctc.pt", map_location="cpu", weights_only=True)
        stats = json.loads((source / "sequence.json").read_text())
        if stats["manifest"] != manifest:
            raise ValueError("Manifest changed")
        net = make_network(ck)
        results = []
        start = time.perf_counter()
        for row in val:
            x = np.load(path.parent / row["file"])
            z = forward(x, row["shape"][0] / row["shape"][1], net, ck)
            z[:, 0] -= ck["penalty"]
            hyp = [t["gloss"] for t in decode(z.argmax(1).tolist(), ck["vocabulary"])]
            results.append(dict(reference=row["glosses"], hypothesis=hyp))
        (source / "validation_trials.json").write_text(json.dumps(results, indent=1))
        metrics = summarize(results)
        metrics["ms_per_trial_with_io"] = (time.perf_counter() - start) * 1000 / len(results)
        anti_collapse = (
            metrics["modal_count"] < len(results) / 2
            and metrics["unique"] >= len(results) / 10
            and metrics["exact"] > 0
        )
        candidates[name] = dict(
            validation=metrics, noncollapsed=anti_collapse, seconds=stats["seconds"]
        )
        print(name, metrics, flush=True)
    valid = [name for name, r in candidates.items() if r["noncollapsed"]]
    winner = min(valid, key=lambda name: candidates[name]["validation"]["wer"]) if valid else None
    base = torch.load("runs/ctc-base/ctc.pt", map_location="cpu", weights_only=True)
    for name, item in candidates.items():
        trials = json.loads(Path("runs", name, "sequence.json").read_text())["trials"]
        item["test"] = summarize(trials)
        item["test"]["retrieved"] = sum(
            bool(translate_reviewed(" ".join(t["hypothesis"]), base["lexicon"])) for t in trials
        )
        item["test"]["incorrect_retrieval"] = sum(
            bool(translate_reviewed(" ".join(t["hypothesis"]), base["lexicon"]))
            and t["hypothesis"] != t["reference"]
            for t in trials
        )
    report = dict(
        manifest=manifest, candidates=candidates, lab_selection=winner, production_selection=None
    )
    if winner:
        source = Path("runs", winner)
        ck = torch.load(source / "ctc.pt", map_location="cpu", weights_only=True)
        assert ck["vocabulary"] == base["vocabulary"]
        selected = Path("runs/sequence-v5")
        selected.mkdir(exist_ok=True)
        ck.update(
            lexicon=base["lexicon"],
            counts=base["counts"],
            source=winner,
            validation=candidates[winner]["validation"],
            research_only=True,
        )
        if (selected / "ctc.pt").exists():
            previous = torch.load(selected / "ctc.pt", map_location="cpu", weights_only=True)
            if previous["source"] != winner or previous["version"] != ck["version"]:
                raise ValueError("Archive prior nomination before replacement")
        else:
            torch.save(ck, selected / "tmp.pt")
            (selected / "tmp.pt").replace(selected / "ctc.pt")
        (selected / "sequence.json").write_bytes((source / "sequence.json").read_bytes())
        report["sha256"] = hashlib.sha256((selected / "ctc.pt").read_bytes()).hexdigest()
    Path("reports/decoder_audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit()
