"""Select a continuous decoder using validation WER on the same grouped corpus."""

import json, shutil, hashlib, os
from pathlib import Path
import torch
from training.continuous import train
from training.translation import rouge
from training.utterances import prepare
from backend.review import translate_reviewed


def study():
    prepare()
    p = Path("data/csltr/grouped.json")
    test = [r for r in json.loads(p.read_text()) if r["split"] == "test"]
    experiments = {}
    for name, weight in [("ctc-base", 0.0), ("ctc-aligned", 0.35), ("ctc-geometry", 0.5)]:
        out = Path("runs", name)
        if not (out / "sequence.json").exists():
            train(p, out, 100, weight, geometry=name == "ctc-geometry")
        stats = json.loads((out / "sequence.json").read_text())
        if stats["manifest"] != hashlib.sha256(p.read_bytes()).hexdigest():
            raise ValueError("Cannot compare different corpus versions")
        experiments[name] = {
            k: v for k, v in stats.items() if k not in ["trials", "vocabulary", "training_gloss_counts"]
        }
    name = min(experiments, key=lambda n: experiments[n]["val_wer"])
    source = Path("runs", name)
    ck = torch.load(source / "ctc.pt", map_location="cpu", weights_only=True)
    stats = json.loads((source / "sequence.json").read_text())
    hypotheses = stats["trials"]
    assert len(hypotheses) == len(test)
    trials = []
    for trial, row in zip(hypotheses, test):
        assert trial["reference"] == row["glosses"]
        predicted = " ".join(trial["hypothesis"])
        actual = " ".join(row["glosses"])
        sentence = translate_reviewed(predicted, ck["lexicon"])
        oracle = translate_reviewed(actual, ck["lexicon"])
        trials.append(
            dict(
                sha=row["sha256"],
                correct=actual == predicted,
                returned=bool(sentence),
                rouge_l=rouge(row["english"], sentence),
                reference_gloss_rouge_l=rouge(row["english"], oracle),
                oracle_returned=bool(oracle),
            )
        )
    report = dict(
        selected=name,
        experiments=experiments,
        gloss_count=len(ck["vocabulary"]),
        exact=sum(t["correct"] for t in trials),
        trials=len(trials),
        retrieval_coverage=sum(t["returned"] for t in trials) / len(trials),
        reference_coverage=sum(t["oracle_returned"] for t in trials) / len(trials),
        returned_with_wrong_gloss=sum(t["returned"] and not t["correct"] for t in trials),
        reference_gloss_rouge_l=sum(t["reference_gloss_rouge_l"] for t in trials) / len(trials),
        decoded_gloss_rouge_l=sum(t["rouge_l"] for t in trials) / len(trials),
        sha256=hashlib.sha256((source / "ctc.pt").read_bytes()).hexdigest(),
    )
    dest = Path("runs/sequence-v4")
    dest.mkdir(exist_ok=True)
    if (dest / "ctc.pt").exists() and hashlib.sha256(
        (dest / "ctc.pt").read_bytes()
    ).hexdigest() != report["sha256"]:
        raise ValueError("Archive the previous selected experiment first")
    for f in ["ctc.pt", "sequence.json"]:
        shutil.copyfile(source / f, dest / "staging.tmp")
        os.replace(dest / "staging.tmp", dest / f)
    (dest / "translation.json").write_text(json.dumps(trials, indent=1))
    Path("reports/sequence_comparison.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    study()
