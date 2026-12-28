"""Combine a direct CTC posterior with time-aligned, train-only CTC posteriors.
No target tokens, English sentences, or reference transcripts enter the alignment.
"""

import json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from training.trajectory import inputs, TrajectoryCTC
from training.continuous import decode, distance


def trajectories(x):
    # Normalize absolute and relative arm locations, suppress resting wrist variation.
    arms = x[:, :, :14].reshape(len(x), -1, 7, 2)[:, :, 1:].clone()
    arms[:, :, :, 1].clamp_(-1, 0.8)
    shift = arms - arms.mean(1, keepdim=True)
    arms = torch.cat((arms, shift * 0.75), 2).flatten(2)
    return arms


def align(query, bank, shape_weight):
    """Banded DTW with a small step cost and independent anatomical hand descriptors."""
    a, b = trajectories(query), trajectories(bank)
    diff = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square() / 12.0
    if shape_weight:
        for j in (28, 68):
            qa = query[:, :, j : j + 40]
            rb = bank[:, :, j : j + 40]
            compared = qa.any(2)[:, :, None] & rb.any(2)[:, None, :]
            cost = torch.cdist(qa, rb, compute_mode="donot_use_mm_for_euclid_dist").square() / 40.0
            diff += torch.where(compared, cost.clamp_max(1.0), 0.3) * shape_weight
    costs = diff.numpy().transpose(1, 2, 0)
    t, u, n = costs.shape
    scores = np.full((t + 1, u + 1, n), np.inf, np.float32)
    scores[0, 0] = 0
    move = np.zeros((t, u, n), np.uint8)
    for i in range(t):
        for j in range(max(0, i - 5), min(u, i + 6)):
            steps = np.stack([scores[i, j], scores[i, j + 1] + 0.025, scores[i + 1, j] + 0.025])
            move[i, j] = steps.argmin(0)
            scores[i + 1, j + 1] = costs[i, j] + steps.min(0)
    best = scores[-1, -1].argsort()[:24]
    warps = []
    for k in best:
        path = np.zeros((t, u), np.float32)
        i, j = t - 1, u - 1
        while i >= 0 and j >= 0:
            path[i, j] = 1.0
            step = move[i, j, k]
            i -= int(step != 2)
            j -= int(step != 1)
        warps.append(path / path.sum(1, keepdims=True))
    return torch.tensor(best), torch.tensor(scores[-1, -1, best] / t), torch.tensor(np.stack(warps))


def mix(indices, dists, warp, posteriors, temperature):
    weights = (-dists / temperature).softmax(0)
    aligned = warp @ posteriors[indices]
    return (aligned * weights[:, None, None]).sum(0)


def build(source):
    net = TrajectoryCTC(len(source["vocabulary"]) + 1)
    net.load_state_dict(source["weights"])
    return net.eval()


def predict(query, net, checkpoint):
    a = net(query)[0].softmax(-1)
    cfg = checkpoint["params"]
    ids, costs, warp = align(query, checkpoint["bank"], cfg["shape_weight"])
    b = mix(ids, costs, warp, checkpoint["posteriors"], cfg["temperature"])
    return torch.lerp(a, b, cfg["blend"]).clamp_min(1e-10).log()


@torch.inference_mode()
def fit():
    start = time.perf_counter()
    torch.set_num_threads(2)
    path = Path("data/csltr/grouped.json")
    rows = json.loads(path.read_text())
    manifest = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = {
        r["file"]: inputs(np.load(path.parent / r["file"]), r["shape"][0] / r["shape"][1]) for r in rows
    }
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    bank = torch.cat([raw[r["file"]] for r in train])
    state = torch.load("runs/ctc-trajectory/resume.pt", map_location="cpu", weights_only=True)
    base = torch.load("runs/ctc-base/ctc.pt", map_location="cpu", weights_only=True)
    assert manifest == state["manifest"]
    vocab = base["vocabulary"]
    assert sorted({g for r in train for g in r["glosses"]}) == vocab
    net = build(dict(weights=state["weights"], vocabulary=vocab))
    ck = dict(
        architecture="trajectory-aligned",
        weights=state["weights"],
        bank=bank,
        posteriors=net(bank).softmax(-1),
        version=manifest,
        vocabulary=vocab,
        counts=base["counts"],
        lexicon=base["lexicon"],
        epoch=state["epoch"] - 1,
    )
    labels = [r["glosses"] for r in val]
    total = sum(map(len, labels))
    a = net(torch.cat([raw[r["file"]] for r in val])).softmax(-1)
    best = float("inf")
    scores = []
    for weight in (0.0, 0.15, 0.45):
        warps = [align(raw[r["file"]], bank, weight) for r in val]
        for temp in (0.012, 0.03, 0.08):
            b = torch.stack([mix(*w, ck["posteriors"], temp) for w in warps])
            for blend in (0.0, 0.65, 0.9, 0.98):
                if blend == 0 and (weight or temp != 0.012):
                    continue
                logits = torch.lerp(a, b, blend).clamp_min(1e-10).log()
                for penalty in (-1.0, 0.0, 0.5, 1.0, 1.5):
                    z = logits.clone()
                    z[:, :, 0] -= penalty
                    hyp = [[v["gloss"] for v in decode(row, vocab)] for row in z.argmax(2).tolist()]
                    wer = sum(distance(x, y) for x, y in zip(labels, hyp)) / total
                    exact = sum(x == y for x, y in zip(labels, hyp))
                    params = dict(shape_weight=weight, temperature=temp, blend=blend)
                    scores.append(dict(**params, penalty=penalty, wer=wer, exact=exact))
                    if wer < best:
                        best = wer
                        ck.update(params=params, penalty=penalty, validation_exact=exact)
        print(weight, best, ck["params"], ck["validation_exact"], flush=True)
    out = Path("runs/ctc-retrieval")
    out.mkdir(exist_ok=True)
    torch.save(ck, out / "ctc.pt")
    (out / "validation.json").write_text(json.dumps(scores, indent=1))
    trials = []
    for row in test:
        z = predict(raw[row["file"]], net, ck)
        z[:, 0] -= ck["penalty"]
        spans = decode(z.argmax(1).tolist(), vocab)
        trials.append(
            dict(reference=row["glosses"], hypothesis=[t["gloss"] for t in spans], spans=spans)
        )
    wer = sum(distance(t["reference"], t["hypothesis"]) for t in trials) / sum(
        len(t["reference"]) for t in trials
    )
    report = dict(
        manifest=manifest,
        val_wer=best,
        test_wer=wer,
        parameters=ck["params"],
        penalty=ck["penalty"],
        validation_exact=ck["validation_exact"],
        test_exact=sum(t["reference"] == t["hypothesis"] for t in trials),
        seconds=time.perf_counter() - start,
        trials=trials,
        hardware="cpu",
        epoch=ck["epoch"],
    )
    (out / "sequence.json").write_text(json.dumps(report, indent=1))
    print(wer, report["test_exact"], flush=True)


if __name__ == "__main__":
    fit()
