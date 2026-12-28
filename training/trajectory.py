"""A CTC ablation with separate anatomical hand shape and upper-body trajectory streams."""

import hashlib, json, time
from pathlib import Path
import torch
from torch import nn
import numpy as np
from training.continuous import load, decode, distance


def inputs(raw, aspect):
    # Use horizontal and vertical body references to handle landscape and portrait video.
    x = np.asarray(raw, dtype=np.float32).copy()
    root = x[:, 11:13].mean(1)
    width = max(0.05, float(np.median(np.abs(x[:, 11, 0] - x[:, 12, 0]))))
    height = max(0.06, float(np.median(root[:, 1] - x[:, 0, 1])))
    arm = (x[:, [0, 13, 14, 15, 16, 19, 20]] - root[:, None, :]) / np.array([width, height * 2])
    arm = arm.clip(-1.5, 1.5)
    hands = []
    for first, wrist in [(33, 15), (54, 16)]:
        hand = x[:, first : first + 21]
        visible = hand.any((1, 2))
        shape = (hand - hand[:, :1]) * np.array([aspect, 1])
        scale = np.linalg.norm(shape[:, [5, 9, 13, 17]], axis=-1).mean(1)
        valid = visible & (scale > 0.006)
        shape = (shape[:, 1:] / np.maximum(0.006, scale)[:, None, None]).clip(-3, 3)
        shape[~valid] = 0
        hands.append(shape.reshape(len(x), -1))
    coords = arm.reshape(len(x), -1)
    motion = np.diff(coords, axis=0, prepend=coords[:1])
    return torch.tensor(np.column_stack((coords, motion, *hands)), dtype=torch.float32)[None]


class TrajectoryCTC(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.traj = nn.Sequential(nn.Linear(28, 96), nn.LayerNorm(96), nn.SiLU())
        self.hand = nn.Sequential(nn.Linear(40, 48), nn.LayerNorm(48), nn.SiLU())
        self.local = nn.Sequential(
            nn.Conv1d(192, 192, 3, padding=1), nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.15)
        )
        self.recurrent = nn.GRU(192, 96, bidirectional=True, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Dropout(0.25), nn.Linear(192, n))

    def forward(self, x, continuous=True):
        arms, left, right = x.split([28, 40, 40], dim=-1)
        z = torch.cat((self.traj(arms), self.hand(left), self.hand(right)), dim=-1)
        z = z + self.local(z.transpose(1, 2)).transpose(1, 2)
        h, _ = self.recurrent(z)
        return self.head(h)


def fit(path=Path("data/csltr/grouped.json"), out=Path("runs/ctc-trajectory"), epochs=100):
    torch.manual_seed(31)
    start = time.perf_counter()
    # Reuse the manifest checks and the exact output indices of the comparison.
    splits, vocab = load(path)
    rows = json.loads(path.read_text())
    index = {s: [r for r in rows if r["split"] == s] for s in splits}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values = {
        s: torch.cat(
            [inputs(np.load(path.parent / r["file"]), r["shape"][0] / r["shape"][1]) for r in data]
        ).to(device)
        for s, data in index.items()
    }
    net = TrajectoryCTC(len(vocab) + 1).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    ctc = nn.CTCLoss()
    out.mkdir(exist_ok=True)
    train = splits["train"]
    lengths = torch.tensor([len(y) for _, y, _ in train])
    alignment = torch.stack([y[torch.arange(20) * len(y) // 20] for _, y, _ in train]).to(device)

    def weights():
        return dict(
            weights=net.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=schedule.state_dict(),
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
        )

    @torch.no_grad()
    def score(s, penalties):
        net.eval()
        raw = torch.cat([net(batch).cpu() for batch in values[s].split(32)])
        scores = []
        for penalty in penalties:
            logits = raw.clone()
            logits[:, :, 0] -= penalty
            mistakes = total = 0
            trials = []
            for (_, _, reference), prediction in zip(splits[s], logits.argmax(-1).tolist()):
                spans = decode(prediction, vocab)
                hypothesis = [v["gloss"] for v in spans]
                mistakes += distance(reference, hypothesis)
                total += len(reference)
                trials.append(dict(reference=reference, hypothesis=hypothesis, spans=spans))
            scores.append((mistakes / total, penalty, trials))
        return min(scores, key=lambda x: x[:2])

    first, best, elapsed = 0, float("inf"), 0
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    if (out / "resume.pt").exists():
        data = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        if data["manifest"] != version or data["epochs"] != epochs:
            raise ValueError("Changed corpus or schedule")
        net.load_state_dict(data["weights"])
        opt.load_state_dict(data["optimizer"])
        schedule.load_state_dict(data["scheduler"])
        torch.set_rng_state(data["rng"])
        if device == "cuda" and data["cuda"] is not None:
            torch.cuda.set_rng_state(data["cuda"])
        first, best, elapsed = data["epoch"], data["best"], data["seconds"]
    for epoch in range(first, epochs):
        net.train()
        for ids in torch.randperm(len(train)).split(24):
            x = values["train"][ids]
            n = len(x)
            x[:, :, :28] *= 1 + torch.randn(n, 1, 1, device=device) * 0.08
            x[:, :, :28] += torch.randn_like(x[:, :, :28]) * 0.018
            x[:, :, 28:] *= torch.rand(n, 1, 1, device=device) > 0.25
            x[:, :, 28:] *= torch.rand(n, 20, 1, device=device) > 0.1
            z = net(x)
            y = torch.cat([train[i][1] for i in ids]).to(device)
            loss = ctc(z.log_softmax(-1).transpose(0, 1), y, [20] * n, lengths[ids].tolist())
            loss += 0.5 * nn.functional.cross_entropy(
                z.transpose(1, 2), alignment[ids], label_smoothing=0.05
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        schedule.step()
        if (epoch + 1) % 2 == 0:
            wer, p, _ = score("val", [-1.0, 0.0, 1.0, 2.0, 3.0])
            if wer < best:
                best = wer
                torch.save(
                    dict(
                        architecture="trajectory",
                        weights=net.state_dict(),
                        vocabulary=vocab,
                        version=version,
                        penalty=p,
                        epoch=epoch,
                    ),
                    out / "tmp.pt",
                )
                (out / "tmp.pt").replace(out / "ctc.pt")
        if (epoch + 1) % 10 == 0:
            print(epoch, best, flush=True)
            torch.save(
                dict(
                    **weights(),
                    epoch=epoch + 1,
                    best=best,
                    manifest=version,
                    epochs=epochs,
                    seconds=elapsed + time.perf_counter() - start,
                ),
                out / "tmp.pt",
            )
            (out / "tmp.pt").replace(out / "resume.pt")
    ck = torch.load(out / "ctc.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ck["weights"])
    test, _, trials = score("test", [ck["penalty"]])
    report = dict(
        val_wer=best,
        test_wer=test,
        epoch=ck["epoch"],
        penalty=ck["penalty"],
        manifest=version,
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        split_counts={k: len(v) for k, v in splits.items()},
        seconds=elapsed + time.perf_counter() - start,
        trials=trials,
        seed=31,
        epochs=epochs,
        batch=24,
    )
    (out / "sequence.json").write_text(json.dumps(report, indent=1))
    print(
        "WER", best, test, "exact", sum(t["reference"] == t["hypothesis"] for t in trials), flush=True
    )


if __name__ == "__main__":
    fit()
