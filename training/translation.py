"""Small paired gloss-to-English benchmark, separate from the review-only phrase memory."""

from pathlib import Path
from collections import defaultdict
import csv, json, random, time, hashlib, re
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def normalize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def rouge(reference, output):
    a, b = normalize(reference), normalize(output)
    d = [0] * (len(b) + 1)
    for x in a:
        prev = d[:]
        for j, y in enumerate(b, 1):
            d[j] = prev[j - 1] + 1 if x == y else max(d[j - 1], prev[j])
    return 2 * d[-1] / max(1, len(a) + len(b))


class Translation(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.embed = nn.Embedding(n, 96, padding_idx=0)
        self.encoder = nn.GRU(96, 128, batch_first=True)
        self.decoder = nn.GRU(96, 128, batch_first=True)
        self.out = nn.Linear(128, n)

    def encode(self, x):
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embed(x), x.ne(0).sum(1).cpu(), batch_first=True, enforce_sorted=False
        )
        return self.encoder(packed)[1]

    def forward(self, x, y):
        return self.out(self.decoder(self.embed(y), self.encode(x))[0])

    @torch.no_grad()
    def predict(self, x, words):
        h = self.encode(x)
        last = torch.ones(len(x), 1, dtype=torch.long, device=x.device)
        results = []
        for _ in range(18):
            z, h = self.decoder(self.embed(last), h)
            last = self.out(z).argmax(2)
            results.append(last)
        return [
            " ".join(words[t] for t in row[: row.index(2) if 2 in row else len(row)] if t > 2)
            for row in torch.cat(results, 1).tolist()
        ]


def train(root=Path("data/csltr"), out=Path("runs/translation")):
    start = time.perf_counter()
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(23)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = list(root.glob("*.csv"))
    if len({hashlib.sha256(p.read_bytes()).digest() for p in files}) != 1:
        raise ValueError("Choose one paired source revision")
    with files[0].open() as f:
        pairs = defaultdict(set)
        for english, gloss in list(csv.reader(f))[1:]:
            pairs[" ".join(normalize(gloss))].add(" ".join(normalize(english)))
    rows = sorted((g, next(iter(v))) for g, v in pairs.items() if len(v) == 1)
    random.Random(23).shuffle(rows)
    split = {"train": rows[20:], "val": rows[:10], "test": rows[10:20]}
    words = ["<pad>", "<start>", "<end>", "<unk>"] + sorted(
        {w for pair in split["train"] for s in pair for w in s.split()}
    )

    def batch(sentences):
        return pad_sequence(
            [
                torch.tensor([1] + [words.index(t) if t in words else 3 for t in s.split()] + [2])
                for s in sentences
            ],
            batch_first=True,
        ).to(device)

    batches = {s: tuple(batch(strings) for strings in zip(*v)) for s, v in split.items()}
    model = Translation(len(words)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    def evaluate(s):
        pred = model.predict(batches[s][0], words)
        trials = [
            dict(gloss=g, reference=r, prediction=h, rouge_l=rouge(r, h))
            for (g, r), h in zip(split[s], pred)
        ]
        return sum(t["rouge_l"] for t in trials) / len(trials), trials

    best = -1
    x, y = batches["train"]
    for epoch in range(120):
        opt.zero_grad()
        z = model(x, y[:, :-1])
        loss = loss_fn(z.transpose(1, 2), y[:, 1:])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if epoch % 4 == 3:
            score, _ = evaluate("val")
            if score > best:
                best = score
                torch.save(dict(model=model.state_dict(), words=words, epoch=epoch), out / "best.pt")
    state = torch.load(out / "best.pt", weights_only=True)
    model.load_state_dict(state["model"])
    metric, trials = evaluate("test")
    result = dict(
        sha256=hashlib.sha256(files[0].read_bytes()).hexdigest(),
        device=device,
        seconds=time.perf_counter() - start,
        seed=23,
        epoch=state["epoch"],
        validation_rouge_l=best,
        test_rouge_l=metric,
        exact=sum(t["reference"] == t["prediction"] for t in trials),
        counts={s: len(v) for s, v in split.items()},
        ambiguous=sum(len(v) > 1 for v in pairs.values()),
    )
    (out / "split.json").write_text(json.dumps(split, indent=1))
    (out / "trials.json").write_text(json.dumps(trials, indent=1))
    Path("reports/translation_model.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    train()
