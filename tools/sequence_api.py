"""Audit the running loopback API against genuine held-out landmarks, one request per clip."""

from pathlib import Path
import json, time
import numpy as np
import requests


def main():
    url = "http://127.0.0.1:8000/"
    client = requests.Session()

    def call(route, payload):
        start = time.perf_counter()
        response = client.post(url + route, json=payload, timeout=20)
        response.raise_for_status()
        result = response.json()
        assert "error" not in result and result["speech_action"] == "none"
        return result, 1000 * (time.perf_counter() - start)

    report = {}
    for mode in ["sequence", "spell"]:
        timings = []
        chars = edits = exact = 0
        mismatches = []

        def distance(a, b):
            row = list(range(len(b) + 1))
            for i, x in enumerate(a):
                nxt = [i + 1]
                for j, y in enumerate(b):
                    nxt.append(min(nxt[j] + 1, row[j + 1] + 1, row[j] + int(x != y)))
                row = nxt
            return row[-1]

        errors, outputs, empty = 0, 0, 0
        if mode == "sequence":
            source = Path("data/csltr")
            samples = [
                r for r in json.loads((source / "grouped.json").read_text()) if r["split"] == "test"
            ]
            trials = json.loads(Path("runs/sequence-v5/sequence.json").read_text())["trials"]
            assert len(samples) == len(trials)
        else:
            trials = json.loads(Path("runs/spelling/trials.json").read_text())
        for i, trial in enumerate(trials):
            if mode == "sequence":
                item = samples[i]
                x = np.load(source / item["file"])
                payload = dict(frames=x.tolist(), aspect=item["shape"][0] / item["shape"][1])
                prediction = " ".join(trial["hypothesis"])
            else:
                with np.load(Path("data/isl-fs/hands") / (trial["uid"] + ".npz")) as a:
                    hands = a["x"]
                x = np.zeros((len(hands), 133, 2), np.float32)
                x[:, 33:75] = hands.reshape(len(x), 42, 2)
                payload = dict(frames=x.tolist(), timestamps=(np.arange(len(x)) * 4 / 30).tolist())
                prediction = trial["hypothesis"]
            result, ms = call(mode, payload)
            timings.append(ms)
            assert not result["translation"]
            if result["glosses"] != prediction:
                mismatches.append(i)
            reference = trial["reference"]
            observed = result["glosses"].split() if mode == "sequence" else result["glosses"]
            chars += len(reference)
            edits += distance(reference, observed)
            exact += int(reference == observed)
            errors += int(result["glosses"] != prediction)
            outputs += int(bool(result["glosses"]))
            empty += int(not result["glosses"])
        report[mode] = dict(
            count=len(trials),
            disagree=errors,
            mismatch_rows=mismatches,
            error_rate=edits / chars,
            exact=exact,
            nonempty=outputs,
            rejected=empty,
            median_ms=float(np.median(timings)),
            p95_ms=float(np.percentile(timings, 95)),
        )
        print(mode, report[mode], flush=True)
    question, _ = call("sequence/review", dict(glosses="WHO YOU"))
    ambiguous, _ = call("sequence/review", dict(glosses="WHAT YOU DO"))
    assert question["translation"] == "Who are you?" and not ambiguous["translation"]
    Path("reports/sequence_api.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
