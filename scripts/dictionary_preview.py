"""Bounded download. Attribution and terms in configs/datasets.json."""

import io, json, tarfile, hashlib
from pathlib import Path
import requests

REV = "aa6f00a8352bbc56230242a920012a219a840d76"
URL = f"https://huggingface.co/datasets/bridgeconn/sign-dictionary-isl/resolve/{REV}/shard_00001-train.tar"


def preview(limit=32 * 1024**2, shard=1):
    url = URL.replace("00001", f"{shard:05d}")
    out = Path("data/bridgeconn") / REV
    if shard != 1:
        out = out / f"shard{shard}"
    out.mkdir(exist_ok=True, parents=True)
    with requests.get(url, headers={"Range": f"bytes=0-{limit - 1}"}, stream=True, timeout=60) as r:
        r.raise_for_status()
        blob = r.raw.read(limit)
    rows = {}
    with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
        while archive.offset + 2048 < len(blob):
            m = archive.next()
            if not m or m.offset_data + m.size > len(blob):
                break
            if not m.isfile() or Path(m.name).name != m.name:
                continue
            key, kind = m.name.split(".", 1)
            content = archive.extractfile(m).read()
            (out / m.name).write_bytes(content)
            rows.setdefault(key, {})[kind] = hashlib.sha256(content).hexdigest()
    (out / "index.json").write_text(json.dumps(dict(source=url, samples=rows), indent=2))
    print(len(rows), next(iter(rows.values())), next(out.glob("*.json")).read_text()[:400])


if __name__ == "__main__":
    preview()
