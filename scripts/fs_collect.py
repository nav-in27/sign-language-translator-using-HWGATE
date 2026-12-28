"""Pinned research-only ISL-FS release and CC0 RealSign archive. Resumes per file."""

import hashlib, json, time, requests, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("data/isl-fs")
REPO = "kirandevraj/ISL-Fingerspelling"
REV = "f62471b421bd2244664c6814ad4a80a6e314d537"
local = threading.local()


def get(row):
    path = ROOT / row["path"]
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("unsafe destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    url = row.get("url", f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{row['path']}")
    if not hasattr(local, "client"):
        local.client = requests.Session()
    for i in range(4):
        try:
            if not path.exists() or path.stat().st_size != row["size"]:
                with local.client.get(url, stream=True, timeout=60) as r:
                    if r.status_code == 429:
                        time.sleep(min(120, int(r.headers.get("Retry-After", "30"))))
                        continue
                    r.raise_for_status()
                    tmp = path.with_suffix(".part")
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(262144):
                            f.write(chunk)
                    if tmp.stat().st_size != row["size"]:
                        raise ValueError("size")
                    path = tmp
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            if "lfs" in row and sha != row["lfs"]["oid"]:
                raise ValueError("checksum")
            if (
                "lfs" not in row
                and hashlib.sha1(
                    f"blob {row['size']}\\0".replace("\\0", chr(0)).encode() + path.read_bytes()
                ).hexdigest()
                != row["oid"]
            ):
                raise ValueError("git object mismatch")
            if path.suffix == ".part":
                path.replace(ROOT / row["path"])
            return {"path": row["path"], "sha256": sha, "size": row["size"]}
        except Exception as e:
            path = ROOT / row["path"]
            error = type(e).__name__ + str(e)[:45]
            time.sleep(2**i)
    return dict(path=row["path"], error=locals().get("error", "rate limit"))


def collect():
    ROOT.mkdir(exist_ok=True, parents=True)
    results = []
    for folder in ["", "/videos"]:
        url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}" + folder
        while url:
            r = requests.get(url, timeout=45)
            r.raise_for_status()
            results.extend(x for x in r.json() if x["type"] == "file" and not x["path"].startswith("."))
            url = r.links.get("next", {}).get("url")
    (ROOT / "files.json").write_text(json.dumps(results))
    results.append(
        dict(
            path="RealSign.zip",
            url="https://media.githubusercontent.com/media/RealSign62/RealSign-Indian-Sign-Language-Dataset/main/Dataset.zip",
            size=656689688,
            lfs=dict(oid="008cae248e346b8c31fbbea057fcc3f69c6909d29a88e6bb1fb0369f528de2b5"),
        )
    )
    with ThreadPoolExecutor(max_workers=5) as pool, (ROOT / "checks.jsonl").open("w") as f:
        for i, r in enumerate(pool.map(get, results)):
            print(json.dumps(r), file=f, flush=True)
            if i % 50 == 0 or "error" in r:
                print(i, r, flush=True)


if __name__ == "__main__":
    collect()
