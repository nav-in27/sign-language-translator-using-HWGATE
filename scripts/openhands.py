"""Fetch only the Indian subsets of OpenHands, pinned by the Zenodo file checksums."""

import hashlib, zipfile, time
from pathlib import Path
import requests

ROOT = Path("data/openhands")
SOURCES = {
    "Indian": (6813108, 28176188, "35d192fe4f05bc894eba004ed7daf052"),
    "INCLUDE": (6674324, 662887244, "f99f6f3ea50d5d94e0ffae44130a6672"),
}


def verify(p, size, md5):
    if not p.exists() or p.stat().st_size != size:
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest() == md5


def chunks(name):
    from concurrent.futures import ThreadPoolExecutor

    n, size, md5 = SOURCES[name]
    url = f"https://zenodo.org/api/records/{n}/files/{name}.zip/content"
    path = ROOT / "parts"
    path.mkdir(exist_ok=True, parents=True)
    step = 8 * 1024**2

    def part(a):
        b = min(size, a + step) - 1
        p = path / str(a)
        if p.exists() and p.stat().st_size == b - a + 1:
            return p
        for attempt in range(5):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
                if (
                    r.status_code == 206
                    and r.headers.get("Content-Range") == f"bytes {a}-{b}/{size}"
                    and len(r.content) == b - a + 1
                ):
                    p.write_bytes(r.content)
                    return p
                print("range error", a, r.status_code, r.headers.get("Content-Range"), flush=True)
                if r.status_code == 429:
                    time.sleep(int(r.headers.get("Retry-After", 60)))
            except requests.RequestException as e:
                print(type(e).__name__, flush=True)
            time.sleep(2**attempt)
        raise ValueError(str(a))

    with ThreadPoolExecutor(3) as pool, (ROOT / (name + ".joining")).open("wb") as f:
        for p in pool.map(part, range(0, size, step)):
            f.write(p.read_bytes())
    if not verify(ROOT / (name + ".joining"), size, md5):
        raise ValueError("archive mismatch")
    (ROOT / (name + ".joining")).replace(ROOT / (name + ".zip"))


def fetch(name):
    n, size, md5 = SOURCES[name]
    ROOT.mkdir(exist_ok=True, parents=True)
    dest = ROOT / (name + ".zip")
    tmp = dest.with_suffix(".part")
    if name == "INCLUDE" and not verify(dest, size, md5):
        try:
            chunks(name)
        except ValueError:
            print("Range fetch failed. Retrying as a full verified archive.", flush=True)
    for i in range(5):
        if verify(dest, size, md5):
            break
        if verify(tmp, size, md5):
            tmp.replace(dest)
            break
        url = (
            f"https://zenodo.org/records/{n}/files/{name}.zip?download=1"
            if i % 2 == 0
            else f"https://zenodo.org/api/records/{n}/files/{name}.zip/content"
        )
        offset = tmp.stat().st_size if tmp.exists() and tmp.stat().st_size < size else 0
        try:
            with requests.get(
                url, headers={"Range": f"bytes={offset}-"} if offset else {}, stream=True, timeout=75
            ) as r:
                r.raise_for_status()
                with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(512 * 1024):
                        f.write(chunk)
            if verify(tmp, size, md5):
                tmp.replace(dest)
                break
        except requests.RequestException as e:
            print(name, type(e).__name__, str(e)[:90], flush=True)
            time.sleep(2**i)
    if not verify(dest, size, md5):
        raise ValueError(name + " incomplete")
    with zipfile.ZipFile(dest) as z:
        print(name, len(z.namelist()), z.namelist()[:4], flush=True)
        if z.testzip():
            raise ValueError("zip check failed")
    return dest


if __name__ == "__main__":
    for name in SOURCES:
        try:
            fetch(name)
        except Exception as e:
            print(name, str(e), flush=True)
