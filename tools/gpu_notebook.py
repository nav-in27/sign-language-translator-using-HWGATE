"""Create a portable, code-only notebook. No credentials, videos or local checkpoints."""

import base64, hashlib, io, json, zipfile
from pathlib import Path

SOURCES = ["scripts/openhands.py"] + [
    "training/" + n + ".py"
    for n in (
        "archive",
        "include",
        "feature_extractor",
        "metrics",
        "temporal",
        "motion",
        "spatial",
        "experiment",
        "nominate",
        "models/__init__",
        "models/ac_hwgate",
    )
]
DEST = Path("notebooks/INCLUDE_GPU.ipynb")


def build():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for rel in SOURCES:
            path = Path(rel)
            if path.resolve() != Path.cwd() / path:
                raise ValueError("Unexpected path")
            z.writestr(zipfile.ZipInfo(rel), path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    payload = base64.b64encode(buf.getvalue()).decode("ascii")
    cells = []

    def cell(src, kind="code"):
        item = dict(
            id="isl-" + str(len(cells)),
            cell_type=kind,
            metadata={},
            source=src.strip().splitlines(True),
        )
        if kind == "code":
            item.update(outputs=[], execution_count=None)
        cells.append(item)

    cell(
        """# ISL isolated recognition on OpenHands INCLUDE
Use a **private** Kaggle or Colab notebook with an approved free GPU and Internet enabled. Keep paid compute disabled. Run cells in order. No local videos or account keys are embedded. Only source code is embedded. Public [AI4Bharat OpenHands poses](https://zenodo.org/records/6674324) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) are converted to normalized XY. Preserve attribution. The split groups related takes. Signer IDs and face features are unavailable.

For recovery, point STORE at a mounted private writable folder, or save the runs folder in private notebook output and copy it under STORE before resuming. Preserve the Python and Torch versions. Use only your own checkpoints. A temporary notebook disk can disappear after disconnection. The final archive stays in STORE for manual download.""",
        "markdown",
    )
    cell("""from pathlib import Path
import sys, os, torch, subprocess, hashlib, zipfile, io, base64, json
assert sys.version_info >= (3,11), "Select Python 3.11 or newer"
assert torch.cuda.is_available(), "Attach an approved free GPU first"
print(torch.cuda.get_device_name(), torch.__version__)
work = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/content")
STORE = work / "isl-results"  # Optional private persistent path
STORE.mkdir(parents=True,exist_ok=True)
src = work / "isl-include-source"
src.mkdir(exist_ok=True)
os.chdir(src)
os.environ["OMP_NUM_THREADS"]="2"
def run(*args):
    subprocess.run([sys.executable,*map(str,args)],check=True)
run("-m","pip","install","-q","onnx==1.17.0","onnxruntime==1.20.1","requests","scipy","scikit-learn","opencv-python-headless")""")
    cell(f"""payload=base64.b64decode("{payload}")
assert hashlib.sha256(payload).hexdigest()=="{digest}"
with zipfile.ZipFile(io.BytesIO(payload)) as code:
    assert code.namelist()=={SOURCES!r}
    for name in code.namelist():
        p=Path(name)
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(code.read(name))
        print(name)
for package in ("scripts","training"):
    Path(package,"__init__.py").touch()
Path("reports").mkdir(exist_ok=True)""")
    cell("""run("-c","from scripts.openhands import fetch; fetch('INCLUDE')")
run("-m","training.include")
runs=STORE/"runs"/"include"
runs.mkdir(parents=True,exist_ok=True)
for arch,epochs in [("tcn",40),("motion",52),("ensemble",0)]:
    run("-m","training.experiment","--model",arch,"--data","data/include-v1","--out",runs,"--epochs",epochs)""")
    cell("""run("-m","training.nominate",runs)
report=Path("reports/include_models.json")
pick=json.loads(report.read_text())["selected"]
if not pick: raise ValueError("No candidate passed validation")
folder=runs/pick
dest=STORE/"include-candidate.zip"
with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as archive:
    archive.write(report,report.name)
    for name in ["model.onnx","registry.json","best.pt","prototypes.npy","test.json","val.json"]:
        archive.write(folder/name,"candidate/"+name)
    archive.writestr("SOURCE.txt","Adapted AI4Bharat OpenHands INCLUDE poses, https://zenodo.org/records/6674324 CC BY 4.0 https://creativecommons.org/licenses/by/4.0/")
print(pick,dest,hashlib.sha256(dest.read_bytes()).hexdigest())
print("Download the candidate, retain private checkpoints and replay before deployment.")""")
    for c in cells:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<notebook>", "exec")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(
        json.dumps(
            dict(
                cells=cells,
                nbformat=4,
                nbformat_minor=5,
                metadata=dict(
                    kernelspec=dict(display_name="Python 3", language="python", name="python3")
                ),
            ),
            indent=1,
        ),
        encoding="utf8",
    )
    print(DEST, digest)


if __name__ == "__main__":
    build()
