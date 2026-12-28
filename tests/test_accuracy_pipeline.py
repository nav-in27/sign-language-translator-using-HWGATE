from pathlib import Path
import json, zipfile, io, base64
import torch
import pytest
from backend.app import profiles, clip_overrides, model_status
from training.gesture_study import inputs, PARTS
from training.stream_validation import select
from training.motion import Motion, augment
from tools.validate_recordings import unpack
from tools.gpu_notebook import DEST, SOURCES


def test_model_and_vocabulary_routing():
    status = model_status()
    for key, m in clip_overrides.items():
        assert m.label_map == profiles[key].label_map
        assert m.loaded_artifact_sha256 == status["clip_overrides"][key]["version"]
        assert m is not profiles[key]
        assert [r["gloss"] for r in status["clip_catalog"][key]] == [
            m.reverse_map[i] for i in range(m.num_classes)
        ]
        if key == "extended":
            release = json.loads(Path("reports/ensemble_clips.json").read_text())
            assert release["model"] == m.loaded_artifact_sha256
            assert (
                profiles[key].loaded_artifact_sha256
                == json.loads(Path("reports/include_events.json").read_text())["model"]
            )


def test_validation_policy_is_not_silent_or_lax():
    correct = [(20, 3, 0.96, "yes")]
    assert select([correct] * 99, ["yes"] * 99, 0.9)["selected"] is None
    assert select([correct] * 110, ["no"] * 110, 0.9)["selected"] is None
    q = select([correct] * 110, ["yes"] * 110, 0.9)["selected"]
    assert q["accepted"] == 110 and q["wrong"] == 0


def test_augmentation_and_modalities():
    x = torch.zeros(2, 32, 133, 6)
    x[:, :, 33:54, :2] = 0.4
    altered = augment(x)
    assert altered.shape == x.shape and not altered[:, :, 54:].any()
    assert not altered[:, 0, :, 2:].any()
    net = Motion(91).eval()
    with torch.no_grad():
        z, h = net(x, True)
        assert z.shape == (2, 91) and torch.isfinite(h).all()
    pts = torch.rand(2, 24, 133, 2)
    vis = torch.ones(2, 24, 133)
    vis[:, :, 33:54] = 0
    f = inputs(pts, vis)
    left, right, pose, face = f.split(PARTS, dim=-1)
    assert not left.any() and all(v.any() for v in (right, pose, face))
    pts[:, :, 75:] = 0
    assert not inputs(pts, vis).split(PARTS, dim=-1)[-1].any()


def test_webcam_zip_rejects_extra_files(tmp_path):
    p = tmp_path / "fixture.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("manifest.json", "[]")
        z.writestr("../video.webm", b"bad")
    with pytest.raises(ValueError):
        unpack(p, tmp_path)
    assert not (tmp_path / "manifest.json").exists()


def test_private_notebook_contains_source_only():
    cells = json.loads(DEST.read_text(encoding="utf8"))["cells"]
    for cell in cells:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "<code>", "exec")
            assert not cell["outputs"]
    payload = "".join(cells[2]["source"]).split('"')[1]
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
        assert z.namelist() == SOURCES
        for name in SOURCES:
            assert z.read(name).replace(b"\r\n", b"\n") == Path(name).read_bytes().replace(
                b"\r\n", b"\n"
            )


def test_missing_base_prototypes_are_explicit_and_corruption_is_rejected(tmp_path, monkeypatch):
    from backend import inference
    from copy import copy

    model = copy(profiles["default"])
    monkeypatch.setattr(inference, "BASE_DIR", str(tmp_path))
    model.production_checkpoint_path = str(tmp_path / "checkpoint.pth")
    assert model._load_prototypes() is None
    Path(model.production_checkpoint_path).touch()
    with pytest.raises(FileNotFoundError):
        model._load_prototypes()
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / model.profile["prototypes"]).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unexpected prototype file"):
        model._load_prototypes()
    assert model_status()["prototype_gate"] == (profiles["default"].prototypes is not None)
