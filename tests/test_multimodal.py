from pathlib import Path
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.app import app, profiles, Stream, KeypointData
from backend.review import translate_reviewed
from training.include import assign
from training.artifacts import sync
from training.utterances import capture_group
from training.translation import rouge
from training.spelling import encode


def test_model_catalog_is_bound_to_actual_output():
    status = TestClient(app).get("/model/status").json()
    for k, model in profiles.items():
        table = status["catalog"][k]
        assert [r["gloss"] for r in table] == [model.reverse_map[i] for i in range(model.num_classes)]
        assert (
            status["profiles"][k]["count"] == len(table) == model.ort_session.get_outputs()[0].shape[-1]
        )
        assert len({r["index"] for r in table}) == len(table)
        if model.bundle:
            assert all(r["train_count"] > 0 for r in table)


def test_duplicate_takes_and_capture_groups():
    rows = [dict(label="group", take=i) for i in [1, 2, 4, 19, 20, 71, 72]]
    assign(rows)
    assert rows[0]["recording"] == rows[2]["recording"]
    assert len({r["split"] for r in rows}) == 3
    assert capture_group([240, 320], np.full((16, 16), 90))[0] is None
    assert capture_group([240, 320], np.full((16, 16), 130))[0] == "test"


def test_ambiguous_sentence_abstention_and_source_questions():
    lex = {
        "WHAT YOU DO": "what are you doing",
        "WHEN TRAIN LEAVE": "when will the train leave",
        "I HUNGRY": "i am hungry",
    }
    assert not translate_reviewed("what you do", lex)
    assert not translate_reviewed("I", lex)
    assert translate_reviewed(" WHEN train  leave", lex) == "When will the train leave?"
    assert translate_reviewed("I HUNGRY", lex) == "I am hungry."
    assert rouge("I am hungry", "I am crying") == pytest.approx(2 / 3)
    assert rouge("I am hungry", "") == 0


def test_corrupt_artifact_never_published(tmp_path):
    source = tmp_path / "candidate"
    source.mkdir()
    (source / "best.pt").write_bytes(b"file hash test")
    (source / "trials.json").write_text("private")
    sync(source, tmp_path / "remote")
    assert not (tmp_path / "remote/trials.json").exists()
    (tmp_path / "remote/best.pt").write_bytes(b"incomplete")
    with pytest.raises(ValueError):
        sync(tmp_path / "remote", tmp_path / "restored", True)
    assert not (tmp_path / "restored").exists()


def test_spell_order_and_no_hand_rejection():
    x = np.zeros((6, 2, 21, 2), "f")
    assert not encode(x).any()
    x[:, 0, 5, :] = 0.05
    assert not np.array_equal(encode(x), encode(x[:, ::-1]))
    client = TestClient(app)
    if not client.get("/model/status").json()["spelling_available"]:
        pytest.skip("No spelling checkpoint")
    q = dict(frames=np.zeros((6, 133, 2)).tolist(), timestamps=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    d = client.post("/spell", json=q).json()
    assert d["state"] == "UNCERTAIN" and not d["glosses"] and d["speech_action"] == "none"
    q["timestamps"].reverse()
    assert "error" in client.post("/spell", json=q).json()


def test_event_switch_session_and_malformed_input():
    s = Stream()
    frame = KeypointData(keypoints=[[0.0, 0.0]] * 133, confidences=[0.0] * 133, timestamp=1.0, seq_id=1)
    d = s.process(frame)
    assert not d["confirmed_sign"] and d["speech_action"] == "none"
    frame.keypoints[-1].append(0)
    assert s.process(frame)["state"] == "ERROR"
    frame.keypoints[-1].pop()
    frame.profile = "missing"
    assert s.process(frame)["state"] == "ERROR"
    for k in profiles:
        frame.profile = k
        frame.session_id = k
        d = s.process(frame)
        assert d["model_version"] == profiles[k].loaded_artifact_sha256
        assert not d["raw_glosses"]


def test_event_real_clip_no_duplicate_commit():
    trials = Path("reports/event_events.json")
    if not trials.exists():
        pytest.skip("Locally staged genuine video required")
    results = json.loads(trials.read_text())
    clip = next(t for t in results if t["reference"] == "hello")
    path = Path("data/replay-v3") / (clip["sha"] + ".npz")
    if not path.exists():
        pytest.skip("Missing local video landmarks")
    events = []
    stream = Stream()
    with np.load(path) as z:
        for i, (frame, conf) in enumerate(zip(z["x"], z["c"])):
            d = stream.process(
                KeypointData(
                    keypoints=frame.tolist(),
                    confidences=conf.tolist(),
                    timestamp=(i + 1) / float(z["fps"]),
                    seq_id=i + 1,
                    mode="isolated",
                )
            )
            if d["confirmed_sign"]:
                events.append(d["confirmed_sign"])
            assert d["speech_action"] == "none"
    assert events == ["HELLO"]


def test_no_automatic_cross_source_merges():
    from training.vocabulary import build

    artifacts = {
        k: dict(hashes={"model.onnx": k}, vocabulary=[dict(gloss="friend")]) for k in ["one", "two"]
    }
    result = build(artifacts, {})
    assert {r["canonical_id"] for r in result["entries"]} == {"one/friend", "two/friend"}
    with pytest.raises(ValueError):
        build(artifacts, {"one/friend": dict(canonical_id="same")})
    decisions = {
        k + "/friend": dict(canonical_id="same", reviewer="unit-test", source_sha=k, evidence="test")
        for k in artifacts
    }
    assert build(artifacts, decisions)["reviewed_meanings"] == 1


def test_no_confirmation_from_empty_or_stale_clip():
    client = TestClient(app)
    frames = np.zeros((16, 133, 2)).tolist()
    d = client.post("/isolated", json={"frames": frames}).json()
    assert d["state"] == "UNCERTAIN" and not d["translation"]
    d = client.post("/isolated", json={"frames": frames, "timestamps": [1.0] * 16}).json()
    assert not d["glosses"] and d["speech_action"] == "none"
    assert "error" in client.post("/isolated", json={"frames": frames, "profile": "unavailable"}).json()


def test_alignment_temporal_order_and_hand_dropout():
    from training.aligned_ctc import align
    from training.trajectory import inputs

    raw = np.zeros((20, 133, 2), dtype=np.float32)
    raw[:, 11] = [0.6, 0.5]
    raw[:, 12] = [0.4, 0.5]
    raw[:, 0] = [0.5, 0.3]
    raw[:, 15, 0] = np.linspace(0.2, 0.8, 20)
    descriptor = inputs(raw, 16 / 9)
    assert not descriptor[:, :, 28:].any()
    ids, cost, warp = align(descriptor, descriptor, 0.45)
    assert ids.tolist() == [0]
    assert np.isfinite(cost).all()
    np.testing.assert_allclose(warp[0], np.eye(20))


def test_research_ctc_never_auto_translates():
    client = TestClient(app)
    status = client.get("/model/status").json()
    path = Path("data/csltr/grouped.json")
    if not status.get("sequence_validation") or not path.is_file():
        pytest.skip("Full sequence lab required")
    example = next(t for t in json.loads(path.read_text()) if t["split"] == "test")
    x = np.load(path.parent / example["file"])
    out = client.post(
        "/sequence", json={"frames": x.tolist(), "aspect": example["shape"][0] / example["shape"][1]}
    ).json()
    assert out["state"] == "UNCERTAIN" and out["review_required"]
    assert out["model_version"] == status["sequence_version"]
    assert out["speech_action"] == "none" and not out["translation"]
    assert all(span["start_frame"] <= span["last_frame"] for span in out["spans"])
    bad = client.post("/sequence", json={"frames": x.tolist(), "timestamps": [1.0] * len(x)}).json()
    assert "error" in bad
