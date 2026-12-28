import json
import numpy as np
import pytest
from backend.app import Stream, KeypointData, app
from backend.review import draft
from training.continuous import decode, distance, load
from training.prepare import group
from fastapi.testclient import TestClient


def test_sequence_order_and_blank():
    spans = decode([0, 1, 1, 0, 1, 2, 0], ["go", "home"])
    assert [s["gloss"] for s in spans] == ["go", "go", "home"]
    assert spans[0] == dict(gloss="go", start=1, end=3)
    assert distance(["go", "go", "home"], ["go", "home"]) == 1


def test_review():
    assert draft(["me", "water", "drink"]) == "I drink water."
    assert draft(["today", "he", "tea", "drink", "not"]) == "He does not drink tea today."
    assert draft(["you", "where"]) == "Where are you?"
    assert draft(["please", "help", "me"]) == "Please help me."
    assert draft(["you", "go", "go"]) == "You go again."
    assert draft(["unknown_sign", "drink"]) == ""
    assert draft(["tiger", "umbrella"]) == ""


def test_no_cross_stream_and_duplicate():
    a, b = Stream(), Stream()
    assert a.model.ort_session is b.model.ort_session
    a.model.raw_frame_buffer.append(np.zeros((133, 2)))
    assert not b.model.raw_frame_buffer
    frame = KeypointData(keypoints=[[0, 0]] * 133, confidences=[0] * 133, seq_id=2, timestamp=1.0)
    assert b.process(frame)["speech_action"] == "none"
    frame.timestamp = 9.0
    assert b.process(frame)["label"] == "STALE_SEQUENCE"
    assert b.model.last_frame_timestamp == 1.0


def test_unsupported_input():
    with TestClient(app).websocket_connect("/ws/predict") as ws:
        ws.send_json({"keypoints": [[1]] * 133, "confidences": [0] * 133})
        assert ws.receive_json()["state"] == "ERROR"
        ws.send_json({"keypoints": [[1, 2]] * 133, "confidences": [0] * 133, "seq_id": 1})
        assert ws.receive_json()["speech_action"] == "none"


def test_group_and_unverified_rejection(tmp_path):
    assert group("abcd123456_WIN_1_left_tilt") == group("WIN_1")
    f = tmp_path / "rows.json"
    f.write_text(json.dumps([dict(glosses=["go"], split="train", language="ins", verified=False)]))
    with pytest.raises(ValueError, match="reviewed"):
        load(f)


def test_independent_trials_reject_duplicates_and_missing_consent(tmp_path):
    from tools.validate_recordings import validate, FIELDS

    row = dict.fromkeys(FIELDS, "test")
    row.update(file="clip", consent=False)
    with pytest.raises(ValueError, match="consent"):
        validate([row], tmp_path)
    (tmp_path / "clip").write_bytes(b"file identity test")
    row["consent"] = True
    with pytest.raises(ValueError, match="Repeated"):
        validate([row, dict(row, recording="other")], tmp_path)
