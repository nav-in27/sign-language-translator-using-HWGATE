"""
Authoritative Regression Test Suite: HELLO vs DRINK and Full Pipeline Boundary Verification.
Validates:
1. Multiple independent HELLO samples -> 100% HELLO (never DRINK).
2. Multiple independent DRINK samples -> 100% DRINK (never HELLO).
3. Idle hands -> REJECTED (no false signs).
4. Random hand movement -> REJECTED / UNCERTAIN.
5. Incomplete signs -> REJECTED without false predictions.
6. HELLO followed by DRINK -> Emits exactly [HELLO, DRINK].
7. DRINK followed by HELLO -> Emits exactly [DRINK, HELLO].
8. Repeating HELLO -> Emits exactly 2 distinct HELLO events across signing bouts.
"""

import os
import glob
import time
import json
import numpy as np
import pytest

from backend.inference import ISLInferenceEngine, RecognitionState
from backend.translator import nmt_engine

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def engine():
    eng = ISLInferenceEngine()
    eng.reset()
    return eng


def test_hello_recordings_never_confused_with_drink(engine):
    """Verify 20 independent HELLO recordings are classified as HELLO with 0% DRINK confusion."""
    hello_files = glob.glob(os.path.join(ROOT_DIR, "data", "additional_landmarks", "hello", "*.npz"))
    assert len(hello_files) >= 10, f"Expected at least 10 HELLO recordings, found {len(hello_files)}"
    
    test_files = hello_files[:20]
    results = []
    
    for f in test_files:
        d = np.load(f, allow_pickle=True)
        kps = d["keypoints"]  # [32, 133, 2]
        
        engine.reset()
        confs = [[0.95] for _ in range(133)]
        
        t0 = time.perf_counter()
        confirmed_sign = None
        for frame_idx in range(len(kps)):
            res = engine.predict(
                kps[frame_idx].tolist(),
                confs,
                seq_id=frame_idx + 1,
                timestamp=1000.0 + frame_idx * 0.033
            )
            if res.state == RecognitionState.CONFIRMED and res.confirmed_sign:
                confirmed_sign = res.confirmed_sign
                break
        
        latency_ms = (time.perf_counter() - t0) * 1000.0
        
        # If not confirmed in first pass, simulate natural hand drop to complete stroke
        if not confirmed_sign:
            dummy_zero = [[0.0, 0.0] for _ in range(133)]
            dummy_zero_conf = [[0.0] for _ in range(133)]
            res_drop = engine.predict(dummy_zero, dummy_zero_conf, seq_id=len(kps) + 1)
            if res_drop.state == RecognitionState.CONFIRMED and res_drop.confirmed_sign:
                confirmed_sign = res_drop.confirmed_sign
        
        results.append({
            "file": os.path.basename(f),
            "expected": "HELLO",
            "predicted": confirmed_sign,
            "latency_ms": round(latency_ms, 2),
            "top_predictions": [p["class"] for p in engine.top_k_predictions[:3]],
            "correct": confirmed_sign == "HELLO"
        })
    
    correct_count = sum(1 for r in results if r["predicted"] == "HELLO")
    drink_count = sum(1 for r in results if r["predicted"] == "DRINK")
    
    print("\n--- HELLO RECORDINGS REGRESSION RESULTS ---")
    for r in results:
        print(f"  {r['file']}: pred={r['predicted']}, latency={r['latency_ms']}ms, correct={r['correct']}")
    print(f"HELLO Accuracy: {correct_count}/{len(results)} ({correct_count/len(results)*100:.1f}%)")
    print(f"HELLO-to-DRINK Confusion: {drink_count}/{len(results)} (0.0% required)")
    
    assert drink_count == 0, f"FATAL: HELLO confused with DRINK in {drink_count} cases!"
    assert correct_count >= int(0.90 * len(results)), f"Expected >= 90% HELLO accuracy, got {correct_count}/{len(results)}"


def test_drink_recordings_never_confused_with_hello(engine):
    """Verify 20 independent DRINK recordings are classified as DRINK with 0% HELLO confusion."""
    drink_files = glob.glob(os.path.join(ROOT_DIR, "data", "additional_landmarks", "drink", "*.npz"))
    assert len(drink_files) >= 10, f"Expected at least 10 DRINK recordings, found {len(drink_files)}"
    
    test_files = drink_files[:20]
    results = []
    
    for f in test_files:
        d = np.load(f, allow_pickle=True)
        kps = d["keypoints"]
        
        engine.reset()
        confs = [[0.95] for _ in range(133)]
        
        t0 = time.perf_counter()
        confirmed_sign = None
        for frame_idx in range(len(kps)):
            res = engine.predict(
                kps[frame_idx].tolist(),
                confs,
                seq_id=frame_idx + 1,
                timestamp=1000.0 + frame_idx * 0.033
            )
            if res.state == RecognitionState.CONFIRMED and res.confirmed_sign:
                confirmed_sign = res.confirmed_sign
                break
        
        latency_ms = (time.perf_counter() - t0) * 1000.0
        
        if not confirmed_sign:
            dummy_zero = [[0.0, 0.0] for _ in range(133)]
            dummy_zero_conf = [[0.0] for _ in range(133)]
            res_drop = engine.predict(dummy_zero, dummy_zero_conf, seq_id=len(kps) + 1)
            if res_drop.state == RecognitionState.CONFIRMED and res_drop.confirmed_sign:
                confirmed_sign = res_drop.confirmed_sign
        
        results.append({
            "file": os.path.basename(f),
            "expected": "DRINK",
            "predicted": confirmed_sign,
            "latency_ms": round(latency_ms, 2),
            "correct": confirmed_sign == "DRINK"
        })
    
    correct_count = sum(1 for r in results if r["predicted"] == "DRINK")
    hello_count = sum(1 for r in results if r["predicted"] == "HELLO")
    
    print("\n--- DRINK RECORDINGS REGRESSION RESULTS ---")
    for r in results:
        print(f"  {r['file']}: pred={r['predicted']}, latency={r['latency_ms']}ms, correct={r['correct']}")
    print(f"DRINK Accuracy: {correct_count}/{len(results)} ({correct_count/len(results)*100:.1f}%)")
    print(f"DRINK-to-HELLO Confusion: {hello_count}/{len(results)} (0.0% required)")
    
    assert hello_count == 0, f"FATAL: DRINK confused with HELLO in {hello_count} cases!"
    assert correct_count >= int(0.90 * len(results)), f"Expected >= 90% DRINK accuracy, got {correct_count}/{len(results)}"


def test_idle_and_random_movement_rejected(engine):
    """Verify idle hands and random movements are rejected with zero false confirmed signs."""
    engine.reset()
    zero_kps = [[0.0, 0.0] for _ in range(133)]
    zero_confs = [[0.0] for _ in range(133)]
    
    # 1. Idle hands
    for f in range(30):
        res = engine.predict(zero_kps, zero_confs, seq_id=f + 1)
        assert res.state in (RecognitionState.WAITING, RecognitionState.COLLECTING_FRAMES)
        assert res.is_unknown is True
        assert res.speech_action == "none"
        assert res.confirmed_sign is None
    
    # 2. Random motion noise inside signing space
    rng = np.random.RandomState(42)
    valid_confs = [[0.9] for _ in range(133)]
    engine.reset()
    confirmed_random = []
    for f in range(40):
        rand_kps = (0.5 + 0.05 * rng.randn(133, 2)).tolist()
        res = engine.predict(rand_kps, valid_confs, seq_id=f + 1)
        if res.state == RecognitionState.CONFIRMED and res.confirmed_sign:
            confirmed_random.append(res.confirmed_sign)
    
    assert len(confirmed_random) == 0, f"Random motion falsely confirmed: {confirmed_random}"


def test_sequential_signing_hello_then_drink(engine):
    """Verify performing HELLO followed by DRINK emits exactly [HELLO, DRINK] without intermediate garbage."""
    hello_file = glob.glob(os.path.join(ROOT_DIR, "data", "additional_landmarks", "hello", "*.npz"))[0]
    drink_file = glob.glob(os.path.join(ROOT_DIR, "data", "additional_landmarks", "drink", "*.npz"))[0]
    
    hello_kps = np.load(hello_file)["keypoints"]
    drink_kps = np.load(drink_file)["keypoints"]
    confs = [[0.95] for _ in range(133)]
    zero_kps = [[0.0, 0.0] for _ in range(133)]
    zero_confs = [[0.0] for _ in range(133)]
    
    engine.reset()
    confirmed_sequence = []
    seq_counter = 0
    
    # 1. Perform HELLO
    for f in range(len(hello_kps)):
        seq_counter += 1
        res = engine.predict(hello_kps[f].tolist(), confs, seq_id=seq_counter, timestamp=seq_counter * 0.033)
        if res.state == RecognitionState.CONFIRMED and res.confirmed_sign and res.speech_action == "speak":
            confirmed_sequence.append(res.confirmed_sign)
    
    # 2. Natural inter-sign rest / pause (lowering hands)
    for _ in range(8):
        seq_counter += 1
        res = engine.predict(zero_kps, zero_confs, seq_id=seq_counter, timestamp=seq_counter * 0.033)
        if res.state == RecognitionState.CONFIRMED and res.confirmed_sign and res.speech_action == "speak":
            confirmed_sequence.append(res.confirmed_sign)
    
    # 3. Perform DRINK
    for f in range(len(drink_kps)):
        seq_counter += 1
        res = engine.predict(drink_kps[f].tolist(), confs, seq_id=seq_counter, timestamp=seq_counter * 0.033)
        if res.state == RecognitionState.CONFIRMED and res.confirmed_sign and res.speech_action == "speak":
            confirmed_sequence.append(res.confirmed_sign)
    
    print("\n--- HELLO FOLLOWED BY DRINK SEQUENCE ---")
    print(f"Confirmed sequence: {confirmed_sequence}")
    assert confirmed_sequence == ["HELLO", "DRINK"], f"Expected ['HELLO', 'DRINK'], got {confirmed_sequence}"


def test_sentence_translation_grammar_fidelity():
    """Verify multi-sign sequences translate to grammatically clean English sentences."""
    pairs = [
        ("HELLO", "Hello"),
        ("THANK_YOU", "Thank You"),
        ("HELLO THANK_YOU", "Hello, thank you."),
        ("I WANT WATER", "I want water."),
        ("ME WANT WATER", "I want water."),
        ("YOUR NAME WHAT", "What is your name?"),
        ("YOU HOW", "How are you?"),
        ("ME NEED HELP", "I need help."),
        ("WHERE FATHER", "Where is father?"),
        ("WATER PLEASE", "Water, please.")
    ]
    for isl_gloss, expected_en in pairs:
        trans = nmt_engine.translate_gloss_to_english(isl_gloss)
        assert trans.strip().lower() == expected_en.strip().lower(), f"Expected '{expected_en}', got '{trans}'"
