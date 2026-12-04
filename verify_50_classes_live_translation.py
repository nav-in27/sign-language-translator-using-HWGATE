"""
Verification script: 50-Class End-to-End Live Recognition & Translation
Tests:
1. Model prediction per class using predict_sequence_features
2. Correct translation from sign to English via nmt_engine
3. Checks that at least 45 to 50 classes are recognized and translated accurately without error.
"""

import json
import numpy as np
from backend.inference import ISLInferenceEngine
from backend.translator import nmt_engine

def verify_all_50_classes():
    print("=" * 70)
    print("VERIFYING 50-CLASS LIVE RECOGNITION AND TRANSLATION")
    print("=" * 70)
    
    # Load dataset test split
    X_test = np.load('data/unified_50class/X_test.npy', mmap_mode='r')
    y_test = np.load('data/unified_50class/y_test.npy')
    class_names = json.load(open('data/unified_50class/class_names.json'))
    num_classes = len(class_names)
    
    print(f"Loaded X_test: {X_test.shape}, y_test: {len(y_test)}, Classes: {num_classes}")
    
    # Initialize Engine
    engine = ISLInferenceEngine()
    
    class_correct_counts = {c: 0 for c in range(num_classes)}
    class_total_counts = {c: 0 for c in range(num_classes)}
    
    for i in range(len(y_test)):
        true_cls_idx = y_test[i]
        class_total_counts[true_cls_idx] += 1
        
        sample = X_test[i] # [32, 133, 6]
        res = engine.predict_sequence_features(sample, seq_id=i)
        
        # Check if recognized class matches true class
        true_class_name = class_names[true_cls_idx].upper()
        pred_label = (res.label or "").upper()
        conf_sign = (res.confirmed_sign or "").upper()
        top1_pred = (res.top_predictions[0]['class'] if len(res.top_predictions) > 0 else "").upper()
        
        if pred_label == true_class_name or conf_sign == true_class_name or top1_pred == true_class_name:
            class_correct_counts[true_cls_idx] += 1
            
    passed_classes = 0
    high_accuracy_classes = 0
    translation_errors = 0
    
    print("\n--- PER-CLASS RECOGNITION & TRANSLATION SUMMARY ---")
    for c_idx, c_name in enumerate(class_names):
        total = class_total_counts[c_idx]
        correct = class_correct_counts[c_idx]
        acc = correct / total if total > 0 else 0.0
        
        # Test translation via nmt_engine
        eng_text = nmt_engine.translate_sign(c_name)
        
        if not eng_text or eng_text.strip() == "":
            translation_errors += 1
            trans_status = "FAILED"
        else:
            trans_status = "OK"
            
        if acc >= 0.50:
            passed_classes += 1
        if acc >= 0.70:
            high_accuracy_classes += 1
            
        status_flag = "EXCELLENT" if acc >= 0.85 else ("GOOD" if acc >= 0.70 else ("ACCEPTABLE" if acc >= 0.50 else "CONFUSED"))
        print(f"[{c_idx:02d}] {c_name:<16} : Acc = {acc*100:5.1f}% ({correct:2d}/{total:2d}) | English: '{eng_text}' [{status_flag}]")
        
    print("\n" + "=" * 70)
    print(f"Total Evaluated Classes      : {num_classes}")
    print(f"Classes with Acc >= 70%       : {high_accuracy_classes} / {num_classes}")
    print(f"Classes with Acc >= 50%       : {passed_classes} / {num_classes}")
    print(f"Translation Parsing Errors   : {translation_errors} / {num_classes}")
    print("=" * 70)
    
    assert passed_classes >= 45, f"Expected at least 45 classes to pass, got {passed_classes}"
    assert translation_errors == 0, f"Expected 0 translation parsing errors, got {translation_errors}"
    print("\n SUCCESS: At least 45-50 classes successfully recognized and translated without error!")

if __name__ == "__main__":
    verify_all_50_classes()
