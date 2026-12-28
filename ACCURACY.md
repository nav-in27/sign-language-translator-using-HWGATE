# ISL research update · 28 December 2026

Run `.venv/Scripts/python start_project.py` in the project root and open [the studio](http://127.0.0.1:5173). Select **Isolated**, **INCLUDE lab**, then **Capture whole sign**. Start the camera, select **Begin sign**, perform one sign, then select **Finish sign**. Review the draft before speech. **Hands lab** has both HELLO and DRINK. The INCLUDE profile has HELLO but lacks DRINK.

## Release decision

[INCLUDE comparison](reports/include_models.json) uses the same 4,284 processed recordings and class order for all six models. There are 2,677 training, 805 validation and 802 test recordings. Only 246 of 262 labels occur in test. Nearby takes stay together. Signer identity is unavailable. Previous experiments inspected this benchmark, so a fresh independent evaluation is still needed.

| Method | Top 1 | Top 5 | Macro F1 | Classifier accepted | Wrong among accepted |
|---|---:|---:|---:|---:|---:|
| Previous TCN | 70.32% | 91.27% | .628 | 198 | 18 |
| Motion | 74.94% | 90.40% | .667 | 178 | 8 |
| Ensemble | 77.56% | 92.89% | .691 | 319 | 16 |

The actual application additionally checks tracking quality, motion and agreement after temporal resampling. [Previous whole signs](reports/include_clips.json) produced 161 correct, 18 wrong and 623 abstentions. [New whole signs](reports/ensemble_clips.json) produced **272 correct, 15 wrong and 515 abstentions**. This is 33.92% correct over all 802 recordings and 94.77% correct among the 287 answers. Both systems abstained on all three HELLO recordings in this mode. The new classifier's raw first choice was HELLO twice and NIGHT once.

[HTTP replay](reports/ensemble_http.json) reproduced each of the 802 decisions against the running service. Median request time was 51.3 ms, p95 178.7 ms including local serialization and transport from precomputed poses. This excludes camera capture, landmark tracking, sentence review and audio. The private v2 release pins the tested registry and ONNX digest via configs/include_clip.json. The status endpoint exposes separate whole-sign and streaming model IDs and per-label validation metrics. The earlier private v1 package remains available.

[Automatic events with the ensemble](reports/ensemble_events.json) gave 180 exact recordings, 31 wrong and 591 silent. The [streaming TCN](reports/include_events.json) gave 92 exact, 19 wrong and 691 silent. [Validation search](reports/ensemble_stream_validation.json) found no rule with at least 100 accepted validation trials and at most 5% errors among them. **The streaming TCN remains active.** The search uses first qualifying windows per recording. Test results use the full event tracker. Isolated event results say nothing about continuous translation. CTC, spelling, translation and the base profile remain as documented in [the original results](RESULTS.md).

## Signer and sensor experiments

[ISL500 hands](reports/signers_models.json) uses 2,113 sequences, 26 labels and 15 signer IDs. Users 3, 8 and 13 were held out for test and 5, 7 and 14 for validation. Motion and ensemble both reached 317/360 top-1 versus 308/360 for TCN. In the ensemble, 9 of 13 HELLO samples were accepted correctly and four rejected. Only four of 23 DRINK samples were accepted correctly. Twelve DRINK samples ranked WATER first and were rejected. Seven of these were from the same signer. No HELLO to DRINK error was observed in this set. Live failures remain possible.

[Sensor study](reports/public/gesture_study.json) extracted 24 frames per recording from 390 local ISL500 videos across the same 15 signers and 99 KTH action videos across 25 actors. These ISL clips can overlap the hand study. Do not add their counts. Wrist-relative fingers, arm and shoulder geometry, head-relative brow, eye and mouth distances and temporal convolutions were ablated. Out of 78 held-out signs, raw top-1 was 70 hands alone, 65 with body, 64 with face and body, and 67 with face, body and activity negatives. The hands-only calibration found no qualifying operating point and abstained on every trial. The negative-trained model accepted 52 signs with three mistakes and rejected 36 held-out actions. The comparable model without negatives also rejected all 36 after calibration. No reduction in calibrated background false positives was established. Research weights remain under runs/gesture-v1.

[Hands lab API replay](reports/public/clip_signers.json) on these 78 signed clips returned 36 correct with the TCN and 33 with the ensemble. All other trials were silent. Keep the existing Hands lab model. [INCLUDE whole-sign negative replay](reports/public/clip_activities.json) used 36 held-out KTH recordings and two previous Wikimedia probes. Neither model fired. Only four recordings had eight or more tracked hand frames. This is weak evidence for webcam robustness. The earlier base streaming hand-wave error remains a concern.

## Training and reproduction

Training used PyTorch 2.5.1 with CUDA 12.1 on the local RTX 3050 Laptop GPU. The new Motion model uses separate hands with shared weights, finger bone directions, wrist position, body and motion paths, a dilated temporal backbone and attention pooling. It uses monotone speed jitter and scale augmentation. AdamW starts at 0.001 with a cosine schedule, batch 16, seed 13, 52 epochs maximum, patience 12. The INCLUDE run took about 215 seconds. The signer run took 57 seconds. The ensemble averages independently temperature-scaled logits and keeps Motion embeddings for prototype rejection. Selection uses validation macro F1 and top 5 with precision, sample and latency gates. CPU ONNX logits and embeddings were checked against PyTorch on the test recordings. The sensor models use a separate feature format and 50 epochs, batch 32, AdamW at 0.002.

Use the project virtual environment. The following commands assume existing datasets, TCN runs and optional research weights. Keep approved runs immutable. Use a fresh output directory for training and preserve the TCN and Motion parent folders together for each ensemble. The project validates checkpoint and split compatibility. Do not replace release files with new training output.

```powershell
.venv/Scripts/python -m scripts.activity_subset
.venv/Scripts/python -m scripts.rich_pose
.venv/Scripts/python -m training.gesture_study
.venv/Scripts/python -m training.experiment --data data/include-v1 --out runs/new-include --model tcn --epochs 40
.venv/Scripts/python -m training.experiment --data data/include-v1 --out runs/new-include --model motion --epochs 52
.venv/Scripts/python -m training.experiment --data data/include-v1 --out runs/new-include --model ensemble
.venv/Scripts/python -m training.nominate runs/new-include
.venv/Scripts/python -m training.stream_validation
.venv/Scripts/python -m tools.pose_trials --candidate ensemble --clip
.venv/Scripts/python -m tools.pose_trials --candidate ensemble
.venv/Scripts/python -m tools.activity_replay
.venv/Scripts/python -m tools.verify_clips
.venv/Scripts/python -m pytest -q
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend run build
```

For the signer comparison change data/include-v1 to data/signer-v1, use a separate output directory and 25 TCN epochs. Validation and replay tools above inspect the existing local release study under runs/include and runs/signers. HTTP replay needs the running service and existing per-trial files. The Git history excludes local videos, checkpoints, logs, temporary files and model packages. Logs are in runs. The release includes inference code and local weights. Keep it private.

## Larger GPU and real trials

Upload [INCLUDE_GPU.ipynb](notebooks/INCLUDE_GPU.ipynb) to a private Kaggle or Colab notebook. Choose an available free GPU, enable Internet and run the cells. Use a private persistent STORE folder or retain notebook outputs for resumption. The notebook checks CUDA, downloads only the pinned public INCLUDE pose archive, trains both parents and exports the nominated candidate and report for download. Rebuild with `python -m tools.gpu_notebook`. The code-only payload and notebook syntax were checked locally. No external GPU session was connected or charged. [FDMSE-ISL](https://cs.rkmvu.ac.in/~isl/isl-dataset/) remains pending the institutional application and access grant.

Open **Independent webcam trials** below the camera. With consent, assign one pseudonymous signer per session, pick the model and expected action before recording, document conditions, and capture one complete event. Include natural rests, reaching, conversational gestures and unfamiliar signs. Save the ZIP before leaving. Clips are silent and kept in tab memory until download, clearing or exit. Keep recordings private. Use a separate test cohort with no training or calibration signers. Repeated trials should be distinct performances.

```powershell
.venv/Scripts/python -m tools.validate_recordings "path/to/isl-trials.zip" runs/private-trials.json
```

The evaluator checks paths, consent and duplicates within each archive, uses WebM timestamps, and scores streaming and whole-sign outputs separately. A Chrome virtual camera using the existing HELLO video passed recording, ZIP download, clearing and replay. In the final 114-frame replay, base streaming returned HELLO once and whole-sign recognition abstained. This fixture is excluded from independent accuracy. **No new participant trials were recorded.**
