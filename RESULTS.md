# ISL Translator research build

**28 December update**  [New whole-sign model, measured accuracy, cloud notebook and opt-in webcam trials](ACCURACY.md). Earlier benchmarks below describe the previous release.

## Run locally

From the repository root run `.venv/Scripts/python start_project.py` and open [the studio](http://127.0.0.1:5173). Use Python 3.11 with the platform-specific Torch 2.5.1 build, requirements-research.txt and Node with npm. The launcher checks API health and UI availability. Use Ctrl+C to stop the services it starts. The UI reads actual model indices. Select **Explore INCLUDE lab** to try the larger model. In **Single Sign**, select **Capture whole sign**, start the camera, choose **Begin sign**, perform one complete sign, then **Finish sign**. For automatic events lower hands between signs. Sentence draft uses limited rules for discrete events. Continuous lab and Fingerspelling use manual utterance boundaries. Confirm edited English before speaking. Replay, pause and stop use browser speech synthesis. Availability and privacy depend on installed voices.

This is a local research application. Reliable conversational recognition, open-ended translation, independent real-world validation and production deployment remain incomplete. Keep private data, weights, gloss pairs and derived feature banks local. [Initial audit and dependency map](RESEARCH.md), [data sources and permissions](DATA_SOURCES.md), Git history and [ranked registry](reports/public/dataset_registry.json) provide supporting detail. Original backups are in sibling directories isl-backup-20261220-131600 and isl-snapshot-20261220-135848.

## Isolated signs

The shipped index order and exported classifier agreed. A serious defect was mixed feature conventions. Of 594 stored test samples, 402 failed the expected XY velocity identity. The ISL500 cache had packed XYZ and velocity where runtime expected XY, velocity and acceleration. The original aggregate also had unreliable signer identifiers. Window timing, missing hands, closed-set overconfidence and transfer between recording conditions compound the problem. The specific HELLO to DRINK substitution did not recur on the 36 HELLO videos below. No sign-specific override was added.

The [base model](reports/onnx_baseline.json) remains the default for existing signs. It achieved 77.61% top-1 on the compromised historical split. Validation temperature, probability margin and prototype checks reduced wrong accepts from 119 to 26 on that split, retaining 385 clips. The event policy checks hand visibility, signing region, motion, agreement across three windows and a second sampling rate. It preserves the lead-in, drops stale packets and waits for completion before rearming. Cropping the lead-in in a discarded design changed five HELLO clips to TEA.

| Source-video replay | Earlier policy | New policy |
|---|---:|---:|
| Correct HELLO on development clips | 10/10 | 10/10 |
| Correct DRINK on development clips | 7/10 | 7/10 |
| Unfamiliar clips with false events | 9/22 | 6/22 |
| Additional correct HELLO | 11/26 | 11/26 |
| Additional correct DRINK | 4/6 | 5/6 |
| HOSPITAL clips with false events | 13/20 | 4/20 |

[Development](reports/public/event_events.json) and [additional replays](reports/public/event_challenge_events.json) count whole videos. Known recordings may overlap historical training. The additional set contained no accepted OKAY samples. Unfamiliar triggers fell from 22 to 10 across 42 probes, still far above the 5% target. [Ordinary activities](reports/nonsigning.json) included one new false HELLO during a 5.2 second group wave and zero during a 121 second interview with no tracked hands. This does not establish a random-motion or idle false-positive rate. Independent trials are still required.

### Model comparison

Windows, RTX 3050 Laptop GPU 4 GB, PyTorch 2.5.1 CUDA 12.1. AdamW, initial learning rate .001, cosine schedule, inverse square root class weights, scale perturbation, seed 13, batches of 16 and patience 7. Maximum 40 epochs on INCLUDE and 25 on ISL500. Each study used the same features and splits across architectures. The validation score weights macro F1 at .8 and top-5 at .2, subject to at least 20 accepted validation clips, at most 5% wrong among accepted and CPU p95 under 30 ms. This nominates experimental profiles only. Thresholds use validation labels. Complete class reports, confusion matrices, checkpoint hashes, timings and recovery state are under runs/include and runs/signers. The graph candidate initially disagreed on two class IDs across devices. Full FP32 evaluation resolved this before ONNX verification.

| Test set and model | Top-1 | Top-5 | Macro F1 |
|---|---:|---:|---:|
| INCLUDE temporal convolution | 70.32% | 91.27% | .628 |
| INCLUDE anatomical graph and temporal convolution | 65.96% | 89.53% | .577 |
| INCLUDE fusion BiGRU | 60.35% | 84.29% | .520 |
| INCLUDE AC-HWGATE | 23.82% | 54.99% | .179 |
| ISL500 temporal convolution | 85.56% | 98.61% | .851 |
| ISL500 anatomical graph | 87.78% | 99.17% | .875 |
| ISL500 fusion BiGRU | 88.61% | 98.61% | .876 |
| ISL500 AC-HWGATE | 84.17% | 98.89% | .835 |

[OpenHands INCLUDE](reports/include_models.json) had 4,284 usable pose recordings, 2,677/805/802 train/validation/test. Adjacent take groups are separated. Signer independence is unknown. The test split covers 246 of 262 model labels. Macro F1 includes the remaining zero-support labels. The selected TCN uses both hands, wrist positions, body and velocity. No face mesh exists in this source. It took 151 seconds to train and evaluate with 1.29 ms CPU inference p95. Before event processing, 198/802 test clips passed calibration, 18 incorrectly. [Automatic replay](reports/include_events.json) gave 92 correct, 19 wrong, 691 abstentions. [Manual boundaries](reports/include_clips.json) gave 161 correct, 18 wrong and 623 abstentions. These are pose replays. The large model lacks DRINK. Do not use it as a universal replacement.

[ISL500 hands](reports/signers_models.json) used 2,113 of 2,439 cached samples, 1,411/342/360 with disjoint users. TCN won validation. The higher GRU test score was not used to change the winner. The older [63-class experiments](reports/candidates.json) failed external transfer. The [vocabulary](reports/active_vocabulary.json) has 262, 50 and 26 model-specific labels, 294 distinct strings and 31 overlapping names. There are zero independently reviewed cross-source meanings. Do not add these counts or assume linguistic equivalence. training.vocabulary accepts documented mappings in configs/gloss_review.json keyed by profile/gloss with reviewer, source_sha, evidence and canonical_id.

## Continuous signing, translation and spelling

The 687 downloaded ISL-CSLTR videos had 682 unique hashes. Exclusions comprised 10 clips in duplicate groups, seven tracking failures, two unseen-token clips and one ambiguous capture group. Of 667 remaining clips, 475 widescreen examples trained the model and two portrait recording conditions provided 96 validation and 96 test examples each. These are acquisition proxies. The same prompts recur across splits. The 165 training gloss tokens come from 98 prompts. No signer-independent generalization is established.

[Decoder audit](reports/decoder_audit.json) and [earlier comparison](reports/sequence_comparison.json) separate recognition from translation. All use ordered CTC decoding. The initial validation winner emitted the same transcript on 92/96 validation and 86/96 test recordings. An exploratory safeguard now requires at least one exact validation match, at least 10% distinct hypotheses and fewer than half with the same output. This was added after inspecting earlier results. All comparisons need fresh prospective validation.

| Decoder | Test WER | Exact / 96 |
|---|---:|---:|
| Fusion CTC | 83.82% | 0 |
| Weak alignment | 88.24% | 0 |
| Aspect correction | 84.71% | 0 |
| Arm trajectories and separate hand shape | 80.29% | 2 |
| Trajectory CTC with time-aligned training posteriors | 91.76% | 12 |

The final lab decoder was the only one passing the exploratory diversity check. It trained a convolutional BiGRU for 100 epochs, seed 31, batch 24, AdamW .002, with weak alignment supervision. Dynamic time warping aligns training predictions to the current utterance. The blend uses visual features and CTC probabilities. No English strings enter the decoder. Its WER is worse than the alternatives. Of 56 potential phrase matches, 45 were wrong. Automatic translation is therefore disabled. The user must enter checked glosses. The model is experimental and uses manual endpoints, not conversational segmentation.

With reference glosses, phrase retrieval returned 88/96 drafts with mean normalized ROUGE-L .905 on the same prompts. Ambiguous or unsupported phrases remain blank. A [separate learned translator](reports/translation_model.json) trained on 79 distinct paired prompts with ten validation and ten unseen test prompts. Test ROUGE-L was .394 with zero exact matches. It changed meanings and was rejected. No bilingual human assessment was available.

[Continuous fingerspelling](reports/spelling.json) used 1,308 verified ISL-FS segments, 544/266/498 split by signer and source. Two independent normalized hands, dense letter supervision and BiGRU CTC, 55 epochs, seed 101, AdamW .002, validation-selected blank penalty. The 37 symbols include punctuation and digits. Test character error was 21.96%, 57 exact sequences. [One near tie](reports/spelling_precision.json) differed between batched GPU evaluation and single-item inference. The API scored 21.94% CER and the same exact count. The independent [alphabet study](reports/alphabet_transfer.json) trained on 22,701 hand detections from deduplicated RealSign images, tested 115 of 172 OpenHands Indian recordings after excluding digits and achieved 40% top-1. It is not served.

## Verification and limits

85 pytest checks, frontend lint, production build and Chrome controls at 390 and 1366 px passed. [WebSocket replay](reports/public/socket_replay.json) sent 5,069 frames per isolated model over loopback. Base median/p95 were 3.45/11.25 ms, with separate cached landmark extraction at 77.58/126.37 ms. [First browser run](reports/browser_first.json) and [repeat](reports/browser_repeat.json) used one looping real HELLO video through a simulated camera. They measured 4.95 and 5.15 processed FPS, 293 and 258 ms p95 capture-to-response, and displayed Hello. These exclude waiting for enough frames, human review and audio onset. Playback dispatch and replay used a speech stub. No physical webcam or audible speaker verification. [Running API tests](reports/sequence_api.json) replayed all 96 sentence and 498 spelling tracks. Sentence p95 was 135 ms after submission and spelling p95 was 45 ms. All sentence outputs matched offline results.

## Reproduction and remaining work

Use the shell commands from [the initial audit](RESEARCH.md) for historical runs. In an authorized private CUDA Python environment use separate persistent data and runs directories. The following commands run the new experiments. On Windows invoke the individual Python modules listed in training/cloud.sh with the project interpreter. Source-specific permissions still apply.

~~~sh
bash training/cloud.sh include
bash training/cloud.sh signers
bash training/cloud.sh spelling
bash training/cloud.sh sequence
python -m scripts.auxiliary
python -m scripts.letter_pose
python -m training.alphabet
python -m scripts.assess --discover --compare runs/v1
python -m training.vocabulary
python -m tools.event_audit --extract
python -m tools.event_audit
python -m tools.event_audit --challenge
python -m tools.nonsigning
python -m tools.pose_trials
python -c "from tools.pose_trials import evaluate; evaluate(clip=True)"
python -m pytest -q
npm --prefix frontend run lint
npm --prefix frontend run build
python -m tools.socket_replay
python -m tools.sequence_api
node tools/browser_check.cjs runs/browser/input.y4m
python -m tools.bundle private-v1
~~~

The last three integration checks require running services. Chrome checks require playwright-core in NODE_PATH and the local Y4M fixture. A private release at runs/releases/private-v1 contains the compiled UI, runtime, active artifacts and checksums. In that directory use the installed Python environment to run `python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000` and `python -m http.server 5173 --bind 127.0.0.1 --directory frontend/dist` in separate terminals. Retain this package privately. The sequence checkpoint includes derived training features.

No paid infrastructure was used. For an approved private mounted volume set ISL_PRIVATE_VOLUME, then use `python -m training.artifacts snapshot runs/include/tcn experiment-1` and `python -m training.artifacts restore runs/recovered experiment-1`. The transfer verifies checksums. Reuse the original training path for recovery or specify a corresponding output directory. Never upload the entire project. Public deployment needs authenticated TLS, request limits and privacy review.

The next accuracy work needs consented independent signers and ordinary-motion negatives under varied cameras, lighting, speed and backgrounds. Follow tools.validate_recordings and the [trial schema](RESEARCH.md#independent-trial-collection). Obtain institutional approval for FDMSE-ISL, review CISLR and iSign terms and secure verified gloss alignments. Have ISL reviewers check label equivalences and translated meaning. Re-evaluate all release targets before promotion. No claims of full vocabulary, facial grammar, robust idle rejection or safe conversational use.
