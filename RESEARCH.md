# Initial ISL audit and first experiments

See [current results](RESULTS.md) for subsequent experiments and updated usage. The sections below record the initial state and first interventions.

## What runs

Use Python 3.11 in the existing project environment and Node with npm. From the project root on Windows run `.venv/Scripts/python start_project.py`. Open [the local studio](http://127.0.0.1:5173). Allow camera access only when ready. The browser loads MediaPipe from the local npm installation. It sends landmark coordinates to the local API. There is no recording upload button. Turn off audio to review in silence. Browser voices vary and some systems can use remote synthesis when no English local voice is installed.

- Single sign uses the shipped 50-label AC-HWGATE ONNX. Sentence draft collects discrete sign events and uses a small, conservative English grammar. Repeated verb events can mean “again”, which requires user review. A blank draft means the mapping was unsupported. The editor and confirmation button control speech.
- Continuous lab appears when a CTC checkpoint is loaded. Choose **Start camera**, **Begin utterance**, sign a short phrase without pauses, then **Finish utterance** within 300 frames. Review the original CTC tokens, correct glosses, select **Use reviewed glosses**, edit English and explicitly confirm. A phrase outside the training lexicon needs manual English. The serving code never replaces the raw tokens with the closest training sentence. This is an utterance model with manual endpoints, no automatic conversational segmentation.
- The launcher detects the local `runs/sequence-v2/ctc.pt`. Set `ISL_CTC` to an absolute checkpoint path for manual uvicorn startup or an empty string to disable the experiment. The new isolated models are private research artifacts in `runs/v1/{ac,fusion,no_face}`. Set `ISL_BUNDLE` to an absolute run folder to test one. Leave it unset for the shipped model. Restart the API after any change. The old 136-label model is available via `ISL_VOCAB_MODE=136`. Its historical test split was absent and the default thresholds for that model are unvalidated.
- Camera, voice and review controls were exercised in headless Chrome at 390 and 1366 px. Speech dispatch was stubbed. The headless video-device smoke check used one looping genuine HELLO recording, generated 11 WebSocket responses in 13 seconds and no sign. No physical camera, audible TTS or independent human trials were measured.

## Dependency map and audit

1. `start_project.py` starts Vite and FastAPI. `frontend/src/App.jsx` routes to LiveTranslator and the historical Benchmark page. CameraFeed uses Holistic, 33 pose, 21 anatomical left, 21 right, first 58 face landmarks. This face subset is limited and does not constitute validated non-manual recognition.
2. `backend/app.py` handles ordered WebSocket frames and HTTP fallback. Per-connection state shares the inference session. HTTP clients need unique session IDs. Anonymous HTTP is a single legacy stream. Reconnection starts fresh and can lose an unfinished sentence. FastAPI runs inference off the async loop. The older `backend/live_inference.py` is a separate path, unused here.
3. `training/feature_extractor.py` normalizes shoulder-relative pose, wrist-relative hands with torso-relative wrist coordinates, nose-relative face, then generates XY position, velocity and acceleration. AC-HWGATE uses adaptive spatial adjacency, gated part projections and a combined-hand residual, local window attention, global transformer blocks and pooled classification. `backend/inference.py` uses a 32-frame buffer with a 16-frame minimum, confidence, margin, entropy, prototype distance, temporal agreement and cooldown.
4. Existing code includes CNN, recurrent, ST-GCN, CTR-GCN and CWA-HWGATE experiments under training/models. The historical comparison dashboard is not a fresh benchmark. `models/ac_hwgate.py` wraps training code. Shipped checkpoints include 50 and 136 class PyTorch and ONNX artifacts, EXP_A, backend copies and prototypes. The new experiment binds a vocabulary and hashes to each export. `reports/vocabulary_registry.json` snapshots model-specific labels, variant slots, source references, counts, and available class metrics. A label string is not a verified linguistic mapping.
5. Old `backend/translator.py` includes expansive template meanings. The live draft path now uses `backend/review.py`. Browser speech is confirmation-only. CTC uses independent part projections and a bidirectional GRU with blank index zero and ordered emission spans. Spans are emission positions, not expert-annotated sign boundaries.
6. No connected GPU cloud or prior reproducible hosted deployment was found. No service was provisioned. Before changes, 13,087 files were copied to sibling folder `isl-backup-20261220-131600`, excluding Git internals, virtual environment, node_modules and Python bytecode directories. No original checkpoint was replaced.

## Evidence and limits

[Offline baseline](reports/onnx_baseline.json) uses the exact deployed ONNX and verifies class indices against unified_50class. The original split contains 2,528 training, 547 validation, 594 test examples. Top-1 was 77.61%, top-5 94.28%, macro F1 85.90%. CPU model-only median was about 3.25 ms and p95 about 4.86 ms. Neither is camera-to-speech latency.

The legacy ISL500 converter wrote XYZ and XYZ velocity into the same shape used for XY position, velocity and acceleration. In the stored arrays 355 validation and 402 test sequences fail the XY velocity identity. The local aggregate sometimes uses categories as signer IDs. The old split builder can move individual recordings for coverage. No claim of signer independence or pristine test isolation is warranted. Do not use the old mixed cache builder to train new models. The earlier webcam reports came from repeated, perturbed train/validation/test clips and artificial negatives in tools/evaluate_webcam_trials.py. They cannot establish live accuracy.

| Offline policy on 594 known clips | Accepted | Wrong among accepted | Correct among accepted |
|---|---:|---:|---:|
| Original gates | 578 | 119 | 459 |
| Temperature, confidence and margin | 462 | 55 | 407 |
| Also apply class-specific prototype floors | 385 | 26 | 359 |

Temperature minimizes validation NLL. A grid maximizes retained validation clips subject to at least 95% precision with 20 or more retained. Per-class fifth-percentile similarity floors use correctly identified validation examples when at least three exist. Small classes have unreliable quantiles. These are complete-clip checks before temporal confirmation. Rejection trades recall for precision. A previously confirming TODAY fixture now abstains. The event-ID test uses a genuine GIVE clip and the incomplete TODAY test checks rejection. The original HELLO test row did not reproduce a DRINK confusion.

[External clips](reports/public/external_legacy.json) include ten HELLO and ten DRINK files from the local aggregate, possibly seen during legacy training. After gating, 14 correct, one wrong, five rejected. The 136-class model accepted one correctly. Dictionary labels were compared literally, so variants such as “help (2)” need human review. Of 22 dictionary samples with out-of-vocabulary strings, five were accepted by the active model. The second shard had two acceptances in ten. [Live logic replay](reports/public/event_replay.json) separately processed those ten clips and three each for HELLO and DRINK with Python Holistic and the actual event handler. Five unfamiliar clips produced false events, three HELLO and one DRINK were correct. These represent individual videos. No ordinary-motion false acceptance rate is available.

[Candidate comparison](reports/candidates.json) uses 1,229 local recordings across 63 labels with 857/186/186 train/validation/test. Tilt copies are excluded, names normalized to recording groups, feature hashes checked, short or missing-hand examples excluded. Some recordings share the same setting and possibly signer. Within-source scores were near ceiling. On the 20 HELLO/DRINK probes, AC-HWGATE recognized five, the fused GRU zero, and its no-face ablation two. No face benefit can be established. Do not promote any. The nomination rule requires development recall at least .85, unfamiliar-label acceptance at most .05, CPU p95 below 30 ms, then ranks by .8 validation macro F1 plus .2 top-5. The policy was added during this exploratory study. Revalidate prospectively.

[CTC results](reports/public/ctc_sequence.json) use ten repeated prompts, 16 glosses and 70 whole videos, with SHA-based recording order and five training, one validation, one test example per prompt. No signer split. Validation selected the epoch and blank penalty. Test WER was 15 edits over 28 reference tokens, with zero exact utterances. The first exploratory run had 16 edits. These runs share a test split. Corpus string joins were checked, not linguistically verified. Reviewed-gloss retrieval covers the ten seen prompts only. There is no independent machine translation quality score or evidence for unseen sentences.

## Data and literature

The [curated registry](configs/datasets.json) and [ranked inventory](reports/public/dataset_registry.json) record known counts and unknowns. Quality is documentation completeness, 20 points each for sample count, signers, vocabulary, modalities and annotation. Suitability is 40% of that plus 20 each for a relevant task, known signer count and reviewed preview access. Unverified discoveries score zero. Ranking cannot confer rights. Dialect, near duplicates, signer diversity, face visibility, label fidelity and imbalance remain unknown unless audited. No unreviewed cross-source label merge is performed.

- [ISL-CSLTR mirror](https://www.kaggle.com/datasets/drblack00/isl-csltr-indian-sign-language-dataset) credits the SASTRA and Navajeevan research participants and SERB grant SRG/2019/001338. Mirror lists CC BY-SA 4.0. Inventory contained 687 MP4s and 19,899 JPEGs. Only selected phrase videos and annotation files were downloaded. The CSV provides ordered glosses. The claimed signer count conflicts with the description. Preserve attribution and verify original rights before distribution.
- [Bridge Connectivity Solutions, ISLV Dictionary](https://huggingface.co/datasets/bridgeconn/sign-dictionary-isl) lists 3,077 lexical items under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Two 32 MiB prefixes from pinned shards were sampled for rejection testing. RGB was converted to landmarks. The dictionary domain has many names and few repetitions. No redistribution of clips.
- [iSign](https://huggingface.co/datasets/Exploration-Lab/iSign) offers paired sentences and poses under noncommercial share-alike terms. [CISLR](https://huggingface.co/datasets/Exploration-Lab/CISLR) has a separate gate. Accept the applicable access terms on each site and use local HF authentication only if authorized. English translations alone cannot supervise gloss CTC. [ISLTranslate](https://aclanthology.org/2023.findings-acl.665/) is relevant for direct translation. Check overlap first. [ISL500](https://huggingface.co/datasets/ISL500/ISL-DATA) limits usage to research and academic work.
- [SignBERT](https://openaccess.thecvf.com/content/ICCV2021/papers/Hu_SignBERT_Pre-Training_of_Hand-Model-Aware_Representation_for_Sign_Language_Recognition_ICCV_2021_paper.pdf) motivates hand pretraining. [Joint recognition and translation](https://arxiv.org/abs/2003.13830) motivates separate CTC and language objectives. RGB/video transformers, graph baselines and transfer from other languages require separate experiments with matched ISL data. The current small controlled comparison does not rank all architectures.

## Reproduction

Run commands from the project root with the local virtual environment active. The current machine used Torch 2.5.1+cu121, ONNX Runtime 1.24.3 CPU, NumPy 2.4.1, MediaPipe 0.10.14 and Python 3.11.5. The separate requirements file proposes compatible cloud pins and was not installed here. Use a new run folder when changing data, code or hyperparameters.

~~~sh
python -m scripts.assess --discover
python -m training.metrics
python -m training.prepare
python -m training.experiment --model fusion
python -m training.experiment --model no_face
python -m training.experiment --model ac
python -m scripts.dictionary_preview
python -c "from scripts.dictionary_preview import preview; preview(shard=2)"
python -m training.external
python -m training.replay
python -m scripts.assess --compare runs/v1
python -m scripts.csltr_inventory
python -m scripts.csltr_sample
python -m training.continuous data/csltr/manifest.json runs/sequence-v2
python -m pytest -q
npm --prefix frontend run lint
npm --prefix frontend run build
~~~

Data and research checkpoints are ignored by Git. Preserve private backups. Re-running training resumes from last.pt or resume.pt. Only load trusted local checkpoints. Full tests need existing local data. Sequence preprocessing uniformly samples up to 20 frames and rejects missing-hand recordings. Local isolated preprocessing accepts the existing 32 × 133 × 2 raw format. The alternative ONNX files use a fixed batch of one. ONNX parity was checked on the test split. Do not conflate experimental code with a portable production deployment.

## Cloud options and operations

No budget was authorized. For approved private research, use a CUDA Python 3.11 environment with a persistent project volume, install the provider-compatible PyTorch build and requirements-research.txt, and invoke `bash training/cloud.sh sequence`. It fetches only the named public subset. The isolated branch requires prior permission to stage both local sources. Never upload this working tree wholesale. Mount data and runs privately, keep credentials in the provider secret store, and copy the resulting registry, report and checkpoint before teardown.

| Option | Practical fit and limits |
|---|---|
| [Colab](https://research.google.com/colaboratory/faq.html) | First choice for a free manual trial when offered. GPU type, VRAM and runtime are variable. Mount private persistent storage for recovery. |
| [Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage) | Dataset proximity and quota-limited notebook GPU. Check remaining time and save private outputs. |
| [HF Jobs](https://huggingface.co/docs/hub/jobs-pricing) | T4 small listed at $0.40/hour with 16 GB VRAM and 50 GB ephemeral storage. Address timeout and artifact persistence before approval. |
| [RunPod](https://www.runpod.io/pricing) | Dedicated pod and network volume suitable for longer runs. Confirm availability, storage charges and bandwidth before provisioning. |
| [Vast](https://docs.vast.ai/guides/pricing) | Marketplace rates, storage and bandwidth vary by host. Interruptible runs need durable recovery. |
| [Modal](https://modal.com/pricing) | Per-second compute with separately configured volumes and timeouts. Check outbound transfer pricing. |

Recheck quotes, transfer, storage, GPU availability and time limits with the selected account. No paid service is needed for the completed local runs. Keep the API on loopback. For future deployment separate training from inference, use TLS and authenticated WebSockets at a reverse proxy, restrict request sizes and origins via ISL_ORIGINS, disable administrative/debug routes, and use sticky sessions for HTTP fallback. Monitor stage latency, user-corrected error rates and unknown-event rate without logging content. No hosted authentication or monitoring service has been provisioned.

Before promotion target macro F1 ≥ .85 on unseen signers, ≤ 5% unknown event acceptance, ≤ 1 false emission per ten idle minutes, CTC WER ≤ .20 and capture-to-draft p95 below 500 ms after the sign ends. Test independent clips across signers, speed, lighting, framing, camera angle, background, hand dominance, two-hand occlusion, expression and ordinary activity. Keep whole sessions disjoint. Record expected and emitted sequences, rejected events, elapsed time and bilingual review with consent. The present evidence fails or cannot establish these targets.


## Independent trial collection

Keep consented video and results under the ignored data directory. Run `python -m tools.validate_recordings data/trials/manifest.json data/trials/results.json`. The manifest is a JSON list with one object per complete isolated event or negative interval. Required keys are file (relative to the manifest), recording (unique ID within session), signer (pseudonym), session, expected (one gloss, unknown or idle), lighting, background, speed, camera_angle, hands, expression, activity and consent (boolean true). File digests and repeated recording IDs are checked. Near-duplicates and signer independence need human audit. Results stay local. The evaluator exercises the Python tracker and event handler, not browser speech. Use training.continuous for separate sequence WER.
