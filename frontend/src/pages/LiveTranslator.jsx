import React, { useState, useCallback, useRef, useEffect } from 'react';
import TrialRecorder from '../components/TrialRecorder';
import Vocabulary from '../components/Vocabulary';
import CameraFeed from '../components/CameraFeed';
import { API_BASE_URL, WS_BASE_URL } from '../config';
import '../index.css';

function normalizeRecognitionState(state) {
  const normalized = String(state || "WAITING").toUpperCase();
  if (normalized === "COLLECTING_FRAMES" || normalized === "BUFFERING") return "LISTENING";
  if (normalized === "RECOGNIZING" || normalized === "PROVISIONAL") return "RECOGNIZING";
  if (normalized === "WAITING" || normalized === "NO_SIGN") return "READY";
  return normalized;
}

function LiveTranslator() {
  const [reviewGloss, setReviewGloss] = useState("");
  const utterance = useRef(null);
  const frameTimes = useRef([]);
  const [profile, setProfile] = useState("default");
  const profileRef = useRef("default");
  const [history, setHistory] = useState([]);
  const [recording, setRecording] = useState(false);
  const [wholeSign,setWholeSign] = useState(false);
  const wholeSignRef = useRef(false);
  const [cameraOn, setCameraOn] = useState(false);
  // Operational mode: 'isolated' (single-sign recognition) vs 'sentence' (multi-sign sequence translation)
  const [translationMode, setTranslationMode] = useState('isolated');
  const [showVocabModal, setShowVocabModal] = useState(false);
  const [showDiagnosticsModal, setShowDiagnosticsModal] = useState(false);

  // 1. Current recognition state (READY, LISTENING, RECOGNIZING, CONFIRMED, UNCERTAIN)
  const [recognitionState, setRecognitionState] = useState("READY");

  // 2. Current buffer progress
  const [bufferProgress, setBufferProgress] = useState({ length: 0, required: 16, percentage: 0 });

  // 3. Current provisional prediction
  const [currentProvisional, setCurrentProvisional] = useState({ sign: null, confidence: 0 });

  // 4. Current confirmed sign
  const [currentConfirmed, setCurrentConfirmed] = useState({
    sign: null,
    confidence: 0,
    eventId: null,
    timestamp: null
  });

  // 5. Confirmed-sign history (list of unique confirmed sign tokens)
  const [confirmedHistory, setConfirmedHistory] = useState([]);

  // 6. Current translation (only set for the current confirmed sign window)
  const [currentTranslation, setCurrentTranslation] = useState("");

  // 7. Historical translations (list of { eventId, sign, translation, timestamp })
  const [historicalTranslations, setHistoricalTranslations] = useState([]);

  // 8. Speech status (READY, SPEAKING: "...", MUTED, ERROR)
  const [speechStatus, setSpeechStatus] = useState("READY");

  // Diagnostic and telemetry state
  const [trackingStatus, setTrackingStatus] = useState("MediaPipe Active");
  const [backendStatus, setBackendStatus] = useState("Connecting...");
  const [fps, setFps] = useState(0);
  const [approved, setApproved] = useState("");
  const [timings, setTimings] = useState({});
  const [voiceMs, setVoiceMs] = useState(null);
  const speechId = useRef(0);
  const stopVoice = useCallback(() => {
    speechId.current++;
    window.speechSynthesis?.cancel();
    setSpeechStatus("READY");
  }, []);
  useEffect(() => () => window.speechSynthesis?.cancel(), []);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [modelStatus, setModelStatus] = useState({ ready: null });
  const [topPredictions, setTopPredictions] = useState([]);
  const [rejectionReason, setRejectionReason] = useState('');
  const [cameraDiagnostics, setCameraDiagnostics] = useState({ fps: 0, handsDetected: false, poseDetected: false });

  // Refs for stateful debounce, sequence ID tracking, and speech prevention
  const wsRef = useRef(null);
  const isWsConnectedRef = useRef(false);
  const sessionIdRef = useRef(
    typeof crypto !== 'undefined' && crypto.randomUUID
      ? crypto.randomUUID()
      : `sess_${Date.now()}_${Math.random().toString(36).substring(2, 9)}`
  );
  const lastProcessedSessionIdRef = useRef(null);
  const lastProcessedSeqIdRef = useRef(0);
  const lastProcessedWindowIdRef = useRef(null);
  const lastSpokenEventIdRef = useRef(null);
  const lastConfirmedEventIdRef = useRef(null);
  const isHttpPendingRef = useRef(false);
  const lastFrameTimeRef = useRef(Date.now());
  const socketGenerationRef = useRef(0);
  const soundEnabledRef = useRef(soundEnabled);
  soundEnabledRef.current = soundEnabled;
  const translationModeRef = useRef(translationMode);
  useEffect(() => {
    translationModeRef.current = translationMode;
  }, [translationMode]);

  useEffect(() => {
    fetch(`${API_BASE_URL}/model/status`, { cache: 'no-store' })
      .then((response) => response.json())
      .then((data) => {
        setModelStatus(data);
        setBackendStatus(data.ready ? `${data.engine} • ${data.num_classes} classes` : "Model unavailable");
      })
      .catch(() => {
        setModelStatus({ ready: false, load_error: "Model status endpoint unavailable" });
        setBackendStatus("Backend unavailable");
      });
  }, []);

  const clearConfirmedState = useCallback((reason) => {
    console.log(`[LiveTranslator] Cleared confirmed state. Reason: ${reason}`);
    setCurrentConfirmed({ sign: null, confidence: 0, eventId: null, timestamp: null });
    setCurrentTranslation("");
  }, []);

  // Robust Non-blocking Speech Synthesis (strictly tied to unique event_id)
  const speakText = useCallback((text) => {
    if (!("speechSynthesis" in window)) {
      setSpeechStatus("Speech unavailable in this browser");
      return;
    }
    if (!soundEnabledRef.current || !text) {
      return;
    }
    try {
      if (window.speechSynthesis.paused) {
        window.speechSynthesis.resume();
      }
      window.speechSynthesis.cancel(); // Cancel obsolete or previous audio

      const id = ++speechId.current;
      const started = performance.now();
      const utterance = new SpeechSynthesisUtterance(text);
      const voices = window.speechSynthesis.getVoices().filter(v => v.localService && v.lang.startsWith("en"));
      utterance.voice = voices.find(v => v.lang === "en-IN") || voices[0] || null;
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      utterance.lang = utterance.voice?.lang || 'en-US';

      setSpeechStatus(`SPEAKING: "${text}"`);
      utterance.onstart = () => setVoiceMs(Math.round(performance.now() - started));
      utterance.onend = () => {
        if (speechId.current !== id) return;
        setSpeechStatus(soundEnabledRef.current ? "READY" : "MUTED");
      };
      utterance.onerror = (e) => {
        if (speechId.current !== id) return;
        console.warn("[TTS Error]", e);
        setSpeechStatus(soundEnabledRef.current ? "READY" : "MUTED");
      };

      window.speechSynthesis.speak(utterance);
    } catch (err) {
      console.warn("TTS Exception:", err);
      setSpeechStatus("READY");
    }
  }, []);

  // Documented state reset helper
  const handleUserResetSentence = useCallback(() => {
    setCurrentTranslation("");
    setTimings({});
    setRejectionReason("");
    setTopPredictions([]);
    setConfirmedHistory([]);
    setReviewGloss("");
    setHistoricalTranslations([]);
    utterance.current = null;
    setRecording(false);
    setRecognitionState("READY");
    lastSpokenEventIdRef.current = null;
    lastConfirmedEventIdRef.current = null;
    clearConfirmedState("User clicked Reset Sentence button");
    setApproved("");
    stopVoice();
    sessionIdRef.current = window.crypto?.randomUUID?.() || String(Date.now());
    lastProcessedSeqIdRef.current = 0;
    if (wsRef.current?.readyState === WebSocket.OPEN) wsRef.current.send(JSON.stringify({reset:true}));
  }, [clearConfirmedState, stopVoice]);

  const toggleUtterance = async () => {
    if (!utterance.current) {
      handleUserResetSentence();
      frameTimes.current = [];
      utterance.current = [];
      setRecording(true);
      setRecognitionState("LISTENING");
      return;
    }
    const frames = utterance.current;
    const id = sessionIdRef.current;
    utterance.current = null;
    setRecording(false);
    const begin = performance.now();
    setRecognitionState("PROCESSING");
    try {
      const video=document.querySelector("video");
      const aspect=video?.videoWidth && video?.videoHeight ? video.videoWidth/video.videoHeight : 16/9;
      const result = await fetch(`${API_BASE_URL}/${singleCapture ? "isolated" : spelling ? "spell" : "sequence"}`, {
        method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({frames,timestamps:frameTimes.current,profile,aspect})
      });
      const data = await result.json();
      if (id !== sessionIdRef.current) return;
      if (!result.ok || data.error) {
        setRejectionReason(data.error || "Capture failed");
        throw new Error(data.error || "Sequence request failed");
      }
      setTimings({roundTrip:Math.round(performance.now()-begin),recognition:data.recognition_ms});
      setRecognitionState(data.state);
      if (singleCapture) {
        setTopPredictions(data.top_predictions || []);
        setCurrentConfirmed({sign:data.glosses || null,confidence:data.confidence || 0});
      }
      // A raw continuous hypothesis must be independently reviewed before retrieval.
      setReviewGloss(spelling ? data.glosses || "" : "");
      setConfirmedHistory(data.glosses ? (spelling ? [data.glosses] : data.glosses.split(" ")) : []);
      if (data.glosses) setHistory(prev => [data.glosses,...prev].slice(0,20));
      setCurrentTranslation(data.translation);
    } catch (e) {
      setBackendStatus(e.message);
      setRecognitionState("UNCERTAIN");
    }
  };

  const reviewSequence = async () => {
    const id = sessionIdRef.current;
    const input = reviewGloss;
    if (spelling) {
      setApproved("");
      setCurrentTranslation(input);
      setRecognitionState("REVIEW");
      return;
    }
    try {
      const begin = performance.now();
      const result = await fetch(`${API_BASE_URL}/sequence/review`, {
        method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({glosses:input})
      });
      const data = await result.json();
      if (id !== sessionIdRef.current || document.getElementById("review-gloss")?.value !== input) return;
      setTimings(prev => ({...prev,translation:performance.now()-begin}));
      setRecognitionState(data.state || "UNCERTAIN");
      setApproved("");
      setCurrentTranslation(data.translation || "");
    } catch {
      setRecognitionState("UNCERTAIN");
    }
  };

  const confirmSpeech = () => {
    const text = currentTranslation.trim();
    if (!text || text === approved) return;
    setApproved(text);
    speakText(text);
  };

  // Process prediction payload from backend (shared by WebSocket and HTTP)
  const handlePredictionPayload = useCallback((data) => {
    if (!data || (data.session_id && data.session_id !== sessionIdRef.current)) return;
    if (data.error) {
      setRecognitionState("ERROR");
      setBackendStatus(`Backend error: ${data.error}`);
      return;
    }

    if (data.session_id) {
      if (lastProcessedSessionIdRef.current && data.session_id !== lastProcessedSessionIdRef.current) {
        lastProcessedSeqIdRef.current = 0;
      }
      lastProcessedSessionIdRef.current = data.session_id;
    }

    if (data.seq_id && data.seq_id <= lastProcessedSeqIdRef.current) {
      return;
    }
    if (data.seq_id) {
      lastProcessedSeqIdRef.current = data.seq_id;
    }
    if (data.window_id !== undefined && data.window_id !== null) {
      lastProcessedWindowIdRef.current = data.window_id;
    }

    setTimings({roundTrip: data.timestamp ? Math.round(performance.timeOrigin + performance.now() - data.timestamp*1000) : null,
      recognition: data.recognition_ms, translation: data.translation_ms});
    if (data.engine) {
      setBackendStatus(data.engine);
    }

    const bufLen = Number(data.buffer_length ?? data.live_diagnostics?.buffer_length ?? 0);
    const bufReq = Number(data.buffer_required ?? data.live_diagnostics?.required_frames ?? 16);
    const bufPct = Math.min(100, Math.round((bufLen / Math.max(1, bufReq)) * 100));
    setBufferProgress({ length: bufLen, required: bufReq, percentage: bufPct });

    setTopPredictions(Array.isArray(data.top_predictions) ? data.top_predictions : []);
    setRejectionReason(data.rejection_reason || '');

    const rawState = data.state || data.status || "WAITING";
    const state = normalizeRecognitionState(rawState);
    const conf = Number(data.confidence) || 0.0;
    setRecognitionState(state);

    if (state === "CONFIRMED" && !data.is_unknown && data.confirmed_sign) {
      const activeSign = data.confirmed_sign.toUpperCase();
      const translationText = data.sentence_translation || "";
      const eventId = data.event_id || `evt_${activeSign}_${Date.now()}`;

      setCurrentConfirmed({
        sign: activeSign,
        confidence: conf,
        eventId: eventId,
        timestamp: Date.now()
      });

      setCurrentProvisional({ sign: null, confidence: 0 });

      if (eventId !== lastConfirmedEventIdRef.current) {
        lastConfirmedEventIdRef.current = eventId;
        setHistory(prev => [activeSign,...prev].slice(0,20));
        setApproved("");
        setCurrentTranslation(translationText);
        setConfirmedHistory((data.raw_glosses || activeSign).toUpperCase().split(" "));
        setHistoricalTranslations((prev) => [
          ...prev.slice(-9),
          {
            eventId,
            sign: activeSign,
            translation: translationText,
            timestamp: Date.now()
          }
        ]);

      }
    } else if (state === "RECOGNIZING") {
      const provSign = data.provisional_sign ? data.provisional_sign.toUpperCase() : null;
      const validProv = provSign && provSign !== "UNKNOWN_SIGN" && provSign !== "UNCERTAIN" && provSign !== "IDLE" ? provSign : null;
      setCurrentProvisional({
        sign: validProv,
        confidence: validProv ? conf : 0
      });
    } else if (state === "UNCERTAIN") {
      setCurrentProvisional({ sign: null, confidence: 0 });
    } else if (state === "READY") {
      setCurrentProvisional({ sign: null, confidence: 0 });
    }
  }, []);

  // Establish Persistent Low-Latency WebSocket with Automatic Exponential Backoff
  useEffect(() => {
    let ws = null;
    let reconnectTimeout = null;
    let unmounted = false;
    let retryCount = 0;
    const currentGen = ++socketGenerationRef.current;

    const connectWebSocket = () => {
      if (unmounted || socketGenerationRef.current !== currentGen) return;

      try {
        ws = new WebSocket(`${WS_BASE_URL}/ws/predict`);
        wsRef.current = ws;

        ws.onopen = () => {
          if (unmounted || socketGenerationRef.current !== currentGen) {
            ws.close();
            return;
          }
          isWsConnectedRef.current = true;
          retryCount = 0;
          setBackendStatus("Live WebSocket Connected");
        };

        ws.onmessage = (event) => {
          if (unmounted || socketGenerationRef.current !== currentGen) return;
          try {
            const data = JSON.parse(event.data);
            handlePredictionPayload(data);
          } catch (err) {
            console.error("[LiveTranslator] WS parse error:", err);
          }
        };

        ws.onerror = (err) => {
          console.warn("[LiveTranslator] WS connection event:", err);
        };

        ws.onclose = () => {
          isWsConnectedRef.current = false;
          if (!unmounted && socketGenerationRef.current === currentGen) {
            const delay = Math.min(1000 * Math.pow(1.5, retryCount), 5000);
            retryCount += 1;
            setBackendStatus(`Reconnecting WebSocket (${Math.round(delay / 1000)}s)...`);
            reconnectTimeout = setTimeout(connectWebSocket, delay);
          }
        };
      } catch (e) {
        console.error("[LiveTranslator] WS instantiation error:", e);
        if (!unmounted && socketGenerationRef.current === currentGen) {
          reconnectTimeout = setTimeout(connectWebSocket, 2000);
        }
      }
    };

    connectWebSocket();

    return () => {
      unmounted = true;
      if (reconnectTimeout) clearTimeout(reconnectTimeout);
      if (ws) {
        try {
          ws.close();
        } catch {}
      }
      wsRef.current = null;
      isWsConnectedRef.current = false;
    };
  }, [handlePredictionPayload]);

  // Frame Capture Handler: Streams to WebSocket, falls back cleanly to HTTP
  const handleFrame = useCallback(async (keypoints, confidences, seqId, timestamp) => {
    const now = Date.now();
    const delta = now - lastFrameTimeRef.current;
    if (delta > 0 && delta < 3000) {
      setFps(Math.round(1000 / delta));
    }
    lastFrameTimeRef.current = now;

    if (["continuous","spelling"].includes(translationModeRef.current) ||
          (translationModeRef.current === "isolated" && wholeSignRef.current)) {
      if (utterance.current) {
        if (utterance.current.length < 300) {
          utterance.current.push(keypoints.map(([x,y]) => [x,y]));
          frameTimes.current.push(timestamp);
        }
        else {
          utterance.current = null;
          setRecording(false);
          setRecognitionState("UNCERTAIN");
          setBackendStatus("Utterance too long. Please repeat in under 300 frames.");
        }
      }
      return;
    }

    const payload = {
      keypoints,
      confidences,
      mode: translationModeRef.current,
      profile: profileRef.current,
      seq_id: seqId || 0,
      timestamp: timestamp || (now / 1000.0),
      session_id: sessionIdRef.current,
      trace_id: window.crypto?.randomUUID ? window.crypto.randomUUID() : `${Date.now()}-${seqId}`
    };

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      if (wsRef.current.bufferedAmount < 32768) wsRef.current.send(JSON.stringify(payload));
      return;
    }

    if (isHttpPendingRef.current) return;
    isHttpPendingRef.current = true;

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await response.json();
      if (data.error) setBackendStatus(`Backend error: ${data.error}`);
      if (!isWsConnectedRef.current) handlePredictionPayload(data);
    } catch {
      setRecognitionState("ERROR");
      setBackendStatus("Backend Reconnecting...");
    } finally {
      isHttpPendingRef.current = false;
    }
  }, [handlePredictionPayload]);

  const switchProfile = (next) => {
    if (profileRef.current === next) return;
    profileRef.current = next;
    setProfile(next);
    handleUserResetSentence();
  };
  const singleCapture = translationMode === "isolated" && wholeSign;
  const spelling = translationMode === "spelling";
  const sequenceMode = translationMode === "continuous" || spelling;
  const activeCatalog = singleCapture ? {...modelStatus.catalog,...modelStatus.clip_catalog} : modelStatus.catalog || {};
  const vocabulary = activeCatalog[sequenceMode ? translationMode : profile] || [];
  const baseOnly = !sequenceMode && profile === "default" && modelStatus.prototype_gate === false;
  const activeTitle = spelling ? "ISL-FS character model" : sequenceMode ? "ISL-CSLTR sequence model" :
    (singleCapture && modelStatus.clip_overrides?.[profile]?.engine) || modelStatus.profiles?.[profile]?.engine || "Connecting";
  return (
    <div className="apple-translator-root">
      {/* Sleek Cupertino/Tesla Floating Control Header */}
      <header className="apple-top-header">
        <div className="header-brand-block">
          <div className="brand-dot"></div>
          <div>
            <h1 className="apple-brand-title">ISL TRANSLATOR</h1>
            <span className="apple-brand-sub">{activeTitle}{baseOnly ? " \u00b7 Prototype filter off" : ""}</span>
          </div>
        </div>

        {/* Tesla Inspired Segmented Operational Mode Switcher */}
        <div className="tesla-segmented-pill">
          <button
            type="button"
            className={`segmented-tab ${translationMode === 'isolated' ? 'active' : ''}`}
            onClick={() => {
              setTranslationMode('isolated');
              handleUserResetSentence();
            }}
          >
            Single Sign
          </button>
          <button
            type="button"
            className={`segmented-tab ${translationMode === 'sentence' ? 'active' : ''}`}
            onClick={() => {
              setTranslationMode('sentence');
              handleUserResetSentence();
            }}
          >
            Sentence draft
          </button>
          <button type="button" className={`segmented-tab ${translationMode === 'continuous' ? 'active' : ''}`}
            disabled={!modelStatus.continuous_available} onClick={() => {
              setTranslationMode("continuous");
              handleUserResetSentence();
            }} title="Experimental CTC sequence decoding">
            {modelStatus.continuous_available ? "Continuous (lab)" : "Continuous (unavailable)"}
          </button>
          <button type="button" className={`segmented-tab ${spelling ? 'active' : ''}`}
            disabled={!modelStatus.spelling_available} onClick={() => {
              setTranslationMode("spelling");
              handleUserResetSentence();
            }}>Fingerspelling</button>
        </div>

        {/* Action Controls & Indicators */}
        <div className="header-actions-block">
          {!sequenceMode && <select aria-label="Isolated model" className="profile-select" value={profile}
            onChange={e => switchProfile(e.target.value)}>
            {Object.entries(modelStatus.profiles || {}).map(([k,p]) =>
              <option key={k} value={k}>{k==="default" ? "Base" : k==="extended" ? "INCLUDE lab" : "Hands lab"} ({p.count})</option>)}
          </select>}
          <button
            type="button"
            className="apple-pill-btn vocab-trigger"
            onClick={() => setShowVocabModal(!showVocabModal)}
          >
            {vocabulary.length || "--"} {spelling ? "characters" : "signs"}
          </button>

          <button 
            type="button"
            className={`apple-pill-btn audio-trigger ${soundEnabled ? 'active' : 'muted'}`}
            onClick={() => {
              const next = !soundEnabled;
              setSoundEnabled(next);
              if (!next && 'speechSynthesis' in window) {
                window.speechSynthesis.cancel();
              }
              setSpeechStatus(next ? "READY" : "MUTED");
            }}
          >
            <span className="audio-icon">{soundEnabled ? '🔊' : '🔇'}</span>
            <span>{soundEnabled ? 'Audio ON' : 'Muted'}</span>
          </button>
        </div>
      </header>

      {showVocabModal && <Vocabulary catalog={activeCatalog} active={sequenceMode ? translationMode : profile} onClose={() => setShowVocabModal(false)} />}

      {/* Diagnostics Drawer (Optional Clean Inspection) */}
      {showDiagnosticsModal && (
        <div className="apple-modal-overlay" onClick={() => setShowDiagnosticsModal(false)}>
          <div className="apple-modal-card diagnostics-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header-row">
              <div>
                <h3 className="modal-title">Hardware &amp; Skeletal Diagnostics</h3>
                <p className="modal-sub">Real-time landmark capture and biomechanical geometry</p>
              </div>
              <button className="modal-close-btn" onClick={() => setShowDiagnosticsModal(false)}>✕</button>
            </div>
            <p className="modal-sub">{backendStatus} | {rejectionReason || "No rejection"}</p>
            <p className="modal-sub">Buffer {bufferProgress.length}/{bufferProgress.required} | Events {historicalTranslations.length}</p>
            <p className="modal-sub">Provisional {currentProvisional.sign || "--"}</p>
            <p className="modal-sub">Candidates only | {topPredictions.map(p => p.class + " " + Math.round(p.prob*100) + "%").join(" | ")}</p>
            <div className="diagnostics-metrics-grid">
              <div className="diag-stat-card">
                <span className="diag-label">Camera FPS</span>
                <span className="diag-val">{cameraDiagnostics.fps || fps} FPS</span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Pose Landmark</span>
                <span className={`diag-val ${cameraDiagnostics.poseDetected ? 'good' : 'bad'}`}>
                  {cameraDiagnostics.poseDetected ? 'Detected' : 'Missing'}
                </span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Hands In Zone</span>
                <span className={`diag-val ${cameraDiagnostics.handsDetected ? 'good' : 'bad'}`}>
                  {cameraDiagnostics.handsDetected ? 'Active' : 'Missing'}
                </span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Left / Right / Face</span>
                <span className="diag-val">{["leftHandDetected","rightHandDetected","faceDetected"].map(k => cameraDiagnostics[k] ? "Yes" : "No").join(" / ")}</span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Landmarks / Recognition / Translation / Voice onset (ms)</span>
                <span className="diag-val">{[cameraDiagnostics.extractionLatencyMs, timings.recognition, timings.translation, voiceMs].map(x => x == null ? "--" : Math.round(x)).join(" / ")}</span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Completeness</span>
                <span className="diag-val">{cameraDiagnostics.landmarkCompleteness || '—'}</span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Pipeline Engine</span>
                <span className="diag-val">{activeTitle}</span>
                {baseOnly && <small>Private prototypes unavailable. Review predictions carefully.</small>}
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Vocabulary Support</span>
                <span className="diag-val">{vocabulary.length} labels</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Two-Column Asymmetric Cockpit: Left Hero Camera (Expanded) & Right Translation Studio */}
      <main className="apple-workspace-grid">
        {/* Left Column: Expanded User Action Cockpit */}
        <section className="apple-camera-cockpit">
          <div className="apple-camera-frame">
            {/* Native 16:9 Expansive Camera Feed with Zero Letterboxing */}
            {!cameraOn && <div className="camera-guide">
              <svg viewBox="0 0 64 64" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
                <path d="M7 21v-8q0-6 6-6h8M43 7h8q6 0 6 6v8M7 43v8q0 6 6 6h8M43 57h8q6 0 6-6v-8" />
                <circle cx="32" cy="24" r="8" /><path d="M15 48q2-12 17-12t17 12" />
              </svg>
              <strong>{spelling ? "Spell a short word" : sequenceMode ? "Sign a short phrase" :
                singleCapture ? "Capture one complete sign" : "Frame your upper body"}</strong>
              <span>{sequenceMode ? "Mark the start and finish. Check every decoded label." :
                singleCapture ? "Select Begin sign, sign once, then finish." :
                "Keep both hands and shoulders visible. Lower your hands between signs."}</span>
              {!sequenceMode && modelStatus.profiles?.extended && <button type="button"
                className="switch-study" onClick={() => switchProfile(profile==="extended" ? "default" : "extended")}>
                {profile==="extended" ? "Return to base model" :
                  `Explore INCLUDE lab (${modelStatus.profiles.extended.count} signs)`}
              </button>}
            </div>}
            {cameraOn && <CameraFeed
              onFrameCaptured={handleFrame}
              onModelStatus={setTrackingStatus}
              onFrameTelemetry={setCameraDiagnostics}
            />}

            {/* Floating Tesla/Apple HUD Elements directly on video */}
            <div className="camera-floating-hud">
              {/* Top HUD Row */}
              <div className="hud-top-bar">
                <div className="hud-pill-group">
                  <div className="hud-pill live-pill">
                    <span className="hud-pulse-dot"></span>
                    <span className="hud-text">{cameraOn ? trackingStatus : "CAMERA OFF"}</span>
                  </div>
                  <div className={`hud-pill state-pill ${recognitionState.toLowerCase()}`}>
                    <span className="hud-dot">●</span>
                    <span className="hud-text">{recognitionState}</span>
                  </div>
                </div>

                {cameraOn && <div className="hud-pill-group">
                  <div className={`hud-pill tracking-pill ${cameraDiagnostics.handsDetected ? 'active' : ''}`}>
                    <span className="hud-dot">●</span>
                    <span className="hud-text">{cameraDiagnostics.handsDetected ? 'Hands In Zone' : 'Position Hands'}</span>
                  </div>
                  <div className="hud-pill fps-pill">
                    <span className="hud-text">{fps} FPS</span>
                  </div>
                </div>}
              </div>

              {/* Bottom Dynamic Status Capsule */}
              <div className="hud-bottom-bar">
                {recognitionState === "CONFIRMED" && currentConfirmed.sign ? (
                  <div className="hud-ambient-pill confirmed">
                    <span className="hud-icon">✓</span>
                    <span className="hud-label">{currentConfirmed.sign} CONFIRMED</span>
                    {currentConfirmed.confidence > 0 && (
                      <span className="hud-meta">{(currentConfirmed.confidence * 100).toFixed(0)}%</span>
                    )}
                  </div>
                ) : recognitionState === "RECOGNIZING" ? (
                  <div className="hud-ambient-pill recognizing">
                    <span className="hud-wave-bars">
                      <span></span><span></span><span></span>
                    </span>
                    <span className="hud-label">Checking motion</span>

                  </div>
                ) : recognitionState === "LISTENING" ? (
                  <div className="hud-ambient-pill listening">
                    <span className="hud-wave-bars">
                      <span></span><span></span><span></span>
                    </span>
                    <span className="hud-label">Capturing motion</span>
                  </div>
                ) : !cameraOn ? null : !cameraDiagnostics.handsDetected ? (
                  <div className="hud-ambient-pill idle">
                    <span className="hud-icon">✋</span>
                    <span className="hud-label">{cameraOn ? "Raise hands into camera frame to sign" : "Start the camera below to sign"}</span>
                  </div>
                ) : (
                  <div className="hud-ambient-pill ready">
                    <span className="hud-icon">●</span>
                    <span className="hud-label">Ready — perform sign</span>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Minimalist Telemetry Hairline Footer */}
          <div className="camera-telemetry-hairline">
            <button className="apple-action-btn primary" onClick={() => {
              handleUserResetSentence();
              setCameraOn(!cameraOn);
              setFps(0);
              setCameraDiagnostics({});
            }}>{cameraOn ? "Stop camera" : "Start camera"}</button>
            {translationMode==="isolated" && <label className="capture-option">
              <input type="checkbox" checked={wholeSign} onChange={e=>{
                wholeSignRef.current=e.target.checked;
                setWholeSign(e.target.checked);
                handleUserResetSentence();
              }} /> Capture whole sign
            </label>}
            {(sequenceMode || singleCapture) && <button className="apple-action-btn primary" disabled={!cameraOn || recognitionState === "PROCESSING"}
              onClick={toggleUtterance}>{singleCapture ? (recording ? "Finish sign" : "Begin sign") : recording ? "Finish utterance" : "Begin utterance"}</button>}
            <div className="telemetry-tags">
              <span className="telemetry-item">ISL to English</span>
              <span className="telemetry-dot">·</span>
              <span className="telemetry-item">{sequenceMode ? "Review required" : profile==="default" ? "Base model" : "Experimental model"}</span>
              <span className="telemetry-dot">·</span>
              <span className="telemetry-item">{sequenceMode ? "Experimental CTC" : singleCapture ? "Whole sign" : "Isolated events"}</span>
              <span className="telemetry-dot">·</span>
              <span className="telemetry-item">{timings.roundTrip ?? "--"} ms {sequenceMode || singleCapture ? "after finish" : "capture to response"}</span>
            </div>
            <button
              type="button"
              className="telemetry-inspect-btn"
              onClick={() => setShowDiagnosticsModal(true)}
            >
              Hardware Stats
            </button>
          </div>
          <TrialRecorder profiles={modelStatus.profiles || {}} catalog={modelStatus.catalog || {}} cameraOn={cameraOn} />
        </section>

        {/* Right Column: Apple Translate Inspired Translation Studio */}
        <section className="apple-translation-cockpit">
          <div className="translation-studio-card">
            {/* Card Header & Controls */}
            <div className="studio-card-header">
              <span className="studio-section-label">
                {translationMode !== 'isolated' ? 'ENGLISH SENTENCE TRANSLATION' : 'ENGLISH MEANING'}
              </span>

              <div className="studio-action-pills">
                <button type="button" className="apple-action-btn primary" onClick={confirmSpeech}
                  disabled={!currentTranslation.trim() || approved === currentTranslation.trim()}>
                  {soundEnabled ? "Confirm & speak" : "Confirm"}
                </button>
                <button
                  type="button"
                  className="apple-action-btn icon-only"
                  onClick={handleUserResetSentence}
                  title="Clear sentence buffer"
                >
                  ↺
                </button>
              </div>
            </div>

            {/* Hero Translation Display (Cupertino Large Typography) */}
            <div className="studio-hero-output">
              {translationMode==="continuous" && modelStatus.sequence_validation && (
                <small className="model-warning">Research only. Validation word error rate {(100*modelStatus.sequence_validation.wer).toFixed(1)}%. The raw transcript may be unrelated to the signing.</small>
              )}
              {sequenceMode && rejectionReason && <small role="alert">{rejectionReason}</small>}
              {sequenceMode && <div className="gloss-review">
                <label htmlFor="review-gloss">{spelling ? "Experimental spelling. Check every character." :
                    "Low accuracy. Enter the checked glosses below before translation."}</label>
                <input id="review-gloss" value={reviewGloss} placeholder="Review or correct glosses"
                  onChange={e => {setReviewGloss(e.target.value);setApproved("");setCurrentTranslation("");}} />
                <button type="button" className="apple-action-btn secondary" disabled={!reviewGloss.trim()}
                  onClick={reviewSequence}>{spelling ? "Use reviewed spelling" : "Use reviewed glosses"}</button>
              </div>}
              <textarea className="translation-editor" aria-label="Review English draft"
                value={currentTranslation} onChange={e => {setCurrentTranslation(e.target.value); setApproved("");}}
                placeholder={sequenceMode ? "Begin an utterance, sign, then finish. Edit English here." : confirmedHistory.length ? "Meaning unclear. Enter your intended sentence." : "Sign one word at a time. Review English here."} />
              <small>{recognitionState === "UNCERTAIN" ? "Uncertain. Repeat or enter the intended meaning." :
                approved ? "Confirmed" : "Review before speaking | English draft"}</small>

              {/* Confirmed Sign Token Banner */}
              <div className="confirmed-token-bar">
                <span className="token-caption">{sequenceMode ? "Sequence" : "Active sign"}</span>
                <span className={`token-badge ${currentConfirmed.sign ? 'active' : ''}`}>
                  {currentConfirmed.sign || "—"}
                </span>
                {currentConfirmed.confidence > 0 && (
                  <span className="token-confidence">
                    {(currentConfirmed.confidence * 100).toFixed(1)}% match
                  </span>
                )}
              </div>
            </div>

            {/* Sentence Timeline Ribbon (in Sentence Mode) */}
            {translationMode !== 'isolated' && (
              <div className="sentence-timeline-block">
                <div className="timeline-header-row">
                  <span className="timeline-label">{sequenceMode ? "Original CTC transcript" : "Accumulated sign sequence"}</span>
                  {confirmedHistory.length > 0 && (
                    <span className="timeline-count">{confirmedHistory.length} signs</span>
                  )}
                </div>
                <div className="timeline-scroll-strip">
                  {confirmedHistory.length > 0 ? (
                    confirmedHistory.map((gloss, idx) => (
                      <React.Fragment key={`${gloss}-${idx}`}>
                        <span className="timeline-chip">{gloss}</span>
                        {idx < confirmedHistory.length - 1 && <span className="timeline-arrow">→</span>}
                      </React.Fragment>
                    ))
                  ) : (
                    <span className="timeline-empty-msg">No gestures in current sentence</span>
                  )}
                </div>
              </div>
            )}

            <details className="event-history">
              <summary>Recognition history ({history.length})</summary>
              <ol>{history.map((h,i) => <li key={i}>{h}</li>)}</ol>
              <button className="speech-replay-link" onClick={() => setHistory([])}>Clear history</button>
            </details>
            {/* Audio Speech Status Footer */}
            <div className="studio-speech-footer">
              <div className="speech-status-indicator">
                <span className={`audio-pulse-ring ${speechStatus.startsWith("SPEAKING") ? 'speaking' : soundEnabled ? 'ready' : 'muted'}`}></span>
                <span className="speech-status-text">
                  {soundEnabled ? speechStatus : "Audio speech muted"}
                </span>
              </div>
              <button className="speech-replay-link" disabled={!approved || !soundEnabled} onClick={() => speakText(approved)}>Replay</button>
              <button className="speech-replay-link" disabled={!soundEnabled || !approved} onClick={() => {
                if (window.speechSynthesis?.paused) window.speechSynthesis.resume();
                else window.speechSynthesis?.pause();
              }}>Pause / resume</button>
              <button className="speech-replay-link" onClick={stopVoice}>Stop</button>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default LiveTranslator;
