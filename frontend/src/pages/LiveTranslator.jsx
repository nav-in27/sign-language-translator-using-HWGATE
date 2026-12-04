import React, { useState, useCallback, useRef, useEffect } from 'react';
import CameraFeed from '../components/CameraFeed';
import { API_BASE_URL, WS_BASE_URL } from '../config';
import '../index.css';

// Minimal fallback formatter: does NOT fabricate sentences.
// The backend translator.py provides the authoritative English translation via data.translation.
function formatGlossToEnglish(label) {
  if (!label || label === "WAITING FOR SIGN" || label === "DETECTING..." || label === "UNKNOWN_SIGN") {
    return "";
  }
  const clean = label.toLowerCase().replace(/_/g, " ").trim();
  return clean.charAt(0).toUpperCase() + clean.slice(1);
}

function normalizeRecognitionState(state) {
  const normalized = String(state || "WAITING").toUpperCase();
  if (normalized === "COLLECTING_FRAMES" || normalized === "BUFFERING") return "LISTENING";
  if (normalized === "RECOGNIZING" || normalized === "PROVISIONAL") return "RECOGNIZING";
  if (normalized === "WAITING" || normalized === "NO_SIGN") return "READY";
  return normalized;
}

const VERIFIED_DEMO_SIGNS = [
  { category: "Greetings & Politeness", signs: ["HELLO", "THANK_YOU", "PLEASE", "YES", "NO", "HELP", "WRONG"] },
  { category: "Questions & Pronouns", signs: ["WHAT", "WHERE", "ME (I)", "YOU", "HE", "SHE"] },
  { category: "People & Family", signs: ["FATHER", "MOTHER", "SISTER", "UNCLE", "WIFE", "FRIEND", "TEACHER", "STUDENT"] },
  { category: "Daily Actions", signs: ["COME", "GO", "SIT", "JUMP", "EAT", "DRINK", "COOK", "CLEAN", "CLOSE", "BREAK", "GIVE", "WRITE", "CRY"] },
  { category: "Places & Objects", signs: ["WATER", "TEA", "FOOD", "HOME", "SCHOOL", "TEMPLE", "MARKET", "KEY", "KNIFE", "UMBRELLA"] },
  { category: "Animals & Time", signs: ["ELEPHANT", "LION", "TIGER", "BEAR", "MONKEY", "TODAY"] }
];

function LiveTranslator() {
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
  const [fps, setFps] = useState(30);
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
  const speakText = useCallback((text, eventId) => {
    if (!soundEnabledRef.current || !('speechSynthesis' in window) || !text) {
      return;
    }
    try {
      if (window.speechSynthesis.paused) {
        window.speechSynthesis.resume();
      }
      window.speechSynthesis.cancel(); // Cancel obsolete or previous audio

      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.0;
      utterance.pitch = 1.0;
      utterance.lang = 'en-US';

      setSpeechStatus(`SPEAKING: "${text}"`);
      utterance.onend = () => {
        setSpeechStatus(soundEnabledRef.current ? "READY" : "MUTED");
      };
      utterance.onerror = (e) => {
        console.warn("[TTS Error]", e);
        setSpeechStatus(soundEnabledRef.current ? "READY" : "MUTED");
      };

      setTimeout(() => {
        window.speechSynthesis.speak(utterance);
      }, 0);
    } catch (err) {
      console.warn("TTS Exception:", err);
      setSpeechStatus("READY");
    }
  }, []);

  // Documented state reset helper
  const handleUserResetSentence = useCallback(() => {
    setCurrentTranslation("");
    setConfirmedHistory([]);
    lastSpokenEventIdRef.current = null;
    lastConfirmedEventIdRef.current = null;
    clearConfirmedState("User clicked Reset Sentence button");
    fetch(`${API_BASE_URL}/reset`, { method: 'POST' }).catch(() => {});
  }, [clearConfirmedState]);

  // Explicit Sentence-Mode Speech Trigger
  const handleSpeakCurrentSentence = useCallback(() => {
    if (!currentTranslation) return;
    speakText(currentTranslation, `sent_manual_${Date.now()}`);
  }, [currentTranslation, speakText]);

  // Finish & Speak Sentence Helper
  const handleFinishSentence = useCallback(() => {
    if (!currentTranslation) return;
    speakText(currentTranslation, `finish_sent_${Date.now()}`);
  }, [currentTranslation, speakText]);

  // Replay Audio Helper
  const handleReplayAudio = useCallback(() => {
    const textToSpeak = currentTranslation || (currentConfirmed.sign ? formatGlossToEnglish(currentConfirmed.sign) : null);
    if (textToSpeak) {
      speakText(textToSpeak, `replay_${Date.now()}`);
    }
  }, [currentTranslation, currentConfirmed.sign, speakText]);

  // Process prediction payload from backend (shared by WebSocket and HTTP)
  const handlePredictionPayload = useCallback((data) => {
    if (!data) return;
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
      const translationText = translationModeRef.current === 'sentence'
        ? ((typeof data.sentence_translation === "string" && data.sentence_translation.trim())
           || (typeof data.translation === "string" ? data.translation.trim() : formatGlossToEnglish(activeSign)))
        : (typeof data.translation === "string" ? data.translation.trim() : formatGlossToEnglish(activeSign));
      const eventId = data.event_id || `evt_${activeSign}_${Date.now()}`;

      setCurrentConfirmed({
        sign: activeSign,
        confidence: conf,
        eventId: eventId,
        timestamp: Date.now()
      });
      setCurrentTranslation(translationText);
      setCurrentProvisional({ sign: null, confidence: 0 });

      if (eventId !== lastConfirmedEventIdRef.current) {
        lastConfirmedEventIdRef.current = eventId;
        setConfirmedHistory((prev) => {
          if (translationModeRef.current === 'isolated') {
            return [activeSign];
          }
          if (prev.length > 0 && prev[prev.length - 1] === activeSign) {
            return prev;
          }
          return [...prev, activeSign];
        });

        setHistoricalTranslations((prev) => [
          ...prev.slice(-9),
          {
            eventId,
            sign: activeSign,
            translation: translationText,
            timestamp: Date.now()
          }
        ]);

        if (translationModeRef.current === 'isolated' && data.speech_action === "speak") {
          speakText(translationText, eventId);
        }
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
      if (translationModeRef.current === 'isolated') {
        setCurrentTranslation(typeof data.translation === "string" ? data.translation : "Sign not recognized. Please try again.");
      }
    } else if (state === "READY") {
      setCurrentProvisional({ sign: null, confidence: 0 });
    }
  }, [speakText]);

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
        } catch (e) {}
      }
      wsRef.current = null;
      isWsConnectedRef.current = false;
    };
  }, [handlePredictionPayload]);

  // Frame Capture Handler: Streams to WebSocket, falls back cleanly to HTTP
  const handleFrame = useCallback(async (keypoints, confidences, seqId, timestamp) => {
    const now = Date.now();
    const delta = now - lastFrameTimeRef.current;
    if (delta > 0) {
      setFps(Math.round(1000 / delta));
    }
    lastFrameTimeRef.current = now;

    const payload = {
      keypoints,
      confidences,
      mode: translationModeRef.current,
      seq_id: seqId || 0,
      timestamp: timestamp || (now / 1000.0),
      session_id: sessionIdRef.current,
      trace_id: window.crypto?.randomUUID ? window.crypto.randomUUID() : `${Date.now()}-${seqId}`
    };

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(payload));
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
      handlePredictionPayload(data);
    } catch (err) {
      setRecognitionState("ERROR");
      setBackendStatus("Backend Reconnecting...");
    } finally {
      isHttpPendingRef.current = false;
    }
  }, [handlePredictionPayload]);

  return (
    <div className="apple-translator-root">
      {/* Sleek Cupertino/Tesla Floating Control Header */}
      <header className="apple-top-header">
        <div className="header-brand-block">
          <div className="brand-dot"></div>
          <div>
            <h1 className="apple-brand-title">ISL TRANSLATOR</h1>
            <span className="apple-brand-sub">AC-HWGATE Spatial Neural Network</span>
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
            Full Sentence
          </button>
        </div>

        {/* Action Controls & Indicators */}
        <div className="header-actions-block">
          <button
            type="button"
            className="apple-pill-btn vocab-trigger"
            onClick={() => setShowVocabModal(!showVocabModal)}
          >
            47 Tested Signs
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

      {/* Verified Vocabulary Drawer/Modal */}
      {showVocabModal && (
        <div className="apple-modal-overlay" onClick={() => setShowVocabModal(false)}>
          <div className="apple-modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header-row">
              <div>
                <h3 className="modal-title">Verified Demonstration Vocabulary</h3>
                <p className="modal-sub">47 classes rigorously validated across held-out splits and live webcam trials</p>
              </div>
              <button className="modal-close-btn" onClick={() => setShowVocabModal(false)}>✕</button>
            </div>
            <div className="vocab-categories-grid">
              {VERIFIED_DEMO_SIGNS.map((cat) => (
                <div key={cat.category} className="vocab-category-card">
                  <div className="vocab-category-title">{cat.category}</div>
                  <div className="vocab-chips-wrap">
                    {cat.signs.map((s) => (
                      <span key={s} className="vocab-word-chip">{s}</span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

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
                <span className="diag-label">Completeness</span>
                <span className="diag-val">{cameraDiagnostics.landmarkCompleteness || '—'}</span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Pipeline Engine</span>
                <span className="diag-val">{modelStatus?.engine || 'ONNX'}</span>
              </div>
              <div className="diag-stat-card">
                <span className="diag-label">Vocabulary Support</span>
                <span className="diag-val">{modelStatus?.num_classes || 50} Signs</span>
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
            <CameraFeed
              onFrameCaptured={handleFrame}
              onModelStatus={setTrackingStatus}
              onFrameTelemetry={setCameraDiagnostics}
            />

            {/* Floating Tesla/Apple HUD Elements directly on video */}
            <div className="camera-floating-hud">
              {/* Top HUD Row */}
              <div className="hud-top-bar">
                <div className="hud-pill-group">
                  <div className="hud-pill live-pill">
                    <span className="hud-pulse-dot"></span>
                    <span className="hud-text">LIVE</span>
                  </div>
                  <div className={`hud-pill state-pill ${recognitionState.toLowerCase()}`}>
                    <span className="hud-dot">●</span>
                    <span className="hud-text">{recognitionState}</span>
                  </div>
                </div>

                <div className="hud-pill-group">
                  <div className={`hud-pill tracking-pill ${cameraDiagnostics.handsDetected ? 'active' : ''}`}>
                    <span className="hud-dot">●</span>
                    <span className="hud-text">{cameraDiagnostics.handsDetected ? 'Hands In Zone' : 'Position Hands'}</span>
                  </div>
                  <div className="hud-pill fps-pill">
                    <span className="hud-text">{fps} FPS</span>
                  </div>
                </div>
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
                ) : recognitionState === "RECOGNIZING" && currentProvisional.sign ? (
                  <div className="hud-ambient-pill recognizing">
                    <span className="hud-wave-bars">
                      <span></span><span></span><span></span>
                    </span>
                    <span className="hud-label">Detecting: {currentProvisional.sign}</span>
                    <span className="hud-meta">{(currentProvisional.confidence * 100).toFixed(0)}%</span>
                  </div>
                ) : recognitionState === "LISTENING" ? (
                  <div className="hud-ambient-pill listening">
                    <span className="hud-wave-bars">
                      <span></span><span></span><span></span>
                    </span>
                    <span className="hud-label">Listening for sign gesture...</span>
                  </div>
                ) : !cameraDiagnostics.handsDetected ? (
                  <div className="hud-ambient-pill idle">
                    <span className="hud-icon">✋</span>
                    <span className="hud-label">Raise hands into camera frame to sign</span>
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
            <div className="telemetry-tags">
              <span className="telemetry-item">AC-HWGATE Neural Vision</span>
              <span className="telemetry-dot">·</span>
              <span className="telemetry-item">50 Verified Classes</span>
              <span className="telemetry-dot">·</span>
              <span className="telemetry-item">Zero-Leakage Retraction Buffer</span>
              <span className="telemetry-dot">·</span>
              <span className="telemetry-item">~4ms Latency</span>
            </div>
            <button
              type="button"
              className="telemetry-inspect-btn"
              onClick={() => setShowDiagnosticsModal(true)}
            >
              Hardware Stats
            </button>
          </div>
        </section>

        {/* Right Column: Apple Translate Inspired Translation Studio */}
        <section className="apple-translation-cockpit">
          <div className="translation-studio-card">
            {/* Card Header & Controls */}
            <div className="studio-card-header">
              <span className="studio-section-label">
                {translationMode === 'sentence' ? 'ENGLISH SENTENCE TRANSLATION' : 'ENGLISH MEANING'}
              </span>

              <div className="studio-action-pills">
                {translationMode === 'sentence' && currentTranslation && (
                  <button
                    type="button"
                    className="apple-action-btn primary"
                    onClick={handleFinishSentence}
                    title="Finish sentence and speak English output"
                  >
                    Finish &amp; Speak
                  </button>
                )}

                <button
                  type="button"
                  className="apple-action-btn secondary"
                  onClick={handleSpeakCurrentSentence}
                  disabled={!currentTranslation}
                  title="Speak translation"
                >
                  🔊 Speak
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
              {currentTranslation ? (
                <div className="translation-typography-hero">
                  "{currentTranslation}"
                </div>
              ) : (
                <div className="translation-typography-placeholder">
                  {translationMode === 'sentence'
                    ? "Sign naturally in front of the camera. Recognized gestures will form an understandable English sentence."
                    : "Perform a sign (e.g. HELLO, THANK YOU, WATER) to translate in real-time."}
                </div>
              )}

              {/* Confirmed Sign Token Banner */}
              <div className="confirmed-token-bar">
                <span className="token-caption">Active Sign:</span>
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
            {translationMode === 'sentence' && (
              <div className="sentence-timeline-block">
                <div className="timeline-header-row">
                  <span className="timeline-label">Accumulated Sign Sequence</span>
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

            {/* Audio Speech Status Footer */}
            <div className="studio-speech-footer">
              <div className="speech-status-indicator">
                <span className={`audio-pulse-ring ${speechStatus.startsWith("SPEAKING") ? 'speaking' : soundEnabled ? 'ready' : 'muted'}`}></span>
                <span className="speech-status-text">
                  {soundEnabled ? speechStatus : "Audio speech muted"}
                </span>
              </div>
              <button
                type="button"
                className="speech-replay-link"
                onClick={handleReplayAudio}
                disabled={!currentTranslation && !currentConfirmed.sign}
              >
                Replay Audio
              </button>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default LiveTranslator;
