import React, { useRef, useEffect, useState } from 'react';

const CameraFeed = ({ onFrameCaptured, onModelStatus, onFrameTelemetry }) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const frameSeqIdRef = useRef(0);
  const lastFrameTimestampRef = useRef(0);
  const sendStartTimeRef = useRef(0);
  const [isStreaming, setIsStreaming] = useState(false);

  const get133Keypoints = (results) => {
    let keypoints = [];
    let confidences = [];
    
    // 1. Pose (33)
    if (results.poseLandmarks) {
      for (let i=0; i<33; i++) {
        const lm = results.poseLandmarks[i];
        keypoints.push([lm.x, lm.y, lm.z || 0.0]);
        confidences.push([lm.visibility ?? 1.0]);
      }
    } else {
      for (let i=0; i<33; i++) { keypoints.push([0, 0, 0]); confidences.push([0]); }
    }
    
    // 2. Left Hand (21)
    if (results.leftHandLandmarks) {
      for (let i=0; i<21; i++) {
        const lm = results.leftHandLandmarks[i];
        keypoints.push([lm.x, lm.y, lm.z || 0.0]);
        confidences.push([1.0]);
      }
    } else {
      for (let i=0; i<21; i++) { keypoints.push([0, 0, 0]); confidences.push([0]); }
    }
    
    // 3. Right Hand (21)
    if (results.rightHandLandmarks) {
      for (let i=0; i<21; i++) {
        const lm = results.rightHandLandmarks[i];
        keypoints.push([lm.x, lm.y, lm.z || 0.0]);
        confidences.push([1.0]);
      }
    } else {
      for (let i=0; i<21; i++) { keypoints.push([0, 0, 0]); confidences.push([0]); }
    }
    
    // 4. Face (58)
    if (results.faceLandmarks) {
      for (let i=0; i<58; i++) {
        const lm = results.faceLandmarks[i];
        keypoints.push([lm.x, lm.y, lm.z || 0.0]);
        confidences.push([1.0]);
      }
    } else {
      for (let i=0; i<58; i++) { keypoints.push([0, 0, 0]); confidences.push([0]); }
    }
    
    return { keypoints, confidences };
  };

  useEffect(() => {
    let camera = null;
    let holistic = null;
    let mounted = true;
    let isProcessing = false;
    
    // Wait for globals to load from CDN
    const checkGlobals = setInterval(() => {
      if (!mounted) {
        clearInterval(checkGlobals);
        return;
      }
      if (window.Holistic && window.Camera) {
        clearInterval(checkGlobals);
        startMediaPipe();
      }
    }, 100);

    const startMediaPipe = () => {
      if (!mounted) return;
      try {
        holistic = new window.Holistic({locateFile: (file) => {
          return `/mediapipe/holistic/${file}`;
        }});
        
        holistic.setOptions({
          modelComplexity: 1,
          smoothLandmarks: true,
          enableSegmentation: false,
          smoothSegmentation: false,
          refineFaceLandmarks: false,
          minDetectionConfidence: 0.45,
          minTrackingConfidence: 0.45
        });
        
        holistic.onResults((results) => {
          if (!mounted) return;
          if (onModelStatus) onModelStatus("MediaPipe Active");
          
          if (!canvasRef.current) return;
          const canvas = canvasRef.current;
          if (results.image && (canvas.width !== results.image.width || canvas.height !== results.image.height)) {
            canvas.width = results.image.width;
            canvas.height = results.image.height;
          }
          const canvasCtx = canvas.getContext('2d');
          canvasCtx.save();
          canvasCtx.clearRect(0, 0, canvas.width, canvas.height);
          
          // Draw high-resolution video frame
          canvasCtx.drawImage(results.image, 0, 0, canvas.width, canvas.height);
          
          // Apple/Tesla Minimalist Spatial Vector Overlays
          // 1. Upper Body Pose: Clean ice-silver vector lines (Shoulders & Arms ONLY - face kept 100% clean, no facial dots)
          if (results.poseLandmarks) {
            const pl = results.poseLandmarks;
            const w = canvas.width;
            const h = canvas.height;
            
            // Upper body joint pairs: shoulders and arms
            const upperBodyPairs = [
              [11, 12], // shoulder line
              [11, 13], // left shoulder to elbow
              [13, 15], // left elbow to wrist
              [12, 14], // right shoulder to elbow
              [14, 16], // right elbow to wrist
            ];
            
            canvasCtx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
            canvasCtx.lineWidth = 2.5;
            canvasCtx.lineCap = 'round';
            canvasCtx.lineJoin = 'round';

            for (const [i, j] of upperBodyPairs) {
              const p1 = pl[i];
              const p2 = pl[j];
              if (p1 && p2 && (p1.visibility === undefined || p1.visibility > 0.4) && (p2.visibility === undefined || p2.visibility > 0.4)) {
                canvasCtx.beginPath();
                canvasCtx.moveTo(p1.x * w, p1.y * h);
                canvasCtx.lineTo(p2.x * w, p2.y * h);
                canvasCtx.stroke();
              }
            }

            // Draw upper body joint dots (11..16 only, ZERO facial dots or eye marks)
            canvasCtx.fillStyle = 'rgba(255, 255, 255, 0.9)';
            for (const idx of [11, 12, 13, 14, 15, 16]) {
              const pt = pl[idx];
              if (pt && (pt.visibility === undefined || pt.visibility > 0.4)) {
                canvasCtx.beginPath();
                canvasCtx.arc(pt.x * w, pt.y * h, 3.5, 0, 2 * Math.PI);
                canvasCtx.fill();
              }
            }
          }
          // 2. Left Hand: Tesla Autopilot precision vector (Cyan/Electric Blue with Emerald tips)
          if (results.leftHandLandmarks && window.drawConnectors) {
            window.drawConnectors(canvasCtx, results.leftHandLandmarks, window.HAND_CONNECTIONS, {
              color: 'rgba(56, 189, 248, 0.85)',
              lineWidth: 2
            });
            window.drawLandmarks(canvasCtx, results.leftHandLandmarks, {
              color: '#34D399',
              fillColor: '#34D399',
              lineWidth: 1.5,
              radius: 2.5
            });
          }
          // 3. Right Hand: Tesla Autopilot precision vector (Cyan/Electric Blue with Emerald tips)
          if (results.rightHandLandmarks && window.drawConnectors) {
            window.drawConnectors(canvasCtx, results.rightHandLandmarks, window.HAND_CONNECTIONS, {
              color: 'rgba(56, 189, 248, 0.85)',
              lineWidth: 2
            });
            window.drawLandmarks(canvasCtx, results.rightHandLandmarks, {
              color: '#34D399',
              fillColor: '#34D399',
              lineWidth: 1.5,
              radius: 2.5
            });
          }
          
          canvasCtx.restore();
          
          // Send keypoints to parent for backend inference with monotonic sequence ID & timestamp
          const { keypoints, confidences } = get133Keypoints(results);
          frameSeqIdRef.current += 1;
          const timestamp = (performance.timeOrigin + sendStartTimeRef.current) / 1000;
          const frameIntervalMs = lastFrameTimestampRef.current ? (timestamp * 1000) - lastFrameTimestampRef.current : 0;
          lastFrameTimestampRef.current = timestamp * 1000;

          const extractTimeMs = Math.round(performance.now() - sendStartTimeRef.current);
          let missingCount = 0;
          if (!results.poseLandmarks) missingCount += 33;
          if (!results.leftHandLandmarks) missingCount += 21;
          if (!results.rightHandLandmarks) missingCount += 21;
          if (!results.faceLandmarks) missingCount += 58;
          const completeness = Math.round(((133 - missingCount) / 133) * 100);

          let avgVisibility = 0;
          if (results.poseLandmarks && results.poseLandmarks.length > 0) {
            avgVisibility = results.poseLandmarks.reduce((acc, p) => acc + (p.visibility || 0), 0) / results.poseLandmarks.length;
          }

          const hasPose = Boolean(results.poseLandmarks);
          const hasLeftHand = Boolean(results.leftHandLandmarks);
          const hasRightHand = Boolean(results.rightHandLandmarks);
          const hasHands = Boolean(hasLeftHand || hasRightHand);
          const isComplete = hasPose && hasHands;

          if (onFrameTelemetry) {
            onFrameTelemetry({
              seqId: frameSeqIdRef.current,
              timestamp,
              fps: frameIntervalMs > 0 ? Math.round(1000 / frameIntervalMs) : 0,
              poseDetected: hasPose,
              faceDetected: Boolean(results.faceLandmarks),
              leftHandDetected: hasLeftHand,
              rightHandDetected: hasRightHand,
              handsDetected: hasHands,
              landmarkVisibility: (avgVisibility * 100).toFixed(1) + "%",
              landmarkCompleteness: completeness + "%",
              missingLandmarksCount: missingCount,
              extractionLatencyMs: extractTimeMs > 0 ? extractTimeMs : null,
              isSkeletonComplete: isComplete,
              trackingConfidence: hasHands ? "Hands tracked" : hasPose ? "Pose only" : "No landmarks"
            });
          }
          
          // Send keypoints whenever tracking has keypoint data
          onFrameCaptured(keypoints, confidences, frameSeqIdRef.current, timestamp);
        });

        if (videoRef.current && mounted) {
          camera = new window.Camera(videoRef.current, {
            onFrame: async () => {
              if (!mounted || !videoRef.current || isProcessing) return;
              isProcessing = true;
              try {
                sendStartTimeRef.current = performance.now();
                await holistic.send({image: videoRef.current});
              } catch {
                // Ignore transient frame errors
              } finally {
                isProcessing = false;
              }
            },
            width: 640,
            height: 360
          });
          
          camera.start().then(() => {
            if (mounted) setIsStreaming(true); else camera.stop();
          }).catch((camErr) => {
            console.error("Camera start error:", camErr);
            if (onModelStatus) onModelStatus("Camera Error");
          });
        }
      } catch (initErr) {
        console.error("MediaPipe initialization error:", initErr);
        if (onModelStatus) onModelStatus("MediaPipe Error");
      }
    };

    return () => {
      mounted = false;
      clearInterval(checkGlobals);
      if (camera) {
        try { camera.stop(); } catch {}
      }
      if (holistic) {
        try { holistic.close(); } catch {}
      }
    };
  }, [onFrameCaptured, onFrameTelemetry, onModelStatus]);

  return (
    <div className="camera-container">
      {/* Hidden original video feed */}
      <video 
        ref={videoRef} 
        style={{ display: 'none' }}
      />
      
      {/* Visible high-res canvas with skeletal drawing */}
      <canvas 
        ref={canvasRef} 
        width={1280} 
        height={720} 
        className="main-camera-canvas"
      />
      {!isStreaming && (
        <div className="camera-loading-overlay">
          <div className="apple-spinner"></div>
          <p className="loading-text">Initializing Vision Pipeline...</p>
        </div>
      )}
    </div>
  );
};

export default CameraFeed;

