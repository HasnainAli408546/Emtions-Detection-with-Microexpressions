import React, { useRef, useCallback, useEffect, useState } from "react";

/* ── Types ─────────────────────────────────────────────────────── */
interface EmotionResult {
  macro: { label: string; confidence: number; emotions: Record<string, number> };
  micro: { label: string; confidence: number; scores: Record<string, number> };
  final: { label: string; strategy: string; reason: string };
  smoothed_emotions: Record<string, number>;
  face_box: { x: number; y: number; w: number; h: number } | null;
  latency_ms: number;
}

interface HistoryEntry {
  time: number; // seconds since start
  result: EmotionResult;
}

const EMOTION_COLORS: Record<string, string> = {
  angry: "#ef4444",
  disgust: "#a855f7",
  fear: "#f59e0b",
  happy: "#22c55e",
  sad: "#3b82f6",
  surprise: "#ec4899",
  neutral: "#94a3b8",
};

const ALL_EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise"];

/* ── Component ─────────────────────────────────────────────────── */
export function WebcamPanel() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const timelineCanvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const intervalRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const startTimeRef = useRef<number>(0);

  const [active, setActive] = useState(false);
  const [status, setStatus] = useState<"idle" | "connecting" | "running" | "error">("idle");
  const [lastResult, setLastResult] = useState<EmotionResult | null>(null);
  const [fps, setFps] = useState(3);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [sessionStats, setSessionStats] = useState<{
    totalFrames: number;
    emotionCounts: Record<string, number>;
    avgLatency: number;
    avgConfidence: number;
  }>({ totalFrames: 0, emotionCounts: {}, avgLatency: 0, avgConfidence: 0 });

  const backendOrigin = import.meta.env.VITE_BACKEND_ORIGIN || "http://localhost:8000";
  const wsUrl = backendOrigin.replace(/^http/, "ws") + "/api/v1/ws/webcam";

  /* ── Update session stats whenever history changes ────────── */
  const updateStats = useCallback((hist: HistoryEntry[]) => {
    if (hist.length === 0) return;
    const counts: Record<string, number> = {};
    let totalLat = 0;
    let totalConf = 0;
    for (const h of hist) {
      const lbl = h.result.final.label;
      counts[lbl] = (counts[lbl] || 0) + 1;
      totalLat += h.result.latency_ms;
      totalConf += h.result.macro.confidence;
    }
    setSessionStats({
      totalFrames: hist.length,
      emotionCounts: counts,
      avgLatency: Math.round(totalLat / hist.length),
      avgConfidence: Math.round((totalConf / hist.length) * 10) / 10,
    });
  }, []);

  /* ── Start / Stop ─────────────────────────────────────────── */
  const start = useCallback(async () => {
    setErrorMsg(null);
    setStatus("connecting");
    setHistory([]);
    setLastResult(null);
    setSessionStats({ totalFrames: 0, emotionCounts: {}, avgLatency: 0, avgConfidence: 0 });
    startTimeRef.current = Date.now();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setStatus("running");
        setActive(true);
        intervalRef.current = window.setInterval(() => {
          sendFrame();
        }, 1000 / fps);
      };

      ws.onmessage = (ev) => {
        try {
          const data: EmotionResult = JSON.parse(ev.data);
          if ((data as any).error) return;
          setLastResult(data);
          drawOverlay(data);

          const elapsed = (Date.now() - startTimeRef.current) / 1000;
          const entry: HistoryEntry = { time: elapsed, result: data };
          setHistory((prev) => {
            const next = [...prev, entry];
            updateStats(next);
            return next;
          });
        } catch {
          /* ignore malformed */
        }
      };

      ws.onerror = () => {
        setErrorMsg("WebSocket connection error — is the backend running?");
        setStatus("error");
      };

      ws.onclose = () => {
        setActive(false);
        setStatus("idle");
      };
    } catch (err: any) {
      setErrorMsg(err?.message || "Could not access webcam");
      setStatus("error");
    }
  }, [wsUrl, fps, updateStats]);

  const stop = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    wsRef.current?.close();
    wsRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setActive(false);
    setStatus("idle");

    const ctx = canvasRef.current?.getContext("2d");
    if (ctx && canvasRef.current) {
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  }, []);

  useEffect(() => {
    return () => { stop(); };
  }, [stop]);

  /* ── Draw the emotion timeline whenever history changes ──── */
  useEffect(() => {
    drawTimeline();
  }, [history]);

  /* ── Capture a frame and send via WS ─────────────────────── */
  const sendFrame = useCallback(() => {
    const video = videoRef.current;
    const ws = wsRef.current;
    if (!video || !ws || ws.readyState !== WebSocket.OPEN) return;

    const offscreen = document.createElement("canvas");
    offscreen.width = video.videoWidth || 640;
    offscreen.height = video.videoHeight || 480;
    const ctx = offscreen.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, offscreen.width, offscreen.height);

    const dataUrl = offscreen.toDataURL("image/jpeg", 0.7);
    ws.send(dataUrl);
  }, []);

  /* ── Draw bounding box + emotion bars on canvas overlay ──── */
  const drawOverlay = useCallback((result: EmotionResult) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    canvas.width = vw;
    canvas.height = vh;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, vw, vh);

    const finalColor = EMOTION_COLORS[result.final.label.toLowerCase()] || "#22c55e";

    if (result.face_box) {
      const { x, y, w, h } = result.face_box;

      // ── Face bounding box ────────────────────────────
      ctx.strokeStyle = finalColor;
      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, w, h);

      // Corner accents for a nicer look
      const corner = 14;
      ctx.lineWidth = 4;
      ctx.strokeStyle = finalColor;
      ctx.beginPath(); ctx.moveTo(x, y + corner); ctx.lineTo(x, y); ctx.lineTo(x + corner, y); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x + w - corner, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + corner); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x, y + h - corner); ctx.lineTo(x, y + h); ctx.lineTo(x + corner, y + h); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x + w - corner, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - corner); ctx.stroke();

      // ── Label badge above face box ───────────────────
      const label = result.final.label;
      const confStr = `${result.macro.confidence.toFixed(0)}%`;
      ctx.font = "bold 15px Inter, system-ui, sans-serif";
      const labelW = ctx.measureText(`${label}  ${confStr}`).width + 16;
      const badgeH = 26;
      const badgeX = x;
      const badgeY = y - badgeH - 4;

      ctx.fillStyle = finalColor;
      roundRect(ctx, badgeX, badgeY, labelW, badgeH, 6);
      ctx.fill();

      ctx.fillStyle = "#fff";
      ctx.fillText(`${label}  ${confStr}`, badgeX + 8, badgeY + 18);

      // ── Emotion probability bars to the right of face ─
      const barX = x + w + 10;
      const barMaxW = Math.min(140, vw - barX - 10);
      if (barMaxW > 40) {
        const sorted = Object.entries(result.smoothed_emotions || result.macro.emotions)
          .sort((a, b) => b[1] - a[1]);
        const barH = 12;
        const barGap = 3;

        sorted.forEach(([emotion, value], i) => {
          const by = y + i * (barH + barGap);
          if (by + barH > vh - 10) return;

          // Bar background
          ctx.fillStyle = "rgba(0,0,0,0.4)";
          roundRect(ctx, barX, by, barMaxW, barH, 3);
          ctx.fill();

          // Bar fill
          const fillW = Math.max((Math.min(value, 100) / 100) * barMaxW, 1);
          ctx.fillStyle = EMOTION_COLORS[emotion] || "#64748b";
          roundRect(ctx, barX, by, fillW, barH, 3);
          ctx.fill();

          // Emotion label
          ctx.fillStyle = "#fff";
          ctx.font = "10px Inter, system-ui, sans-serif";
          ctx.fillText(`${emotion} ${value.toFixed(0)}%`, barX + 4, by + 10);
        });
      }

      // ── Micro model label below face box ─────────────
      if (result.micro.label !== "unknown") {
        const microLabel = `Micro: ${result.micro.label} (${result.micro.confidence.toFixed(0)}%)`;
        ctx.font = "12px Inter, system-ui, sans-serif";
        const mlw = ctx.measureText(microLabel).width + 12;
        const mlX = x;
        const mlY = y + h + 6;
        ctx.fillStyle = "rgba(0,0,0,0.6)";
        roundRect(ctx, mlX, mlY, mlw, 20, 4);
        ctx.fill();
        ctx.fillStyle = "#e0e7ff";
        ctx.fillText(microLabel, mlX + 6, mlY + 14);
      }
    } else {
      // No face detected indicator
      ctx.fillStyle = "rgba(239, 68, 68, 0.8)";
      roundRect(ctx, 10, 10, 170, 28, 6);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 13px Inter, system-ui, sans-serif";
      ctx.fillText("No face detected", 20, 28);
    }

    // ── Latency info (top-right corner) ─────────────────
    const infoText = `${result.latency_ms}ms`;
    ctx.font = "12px Inter, system-ui, sans-serif";
    const infoW = ctx.measureText(infoText).width + 12;
    ctx.fillStyle = "rgba(0,0,0,0.5)";
    roundRect(ctx, vw - infoW - 8, 8, infoW, 20, 4);
    ctx.fill();
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(infoText, vw - infoW - 2, 22);
  }, []);

  /* ── Draw an emotion timeline on a separate canvas ───────── */
  const drawTimeline = useCallback(() => {
    const canvas = timelineCanvasRef.current;
    if (!canvas || history.length < 2) return;

    const W = canvas.clientWidth * (window.devicePixelRatio || 1);
    const H = canvas.clientHeight * (window.devicePixelRatio || 1);
    canvas.width = W;
    canvas.height = H;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(window.devicePixelRatio || 1, window.devicePixelRatio || 1);

    const dW = canvas.clientWidth;
    const dH = canvas.clientHeight;
    ctx.clearRect(0, 0, dW, dH);

    // Background
    ctx.fillStyle = "#f8fafc";
    roundRect(ctx, 0, 0, dW, dH, 8);
    ctx.fill();

    const data = history.slice(-60);
    const pad = { top: 22, right: 14, bottom: 24, left: 44 };
    const plotW = dW - pad.left - pad.right;
    const plotH = dH - pad.top - pad.bottom;

    const t0 = data[0].time;
    const t1 = data[data.length - 1].time;
    const tRange = Math.max(t1 - t0, 1);

    // Grid lines
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (let pct = 0; pct <= 100; pct += 25) {
      const gy = pad.top + plotH - (pct / 100) * plotH;
      ctx.beginPath();
      ctx.moveTo(pad.left, gy);
      ctx.lineTo(pad.left + plotW, gy);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px Inter, system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`${pct}%`, pad.left - 4, gy + 4);
    }

    // X axis labels
    ctx.textAlign = "center";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px Inter, system-ui, sans-serif";
    ctx.fillText(`${Math.floor(t0)}s`, pad.left, dH - 6);
    ctx.fillText(`${Math.floor(t1)}s`, pad.left + plotW, dH - 6);
    if (data.length > 4) {
      const midT = Math.floor((t0 + t1) / 2);
      ctx.fillText(`${midT}s`, pad.left + plotW / 2, dH - 6);
    }

    // Draw a line for each emotion
    for (const emotion of ALL_EMOTIONS) {
      ctx.strokeStyle = EMOTION_COLORS[emotion] || "#64748b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;

      for (const d of data) {
        const emos = d.result.smoothed_emotions || d.result.macro.emotions;
        const val = emos[emotion] ?? 0;
        const px = pad.left + ((d.time - t0) / tRange) * plotW;
        const py = pad.top + plotH - (val / 100) * plotH;
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
    }

    // Legend at top
    ctx.font = "10px Inter, system-ui, sans-serif";
    ctx.textAlign = "left";
    let lx = pad.left;
    for (const emotion of ALL_EMOTIONS) {
      ctx.fillStyle = EMOTION_COLORS[emotion] || "#64748b";
      ctx.fillRect(lx, 5, 8, 8);
      ctx.fillStyle = "#334155";
      ctx.fillText(emotion, lx + 11, 13);
      lx += ctx.measureText(emotion).width + 22;
    }
  }, [history]);

  /* ── Session dominant ────────────────────────────────────── */
  const dominantSession = React.useMemo(() => {
    if (sessionStats.totalFrames === 0) return null;
    let best = "";
    let bestCount = 0;
    for (const [emotion, count] of Object.entries(sessionStats.emotionCounts)) {
      if (count > bestCount) { best = emotion; bestCount = count; }
    }
    return { emotion: best, count: bestCount, pct: Math.round((bestCount / sessionStats.totalFrames) * 100) };
  }, [sessionStats]);

  /* ── UI ───────────────────────────────────────────────────── */
  return (
    <div className="webcam-panel">
      {/* ── Row 1: Video + Real-time Results ──────────── */}
      <div className="webcam-main-row">
        {/* Left: Video feed with overlays */}
        <div className="webcam-video-container card">
          <h2>Live Webcam Feed</h2>
          <div className="webcam-video-wrapper">
            <video ref={videoRef} autoPlay playsInline muted className="webcam-video" />
            <canvas ref={canvasRef} className="webcam-overlay-canvas" />
            {status === "idle" && !lastResult && (
              <div className="webcam-placeholder">
                <span className="webcam-icon">📷</span>
                <p>Click <strong>Start Webcam</strong> to begin real-time emotion analysis</p>
              </div>
            )}
          </div>

          <div className="webcam-controls">
            <label className="webcam-fps-label">
              Capture FPS:
              <select
                value={fps}
                onChange={(e) => setFps(Number(e.target.value))}
                disabled={active}
                className="webcam-fps-select"
              >
                <option value={1}>1 fps</option>
                <option value={2}>2 fps</option>
                <option value={3}>3 fps</option>
                <option value={5}>5 fps</option>
              </select>
            </label>

            {!active ? (
              <button className="btn webcam-start-btn" onClick={start} disabled={status === "connecting"}>
                {status === "connecting" ? "Connecting…" : "▶  Start Webcam"}
              </button>
            ) : (
              <button className="btn webcam-stop-btn" onClick={stop}>
                ■  Stop
              </button>
            )}
          </div>

          {errorMsg && <div className="error">{errorMsg}</div>}
        </div>

        {/* Right: Live results panel */}
        <div className="webcam-results-col">
          {/* Final resolved emotion – large card */}
          <div className="card metric-card webcam-final-card">
            <h3>Resolved Emotion</h3>
            <strong
              className="metric-value"
              style={{ color: EMOTION_COLORS[lastResult?.final.label.toLowerCase() ?? ""] || undefined }}
            >
              {lastResult?.final.label ?? "—"}
            </strong>
            {lastResult && (
              <p className="webcam-strategy">
                {lastResult.final.strategy} &bull; {lastResult.final.reason}
              </p>
            )}
          </div>

          {/* Macro + Micro side by side */}
          <div className="webcam-model-row">
            <div className="card metric-card">
              <h3>Macro (DeepFace)</h3>
              <strong className="metric-value">{lastResult?.macro.label ?? "—"}</strong>
              <p>{lastResult ? `${lastResult.macro.confidence.toFixed(1)}%` : ""}</p>
            </div>
            <div className="card metric-card">
              <h3>Micro (ResNet18)</h3>
              <strong className="metric-value">{lastResult?.micro.label ?? "—"}</strong>
              <p>{lastResult ? `${lastResult.micro.confidence.toFixed(1)}%` : ""}</p>
            </div>
          </div>

          {/* Emotion probability bars (smoothed) */}
          {lastResult && Object.keys(lastResult.smoothed_emotions).length > 0 && (
            <div className="card webcam-bars-card">
              <h3>Emotion Probabilities (Combined)</h3>
              <div className="webcam-bars">
                {Object.entries(lastResult.smoothed_emotions)
                  .filter(([emotion]) => emotion.toLowerCase() !== "neutral")
                  .sort((a, b) => b[1] - a[1])
                  .map(([emotion, value]) => (
                    <div key={emotion} className="webcam-bar-row">
                      <span className="webcam-bar-label">{emotion}</span>
                      <div className="webcam-bar-track">
                        <div
                          className="webcam-bar-fill"
                          style={{
                            width: `${Math.min(value, 100)}%`,
                            background: EMOTION_COLORS[emotion] || "#64748b",
                          }}
                        />
                      </div>
                      <span className="webcam-bar-value">{value.toFixed(1)}%</span>
                    </div>
                  ))}
              </div>
            </div>
          )}

          {/* Latency info */}
          {status === "running" && lastResult && (
            <div className="webcam-info-row">
              <span>Latency: <strong>{lastResult.latency_ms}ms</strong></span>
              <span>Frames: <strong>{sessionStats.totalFrames}</strong></span>
            </div>
          )}
        </div>
      </div>

      {/* ── Row 2: Emotion Timeline ──────────────────── */}
      {history.length >= 2 && (
        <div className="card webcam-timeline-card">
          <h2>Live Emotion Timeline</h2>
          <p className="webcam-timeline-sub">Real-time emotion probabilities over time (last 60 samples)</p>
          <canvas
            ref={timelineCanvasRef}
            className="webcam-timeline-canvas"
          />
        </div>
      )}

      {/* ── Row 3: Session Summary ───────────────────── */}
      {sessionStats.totalFrames > 0 && (
        <div className="webcam-session-row">
          <div className="card metric-card webcam-session-stat">
            <h3>Session Dominant</h3>
            <strong
              className="metric-value"
              style={{ color: EMOTION_COLORS[dominantSession?.emotion.toLowerCase() ?? ""] }}
            >
              {dominantSession?.emotion ?? "—"}
            </strong>
            <p>{dominantSession ? `${dominantSession.pct}% of frames` : ""}</p>
          </div>

          <div className="card metric-card webcam-session-stat">
            <h3>Frames Analyzed</h3>
            <strong className="metric-value">{sessionStats.totalFrames}</strong>
            <p>Avg latency: {sessionStats.avgLatency}ms</p>
          </div>

          <div className="card metric-card webcam-session-stat">
            <h3>Avg Confidence</h3>
            <strong className="metric-value">{sessionStats.avgConfidence}%</strong>
            <p>Macro model average</p>
          </div>

          {/* Session emotion distribution */}
          <div className="card webcam-session-dist">
            <h3>Session Distribution</h3>
            <div className="webcam-bars">
              {Object.entries(sessionStats.emotionCounts)
                .sort((a, b) => b[1] - a[1])
                .map(([emotion, count]) => {
                  const pct = Math.round((count / sessionStats.totalFrames) * 100);
                  return (
                    <div key={emotion} className="webcam-bar-row">
                      <span className="webcam-bar-label">{emotion}</span>
                      <div className="webcam-bar-track">
                        <div
                          className="webcam-bar-fill"
                          style={{
                            width: `${pct}%`,
                            background: EMOTION_COLORS[emotion.toLowerCase()] || "#64748b",
                          }}
                        />
                      </div>
                      <span className="webcam-bar-value">{pct}% ({count})</span>
                    </div>
                  );
                })}
            </div>
          </div>
        </div>
      )}

      {/* ── Row 4: Analysis Log ──────────────────────── */}
      {history.length > 0 && (
        <div className="card webcam-log-card">
          <h2>Analysis Log</h2>
          <div className="webcam-log-scroll">
            <table className="webcam-log-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Final Emotion</th>
                  <th>Macro</th>
                  <th>Micro</th>
                  <th>Confidence</th>
                  <th>Latency</th>
                  <th>Strategy</th>
                </tr>
              </thead>
              <tbody>
                {[...history].reverse().slice(0, 50).map((h, i) => (
                  <tr key={i}>
                    <td>{h.time.toFixed(1)}s</td>
                    <td>
                      <span
                        className="webcam-log-badge"
                        style={{ background: EMOTION_COLORS[h.result.final.label.toLowerCase()] || "#64748b" }}
                      >
                        {h.result.final.label}
                      </span>
                    </td>
                    <td>{h.result.macro.label}</td>
                    <td>{h.result.micro.label}</td>
                    <td>{h.result.macro.confidence.toFixed(1)}%</td>
                    <td>{h.result.latency_ms}ms</td>
                    <td className="webcam-log-reason">{h.result.final.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

/* ── Canvas rounded-rect helper (cross-browser) ─────────────── */
function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, w: number, h: number, r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}
