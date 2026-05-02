"""WebSocket endpoint for real-time webcam emotion analysis.

The frontend captures webcam frames via getUserMedia(), encodes them as
base64 JPEG, and sends them over the WebSocket.  The backend runs
DeepFace (macro) + micro model + SmartWeightedConflictResolver on each
received frame and sends the result back as JSON.

Protocol
--------
Client → Server:  base64-encoded JPEG bytes  (text message)
Server → Client:  JSON with analysis results  (text message)
"""

from __future__ import annotations

import base64
import io
import json
import logging
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from deepface import DeepFace

from app.services.factory import build_micro_analyzer, build_conflict_resolver
from app.models.schemas import ModelPrediction
from app.core.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# ── Micro-model singleton (loaded once, reused across connections) ────
_micro_analyzer = None
_conflict_resolver = None

_NEGATIVE_MACRO_EMOTIONS = {"angry", "disgust", "fear", "sad"}


def _get_micro():
    global _micro_analyzer
    if _micro_analyzer is None:
        _micro_analyzer = build_micro_analyzer()
    return _micro_analyzer


def _get_conflict_resolver():
    global _conflict_resolver
    if _conflict_resolver is None:
        _conflict_resolver = build_conflict_resolver()
    return _conflict_resolver


def _map_micro_label(micro_label: str, macro_emotions: dict[str, float] | None = None) -> str:
    label = micro_label.lower()
    if label == "neutral":
        return "neutral"
    if label == "positive":
        return "happy"
    if label == "surprise":
        return "surprise"
    if macro_emotions:
        neg = {k: v for k, v in macro_emotions.items() if k.lower() in _NEGATIVE_MACRO_EMOTIONS}
        if neg:
            return max(neg, key=lambda k: neg[k])
    return "sad"


def _decode_frame(data: str) -> np.ndarray:
    """Decode a base64-encoded JPEG/PNG into a BGR numpy array."""
    # Strip optional data-URI prefix  (e.g. "data:image/jpeg;base64,")
    if "," in data[:80]:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image")
    return img


@router.websocket("/ws/webcam")
async def webcam_ws(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket webcam connection accepted")

    # Pre-build the DeepFace emotion model once to avoid cold-start lag
    try:
        DeepFace.build_model(task="facial_attribute", model_name="Emotion")
    except Exception:
        pass

    micro = _get_micro()
    resolver = _get_conflict_resolver()

    # Smoothing buffer – sliding window of recent emotion dicts
    SMOOTHING_WINDOW = 5
    emotion_buffer: deque[dict[str, float]] = deque(maxlen=SMOOTHING_WINDOW)

    try:
        while True:
            # Receive base64 frame from client
            raw_msg = await websocket.receive_text()

            t0 = time.perf_counter()
            try:
                frame = _decode_frame(raw_msg)
            except Exception as exc:
                await websocket.send_json({"error": f"decode failed: {exc}"})
                continue

            # ── MACRO: DeepFace on the full frame ──────────────────
            macro_emotions: Dict[str, float] = {}
            macro_dominant = "unknown"
            macro_confidence = 0.0
            face_box: Optional[Dict[str, int]] = None

            try:
                results = DeepFace.analyze(
                    img_path=frame,
                    actions=["emotion"],
                    detector_backend="opencv",
                    enforce_detection=False,
                    silent=True,
                )
                if isinstance(results, list) and results:
                    dem = results[0]
                elif isinstance(results, dict):
                    dem = results
                else:
                    dem = {}

                macro_emotions = dem.get("emotion", {})
                macro_dominant = dem.get("dominant_emotion", "unknown")
                macro_confidence = float(macro_emotions.get(macro_dominant, 0.0))

                # Extract face bounding box
                region = dem.get("region", {})
                if region:
                    face_box = {
                        "x": int(region.get("x", 0)),
                        "y": int(region.get("y", 0)),
                        "w": int(region.get("w", 0)),
                        "h": int(region.get("h", 0)),
                    }
            except Exception as exc:
                logger.warning("DeepFace analysis error: %s", exc)

            # ── MICRO: micro model on the same frame ───────────────
            micro_label = "unknown"
            micro_confidence = 0.0
            micro_scores: Dict[str, float] = {}

            try:
                # Save frame to a temp file for the micro analyzer
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                cv2.imwrite(tmp.name, frame)
                tmp.close()

                micro_result = micro.analyze_frames([Path(tmp.name)])
                if micro_result.status == "ok":
                    micro_label = micro_result.label
                    micro_confidence = micro_result.confidence
                    micro_scores = dict(micro_result.scores)

                # ── Calibration: mild dampen negative bias, mild boost positive ──
                _CALIB = {"negative": 0.80, "positive": 1.25}
                if micro_scores:
                    micro_scores = {k: v * _CALIB.get(k, 1.0) for k, v in micro_scores.items()}
                    cal_total = sum(micro_scores.values()) or 1.0
                    micro_scores = {k: v / cal_total for k, v in micro_scores.items()}
                    micro_label = max(micro_scores, key=lambda k: micro_scores[k])
                    micro_confidence = micro_scores[micro_label]

                Path(tmp.name).unlink(missing_ok=True)
            except Exception as exc:
                logger.warning("Micro analysis error: %s", exc)

            # ── Conflict resolution ────────────────────────────────
            macro_pred = ModelPrediction(
                label=macro_dominant,
                confidence=macro_confidence,
                scores={k: round(float(v), 3) for k, v in macro_emotions.items()},
                status="ok" if macro_emotions else "unavailable",
                provider="deepface",
            )
            micro_pred = ModelPrediction(
                label=micro_label,
                confidence=micro_confidence,
                scores=micro_scores,
                status="ok" if micro_scores else "unavailable",
                provider="micro",
            )

            try:
                resolution = resolver.resolve(macro_pred, micro_pred)
                final_label = resolution.final_label
                strategy = resolution.strategy
                reason = resolution.reason
            except Exception:
                final_label = macro_dominant
                strategy = "fallback"
                reason = "Resolver error, using macro"

            # ── Neutral override (same logic as pipeline) ──────────
            if final_label.lower() == "neutral" and micro_label != "unknown":
                final_label = _map_micro_label(micro_label, macro_emotions)
                reason = f"neutral overridden by micro → {final_label}"

            # ── Combined probabilities (macro + micro, no neutral) ──
            macro_w = settings.macro_weight
            micro_w = settings.micro_weight

            # Non-neutral macro emotions
            non_neutral_macro = {k: float(v) for k, v in macro_emotions.items()
                                 if k.lower() != "neutral"}
            nn_total = sum(non_neutral_macro.values()) or 1.0

            combined: Dict[str, float] = {}

            if macro_dominant.lower() == "neutral":
                # When macro is neutral, normalise non-neutral macro emotions
                # then blend with micro — same approach as the conflict resolver
                for k, v in non_neutral_macro.items():
                    combined[k] = (v / nn_total) * macro_w

                if micro_scores:
                    for micro_lbl, micro_val in micro_scores.items():
                        mapped = _map_micro_label(micro_lbl, macro_emotions)
                        combined[mapped] = combined.get(mapped, 0.0) + float(micro_val) * micro_w
            else:
                # Non-neutral macro: use raw percentages
                for k, v in non_neutral_macro.items():
                    combined[k] = v * macro_w

                if micro_scores:
                    for micro_lbl, micro_val in micro_scores.items():
                        mapped = _map_micro_label(micro_lbl, macro_emotions)
                        combined[mapped] = combined.get(mapped, 0.0) + float(micro_val) * 100.0 * micro_w

            # Re-normalize to 100%
            total_combined = sum(combined.values()) or 1.0
            combined = {k: (v / total_combined) * 100.0 for k, v in combined.items()}

            # ── Smoothing over combined probabilities ──────────────
            if combined:
                emotion_buffer.append(combined)

            smoothed: Dict[str, float] = {}
            if emotion_buffer:
                for buf_entry in emotion_buffer:
                    for k, v in buf_entry.items():
                        smoothed[k] = smoothed.get(k, 0.0) + v
                for k in smoothed:
                    smoothed[k] = round(smoothed[k] / len(emotion_buffer), 2)

            elapsed = round((time.perf_counter() - t0) * 1000, 1)

            payload: Dict[str, Any] = {
                "macro": {
                    "label": macro_dominant,
                    "confidence": round(float(macro_confidence), 2),
                    "emotions": {k: round(float(v), 2) for k, v in macro_emotions.items()},
                },
                "micro": {
                    "label": micro_label,
                    "confidence": round(float(micro_confidence), 2),
                    "scores": {k: round(float(v) * 100, 2) for k, v in micro_scores.items()}
                    if micro_scores
                    else {},
                },
                "final": {
                    "label": final_label,
                    "strategy": strategy,
                    "reason": reason,
                },
                "smoothed_emotions": {k: round(float(v), 2) for k, v in smoothed.items()},
                "face_box": face_box,
                "latency_ms": float(elapsed),
            }

            # Use json.dumps to avoid numpy float32 serialization issues
            await websocket.send_text(json.dumps(payload, default=lambda o: float(o) if isinstance(o, (np.floating,)) else str(o)))

    except WebSocketDisconnect:
        logger.info("WebSocket webcam connection closed")
    except Exception as exc:
        logger.error("WebSocket error: %s", exc, exc_info=True)
        try:
            await websocket.close(code=1011)
        except Exception:
            pass
