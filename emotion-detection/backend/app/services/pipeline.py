from collections import Counter
from pathlib import Path

from app.models.schemas import FrameEmotionResult, EmotionSummary, VideoAnalysisResponse, ImageAnalysisResponse
from app.services.contracts import (
    MacroAnalyzerContract,
    MicroAnalyzerContract,
    ConflictResolverContract,
)
from app.services.emotion_analyzer import NullMacroAnalyzer
from app.services.video_processor import VideoProcessor
from app.services.preprocessor import FramePreprocessor

_NEGATIVE_MACRO_EMOTIONS = {"angry", "disgust", "fear", "sad"}


def _map_micro_label(micro_label: str, macro_emotions: dict[str, float] | None = None) -> str:
    """Map a micro label (positive/negative/neutral/surprise) to a macro-level emotion."""
    label = micro_label.lower()
    if label == "neutral":
        return "neutral"
    if label == "positive":
        return "happy"
    if label == "surprise":
        return "surprise"
    # negative → pick highest-confidence negative macro emotion
    if macro_emotions:
        neg = {k: v for k, v in macro_emotions.items() if k.lower() in _NEGATIVE_MACRO_EMOTIONS}
        if neg:
            return max(neg, key=lambda k: neg[k])
    return "sad"


class VideoEmotionPipeline:
    def __init__(
        self,
        video_processor: VideoProcessor,
        preprocessor: FramePreprocessor,
        macro_analyzer: MacroAnalyzerContract,
        micro_analyzer: MicroAnalyzerContract,
        conflict_resolver: ConflictResolverContract,
    ):
        self.video_processor = video_processor
        self.preprocessor = preprocessor
        self.macro_analyzer = macro_analyzer
        self.micro_analyzer = micro_analyzer
        self.conflict_resolver = conflict_resolver

    def run(
        self,
        video_name: str,
        video_path: Path,
        frame_output_dir: Path,
        sampling_fps: float,
        max_frames: int,
    ) -> VideoAnalysisResponse:
        frame_paths, source_fps, effective_fps = self.video_processor.extract_frames(
            video_path=video_path,
            output_dir=frame_output_dir,
            sampling_fps=sampling_fps,
            max_frames=max_frames,
        )

        processed_frames = self.preprocessor.preprocess(frame_paths)

        results, summary, macro_prediction = self.macro_analyzer.analyze_frames(
            frame_paths=processed_frames,
            effective_fps=effective_fps,
            frame_output_dir_name=frame_output_dir.name,
        )
        # Feed raw colour frames to micro — the preprocessor converts to
        # grayscale for DeepFace, but ResNet/CNN micro models need colour.
        micro_prediction = self.micro_analyzer.analyze_frames(frame_paths)

        # --- When macro is disabled, overlay micro per-frame predictions ---
        per_frame_data = getattr(self.micro_analyzer, "_per_frame_data", None)
        if isinstance(self.macro_analyzer, NullMacroAnalyzer) and per_frame_data:
            # Apply direct micro predictions
            for i, result in enumerate(results):
                if i in per_frame_data:
                    pf = per_frame_data[i]
                    results[i] = FrameEmotionResult(
                        frame_index=result.frame_index,
                        timestamp_sec=result.timestamp_sec,
                        dominant_emotion=pf["label"],
                        confidence=pf["confidence"],
                        emotions=pf["scores"],
                        face_detected=True,
                        frame_path=result.frame_path,
                    )

            # Fill gaps: assign each unanalyzed frame the prediction of its
            # nearest analyzed neighbour so no frames stay "unknown".
            analyzed_indices = sorted(per_frame_data.keys())
            if analyzed_indices:
                for i, result in enumerate(results):
                    if i not in per_frame_data:
                        nearest = min(analyzed_indices, key=lambda x: abs(x - i))
                        pf = per_frame_data[nearest]
                        results[i] = FrameEmotionResult(
                            frame_index=result.frame_index,
                            timestamp_sec=result.timestamp_sec,
                            dominant_emotion=pf["label"],
                            confidence=pf["confidence"],
                            emotions=pf["scores"],
                            face_detected=True,
                            frame_path=result.frame_path,
                        )

            # Recompute summary from updated per-frame results
            analyzed = [r for r in results if r.dominant_emotion != "unknown"]
            if analyzed:
                emotion_counts = Counter(r.dominant_emotion for r in analyzed)
                dominant = emotion_counts.most_common(1)[0][0]
                avg_conf = sum(r.confidence for r in analyzed) / len(analyzed)
                summary = EmotionSummary(
                    dominant_emotion=dominant,
                    emotion_distribution=dict(emotion_counts),
                    average_confidence=round(avg_conf, 2),
                    total_frames=len(results),
                    analyzed_frames=len(analyzed),
                )

        # --- Override neutral frames with micro predictions ---
        if not isinstance(self.macro_analyzer, NullMacroAnalyzer) and per_frame_data:
            changed = False
            analyzed_micro_indices = sorted(per_frame_data.keys())
            for i, result in enumerate(results):
                if result.dominant_emotion.lower() == "neutral":
                    # Use exact micro data if available, otherwise nearest
                    if i in per_frame_data:
                        pf = per_frame_data[i]
                    elif analyzed_micro_indices:
                        nearest = min(analyzed_micro_indices, key=lambda x: abs(x - i))
                        pf = per_frame_data[nearest]
                    else:
                        continue
                    mapped = _map_micro_label(pf["label"], result.emotions)
                    results[i] = FrameEmotionResult(
                        frame_index=result.frame_index,
                        timestamp_sec=result.timestamp_sec,
                        dominant_emotion=mapped,
                        confidence=pf["confidence"],
                        emotions=result.emotions,
                        face_detected=result.face_detected,
                        frame_path=result.frame_path,
                    )
                    changed = True

            # Recompute summary if any frames were overridden
            if changed:
                analyzed = [r for r in results if r.dominant_emotion != "unknown"]
                if analyzed:
                    emotion_counts = Counter(r.dominant_emotion for r in analyzed)
                    dominant = emotion_counts.most_common(1)[0][0]
                    avg_conf = sum(r.confidence for r in analyzed) / len(analyzed)
                    summary = EmotionSummary(
                        dominant_emotion=dominant,
                        emotion_distribution=dict(emotion_counts),
                        average_confidence=round(avg_conf, 2),
                        total_frames=len(results),
                        analyzed_frames=len(analyzed),
                    )

        resolution = self.conflict_resolver.resolve(macro_prediction, micro_prediction)

        return VideoAnalysisResponse(
            video_name=video_name,
            fps_used=round(effective_fps, 3),
            results=results,
            summary=summary,
            macro=macro_prediction,
            micro=micro_prediction,
            resolution=resolution,
            metadata={
                "source_fps": round(source_fps, 3),
                "sampled_frames": len(frame_paths),
                "processed_frames": len(processed_frames),
                "final_label": resolution.final_label,
            },
        )

    def run_image(
        self,
        image_name: str,
        image_path: Path,
        frame_output_dir: Path,
    ) -> ImageAnalysisResponse:
        """Analyse a single uploaded image (no video extraction)."""
        import shutil

        # Copy image into the frames directory so it's served via /frames
        dest = frame_output_dir / image_path.name
        shutil.copy2(str(image_path), str(dest))
        frame_paths = [dest]

        processed_frames = self.preprocessor.preprocess(frame_paths)
        if not processed_frames:
            raise RuntimeError("Failed to preprocess the uploaded image")

        results, _summary, macro_prediction = self.macro_analyzer.analyze_frames(
            frame_paths=processed_frames,
            effective_fps=1.0,
            frame_output_dir_name=frame_output_dir.name,
        )
        # Feed raw colour frame to micro (preprocessor grayscale hurts CNNs)
        micro_prediction = self.micro_analyzer.analyze_frames(frame_paths)

        # Overlay micro per-frame data when macro is disabled
        per_frame_data = getattr(self.micro_analyzer, "_per_frame_data", None)
        if isinstance(self.macro_analyzer, NullMacroAnalyzer) and per_frame_data and 0 in per_frame_data:
            pf = per_frame_data[0]
            results[0] = FrameEmotionResult(
                frame_index=0,
                timestamp_sec=0.0,
                dominant_emotion=pf["label"],
                confidence=pf["confidence"],
                emotions=pf["scores"],
                face_detected=True,
                frame_path=results[0].frame_path,
            )

        # Override neutral frame with micro prediction
        if not isinstance(self.macro_analyzer, NullMacroAnalyzer) and per_frame_data and 0 in per_frame_data:
            if results[0].dominant_emotion.lower() == "neutral":
                pf = per_frame_data[0]
                mapped = _map_micro_label(pf["label"], results[0].emotions)
                results[0] = FrameEmotionResult(
                    frame_index=0,
                    timestamp_sec=0.0,
                    dominant_emotion=mapped,
                    confidence=pf["confidence"],
                    emotions=results[0].emotions,
                    face_detected=results[0].face_detected,
                    frame_path=results[0].frame_path,
                )

        resolution = self.conflict_resolver.resolve(macro_prediction, micro_prediction)

        frame_result = results[0] if results else FrameEmotionResult(
            frame_index=0,
            timestamp_sec=0.0,
            dominant_emotion="unknown",
            confidence=0.0,
            emotions={},
            face_detected=False,
            frame_path="",
        )

        return ImageAnalysisResponse(
            image_name=image_name,
            frame=frame_result,
            macro=macro_prediction,
            micro=micro_prediction,
            resolution=resolution,
            metadata={
                "processed": len(processed_frames),
                "final_label": resolution.final_label,
            },
        )
