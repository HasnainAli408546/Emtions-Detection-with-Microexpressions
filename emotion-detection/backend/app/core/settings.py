from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Emotion Detection API"
    api_prefix: str = "/api/v1"

    upload_dir: Path = Path("/tmp/emotion/uploads")
    frames_dir: Path = Path("/tmp/emotion/frames")
    max_frames: int = 120
    frame_sampling_fps: float = 4.0

    deepface_local_path: str | None = None
    detector_backend: str = "opencv"
    enforce_detection: bool = False

    macro_provider: str = "deepface"
    micro_enabled: bool = True
    micro_provider: str = "student_resnet18"
    micro_model_path: str = "/models/student_resnet18/data.pkl"
    micro_checkpoint_sha256: str = ""
    micro_allow_unsafe_pickle: bool = False
    micro_input_size: int = 224
    micro_hsta_repo_path: str = ""
    micro_hsta_model_name: str = "cross_uni_hsta_base_224"
    micro_hsta_num_frames: int = 6
    micro_hsta_header_mode: int = 2
    micro_vit_model_name: str = "vit_base_patch16_224"
    micro_labels: tuple[str, ...] = (
        "anger",
        "disgust",
        "fear",
        "happiness",
        "neutral",
        "sadness",
        "surprise",
    )
    micro_norm_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    micro_norm_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    micro_max_frames: int = 24

    conflict_strategy: str = "weighted"
    macro_weight: float = 0.4
    micro_weight: float = 0.6

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()
