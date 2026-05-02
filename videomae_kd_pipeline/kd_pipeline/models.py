import torch
import torch.nn as nn
import timm
from transformers import VideoMAEForVideoClassification


class VideoMAETeacherWrapper(nn.Module):
    def __init__(self, model_name: str, num_labels: int) -> None:
        super().__init__()
        # ignore_mismatched_sizes allows replacing the classifier head for 3 classes.
        self.model = VideoMAEForVideoClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            ignore_mismatched_sizes=True,
        )

    def forward(self, video: torch.Tensor):
        # Expected input from the dataset: [B, T, C, H, W]
        pixel_values = video.permute(0, 2, 1, 3, 4).contiguous()
        return self.model(pixel_values=pixel_values)


def create_videomae_teacher(model_name: str, num_labels: int) -> nn.Module:
    return VideoMAETeacherWrapper(model_name=model_name, num_labels=num_labels)


class FrameEncoderTemporalPool(nn.Module):
    def __init__(self, encoder_name: str, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        self.encoder = timm.create_model(encoder_name, pretrained=pretrained, num_classes=0)

        if not hasattr(self.encoder, "num_features"):
            raise ValueError(f"Encoder '{encoder_name}' does not expose num_features.")

        self.classifier = nn.Linear(self.encoder.num_features, num_classes)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        # video: [B, T, C, H, W]
        b, t, c, h, w = video.shape
        x = video.view(b * t, c, h, w)
        feats = self.encoder(x)              # [B*T, F]
        feats = feats.view(b, t, -1).mean(1) # temporal average pooling
        logits = self.classifier(feats)
        return logits


def create_small_teacher_mvit(num_classes: int, pretrained: bool = True) -> nn.Module:
    return FrameEncoderTemporalPool(
        encoder_name="mvitv2_tiny",
        num_classes=num_classes,
        pretrained=pretrained,
    )


def create_student_mobilenet(num_classes: int, pretrained: bool = True) -> nn.Module:
    return FrameEncoderTemporalPool(
        encoder_name="mobilenetv3_small_100",
        num_classes=num_classes,
        pretrained=pretrained,
    )
