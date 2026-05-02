from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 4.0,
    alpha_ce: float = 0.5,
    beta_kd: float = 0.5,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combined CE + KD loss.

    Returns:
        total_loss, ce_loss, kd_loss
    """
    ce_loss = F.cross_entropy(student_logits, labels, weight=class_weights)
    kd_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature * temperature)

    total = (alpha_ce * ce_loss) + (beta_kd * kd_loss)
    return total, ce_loss.detach(), kd_loss.detach()
