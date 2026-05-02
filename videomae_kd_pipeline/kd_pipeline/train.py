from typing import Dict, Tuple

import torch
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from .losses import distillation_loss


def _extract_logits(model_output: torch.Tensor) -> torch.Tensor:
    if hasattr(model_output, "logits"):
        return model_output.logits
    return model_output


def run_supervised_epoch(
    model: torch.nn.Module,
    loader,
    optimizer,
    device: torch.device,
    amp: bool,
    grad_accum_steps: int,
    class_weights: torch.Tensor = None,
) -> Tuple[float, list, list]:
    model.train()
    scaler = GradScaler(enabled=amp)
    running_loss = 0.0
    all_preds, all_labels = [], []

    optimizer.zero_grad(set_to_none=True)

    for step, (video, labels) in enumerate(tqdm(loader, leave=False), start=1):
        video = video.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=amp):
            logits = _extract_logits(model(video))
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=class_weights)
            loss = loss / grad_accum_steps

        scaler.scale(loss).backward()

        if step % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += loss.item() * grad_accum_steps
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    return running_loss / max(1, len(loader)), all_preds, all_labels


@torch.no_grad()
def run_eval_epoch(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    amp: bool,
) -> Tuple[float, list, list]:
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for video, labels in tqdm(loader, leave=False):
        video = video.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=amp):
            logits = _extract_logits(model(video))
            loss = torch.nn.functional.cross_entropy(logits, labels)

        running_loss += loss.item()
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    return running_loss / max(1, len(loader)), all_preds, all_labels


def run_kd_epoch(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    loader,
    optimizer,
    device: torch.device,
    amp: bool,
    grad_accum_steps: int,
    temperature: float,
    alpha_ce: float,
    beta_kd: float,
    class_weights: torch.Tensor = None,
) -> Tuple[float, Dict[str, float], list, list]:
    student.train()
    teacher.eval()

    scaler = GradScaler(enabled=amp)
    optimizer.zero_grad(set_to_none=True)

    running_total = 0.0
    running_ce = 0.0
    running_kd = 0.0
    all_preds, all_labels = [], []

    for step, (video, labels) in enumerate(tqdm(loader, leave=False), start=1):
        video = video.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.no_grad():
            teacher_logits = _extract_logits(teacher(video))

        with autocast(enabled=amp):
            student_logits = _extract_logits(student(video))
            total, ce, kd = distillation_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                labels=labels,
                temperature=temperature,
                alpha_ce=alpha_ce,
                beta_kd=beta_kd,
                class_weights=class_weights,
            )
            loss = total / grad_accum_steps

        scaler.scale(loss).backward()

        if step % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_total += total.item()
        running_ce += ce.item()
        running_kd += kd.item()

        preds = student_logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    parts = {
        "ce": running_ce / max(1, len(loader)),
        "kd": running_kd / max(1, len(loader)),
    }
    return running_total / max(1, len(loader)), parts, all_preds, all_labels
