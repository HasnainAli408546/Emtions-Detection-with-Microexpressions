import argparse
import os

import torch
from torch.optim import AdamW

from kd_pipeline.data import create_dataloader
from kd_pipeline.models import create_small_teacher_mvit, create_student_mobilenet, create_videomae_teacher
from kd_pipeline.train import run_eval_epoch, run_kd_epoch
from kd_pipeline.utils import (
    compute_class_weights,
    ensure_dir,
    evaluate_predictions,
    load_checkpoint,
    save_checkpoint,
    save_json,
    set_seed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C: Distill small teacher -> MobileNetV3 student")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--teacher-ckpt", required=True)
    parser.add_argument("--teacher-type", default="small", choices=["small", "videomae"])
    parser.add_argument("--teacher-model-name", default="MCG-NJU/videomae-base-finetuned-kinetics")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha-ce", type=float, default=0.5)
    parser.add_argument("--beta-kd", type=float, default=0.5)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=True)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = create_dataloader(
        metadata_csv=args.metadata_csv,
        split="train",
        num_frames=args.num_frames,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_mode=True,
    )
    val_loader = create_dataloader(
        metadata_csv=args.metadata_csv,
        split="val",
        num_frames=args.num_frames,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_mode=False,
    )

    train_labels = [int(row[1]) for row in train_loader.dataset.df[["sample_id", "label_id"]].itertuples(index=False, name=None)]
    class_weights = compute_class_weights(train_labels, args.num_classes).to(device)

    if args.teacher_type == "videomae":
        teacher = create_videomae_teacher(args.teacher_model_name, args.num_classes).to(device)
    else:
        teacher = create_small_teacher_mvit(num_classes=args.num_classes, pretrained=False).to(device)

    load_checkpoint(args.teacher_ckpt, teacher, map_location=device)
    teacher.eval()

    student = create_student_mobilenet(num_classes=args.num_classes, pretrained=True).to(device)
    optimizer = AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_macro_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, kd_parts, train_preds, train_true = run_kd_epoch(
            student=student,
            teacher=teacher,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            amp=args.amp,
            grad_accum_steps=args.grad_accum_steps,
            temperature=args.temperature,
            alpha_ce=args.alpha_ce,
            beta_kd=args.beta_kd,
            class_weights=class_weights,
        )

        val_loss, val_preds, val_true = run_eval_epoch(
            model=student,
            loader=val_loader,
            device=device,
            amp=args.amp,
        )

        val_metrics = evaluate_predictions(val_true, val_preds, ["negative", "neutral", "positive"])
        train_metrics = evaluate_predictions(train_true, train_preds, ["negative", "neutral", "positive"])

        payload = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_loss_parts": kd_parts,
            "val_loss": val_loss,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        history.append(payload)

        print(
            f"[Stage C][Epoch {epoch}] train_loss={train_loss:.4f} "
            f"ce={kd_parts['ce']:.4f} kd={kd_parts['kd']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            save_checkpoint(
                path=os.path.join(args.output_dir, "best.pt"),
                model=student,
                optimizer=optimizer,
                epoch=epoch,
                extra={"best_macro_f1": best_macro_f1},
            )

    save_json(os.path.join(args.output_dir, "history.json"), {"history": history})
    print(f"Stage C done. Best val macro-F1: {best_macro_f1:.4f}")


if __name__ == "__main__":
    main()
