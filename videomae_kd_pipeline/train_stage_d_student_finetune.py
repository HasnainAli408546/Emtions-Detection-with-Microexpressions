import argparse
import os

import torch
from torch.optim import AdamW

from kd_pipeline.data import create_dataloader
from kd_pipeline.models import create_student_mobilenet
from kd_pipeline.train import run_eval_epoch, run_supervised_epoch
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
    parser = argparse.ArgumentParser(description="Stage D: Supervised fine-tune MobileNetV3 student")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--student-ckpt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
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
    test_loader = create_dataloader(
        metadata_csv=args.metadata_csv,
        split="test",
        num_frames=args.num_frames,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_mode=False,
    )

    train_labels = [int(row[1]) for row in train_loader.dataset.df[["sample_id", "label_id"]].itertuples(index=False, name=None)]
    class_weights = compute_class_weights(train_labels, args.num_classes).to(device)

    student = create_student_mobilenet(num_classes=args.num_classes, pretrained=False).to(device)
    load_checkpoint(args.student_ckpt, student, map_location=device)

    optimizer = AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_macro_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_preds, train_true = run_supervised_epoch(
            model=student,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            amp=args.amp,
            grad_accum_steps=args.grad_accum_steps,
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
            "val_loss": val_loss,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        history.append(payload)

        print(
            f"[Stage D][Epoch {epoch}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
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

    # Final test evaluation with best checkpoint.
    load_checkpoint(os.path.join(args.output_dir, "best.pt"), student, map_location=device)
    test_loss, test_preds, test_true = run_eval_epoch(student, test_loader, device=device, amp=args.amp)
    test_metrics = evaluate_predictions(test_true, test_preds, ["negative", "neutral", "positive"])
    test_payload = {"test_loss": test_loss, "test_metrics": test_metrics}
    save_json(os.path.join(args.output_dir, "test_metrics.json"), test_payload)

    print(f"Stage D done. Best val macro-F1: {best_macro_f1:.4f}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
