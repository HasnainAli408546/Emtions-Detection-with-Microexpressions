# VideoMAE KD Pipeline Plan

## Objective
Build an end-to-end 4-stage training pipeline for 3-class sentiment classification using:
1. VideoMAE teacher fine-tuning (Stage A)
2. MViT-Tiny smaller-teacher distillation (Stage B)
3. MobileNetV3 student distillation (Stage C)
4. Final student supervised fine-tuning (Stage D)

## Why This Design
- Uses strong pretrained video features (VideoMAE) for best transfer under small-data settings.
- Uses MViT-Tiny bridge teacher to reduce capacity gap before student KD.
- Uses frame-wise MobileNetV3 + temporal pooling for fast deployment and practical training.
- Supports mixed precision + gradient accumulation for ~6 GB GPU setups.

## Data Assumption and Adaptation
Current available data:
- One image folder with UUID-named files.
- Three CSV files containing UUIDs per class.

Pipeline adaptation:
- Build metadata where each UUID image becomes a training sample.
- For video models, each image is expanded to a pseudo-clip by repeating the frame to match `num_frames`.
- This keeps training functional immediately, while allowing easy migration to real multi-frame clips later.

## Code Structure
- `prepare_metadata.py`: convert image folder + 3 class CSVs into train/val/test metadata.
- `run_pipeline.py`: one-command orchestrator for Stage A/B/C/D.
- `train_stage_a_teacher.py`: supervised VideoMAE fine-tuning.
- `train_stage_b_small_teacher.py`: KD from VideoMAE -> MViT-Tiny.
- `train_stage_c_student_kd.py`: KD from MViT-Tiny -> MobileNetV3.
- `train_stage_d_student_finetune.py`: short supervised student fine-tune.
- `kd_pipeline/*`: reusable data/model/loss/utility modules.

## Metrics and Checkpoints
- Primary metric: macro-F1.
- Also logs: balanced accuracy, per-class precision/recall/F1, confusion matrix.
- Best checkpoint selection: validation macro-F1.

## Execution Sequence
1. Generate metadata from image folder and class CSVs.
2. Run Stage A.
3. Run Stage B (optional skip).
4. Run Stage C.
5. Run Stage D.
6. Evaluate final student and export artifacts.

## Practical Defaults
- `num_frames=8`
- `image_size=160`
- AMP enabled
- gradient accumulation enabled
- weighted CE for class imbalance

## Future Upgrade Path
When real clips are available:
- Replace `frame_paths` in metadata with real semicolon-separated frame sequences.
- No training-script rewrite needed; dataset loader already supports sequence input.
