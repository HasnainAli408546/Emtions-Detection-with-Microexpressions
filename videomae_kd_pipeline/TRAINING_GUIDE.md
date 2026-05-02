# VideoMAE -> MViT-Tiny -> MobileNetV3 Training Guide

## 1) Install
From project root:

```powershell
cd videomae_kd_pipeline
pip install -r requirements.txt
```

## 2) Prepare Metadata (from your current dataset format)
You currently have:
- an image folder of UUID files
- 3 CSV files with UUIDs per class

Run:

```powershell
python prepare_metadata.py \
  --images-dir "D:/path/to/images" \
  --negative-csv "D:/path/to/negative.csv" \
  --neutral-csv "D:/path/to/neutral.csv" \
  --positive-csv "D:/path/to/positive.csv" \
  --out-csv "artifacts/metadata.csv"
```

If your middle class file is named `surprise.csv`, pass it via `--neutral-csv` and optionally set `--neutral-label-name surprise`.

## 3) Run Full Pipeline (single command)

```powershell
python run_pipeline.py \
  --metadata-csv "artifacts/metadata.csv" \
  --output-dir "artifacts/outputs" \
  --num-frames 8 \
  --image-size 160
```

## 4) Optional: Skip Stage B
If short on time:

```powershell
python run_pipeline.py \
  --metadata-csv "artifacts/metadata.csv" \
  --output-dir "artifacts/outputs" \
  --skip-stage-b
```

## 5) Output Artifacts
- `artifacts/outputs/stage_a_teacher/best.pt`
- `artifacts/outputs/stage_b_small_teacher/best.pt` (if enabled)
- `artifacts/outputs/stage_c_student_kd/best.pt`
- `artifacts/outputs/stage_d_student_finetune/best.pt`
- metrics JSON files under each stage folder

## 6) Notes for 6 GB GPU
- Keep `num_frames=8`
- Keep `image_size=160` or `192`
- Use small batch sizes and gradient accumulation
- AMP is enabled by default

## 7) How labels are mapped
Default label IDs:
- negative = 0
- neutral = 1
- positive = 2

## 8) What this pipeline currently assumes
- Each UUID image is treated as one sample.
- For video-based stages, that image is repeated as a pseudo-clip.
- This is intentional so you can train now and swap to real frame sequences later.
