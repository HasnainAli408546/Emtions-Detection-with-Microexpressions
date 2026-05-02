# VideoMAE -> Smaller Teacher -> MobileNetV3 Student

## Purpose
This document is a handoff plan for continuing model work in a new conversation.
It captures the agreed direction, constraints, and exact execution flow for using a VideoMAE-based teacher and distilling to a MobileNetV3 student for micro-expression sentiment (3 classes).

## Project Constraints (Must Keep)
- Task: 3-class sentiment prediction (`negative`, `neutral`, `positive`) from micro-expression clips.
- Data: CASME II + SAMM (small dataset regime).
- Input style: onset-apex focused clips (short temporal windows).
- Hardware target: single GPU around 6 GB VRAM.
- Time target: around 5 days for an MVP-quality result.
- Deployment target: near real-time inference (student model).

## Important Clarification About VideoMAE
VideoMAE checkpoints are typically self-supervised pretrained on large generic action/video datasets (for example Kinetics), not directly pretrained for micro-expressions by default.

This is still useful: we use VideoMAE as a strong transferable initialization, then adapt it to our domain.

## Final Agreed Training Strategy
Use a 3-stage pipeline:

1. Stage A: Fine-tune VideoMAE teacher on our MER dataset (3 classes).
2. Stage B: Create a smaller teacher (optional but requested in plan):
   - Distill from full VideoMAE teacher to a lighter intermediate teacher.
3. Stage C: Distill from smaller teacher to MobileNetV3 student.
4. Stage D: Final short supervised fine-tune of MobileNetV3 student.

Notes:
- If time becomes tight, skip Stage B and distill directly from Stage A teacher to MobileNetV3.
- Stage B exists mainly to stabilize transfer and reduce teacher-student capacity gap.

## Model Roles
- Full teacher: VideoMAE (transformer, high capacity, strongest representation).
- Smaller teacher: lightweight transformer or compact CNN-temporal model (teacher-assistant role).
- Final student: MobileNetV3 (deployment model).

## Recommended Concrete Variant for This Repo
- Full teacher candidate: VideoMAE ViT-S/B checkpoint (pick smallest that fits 6 GB with short clips).
- Smaller teacher candidate:
  - Preferred: compact transformer (for example VideoMAE-small variant or reduced temporal config).
  - Fallback: small ResNet-temporal head if transformer memory is too high.
- Student: MobileNetV3-Small (or MobileNetV3-Large if latency budget allows).

## Data Preparation Rules
- Build one unified label map across datasets:
  - `negative = 0`
  - `neutral = 1`
  - `positive = 2`
- Ensure no subject leakage between train/val/test.
- Clip construction:
  - Use onset->apex or short temporal windows centered near apex.
  - Keep frame count small for VRAM (start with 8 or 12 frames).
- Save metadata CSV/JSON with fields like:
  - `clip_path`, `label_id`, `subject_id`, `dataset_name`, `split`
- Track class imbalance and compute per-split class counts.

## Stage A: Fine-tune VideoMAE Teacher
Objective: produce best possible domain-adapted teacher logits/features.

Suggested starting config (6 GB friendly):
- Frames: 8 (increase to 12/16 only if memory allows).
- Resolution: 160 or 192 (224 only if stable).
- Batch size: 1-4 (use gradient accumulation to emulate larger batch).
- Mixed precision: enabled.
- Epochs: 20-40 with early stopping.
- LR: low (for finetuning), use cosine or step decay.
- Regularization: weight decay + dropout/drop-path where available.

Outputs to save:
- Best checkpoint by validation metric.
- Validation confusion matrix and per-class F1.
- Teacher logits for train set (optional cache for faster KD).

## Stage B: Distill to Smaller Teacher
Objective: create a bridge model between large transformer and MobileNetV3.

Loss:
- Hard-label CE + soft KD KL divergence.
- Typical form:
  - `L = alpha * CE(y_hat, y_true) + beta * T^2 * KL(softmax(z_s/T), softmax(z_t/T))`
- Start with:
  - `T = 3 or 4`
  - `alpha = 0.5`
  - `beta = 0.5`

Optional:
- Feature-level distillation on one intermediate feature block.

Output:
- Best smaller-teacher checkpoint and metrics.

## Stage C: Distill to MobileNetV3 Student
Objective: train deployment model with teacher guidance.

Student input options:
- Option 1: stack sampled frames as channels (simple, fast to prototype).
- Option 2: frame-wise MobileNet + temporal pooling head (better temporal modeling).

KD recipe:
- Same CE + KL formulation as Stage B.
- Start with same `T`, `alpha`, `beta`, then tune.
- Use class weighting or focal loss if severe imbalance persists.

Expected result:
- Lower raw accuracy than full teacher, but much better speed.
- More stable than pure supervised student-only training on tiny data.

## Stage D: Final Student Fine-tune
- Short supervised fine-tune (3-10 epochs).
- Lower LR than Stage C.
- Keep augmentation mild (avoid destroying subtle micro-expression cues).
- Select checkpoint by macro-F1 (not only accuracy).

## Evaluation Protocol (Important)
Primary metrics:
- Macro-F1 (primary).
- Balanced accuracy.
- Per-class precision/recall/F1.
- Confusion matrix.

Secondary metrics:
- Inference latency (ms/clip) on target hardware.
- Throughput (clips/sec).

Validation guidance:
- Prefer subject-independent splits.
- Run at least 3 seeds if possible and report mean +/- std.

## Integration With Existing App
- Keep backend output in existing 3-class schema.
- Ensure student outputs calibrated class probabilities.
- Re-check fusion/conflict resolver behavior after student replacement.
- Re-tune micro calibration factors only if needed after evaluating real predictions.

## Risks and Mitigations
1. Overfitting (small data):
- Use stronger validation discipline, early stopping, weight decay, mild augmentation.

2. Domain mismatch from generic pretraining:
- Focus on careful teacher finetuning before KD.

3. VRAM limits:
- Reduce frames/resolution/batch; use accumulation and AMP.

4. Class imbalance:
- Use weighted loss/sampler and track macro-F1.

5. Timeline pressure:
- Keep Stage B optional fallback. If behind schedule, distill directly to MobileNetV3.

## 5-Day Execution Plan
Day 1:
- Finalize data pipeline + splits + label harmonization.
- Smoke-test dataloaders and baseline supervised run.

Day 2:
- Fine-tune VideoMAE teacher with memory-safe config.
- Log metrics and save best checkpoint.

Day 3:
- Stage B smaller-teacher KD (or skip if schedule is tight).
- Compare against teacher.

Day 4:
- KD training for MobileNetV3 student.
- Start latency profiling.

Day 5:
- Final student fine-tune, full evaluation, integration packaging.
- Produce final model card and result table.

## What to Tell a New Conversation Immediately
Copy this context first:
- We are doing 3-class micro-expression sentiment (`negative/neutral/positive`) on CASME II + SAMM.
- We need near real-time deployment, 6 GB VRAM, and ~5-day turnaround.
- Pipeline: VideoMAE teacher finetune -> optional smaller teacher KD -> MobileNetV3 KD -> final student finetune.
- Primary metric is macro-F1 (not only accuracy).
- Subject-independent split and no leakage are mandatory.

## Deliverables Checklist
- [ ] Unified dataset metadata file with split + labels.
- [ ] Best VideoMAE teacher checkpoint + metrics.
- [ ] Smaller teacher checkpoint (if used) + metrics.
- [ ] Best MobileNetV3 student checkpoint + metrics.
- [ ] Inference speed report.
- [ ] Integration notes for backend deployment.

## Practical Decision Rule
- If Stage B improves student macro-F1 by meaningful margin (for example >= 1-2 points), keep it.
- If not, remove Stage B and use direct teacher->student KD to simplify pipeline.

## End Goal
A stable, fast MobileNetV3 student that preserves as much teacher knowledge as possible, performs robustly on subject-independent MER evaluation, and plugs into the existing application without breaking the current 3-class contract.
