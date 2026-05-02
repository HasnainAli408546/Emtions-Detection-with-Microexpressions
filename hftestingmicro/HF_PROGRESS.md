# Hugging Face Micro-Expression Progress

## What We Did for HF

1. Created a dedicated HF workspace folder and cloned the model repo:
	- hftestingmicro/vit-micro-facial-expressions
2. Installed and validated inference dependencies in the active environment:
	- transformers, torch, torchvision, pillow, safetensors
3. Added and ran a quick sanity script for one-image inference:
	- hftestingmicro/run_hf_test.py
4. Added and ran batch evaluation on TESTDATA (9 images):
	- hftestingmicro/eval_testdata_hf.py
5. Generated HF evaluation reports:
	- HF_TESTDATA_REPORT.md
	- HF_TESTDATA_REPORT_CALIBRATED.md

## HF Calibration We Added

1. Applied post-prediction calibration with thresholds:
	- Minimum confidence = 0.60
	- Minimum top-1/top-2 margin = 0.20
2. If a prediction fails either threshold, it is marked as:
	- No clear emotion (calibrated)
3. This reduced forced low-confidence classifications and improved safety of outputs.

## HF Findings

1. The HF model is plug-and-play and runnable without local training.
2. On TESTDATA, raw output quality was mixed.
3. Calibration rejected uncertain cases, which is better than forcing incorrect labels.
4. Important issue discovered:
	- README documents 7 emotions
	- Model config exposes 9 labels (LABEL_0..LABEL_8)
	- This creates label-meaning ambiguity for interpretation.

## HF Next Routes

1. Confirm exact label mapping from model author or original training artifacts.
2. Keep calibration and tune thresholds on a larger validation set.
3. Build a small HF-based upload UI for easier user testing.
4. Benchmark HF model on a larger and cleaner subject-independent test split.
5. If needed, fine-tune a new HF checkpoint with verified labels and clear class definitions.
