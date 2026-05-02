# Hugging Face Model Test Report (Calibrated)

Date: 2026-04-24
Model: LaurenGurgiolo/vit-micro-facial-expressions
Eval script: hftestingmicro/eval_testdata_hf.py

## Calibration Settings

- Min confidence: 0.60
- Min top-1 vs top-2 margin: 0.20
- If either fails -> No clear emotion (calibrated)

## Label Integrity Note

There is still a model packaging inconsistency:
- README documents 7 emotions (0..6)
- config.json exposes 9 labels (LABEL_0..LABEL_8)

So semantic emotion mapping is partially uncertain for LABEL_7 and LABEL_8.

## Per-Image Calibrated Output

| File | GT | Raw Top-1 | Conf | Margin | Calibrated Output | Pass Calib |
|---|---|---|---:|---:|---|---|
| a1.jpeg | angry | LABEL_5 | 0.9939 | 0.9926 | LABEL_5 | Yes |
| a2.jpeg | angry | LABEL_8 | 0.5444 | 0.3350 | No clear emotion (calibrated) | No |
| a3.jpeg | angry | LABEL_0 | 0.7236 | 0.6173 | LABEL_0 | Yes |
| d1.jpeg | disgust | LABEL_4 | 0.9723 | 0.9592 | LABEL_4 | Yes |
| d2.jpeg | disgust | LABEL_5 | 0.4339 | 0.0283 | No clear emotion (calibrated) | No |
| d3.jpeg | disgust | LABEL_0 | 0.6195 | 0.4854 | LABEL_0 | Yes |
| h1.jpeg | happy | LABEL_0 | 0.5129 | 0.1149 | No clear emotion (calibrated) | No |
| h2.jpeg | happy | LABEL_6 | 0.8037 | 0.6498 | LABEL_6 | Yes |
| h3.jpeg | happy | LABEL_5 | 0.7805 | 0.5936 | LABEL_5 | Yes |

## Calibration Summary

- Total images: 9
- Passed calibration: 6
- Rejected as No clear emotion: 3

## Optional Interpreted View (Using README Mapping for 0..6)

Assumed mapping: 0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral

Calibrated interpreted predictions:
- a1 -> Surprise
- a3 -> Angry
- d1 -> Sad
- d3 -> Angry
- h2 -> Neutral
- h3 -> Surprise
- (a2, d2, h1 rejected as No clear emotion)

## Metric Snapshots Under This Assumption

1. Strict exact match (angry/disgust/happy exact):
- 1 / 9 = 11.11%

2. Sign-based mapping for your 3-emotion direction
- Negative set = {Angry, Disgust, Fear, Sad}
- Positive = {Happy}
- Surprise = {Surprise}

Against your GT (angry/disgust/happy), calibrated correctness on all 9:
- 3 / 9 = 33.33%

On only confident predictions (6 passed calibration):
- 3 / 6 = 50.00%

## Conclusion

Calibration helped by rejecting 3 uncertain samples instead of forcing a label, but overall quality on your TESTDATA is still not strong enough for dependable deployment.
