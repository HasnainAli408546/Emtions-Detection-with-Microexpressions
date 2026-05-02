# Hugging Face Model Test Report (TESTDATA)

Date: 2026-04-24
Model source: LaurenGurgiolo/vit-micro-facial-expressions
Local clone: hftestingmicro/vit-micro-facial-expressions
Evaluation script: hftestingmicro/eval_testdata_hf.py

## Important Finding Before Metrics

There is a label-definition mismatch in this model package:
- README states 7 classes (0..6): Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.
- config.json in the downloaded model exposes 9 classes (LABEL_0..LABEL_8).

Because of this, absolute semantic interpretation is uncertain for LABEL_7 and LABEL_8, and partially uncertain overall.

## Test Set

- Folder: TESTDATA
- Images: a1..a3 (angry), d1..d3 (disgust), h1..h3 (happy)
- Total: 9

## Raw Outputs

| File | Ground Truth | Pred Label | Pred Idx | Confidence | Top-3 |
|---|---|---|---:|---:|---|
| a1.jpeg | angry | LABEL_5 | 5 | 0.9939 | LABEL_5:0.9939, LABEL_8:0.0014, LABEL_6:0.0013 |
| a2.jpeg | angry | LABEL_8 | 8 | 0.5444 | LABEL_8:0.5444, LABEL_5:0.2094, LABEL_6:0.1290 |
| a3.jpeg | angry | LABEL_0 | 0 | 0.7236 | LABEL_0:0.7236, LABEL_6:0.1063, LABEL_5:0.0820 |
| d1.jpeg | disgust | LABEL_4 | 4 | 0.9723 | LABEL_4:0.9723, LABEL_8:0.0131, LABEL_6:0.0075 |
| d2.jpeg | disgust | LABEL_5 | 5 | 0.4339 | LABEL_5:0.4339, LABEL_6:0.4056, LABEL_0:0.1030 |
| d3.jpeg | disgust | LABEL_0 | 0 | 0.6195 | LABEL_0:0.6195, LABEL_6:0.1341, LABEL_5:0.1241 |
| h1.jpeg | happy | LABEL_0 | 0 | 0.5129 | LABEL_0:0.5129, LABEL_5:0.3979, LABEL_6:0.0390 |
| h2.jpeg | happy | LABEL_6 | 6 | 0.8037 | LABEL_6:0.8037, LABEL_8:0.1539, LABEL_5:0.0210 |
| h3.jpeg | happy | LABEL_5 | 5 | 0.7805 | LABEL_5:0.7805, LABEL_8:0.1868, LABEL_4:0.0156 |

## Interpreted View (Assuming README Mapping for 0..6)

Assumed mapping used only for interpretation:
- 0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Sad, 5 Surprise, 6 Neutral
- 8 remains unknown

Interpreted predictions:
- a1 -> Surprise
- a2 -> Unknown
- a3 -> Angry
- d1 -> Sad
- d2 -> Surprise
- d3 -> Angry
- h1 -> Angry
- h2 -> Neutral
- h3 -> Surprise

## Quick Accuracy Snapshots

1) Strict class-level (angry/disgust/happy exact) under README mapping assumption:
- Correct: 1/9 (11.11%)
- Only a3 matched exactly.

2) Collapsed 3-emotion view for your use case (angry/disgust -> Negative, happy -> Positive):
- Using interpreted labels: Negative set = {Angry, Disgust, Fear, Sad}
- Correct: 3/9 (33.33%)
- Correct files: a3, d1, d3

## Conclusion

- The model runs plug-and-play without local training, but quality on your TESTDATA is not good yet.
- The 7-vs-9 label mismatch is a serious reliability concern for direct production use.
- If we keep this HF model, we should add a calibration/threshold layer and verify true label mapping from the model author before trusting emotion names.
