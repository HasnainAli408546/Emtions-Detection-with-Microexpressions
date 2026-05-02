# TESTDATA Inference Report

Date: 2026-04-24
Model: quick_demo_model.keras
Inference mode: single-image with uncertainty gating
Thresholds: min confidence = 0.55, min margin = 0.20

## Dataset Under Test

- Folder: TESTDATA
- Files: a1.jpeg, a2.jpeg, a3.jpeg, d1.jpeg, d2.jpeg, d3.jpeg, h1.jpeg, h2.jpeg, h3.jpeg
- Ground truth mapping used:
  - a* -> angry
  - d* -> disgust
  - h* -> happy
- 3-class mapping used for scoring:
  - angry/disgust -> Negative
  - happy -> Positive

## Per-Image Outputs

| File | Ground Truth | Predicted | Confidence | Margin | Positive | Negative | Surprise | Faces |
|---|---|---|---:|---:|---:|---:|---:|---:|
| a1.jpeg | angry | Negative | 0.6065 | 0.3888 | 0.1759 | 0.6065 | 0.2177 | 1 |
| a2.jpeg | angry | No clear micro-expression | 0.4646 | 0.0850 | 0.1559 | 0.4646 | 0.3796 | 1 |
| a3.jpeg | angry | No clear micro-expression | 0.3934 | 0.0253 | 0.3934 | 0.3681 | 0.2384 | 1 |
| d1.jpeg | disgust | No clear micro-expression | 0.5308 | 0.2699 | 0.2083 | 0.5308 | 0.2609 | 1 |
| d2.jpeg | disgust | No clear micro-expression | 0.4857 | 0.1661 | 0.4857 | 0.3197 | 0.1946 | 1 |
| d3.jpeg | disgust | No clear micro-expression | 0.4274 | 0.0771 | 0.3504 | 0.4274 | 0.2222 | 1 |
| h1.jpeg | happy | No clear micro-expression | 0.4323 | 0.0739 | 0.4323 | 0.3583 | 0.2094 | 1 |
| h2.jpeg | happy | No clear micro-expression | 0.4826 | 0.2113 | 0.2713 | 0.4826 | 0.2461 | 1 |
| h3.jpeg | happy | No clear micro-expression | 0.4769 | 0.1795 | 0.2974 | 0.4769 | 0.2256 | 1 |

## Summary

- Total images: 9
- Correct under 3-class mapping: 1
- Accuracy: 0.1111 (11.11%)

Predicted label distribution:
- Negative: 1
- No clear micro-expression: 8
- Positive: 0
- Surprise: 0

## Interpretation

- The uncertainty gate is working as designed: most uncertain samples are rejected as No clear micro-expression instead of being forced into Negative.
- This protects against false certainty on subtle or neutral-looking faces.
- Current model quality is not sufficient for reliable classification on this test set (quick 1-epoch demo model).

## Recommendations

1. Train a stronger model (more epochs, balanced classes, validation-based checkpointing).
2. Add a Neutral class explicitly if poker/flat expressions are common.
3. Keep uncertainty gating and tune thresholds using a validation set.
4. For real micro-expression use, prefer short video sequence modeling instead of single-frame image classification.
