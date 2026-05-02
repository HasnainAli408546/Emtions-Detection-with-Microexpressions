import requests, os

frames_dir = r"d:\Code\FYP\emotion-detection\runtime\frames\frames_f6724ae9"
for f in ["frame_00000.jpg", "frame_00005.jpg", "frame_00010.jpg", "frame_00015.jpg"]:
    fp = os.path.join(frames_dir, f)
    r = requests.post(
        "http://127.0.0.1:8000/api/v1/micro-predict",
        files={"file": (f, open(fp, "rb"), "image/jpeg")},
    )
    d = r.json()
    pred = d["prediction"]
    conf = d["confidence"]
    scores = d["scores"]
    print(f"{f}: {pred} ({conf:.1f}%) | {scores}")
