import argparse
import os
import subprocess
import sys


def run_cmd(cmd):
    print("\n[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end VideoMAE -> MViT-Tiny -> MobileNetV3 pipeline")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--skip-stage-b", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    py = sys.executable

    stage_a_dir = os.path.join(args.output_dir, "stage_a_teacher")
    stage_b_dir = os.path.join(args.output_dir, "stage_b_small_teacher")
    stage_c_dir = os.path.join(args.output_dir, "stage_c_student_kd")
    stage_d_dir = os.path.join(args.output_dir, "stage_d_student_finetune")

    # Stage A
    run_cmd(
        [
            py,
            "train_stage_a_teacher.py",
            "--metadata-csv",
            args.metadata_csv,
            "--output-dir",
            stage_a_dir,
            "--num-frames",
            str(args.num_frames),
            "--image-size",
            str(args.image_size),
        ]
    )

    if args.skip_stage_b:
        print("[INFO] Stage B skipped. Running direct teacher -> student distillation.")

        stage_c_teacher_ckpt = os.path.join(stage_a_dir, "best.pt")
        stage_c_teacher_type = "videomae"
    else:
        # Stage B
        run_cmd(
            [
                py,
                "train_stage_b_small_teacher.py",
                "--metadata-csv",
                args.metadata_csv,
                "--teacher-ckpt",
                os.path.join(stage_a_dir, "best.pt"),
                "--output-dir",
                stage_b_dir,
                "--num-frames",
                str(args.num_frames),
                "--image-size",
                str(args.image_size),
            ]
        )

        stage_c_teacher_ckpt = os.path.join(stage_b_dir, "best.pt")
        stage_c_teacher_type = "small"

    # Stage C
    run_cmd(
        [
            py,
            "train_stage_c_student_kd.py",
            "--metadata-csv",
            args.metadata_csv,
            "--teacher-ckpt",
            stage_c_teacher_ckpt,
            "--teacher-type",
            stage_c_teacher_type,
            "--output-dir",
            stage_c_dir,
            "--num-frames",
            str(args.num_frames),
            "--image-size",
            str(args.image_size),
        ]
    )

    # Stage D
    run_cmd(
        [
            py,
            "train_stage_d_student_finetune.py",
            "--metadata-csv",
            args.metadata_csv,
            "--student-ckpt",
            os.path.join(stage_c_dir, "best.pt"),
            "--output-dir",
            stage_d_dir,
            "--num-frames",
            str(args.num_frames),
            "--image-size",
            str(args.image_size),
        ]
    )

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
