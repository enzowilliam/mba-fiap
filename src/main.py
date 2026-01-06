import os
import sys
import argparse

from .pipeline import build_pipeline, reset_pipeline, cleanup_pipeline
from .state import AnalysisState
from .utils.video_utils import VideoReader, save_analyzed_frames, save_annotated_video
from .nodes.summary_generator import save_report, save_answers_txt


def process_video(video_path: str, output_dir: str = "output",
                  frame_skip: int = 90, save_annotated: bool = True) -> dict:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    os.makedirs(output_dir, exist_ok=True)

    with VideoReader(video_path) as reader:
        video_info = reader.get_info()
        total_frames = video_info["total_frames"]

    print(f"Processing: {video_path}")
    print(f"Frames: {total_frames} | Analyzing: ~{total_frames // frame_skip} frames")

    reset_pipeline()
    pipeline = build_pipeline()

    initial_state: AnalysisState = {
        "video_path": video_path,
        "output_path": output_dir,
        "frame_skip": frame_skip,
        "current_frame_idx": 0,
        "total_frames": total_frames,
        "all_frame_results": [],
        "all_anomalies": [],
        "emotion_history": {},
        "position_history": {},
        "is_complete": False,
    }

    estimated_iterations = total_frames // frame_skip
    config = {"recursion_limit": estimated_iterations * 5 + 100}

    try:
        result = pipeline.invoke(initial_state, config=config)
        current_state = result
    except Exception as e:
        print(f"Error: {e}")
        current_state = initial_state
        current_state["is_complete"] = True

    summary = current_state.get("summary", {})
    frame_results = current_state.get("all_frame_results", [])

    if save_annotated:
        save_annotated_video(video_path, os.path.join(output_dir, "annotated_video.mp4"), frame_results, frame_skip)

    save_analyzed_frames(video_path, output_dir, frame_results, frame_skip)
    save_report(summary, os.path.join(output_dir, "report.json"))
    save_answers_txt(summary, os.path.join(output_dir, "respostas_tech_challenge.txt"))

    cleanup_pipeline()

    print(f"Done! Output: {output_dir}/")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Video Analysis - Tech Challenge Phase 4")
    parser.add_argument("video", nargs="?", default="Docs/Facial_recognition_video.mp4", help="Video file path")
    parser.add_argument("-o", "--output", default="output", help="Output directory")
    parser.add_argument("-s", "--frame-skip", type=int, default=90, help="Frame skip (default: 90 = ~3s)")
    parser.add_argument("--no-annotated", action="store_true", help="Skip annotated video")

    args = parser.parse_args()

    try:
        process_video(args.video, args.output, args.frame_skip, not args.no_annotated)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
