"""
Summary generation node for LangGraph pipeline.
Generates rule-based summary report (no LLM required).
"""

import json
from typing import Dict, Any, List
from collections import Counter
from ..state import AnalysisState


def generate_summary_node(state: AnalysisState) -> Dict[str, Any]:
    """
    LangGraph node: Generate summary report.

    This node:
    1. Aggregates all frame results
    2. Computes emotion statistics
    3. Identifies activity timeline
    4. Counts anomalies
    5. Generates structured summary report

    Returns partial state update with summary.
    """
    video_info = state.get("video_info", {})
    all_frame_results = state.get("all_frame_results", [])
    all_anomalies = state.get("all_anomalies", [])
    frame_skip = state.get("frame_skip", 5)

    # Basic stats
    total_frames = video_info.get("total_frames", 0)
    frames_analyzed = len(all_frame_results)
    fps = video_info.get("fps", 30)
    duration = video_info.get("duration_seconds", 0)

    # Count unique faces
    all_face_ids = set()
    total_face_detections = 0
    for fr in all_frame_results:
        for face in fr.get("faces", []):
            all_face_ids.add(face["id"])
            total_face_detections += 1

    # Emotion statistics
    emotion_counter = Counter()
    for fr in all_frame_results:
        for emotion_data in fr.get("emotions", []):
            emotion = emotion_data.get("emotion", "unknown")
            emotion_counter[emotion] += 1

    total_emotions = sum(emotion_counter.values())
    emotion_distribution = {}
    if total_emotions > 0:
        for emotion, count in emotion_counter.items():
            emotion_distribution[emotion] = round(count / total_emotions * 100, 1)

    dominant_emotion = emotion_counter.most_common(1)[0][0] if emotion_counter else "unknown"

    # Activity statistics
    activity_counter = Counter()
    for fr in all_frame_results:
        for activity in fr.get("activities", []):
            activity_counter[activity] += 1

    detected_activities = list(activity_counter.keys())

    # Build activity timeline
    activity_timeline = []
    current_activity = None
    start_frame = 0

    for fr in all_frame_results:
        frame_num = fr.get("frame_number", 0)
        activities = fr.get("activities", [])
        main_activity = activities[0] if activities else "unknown"

        if main_activity != current_activity:
            if current_activity is not None:
                activity_timeline.append({
                    "activity": current_activity,
                    "start_frame": start_frame,
                    "end_frame": frame_num - frame_skip,
                    "start_time": round(start_frame / fps, 2) if fps > 0 else 0,
                    "end_time": round((frame_num - frame_skip) / fps, 2) if fps > 0 else 0
                })
            current_activity = main_activity
            start_frame = frame_num

    # Add final activity segment
    if current_activity is not None and all_frame_results:
        last_frame = all_frame_results[-1].get("frame_number", 0)
        activity_timeline.append({
            "activity": current_activity,
            "start_frame": start_frame,
            "end_frame": last_frame,
            "start_time": round(start_frame / fps, 2) if fps > 0 else 0,
            "end_time": round(last_frame / fps, 2) if fps > 0 else 0
        })

    # Anomaly statistics
    anomaly_counter = Counter()
    for anomaly in all_anomalies:
        anomaly_counter[anomaly.get("type", "unknown")] += 1

    anomaly_details = []
    for anomaly in all_anomalies[:20]:  # Limit to first 20 anomalies
        anomaly_details.append({
            "frame": anomaly.get("frame", 0),
            "type": anomaly.get("type", "unknown"),
            "description": anomaly.get("description", ""),
            "severity": anomaly.get("severity", "low")
        })

    # Generate text summary
    summary_text = _generate_text_summary(
        frames_analyzed=frames_analyzed,
        unique_faces=len(all_face_ids),
        dominant_emotion=dominant_emotion,
        detected_activities=detected_activities,
        anomaly_count=len(all_anomalies)
    )

    # Build complete summary
    summary = {
        "video_info": {
            "filename": video_info.get("filename", "unknown"),
            "total_frames": total_frames,
            "frames_analyzed": frames_analyzed,
            "fps": fps,
            "duration_seconds": round(duration, 2),
            "frame_skip": frame_skip
        },
        "faces": {
            "total_detections": total_face_detections,
            "unique_faces": len(all_face_ids),
            "face_ids": list(all_face_ids)
        },
        "emotions": {
            "distribution": emotion_distribution,
            "dominant_emotion": dominant_emotion,
            "total_analyzed": total_emotions
        },
        "activities": {
            "detected": detected_activities,
            "timeline": activity_timeline,
            "counts": dict(activity_counter)
        },
        "anomalies": {
            "total_count": len(all_anomalies),
            "by_type": dict(anomaly_counter),
            "details": anomaly_details
        },
        "summary_text": summary_text
    }

    return {
        "summary": summary,
        "is_complete": True
    }


def _generate_text_summary(
    frames_analyzed: int,
    unique_faces: int,
    dominant_emotion: str,
    detected_activities: List[str],
    anomaly_count: int
) -> str:
    """Generate human-readable summary text."""
    parts = []

    parts.append(f"Video analysis complete. {frames_analyzed} frames analyzed.")

    if unique_faces > 0:
        face_text = "face" if unique_faces == 1 else "faces"
        parts.append(f"{unique_faces} unique {face_text} detected")
        parts.append(f"with predominantly {dominant_emotion} expressions.")
    else:
        parts.append("No faces detected in the video.")

    if detected_activities:
        activities_str = ", ".join(detected_activities[:5])
        parts.append(f"Main activities: {activities_str}.")

    if anomaly_count > 0:
        anomaly_text = "anomaly" if anomaly_count == 1 else "anomalies"
        parts.append(f"{anomaly_count} {anomaly_text} detected.")
    else:
        parts.append("No anomalies detected.")

    return " ".join(parts)


def save_report(summary: Dict[str, Any], output_path: str):
    """Save summary report to JSON file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def save_answers_txt(summary: Dict[str, Any], output_path: str):
    """Save Tech Challenge answers as TXT file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("TECH CHALLENGE - FASE 4 - RESPOSTAS\n")
        f.write("=" * 60 + "\n\n")

        video_info = summary.get("video_info", {})
        f.write("1. INFORMACOES DO VIDEO\n")
        f.write(f"   Arquivo: {video_info.get('filename', 'N/A')}\n")
        f.write(f"   Frames analisados: {video_info.get('frames_analyzed', 0)}\n")
        f.write(f"   Duracao: {video_info.get('duration_seconds', 0):.1f}s\n\n")

        faces = summary.get("faces", {})
        f.write("2. RECONHECIMENTO FACIAL\n")
        f.write(f"   Faces detectadas: {faces.get('unique_faces', 0)}\n\n")

        emotions = summary.get("emotions", {})
        f.write("3. ANALISE DE EMOCOES\n")
        f.write(f"   Emocao dominante: {emotions.get('dominant_emotion', 'N/A')}\n")
        for emotion, pct in sorted(emotions.get("distribution", {}).items(), key=lambda x: -x[1]):
            f.write(f"   - {emotion}: {pct}%\n")
        f.write("\n")

        activities = summary.get("activities", {})
        f.write("4. ATIVIDADES DETECTADAS\n")
        f.write(f"   {activities.get('detected', [])}\n\n")

        anomalies = summary.get("anomalies", {})
        f.write("5. ANOMALIAS\n")
        f.write(f"   Total: {anomalies.get('total_count', 0)}\n")
        for detail in anomalies.get("details", [])[:5]:
            f.write(f"   - Frame {detail.get('frame', 0)}: {detail.get('type', 'N/A')}\n")
        f.write("\n")

        f.write("6. RESUMO\n")
        f.write(f"   {summary.get('summary_text', 'N/A')}\n")
