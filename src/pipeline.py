from langgraph.graph import StateGraph, END
from .state import AnalysisState
from .nodes.frame_extractor import extract_frame_node, cleanup_video_reader
from .nodes.face_detector import detect_faces_node, reset_face_tracker
from .nodes.emotion_analyzer import analyze_emotions_node
from .nodes.activity_detector import detect_activities_node, reset_activity_detector
from .nodes.summary_generator import generate_summary_node


def route_frame(state: AnalysisState) -> str:
    """Route to summary if complete, else continue processing."""
    return "done" if state.get("is_complete", False) else "process"


def build_pipeline() -> StateGraph:
    """Build the video analysis LangGraph pipeline."""
    graph = StateGraph(AnalysisState)

    graph.add_node("extract_frame", extract_frame_node)
    graph.add_node("detect_faces", detect_faces_node)
    graph.add_node("analyze_emotions", analyze_emotions_node)
    graph.add_node("detect_activities", detect_activities_node)
    graph.add_node("generate_summary", generate_summary_node)

    graph.set_entry_point("extract_frame")
    graph.add_conditional_edges("extract_frame", route_frame, {"process": "detect_faces", "done": "generate_summary"})
    graph.add_edge("detect_faces", "analyze_emotions")
    graph.add_edge("analyze_emotions", "detect_activities")
    graph.add_edge("detect_activities", "extract_frame")
    graph.add_edge("generate_summary", END)

    return graph.compile()


def reset_pipeline():
    """Reset pipeline for new video."""
    reset_face_tracker()
    reset_activity_detector()


def cleanup_pipeline():
    """Clean up resources."""
    cleanup_video_reader()
