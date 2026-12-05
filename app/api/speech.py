from typing import List, Dict, Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Body
from app.services.security import verify_admin_access

from app.db.database import (
    create_or_get_speech_session,
    get_speech_session_by_id,
    get_active_speech_session,
    update_speech_session,
    get_previous_speech_attempts,
    PROTOTYPE_STUDENT_ID
)
from app.db.models import SpeechSessionResponse
from app.services.speech_service import speech_service

router = APIRouter(
    prefix="/api/v1/speech",
    tags=["Speech & Seminar Practice"],
    dependencies=[Depends(verify_admin_access)],
)


@router.get("/session", response_model=Dict[str, Any])
def get_current_speech_session(
    student_id: int = Query(default=PROTOTYPE_STUDENT_ID),
    session_id: str = Query(default="speech_default")
):
    """Returns the current speech practice session state."""
    sess = create_or_get_speech_session(student_id=student_id, session_id=session_id)
    return sess


def _compute_rubric_scores(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Derives deterministic numeric rubric scores strictly from real SpeechPracticeService analysis."""
    covered = analysis.get("covered_points") or []
    partial = analysis.get("partial_points") or []
    missing = analysis.get("missing_points") or []
    total_pts = len(covered) + len(partial) + len(missing)
    coverage_score = ((len(covered) + 0.5 * len(partial)) / total_pts * 100.0) if total_pts > 0 else 80.0

    struct = analysis.get("structure") or {}
    intro_ok = 1.0 if "clear" in str(struct.get("introduction", "")).lower() or "good" in str(struct.get("introduction", "")).lower() else 0.55
    flow_ok = 1.0 if "clear" in str(struct.get("flow", "")).lower() or "logical" in str(struct.get("flow", "")).lower() else 0.65
    concl_ok = 1.0 if "clear" in str(struct.get("conclusion", "")).lower() else 0.50
    structure_score = round(((intro_ok + flow_ok + concl_ok) / 3.0) * 100)

    issue_count = int(analysis.get("grammar_issue_count") or 0)
    grammar_score = max(35, min(100, 100 - (issue_count * 12)))

    timing_status = str(analysis.get("timing_status") or "").lower()
    timing_bonus = 0 if "within" in timing_status else (-8 if "under" in timing_status or "over" in timing_status else 0)

    overall_score = max(25, min(100, round((coverage_score * 0.45) + (structure_score * 0.30) + (grammar_score * 0.25) + timing_bonus)))
    improvements = analysis.get("improvement_points") or analysis.get("improvements") or []
    delivery = analysis.get("delivery_indicators") or []
    coach_summary = " ".join(delivery[:1] + improvements[:2]).strip() or analysis.get("formatted_report", "")

    return {
        "overall_score": overall_score,
        "structure_score": structure_score,
        "grammar_score": grammar_score,
        "missed_points": missing,
        "covered_points": covered,
        "partial_points": partial,
        "coach_summary": coach_summary,
    }


@router.post("/setup", response_model=Dict[str, Any])
def setup_speech_session(
    student_id: Optional[int] = Query(default=None),
    session_id: str = Query(default="speech_default"),
    topic: str = Body(...),
    required_points: List[str] = Body(default=[]),
    time_limit_seconds: Optional[int] = Body(default=None),
    allowed_duration_seconds: Optional[int] = Body(default=None),
    student_id_body: Optional[int] = Body(default=None, alias="student_id"),
):
    """Explicitly configures the topic, points, and time limit."""
    resolved_student_id = student_id if student_id is not None else (student_id_body if student_id_body is not None else PROTOTYPE_STUDENT_ID)
    resolved_limit = time_limit_seconds if time_limit_seconds is not None else (allowed_duration_seconds if allowed_duration_seconds is not None else 180)
    if resolved_limit <= 0:
        raise HTTPException(status_code=400, detail="time_limit_seconds must be positive")
    sess = create_or_get_speech_session(student_id=resolved_student_id, session_id=session_id)
    updated = update_speech_session(sess["id"], {
        "topic": topic.strip(),
        "required_points": required_points,
        "time_limit_seconds": resolved_limit,
        "state": speech_service.STATE_READY
    })
    return {"success": True, "session": updated}


@router.post("/start", response_model=Dict[str, Any])
def start_speech_recording(
    student_id: int = Query(default=PROTOTYPE_STUDENT_ID),
    session_id: str = Query(default="speech_default")
):
    """Transitions state from READY (or FEEDBACK retry) to RECORDING."""
    sess = create_or_get_speech_session(student_id=student_id, session_id=session_id)
    if sess.get("state") not in (speech_service.STATE_READY, speech_service.STATE_FEEDBACK, speech_service.STATE_OPTIONAL_RETRY):
        raise HTTPException(
            status_code=400,
            detail=f"Cannot start recording from state '{sess.get('state')}'. Complete SETUP first."
        )
    updated = update_speech_session(sess["id"], {"state": speech_service.STATE_RECORDING})
    return {"success": True, "session": updated}


@router.post("/finish", response_model=Dict[str, Any])
async def finish_speech_and_analyze(
    student_id: int = Query(default=PROTOTYPE_STUDENT_ID),
    session_id: str = Query(default="speech_default"),
    transcript: str = Body(...),
    duration_seconds: Optional[float] = Body(default=None)
):
    """Finishes speech attempt, processes transcript, and generates structured feedback."""
    res = await speech_service.process_speech_turn(
        student_id=student_id,
        session_id=session_id,
        user_text=transcript,
        duration_seconds=duration_seconds
    )
    if res.get("analysis"):
        res["feedback"] = _compute_rubric_scores(res["analysis"])
    return res


@router.get("/history", response_model=List[Dict[str, Any]])
def get_speech_history(
    topic: str = Query(...),
    student_id: int = Query(default=PROTOTYPE_STUDENT_ID)
):
    """Returns past attempts and feedback for comparison."""
    return get_previous_speech_attempts(student_id=student_id, topic=topic)


@router.post("/analyze-transcript", response_model=Dict[str, Any])
async def analyze_speech_transcript_endpoint(data: Dict[str, Any] = Body(...)):
    """Evaluates a submitted speech transcript and returns real rubric feedback."""
    student_id = int(data.get("student_id") or PROTOTYPE_STUDENT_ID)
    session_id = str(data.get("session_id") or "speech_default")
    transcript = str(data.get("transcript") or "").strip()
    if len(transcript.split()) < 4:
        raise HTTPException(status_code=400, detail="Transcript too short to analyze (minimum 4 words required).")
    duration_seconds = data.get("duration_seconds")
    topic = str(data.get("topic") or "").strip()
    required_points = data.get("required_points")
    allowed_seconds = data.get("time_limit_seconds") or data.get("allowed_duration_seconds")

    sess = create_or_get_speech_session(student_id=student_id, session_id=session_id)
    prep_updates: Dict[str, Any] = {"state": speech_service.STATE_RECORDING}
    if topic:
        prep_updates["topic"] = topic
    elif not sess.get("topic"):
        prep_updates["topic"] = "General Presentation"
    if isinstance(required_points, list):
        prep_updates["required_points"] = required_points
    if allowed_seconds and int(allowed_seconds) > 0:
        prep_updates["time_limit_seconds"] = int(allowed_seconds)
    update_speech_session(sess["id"], prep_updates)

    res = await speech_service.process_speech_turn(
        student_id=student_id,
        session_id=session_id,
        user_text=transcript,
        duration_seconds=float(duration_seconds) if duration_seconds is not None else None
    )
    if res.get("analysis"):
        res["feedback"] = _compute_rubric_scores(res["analysis"])
    return res

