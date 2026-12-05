"""
Mizo Normal Chat Service
========================
Dedicated agent for General Conversation & English Communication Coaching.

Purpose:
- General conversation
- English communication practice
- Grammar correction when useful
- General questions
- Natural conversation

Strict Isolation Boundaries:
- Must NOT automatically become a tutor simply because the user mentions studying.
- Must NOT load syllabus material.
- Must NOT run speech analysis.
- Keeps working memory isolated from Study and Speech agents.
- Old study topics (e.g., Forward Kinematics) do NOT appear in Normal Chat responses
  unless explicitly requested by the user.
"""

from typing import Dict, Any, List, Optional

from app.db.database import (
    get_student,
    get_session_by_id,
    get_active_session,
    get_session_context,
    reset_session_context,
)
from app.services.context_service import update_conversation_topic_state
from app.services.personalization_service import personalization_service
from app.services.memory_service import memory_manager
from app.services.llm_service import llm_service, LLMServiceError


class NormalChatService:
    """
    Dedicated Normal Communication & English Coaching Agent.
    """
    _working_turns: Dict[str, List[str]] = {}

    @classmethod
    def get_isolated_topic_state(cls, session_id: str, student_id: int, user_text: str) -> Dict[str, Any]:
        """
        Updates and retrieves normal conversation topic state without contaminating from tutor or speech sessions.
        """
        prev_ctx = get_session_context(session_id) if session_id else {}
        return update_conversation_topic_state(
            session_id=session_id,
            student_id=student_id,
            user_text=user_text,
            last_mizo_question=prev_ctx.get("last_mizo_question", "")
        )

    @classmethod
    def clear_working_context(cls, student_id: int, session_id: Optional[str] = None):
        """Clears working context for the learner."""
        sess = get_session_by_id(session_id) if session_id else get_active_session(student_id)
        if sess and sess.get("session_id"):
            sid = sess["session_id"]
            cls._working_turns.pop(sid, None)
            reset_session_context(sid)
        elif session_id:
            cls._working_turns.pop(session_id, None)
            reset_session_context(session_id)

    @classmethod
    def get_working_context(cls, student_id: int, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Returns the current working context for normal chat."""
        sess = get_session_by_id(session_id) if session_id else get_active_session(student_id)
        if not sess or not sess.get("session_id"):
            return {"recent_user_turns": [], "current_topic": None}
        sid = sess["session_id"]
        ctx = get_session_context(sid)
        return {
            "recent_user_turns": list(cls._working_turns.get(sid, [])),
            "current_topic": ctx.get("current_topic") or None,
            "current_subtopic": ctx.get("current_subtopic") or None,
        }

    @classmethod
    async def process_chat_turn(
        cls,
        student_id: int,
        session_id: str,
        user_text: str,
        is_typed_text: bool = False
    ) -> Dict[str, Any]:
        """
        Processes a conversation turn strictly within the Normal Chat workspace.
        """
        student = get_student(student_id) or {}
        st_name = student.get("name") or "there"

        if session_id and user_text and user_text.strip():
            turns = cls._working_turns.setdefault(session_id, [])
            turns.append(user_text.strip())
            if len(turns) > 10:
                cls._working_turns[session_id] = turns[-10:]

        # 1. Update isolated topic state
        conv_context = cls.get_isolated_topic_state(session_id, student_id, user_text)

        # 2. Linguistic evaluation (grammar corrections, vocabulary suggestions)
        g_errs, v_suggs, flu, pac, conf = personalization_service.evaluate_utterance(
            text=user_text,
            student_id=student_id,
            session_id=session_id
        )

        # 3. Build LLM Context strictly with mode="coach" (no syllabus or RAG injection)
        context = memory_manager.build_llm_context(
            student_id=student_id,
            session_id=session_id,
            current_message=user_text,
            mode="coach",
            rag_context="",  # strictly empty in Normal Chat
            max_recent_messages=8
        )

        # Ensure no accidental syllabus leak in prompt
        system_prompt = context.get("system_prompt", "")
        # Add explicit guard ensuring general communication persona
        chat_guard = (
            f"\nYou are Mizo, a friendly, intelligent human-like English communication coach for {st_name}. "
            "Speak naturally and conversationally using everyday words and natural contractions ('I'm', 'you're', 'that's', 'don't', 'we'll'). "
            "Respond directly and genuinely to what the student actually said before adding a thought or asking a natural follow-up. "
            "Keep responses concise (1 to 3 short sentences max) suitable for speech. "
            "Do not sound scripted, textbook-like, or like an interviewer. Never force lessons or repetitive questions. "
            "If offering a correction, acknowledge their thought first, gently model the natural phrasing without a grammar lecture, and keep the conversation flowing."
        )
        system_prompt += chat_guard

        reply_text = ""
        provider_used = "ollama"
        is_fallback = False
        latency_ms = 0.0

        try:
            llm_res = await llm_service.generate_response(
                messages=context["messages"],
                system_prompt=system_prompt
            )
            reply_text = llm_res.text
            provider_used = f"{llm_res.provider} ({llm_res.model})"
            is_fallback = llm_res.is_fallback
            latency_ms = llm_res.latency_ms
        except LLMServiceError as e:
            reply_text = e.user_message
            provider_used = f"error ({e.category})"
        except Exception as e:
            reply_text = "I encountered a temporary connection issue reaching the AI service. Please check your internet connection or try again."
            provider_used = "error (timeout_or_network)"

        # Record metrics for conversation practice
        personalization_service.record_interaction_metrics(
            student_id=student_id,
            session_id=session_id,
            grammar_errors=g_errs,
            vocab_suggestions=v_suggs,
            fluency_score=flu,
            pacing_score=pac,
            confidence_score=conf
        )

        return {
            "reply_text": reply_text,
            "response": reply_text,
            "provider_used": provider_used,
            "is_fallback": is_fallback,
            "latency_ms": latency_ms,
            "grammar_errors": g_errs,
            "vocab_suggestions": v_suggs,
            "fluency_score": flu,
            "pacing_score": pac,
            "confidence_score": conf,
            "current_topic": conv_context.get("current_topic") or ""
        }


normal_chat_service = NormalChatService()
