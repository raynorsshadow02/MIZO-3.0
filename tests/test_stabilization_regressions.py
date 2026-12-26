import io
import json
import struct
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.db.database import (
    PROTOTYPE_STUDENT_ID,
    add_conversation_message,
    create_session,
    create_student,
    delete_learner_data,
    get_all_topics_for_subject,
    get_connection,
    get_db_settings,
    get_session_by_id,
    get_student,
    get_subject,
    init_db,
    create_device,
    restart_onboarding,
    reset_student_to_fresh,
    update_db_settings,
    update_speech_session,
    update_student,
    update_student_subject_progress,
)
from app.main import app
from app.services.agent_router import AgentRoute, agent_router
from app.services.context_service import (
    extract_durable_facts,
    extract_topic_and_entities,
    update_conversation_topic_state,
)
from app.services.latency_tracker import LatencyTracker
from app.services.llm_service import LLMErrorCategory, LLMService, classify_error
from app.services.memory_service import memory_manager
from app.services.normal_chat_service import normal_chat_service
from app.services.personalization_service import personalization_service
from app.services.rag_service import rag_service
from app.services.security import (
    sanitize_upload_filename,
    safe_upload_path,
    validate_external_provider_url,
)
from app.services.study_document_service import study_doc_service
from app.services.stt_service import stt_service
from app.services.tts_service import tts_service
from app.services.tutor_service import SubjectTutorService


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clean_state():
    init_db()
    reset_student_to_fresh(PROTOTYPE_STUDENT_ID)
    SubjectTutorService.reset_study_session()
    yield
    SubjectTutorService.reset_study_session()
    reset_student_to_fresh(PROTOTYPE_STUDENT_ID)


# ---------------------------------------------------------------------------
# Workflow 1: Onboarding Weakness Extraction, Regex Expand, Tier-0 & Reset
# ---------------------------------------------------------------------------
def test_workflow1_onboarding_weakness_and_regex_backref():
    personalization_service.extract_and_update_student_memory(
        PROTOTYPE_STUDENT_ID,
        "I am struggling with presenting and I feel nervous when presenting."
    )
    st = get_student(PROTOTYPE_STUDENT_ID)
    weaknesses = st.get("weaknesses") or []
    assert any("Presenting" in w or "presenting" in w for w in weaknesses), f"Clipped weaknesses: {weaknesses}"

    errs, _, _, _, _ = personalization_service.evaluate_utterance(
        "He are going home and I didn't went there.",
        student_id=PROTOTYPE_STUDENT_ID
    )
    for err in errs:
        assert "\\1" not in err.get("correction", ""), f"Literal backreference leaked: {err}"


def test_workflow1_tier0_projects_and_restart_onboarding():
    res = LLMService.resolve_tier0("What are my projects?")
    assert res is not None and res.get("handled") is True
    assert "project" in res["reply_text"].lower() or "saved" in res["reply_text"].lower()

    restart_onboarding(PROTOTYPE_STUDENT_ID)
    reset = get_student(PROTOTYPE_STUDENT_ID)
    assert reset is not None
    assert reset["onboarding_completed"] == 0
    assert reset["onboarding_step"] == "ask_name"
    assert reset["grammar_score"] == 0.0


# ---------------------------------------------------------------------------
# Workflow 2: Normal Chat Memory, Context Switching, Acronyms & Router
# ---------------------------------------------------------------------------
def test_workflow2_context_acronyms_topic_change_and_favorite_replace():
    cat, key, val = extract_durable_facts("My favorite hobby is AI and I work late.")
    assert (cat, key) == ("favorite_things", "favorite_hobby")
    assert val == "AI"

    # Bare "Mizo" greeting must NOT be classified as robotics
    top, sub, _ = extract_topic_and_entities("Hey Mizo, how are you today?")
    assert top != "robotics"

    # Topic change naming a new topic switches cleanly instead of dropping to empty
    top2, sub2, _ = extract_topic_and_entities(
        "Let's change the topic to kinematics",
        current_topic="anime",
        current_subtopic="One Piece",
        current_entities=["Zoro"],
    )
    assert top2 == "physics_and_engineering"
    assert sub2 == "Kinematics"

    # Same-key favorite replacement in DB memories
    update_conversation_topic_state("ses_wf2", PROTOTYPE_STUDENT_ID, "My favorite character is Zoro.")
    update_conversation_topic_state("ses_wf2", PROTOTYPE_STUDENT_ID, "My favorite character is Luffy.")
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT memory_text FROM memories WHERE student_id = ? AND category = 'favorite_things' AND memory_text LIKE 'favorite_character:%'",
            (PROTOTYPE_STUDENT_ID,),
        ).fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
    assert "Luffy" in rows[0][0]


def test_workflow2_memory_prompt_scores_keywords_and_router():
    profile = memory_manager.get_student_profile(999999)
    assert "favorite_things" in profile and "durable_memories" in profile

    restart_onboarding(PROTOTYPE_STUDENT_ID)
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE students SET baseline_grammar = NULL, grammar_score = NULL WHERE id = ?",
            (PROTOTYPE_STUDENT_ID,),
        )
        conn.commit()
    finally:
        conn.close()
    ctx = memory_manager.build_llm_context(
        student_id=PROTOTYPE_STUDENT_ID,
        session_id="ses_wf2_ctx",
        current_message="Tell me about AI",
        mode="coach",
    )
    prompt = ctx["system_prompt"]
    assert "None%" not in prompt
    assert "Not assessed" in prompt
    assert "Strictness:" in prompt
    assert prompt.count("- Relevant Saved Memories:") == 1

    normal_chat_service.clear_working_context("ses_wf2_ctx")
    assert agent_router.route_intent("Can we practice?")["route"] == AgentRoute.AMBIGUOUS.value
    assert agent_router.route_intent("Let's continue talking about movies")["route"] == AgentRoute.NORMAL_CHAT.value


# ---------------------------------------------------------------------------
# Workflow 3: Study Tutor Multi-Doc Append, Topic Persistence, Quiz & RAG
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_workflow3_multidoc_topic_persistence_quiz_and_rag(tmp_path):
    doc1 = tmp_path / "unit1.txt"
    doc2 = tmp_path / "unit2.txt"
    doc1.write_text(
        "Unit 1: Motion Fundamentals\n"
        "Forward Kinematics calculates the Cartesian position and orientation of the end-effector from joint angles.\n",
        encoding="utf-8",
    )
    doc2.write_text(
        "Unit 2: Feedback Control\n"
        "PID Control computes proportional, integral, and derivative error corrections for stability.\n",
        encoding="utf-8",
    )

    r1 = study_doc_service.index_and_load_study_material(doc1, "unit1.txt", student_id=PROTOTYPE_STUDENT_ID)
    sub_id = r1["subject_id"]
    topics_after_1 = get_all_topics_for_subject(sub_id)
    assert len(topics_after_1) >= 1

    r2 = study_doc_service.index_and_load_study_material(
        doc2, "unit2.txt", student_id=PROTOTYPE_STUDENT_ID, target_subject_id=sub_id
    )
    topics_after_2 = get_all_topics_for_subject(sub_id)
    assert len(topics_after_2) > len(topics_after_1), "Uploading second document wiped prior units!"

    # Explicit topic selection persists to active session
    sess_id = "ses_wf3"
    create_session(PROTOTYPE_STUDENT_ID, "tutor", session_id=sess_id)
    SubjectTutorService.set_active_subject_and_topic(PROTOTYPE_STUDENT_ID, sess_id, sub_id, topics_after_2[0]["id"])
    target_topic = topics_after_2[-1]
    res_sel = await SubjectTutorService.process_tutor_turn(
        PROTOTYPE_STUDENT_ID, sess_id, f"Teach me about {target_topic['topic_name']}"
    )
    assert res_sel["current_topic"] == target_topic["topic_name"]

    # Student-scoped reset must not wipe another student's active session
    other_id = create_student({"name": "Isolated Student"})["id"]
    other_sess = "ses_wf3_other"
    SubjectTutorService.set_active_subject_and_topic(other_id, other_sess, sub_id, topics_after_2[0]["id"])
    SubjectTutorService.reset_study_session(student_id=PROTOTYPE_STUDENT_ID)
    assert other_sess in SubjectTutorService._session_active_topics

    # Quiz false-positive resistance (echoing question word "robot" must not pass)
    ok, _ = SubjectTutorService.evaluate_quiz_answer(
        {"topic_name": "Forward Kinematics"},
        "I think it heats the robot motor",
        {
            "question": "What does forward kinematics calculate for a robot arm?",
            "expected_keywords": ["position", "orientation", "end-effector", "joint angles"],
            "correct_answer": "It calculates Cartesian position and orientation of the end-effector from joint angles.",
        },
    )
    assert ok is False

    # RAG chunking safety & DB-switch cache invalidation
    assert rag_service.chunk_text("") == []
    assert len(rag_service.chunk_text("one two three four", chunk_size=2, overlap=5)) >= 2


# ---------------------------------------------------------------------------
# Workflow 4: Speech Coach API End-to-End Flow
# ---------------------------------------------------------------------------
def test_workflow4_speech_coach_end_to_end():
    with TestClient(app) as client:
        r_setup = client.post(
            f"/api/v1/speech/setup?student_id={PROTOTYPE_STUDENT_ID}&session_id=ses_wf4_speech",
            json={
                "topic": "Robotics Ethics",
                "allowed_duration_seconds": 60,
            },
        )
        assert r_setup.status_code == 200
        assert client.post(
            f"/api/v1/speech/start?student_id={PROTOTYPE_STUDENT_ID}&session_id=ses_wf4_speech"
        ).status_code == 200
        assert client.post(
            f"/api/v1/speech/finish?student_id={PROTOTYPE_STUDENT_ID}&session_id=ses_wf4_speech",
            json={
                "transcript": "Today I want to talk about robotics ethics and safe deployment.",
                "duration_seconds": 35,
            },
        ).status_code == 200

        r_an = client.post(
            "/api/v1/speech/analyze-transcript",
            json={
                "student_id": PROTOTYPE_STUDENT_ID,
                "session_id": "ses_wf4_speech",
                "topic": "Robotics Ethics",
                "duration_seconds": 40,
                "transcript": (
                    "Today I want to talk about robotics ethics. First, autonomous machines need clear safety rules. "
                    "Second, engineers must audit sensors carefully so people remain safe in real deployments."
                ),
            },
        )
        assert r_an.status_code == 200
        body = r_an.json()
        assert body["feedback"]["overall_score"] > 0
        assert isinstance(body["feedback"]["structure_score"], (int, float))
        assert isinstance(body["feedback"]["grammar_score"], (int, float))

        r_hist = client.get(f"/api/v1/speech/history?topic=Robotics%20Ethics&student_id={PROTOTYPE_STUDENT_ID}")
        assert r_hist.status_code == 200
        assert isinstance(r_hist.json(), list) and len(r_hist.json()) >= 1

        # Retry from FEEDBACK allowed
        r_retry = client.post(f"/api/v1/speech/start?student_id={PROTOTYPE_STUDENT_ID}&session_id=ses_wf4_speech")
        assert r_retry.status_code == 200


# ---------------------------------------------------------------------------
# Workflow 5: TTS Fallback WAV, STT Auto Language, Latency Tracker & Firmware
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_workflow5_tts_stt_latency_and_firmware_contracts(tmp_path):
    bad_mp3 = tmp_path / "corrupt.mp3"
    out_wav = tmp_path / "out.wav"
    bad_mp3.write_bytes(b"ID3NOT_REALLY_MP3_CORRUPT_PAYLOAD")
    tts_service._convert_mp3_to_wav(bad_mp3, out_wav)
    assert out_wav.exists()
    hdr = out_wav.read_bytes()[:12]
    assert hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE", "TTS copied raw non-WAV bytes on PyAV failure!"

    # STT auto-detect omits forced "en"
    wav_file = tmp_path / "sample.wav"
    wav_file.write_bytes(_make_wav_bytes(0.2))
    captured_data = {}

    async def fake_post(url, headers=None, files=None, data=None):
        captured_data.update(data or {})
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"text": "Hello Mizo", "duration": 0.2, "language": "en", "segments": []}
        return resp

    mock_client = MagicMock()
    mock_client.is_closed = False
    mock_client.post = AsyncMock(side_effect=fake_post)

    with patch.object(settings, "STT_LANGUAGE", "auto"), \
         patch.object(settings, "GROQ_API_KEY", "gsk_test_dummy"), \
         patch("app.services.stt_service.get_db_settings", return_value={"groq_api_key": "gsk_test_dummy"}), \
         patch("app.services.stt_service._get_stt_client", return_value=mock_client):
        res = await stt_service.transcribe_audio_with_metadata(wav_file)
    assert res["text"] == "Hello Mizo"
    assert "language" not in captured_data

    # Latency tracker finishes active turns cleanly
    tracker = LatencyTracker()
    tracker.start_turn("t_leak", input_type="audio")
    rec = tracker.finish_turn_if_active("t_leak", total_e2e_ms=12.5)
    assert rec is not None
    assert tracker.finish_turn_if_active("t_leak", total_e2e_ms=99.0) is None

    # Error classification HTTP code precedence over message substring
    assert classify_error(RuntimeError("Groq API returned HTTP 401: timeout token invalid")) == LLMErrorCategory.AUTHENTICATION_ERROR

    # Firmware static checks
    ino = Path("firmware/esp32_s3_mizo/esp32_s3_mizo.ino").read_text(encoding="utf-8")
    assert "recoverFromProcessing(" in ino
    assert "audioFormat != 1 || bitsPerSample != 16" in ino
    assert "kingshaikh" not in ino
    assert "mizo_esp32_secret_key_123" not in ino


# ---------------------------------------------------------------------------
# Workflow 6: DB Foreign Keys, Delete/Recreate, SQL Whitelist, Mastery Clamp
# ---------------------------------------------------------------------------
def test_workflow6_db_integrity_fk_whitelist_and_clamp():
    conn = get_connection()
    try:
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    finally:
        conn.close()
    assert fk == 1

    with pytest.raises(ValueError):
        update_student_subject_progress(PROTOTYPE_STUDENT_ID, 1, {"id = 999 --": 5})
    with pytest.raises(ValueError):
        update_speech_session("ses_bad", {"malicious_col": "x"})

    # Clamp mastery_score <= 100
    s2_id = create_student({"name": "Clamp Learner"})["id"]
    res_doc = study_doc_service.index_and_load_study_material(
        Path("README.md") if Path("README.md").exists() else Path("requirements.txt"),
        "requirements.txt",
        student_id=s2_id,
    )
    sub_id = res_doc["subject_id"]
    prog = update_student_subject_progress(s2_id, sub_id, {"completed_topics": [1, 2, 3, 4, 5]})
    assert prog["mastery_score"] <= 100.0

    # Distinct session creation & clean atomic delete (resets secondary learner cleanly)
    sid1 = create_session(s2_id, "coach")
    sid2 = create_session(s2_id, "coach")
    assert sid1 != sid2
    reset_s2 = delete_learner_data(s2_id)
    assert reset_s2["onboarding_completed"] == 0
    assert reset_s2["name"] == "New Learner"


# ---------------------------------------------------------------------------
# Workflow 7: Security Hardening (Traversal, SSRF, Auth, Masking, 413 Cap)
# ---------------------------------------------------------------------------
def test_workflow7_security_traversal_ssrf_auth_and_size_cap(tmp_path):
    from fastapi import HTTPException
    assert sanitize_upload_filename("clean_notes.pdf") == "clean_notes.pdf"
    with pytest.raises(HTTPException):
        sanitize_upload_filename("../../etc/passwd")
    with pytest.raises(HTTPException):
        safe_upload_path(tmp_path, "../escape.txt")

    with pytest.raises(ValueError):
        validate_external_provider_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_external_provider_url("file:///etc/passwd")

    dev = create_device("WF7 Robot")
    dev_key = dev["api_key"]

    with TestClient(app) as client:
        with patch.object(settings, "ADMIN_API_KEY", "wf7_admin_secret"), \
             patch.object(settings, "REQUIRE_AUTH", True), \
             patch.object(settings, "REQUIRE_DEVICE_AUTH", True):
            # Admin auth enforcement
            assert client.get("/api/v1/admin/settings").status_code == 401
            assert client.get("/api/v1/admin/settings", headers={"X-Admin-Key": "wrong"}).status_code == 401
            assert client.get("/api/v1/admin/settings", headers={"X-Admin-Key": "wf7_admin_secret"}).status_code == 200

            # SSRF blocked on settings save
            r_ssrf = client.post(
                "/api/v1/admin/settings",
                json={"ollama_base_url": "http://169.254.169.254/latest"},
                headers={"X-Admin-Key": "wf7_admin_secret"},
            )
            assert r_ssrf.status_code == 400

            # Device keys masked
            r_devs = client.get("/api/v1/devices", headers={"X-Admin-Key": "wf7_admin_secret"})
            assert r_devs.status_code == 200
            dev_list = r_devs.json()
            assert isinstance(dev_list, list) and len(dev_list) >= 1
            for d in dev_list:
                assert dev_key not in str(d.get("api_key", ""))

            # ESP32 ping device key validation
            assert client.get("/api/v1/esp32/ping", headers={"X-Device-Key": "invalid"}).status_code == 401
            assert client.get("/api/v1/esp32/ping", headers={"X-Device-Key": dev_key}).status_code == 200

            # Oversized upload rejected with 413
            huge = io.BytesIO(b"A" * (15 * 1024 * 1024 + 64))
            r_big = client.post(
                "/api/v1/esp32/audio",
                files={"audio": ("huge.wav", huge, "audio/wav")},
                data={"student_id": "1"},
                headers={"X-Device-Key": dev_key},
            )
            assert r_big.status_code == 413


@pytest.mark.asyncio
async def test_workflow8_mizo_stop_button_and_voice_snooze_sync():
    from app.services.llm_service import LLMResult
    from app.services.voice_service import is_stop_command, voice_manager, VoiceState

    assert is_stop_command("Mizo stop") is True
    assert is_stop_command("Hey Mizo please stop") is True
    assert is_stop_command("Mezo stop") is True

    with TestClient(app) as client:
        # Wake first via manual_activate
        r_wake0 = client.post("/api/v1/esp32/manual_activate", json={"action": "activate", "timeout_seconds": 30.0})
        assert r_wake0.status_code == 200
        ping_awake = client.get("/api/v1/esp32/ping").json()
        assert ping_awake["is_snoozed"] is False
        seq_before_stop = ping_awake["stop_seq"]
        wake_before = ping_awake["wake_seq"]

        # Dashboard "Mizo Stop" button endpoint bumps stop_seq and enters STANDBY/snooze
        r_stop = client.post("/api/v1/esp32/stop")
        assert r_stop.status_code == 200
        stop_data = r_stop.json()
        assert stop_data["command"] == "stop"
        assert stop_data["is_snoozed"] is True
        assert stop_data["voice_state"] == "STANDBY"
        assert stop_data["stop_seq"] == seq_before_stop + 1

        ping_snoozed = client.get("/api/v1/esp32/ping").json()
        assert ping_snoozed["is_snoozed"] is True
        assert ping_snoozed["stop_seq"] == stop_data["stop_seq"]

        # Manual activate wakes from snooze and increments wake_seq
        r_wake1 = client.post("/api/v1/esp32/manual_activate", json={"action": "activate", "timeout_seconds": 30.0})
        assert r_wake1.status_code == 200
        ping_rewoken = client.get("/api/v1/esp32/ping").json()
        assert ping_rewoken["is_snoozed"] is False
        assert ping_rewoken["wake_seq"] == wake_before + 1

        # Voice "Mizo stop" during active audio returns control JSON (no WAV) and snoozes
        wav_bytes = _make_wav_bytes(0.4)
        with patch("app.services.stt_service.stt_service.transcribe_audio_with_metadata", new_callable=AsyncMock) as mock_stt:
            mock_stt.return_value = {"text": "Mizo stop", "duration_seconds": 0.4, "language": "en"}
            r_voice_stop = client.post(
                "/api/v1/esp32/audio?format=audio",
                files={"audio": ("inmp441.wav", io.BytesIO(wav_bytes), "audio/wav")},
                data={"student_id": "1"},
            )
        assert r_voice_stop.status_code == 200
        assert "application/json" in r_voice_stop.headers["content-type"]
        vs_data = r_voice_stop.json()
        assert vs_data["command"] == "stop"
        assert vs_data["is_snoozed"] is True
        assert vs_data["audio_url"] is None

        # Mid-turn stop cancellation: if /stop fires while LLM is generating, no TTS/audio is returned and state stays snoozed
        client.post("/api/v1/esp32/manual_activate", json={"action": "activate", "timeout_seconds": 30.0})
        update_student(PROTOTYPE_STUDENT_ID, {"onboarding_completed": 1, "name": "Tester"})

        async def _slow_llm_stopped_midturn(*args, **kwargs):
            from app.api.esp32 import _trigger_esp32_stop
            _trigger_esp32_stop("test_concurrent_stop_button")
            return LLMResult(text="Should never play", provider="mock", model="mock", is_fallback=False, latency_ms=10.0)

        with patch("app.services.stt_service.stt_service.transcribe_audio_with_metadata", new_callable=AsyncMock) as mock_stt, \
             patch("app.services.llm_service.llm_service.generate_response", side_effect=_slow_llm_stopped_midturn), \
             patch("app.services.tts_service.TTSService.synthesize_to_file", new_callable=AsyncMock) as mock_tts:
            mock_stt.return_value = {"text": "How are robots used in modern healthcare today?", "duration_seconds": 0.4, "language": "en"}
            mock_tts.return_value = ("/audio/mock.wav", "mock.wav")
            r_aborted = client.post(
                "/api/v1/esp32/audio?format=audio",
                files={"audio": ("inmp441.wav", io.BytesIO(wav_bytes), "audio/wav")},
                data={"student_id": "1"},
            )
        assert r_aborted.status_code == 200
        assert "application/json" in r_aborted.headers["content-type"]
        assert r_aborted.json()["command"] == "stop"
        assert mock_tts.await_count == 0
        assert voice_manager.state in (VoiceState.WAKE_LISTENING, VoiceState.STANDBY, VoiceState.SNOOZED)

        # Dashboard Mic / Mizo button (trigger_capture=True) bumps listen_seq and reports hw_phase='listening'
        listen_before = client.get("/api/v1/esp32/ping").json()["listen_seq"]
        r_mic = client.post(
            "/api/v1/esp32/manual_activate",
            json={"action": "activate", "timeout_seconds": 30.0, "trigger_capture": True},
        )
        assert r_mic.status_code == 200
        assert r_mic.json()["listen_seq"] == listen_before + 1
        assert client.get("/api/v1/esp32/voice_state").json()["hw_phase"] == "listening"

        # Hardware live phase updates via /ping?hw_phase=... propagate immediately to /voice_state
        assert client.get("/api/v1/esp32/ping?hw_phase=thinking").json()["hw_phase"] == "thinking"
        assert client.get("/api/v1/esp32/voice_state").json()["hw_phase"] == "thinking"
        assert client.get("/api/v1/esp32/ping?hw_phase=speaking").json()["hw_phase"] == "speaking"
        assert client.get("/api/v1/esp32/voice_state").json()["hw_phase"] == "speaking"

        # Voice wake word "Hey Mizo" from STANDBY wakes assistant cleanly
        client.post("/api/v1/esp32/stop")
        assert client.get("/api/v1/esp32/voice_state").json()["hw_phase"] == "snoozed"
        with patch("app.services.stt_service.stt_service.transcribe_audio_with_metadata", new_callable=AsyncMock) as mock_stt, \
             patch("app.services.tts_service.TTSService.synthesize_to_file", new_callable=AsyncMock) as mock_tts:
            tmp_wav = Path("data/audio_cache/test_wake_reply.wav")
            tmp_wav.parent.mkdir(parents=True, exist_ok=True)
            tmp_wav.write_bytes(wav_bytes)
            mock_stt.return_value = {"text": "Hey Mizo", "duration_seconds": 0.4, "language": "en"}
            mock_tts.return_value = ("/api/v1/esp32/audio/cache/test_wake_reply.wav", str(tmp_wav))
            try:
                r_wake_voice = client.post(
                    "/api/v1/esp32/audio?format=audio",
                    files={"audio": ("inmp441.wav", io.BytesIO(wav_bytes), "audio/wav")},
                    data={"student_id": "1"},
                )
            finally:
                if tmp_wav.exists():
                    tmp_wav.unlink()
        assert r_wake_voice.status_code == 200
        assert r_wake_voice.headers.get("x-wake-detected") == "true"
        assert "ACTIVE" in (r_wake_voice.headers.get("x-voice-state") or "")


@pytest.mark.asyncio
async def test_workflow9_phantom_thank_you_hallucination_rejected(tmp_path):
    from app.services.stt_service import _sanitize_whisper_transcript

    # Low-energy ambient hum or uncertain Whisper 'Thank you.' hallucination must be dropped
    txt1, rej1 = _sanitize_whisper_transcript("Thank you.", avg_logprob=-0.30, no_speech_prob=0.10, wav_peak=300, wav_rms=80.0)
    assert txt1 == "" and rej1 is True

    txt2, rej2 = _sanitize_whisper_transcript("Thank you.", avg_logprob=-0.75, no_speech_prob=0.20, wav_peak=3000, wav_rms=900.0)
    assert txt2 == "" and rej2 is True

    txt3, rej3 = _sanitize_whisper_transcript("Thank you for watching.", avg_logprob=-0.10, no_speech_prob=0.05, wav_peak=5000, wav_rms=1500.0)
    assert txt3 == "" and rej3 is True

    # Genuine clearly spoken 'Thank you!' passes cleanly
    txt_real, rej_real = _sanitize_whisper_transcript("Thank you!", avg_logprob=-0.18, no_speech_prob=0.05, wav_peak=4500, wav_rms=1100.0)
    assert txt_real == "Thank you!" and rej_real is False

    # Rejected silence hallucination on /api/v1/esp32/audio?format=audio returns silent JSON (no speaker output)
    silent_wav = _make_wav_bytes(0.4)
    with TestClient(app) as client:
        client.post("/api/v1/esp32/manual_activate", json={"action": "activate", "timeout_seconds": 30.0})
        with patch("app.services.stt_service.stt_service.transcribe_audio_with_metadata", new_callable=AsyncMock) as mock_stt, \
             patch("app.services.tts_service.TTSService.synthesize_to_file", new_callable=AsyncMock) as mock_tts:
            mock_stt.return_value = {
                "text": "",
                "duration_seconds": 0.4,
                "language": "en",
                "hallucination_rejected": True,
            }
            res = client.post(
                "/api/v1/esp32/audio?format=audio",
                files={"audio": ("inmp441.wav", io.BytesIO(silent_wav), "audio/wav")},
                data={"student_id": "1"},
            )
    assert res.status_code == 200
    assert "application/json" in res.headers["content-type"]
    payload = res.json()
    assert payload.get("ignored") is True
    assert payload.get("audio_url") is None
    assert mock_tts.await_count == 0
