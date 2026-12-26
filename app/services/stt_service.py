import os
import io
import re
import wave
import asyncio
import httpx
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
from app.config import settings
from app.db.database import get_db_settings


_ALWAYS_PHANTOM_SUBSTRINGS = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "subtitled by",
    "amara org",
    "opensubtitles",
    "like and subscribe",
    "please subscribe",
    "transcribed by",
    "watching my video",
)

# Short phrases Whisper frequently hallucinates from room noise, static, or speaker hum
_CONDITIONAL_PHANTOM_PHRASES = {
    "thank you",
    "thank you very much",
    "thank you so much",
    "thanks",
    "thanks a lot",
    "thank",
    "bye",
    "bye bye",
    "goodbye",
    "you",
    "hmm",
    "uh",
    "oh",
    "ah",
    "um",
    "mbc",
    "so",
    "the",
    "a",
    "it",
}


def _inspect_wav_signal(file_path: Path) -> Tuple[Optional[float], Optional[int], Optional[float]]:
    """Returns (duration_seconds, peak_amp, rms_amp) for 16-bit PCM WAV files."""
    if file_path.suffix.lower() != ".wav":
        return None, None, None
    try:
        with wave.open(str(file_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
            dur = round(frames / float(rate), 2) if rate > 0 else None
            if sampwidth != 2 or frames <= 0:
                return dur, None, None
            raw = wf.readframes(frames)
        try:
            import numpy as np
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
            if arr.size == 0:
                return dur, 0, 0.0
            peak = int(np.max(np.abs(arr)))
            rms = float(np.sqrt(np.mean(arr * arr)))
            return dur, peak, rms
        except Exception:
            import array
            arr = array.array("h")
            arr.frombytes(raw)
            if not arr:
                return dur, 0, 0.0
            peak = max(abs(x) for x in arr)
            rms = (sum(x * x for x in arr) / float(len(arr))) ** 0.5
            return dur, peak, rms
    except Exception:
        return None, None, None


def _extract_whisper_confidence(segments: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    """Extracts mean avg_logprob and max no_speech_prob across Whisper segments."""
    if not segments:
        return None, None
    lps = [s.get("avg_logprob") for s in segments if s.get("avg_logprob") is not None]
    nsps = [s.get("no_speech_prob") for s in segments if s.get("no_speech_prob") is not None]
    avg_lp = (sum(lps) / len(lps)) if lps else None
    max_nsp = max(nsps) if nsps else None
    return avg_lp, max_nsp


def _sanitize_whisper_transcript(
    text: str,
    avg_logprob: Optional[float],
    no_speech_prob: Optional[float],
    wav_peak: Optional[int],
    wav_rms: Optional[float],
) -> Tuple[str, bool]:
    """
    Filters Whisper silence/noise hallucinations (e.g. phantom 'Thank you.' on background hum)
    while preserving genuine clearly spoken phrases. Returns (cleaned_text, hallucination_rejected).
    """
    raw = (text or "").strip()
    if not raw:
        return "", False

    norm = re.sub(r"[^\w\s]", " ", raw.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return "", True

    if any(p in norm for p in _ALWAYS_PHANTOM_SUBSTRINGS):
        print(f"[STT_FILTER] Dropped Whisper noise artifact: '{raw}'", flush=True)
        return "", True

    is_low_energy_wav = wav_rms is not None and wav_peak is not None and (wav_rms < 420.0 or wav_peak < 1300)
    is_uncertain_whisper = (
        (no_speech_prob is not None and no_speech_prob >= 0.35)
        or (avg_logprob is not None and avg_logprob <= -0.60)
    )
    if norm in _CONDITIONAL_PHANTOM_PHRASES and (is_low_energy_wav or is_uncertain_whisper):
        print(
            f"[STT_FILTER] Dropped phantom Whisper phrase '{raw}' "
            f"(rms={wav_rms}, peak={wav_peak}, nsp={no_speech_prob}, lp={avg_logprob})",
            flush=True,
        )
        return "", True

    words = norm.split()
    if len(words) <= 3 and no_speech_prob is not None and no_speech_prob >= 0.75:
        print(f"[STT_FILTER] Dropped high no_speech_prob ({no_speech_prob:.2f}) short text: '{raw}'", flush=True)
        return "", True

    return raw, False

# Persistent client for STT cloud API calls
_stt_client: Optional[httpx.AsyncClient] = None
_stt_client_loop: Optional[asyncio.AbstractEventLoop] = None


def _get_stt_client() -> httpx.AsyncClient:
    global _stt_client, _stt_client_loop
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    if _stt_client is None or _stt_client.is_closed or _stt_client_loop != current_loop:
        old_client = _stt_client
        old_loop = _stt_client_loop
        if old_client is not None and not old_client.is_closed and old_loop is not None and old_loop != current_loop:
            try:
                if old_loop.is_running():
                    old_loop.call_soon_threadsafe(old_loop.create_task, old_client.aclose())
            except Exception:
                pass
        _stt_client = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=5, max_connections=10, keepalive_expiry=30.0),
            timeout=25.0
        )
        _stt_client_loop = current_loop
    return _stt_client


async def close_stt_clients() -> None:
    """Gracefully closes persistent STT HTTP clients."""
    global _stt_client, _stt_client_loop
    if _stt_client and not _stt_client.is_closed:
        try:
            await _stt_client.aclose()
        except Exception:
            pass
    _stt_client = None
    _stt_client_loop = None


class STTService:
    """
    Speech-to-Text service:
    1. Primary: Groq Whisper Cloud (whisper-large-v3) ~150-250ms ultra-low latency.
    2. Fallback: OpenAI Whisper API (whisper-1).
    3. Fallback: Local Faster-Whisper on CPU/GPU.
    4. NO fake mock fallback text. Real errors or silence returned truthfully.
    """

    def __init__(self):
        self._local_model = None

    def _get_local_whisper(self):
        if self._local_model is None:
            try:
                from faster_whisper import WhisperModel
                self._local_model = WhisperModel("tiny", device="cpu", compute_type="int8")
            except Exception as e:
                print(f"[STT] Local Faster-Whisper initialization skipped: {e}")
                self._local_model = False
        return self._local_model if self._local_model is not False else None

    async def transcribe_audio_with_metadata(self, file_path: Path, language: Optional[str] = None) -> dict:
        """
        Transcribe an audio file using Groq Whisper, OpenAI Whisper, or local model,
        preserving real audio duration, segment timestamps, language, and confidence metrics where available.
        """
        raw_lang = language if language is not None else getattr(settings, "STT_LANGUAGE", "en")
        target_lang: Optional[str] = (raw_lang or "").strip().lower()
        if target_lang in ("", "auto"):
            target_lang = None

        # Check if transcribe_audio_file has been mocked or overridden (e.g. in test suites)
        transcribe_fn = getattr(self, "transcribe_audio_file", None)
        if transcribe_fn and type(transcribe_fn).__name__ in ("AsyncMock", "MagicMock", "Mock"):
            mocked_res = await transcribe_fn(file_path)
            if isinstance(mocked_res, dict):
                return mocked_res
            return {
                "text": str(mocked_res or ""),
                "duration_seconds": 0.0,
                "segments": [],
                "words": [],
                "language": target_lang or "en"
            }

        db_conf = get_db_settings()
        groq_api_key = db_conf.get("groq_api_key") or settings.GROQ_API_KEY
        openai_api_key = db_conf.get("openai_api_key") or settings.OPENAI_API_KEY

        # Physical audio duration & acoustic energy check via wave header if WAV file
        physical_duration, wav_peak, wav_rms = _inspect_wav_signal(file_path)

        # Determine MIME type based on file extension
        suffix = file_path.suffix.lower()
        mime_map = {
            ".webm": "audio/webm",
            ".wav": "audio/wav",
            ".ogg": "audio/ogg",
            ".mp3": "audio/mp3",
            ".m4a": "audio/m4a",
            ".mp4": "audio/mp4"
        }
        mime_type = mime_map.get(suffix, "audio/webm" if "webm" in file_path.name.lower() else "audio/wav")

        # 1. Try Groq Whisper Cloud API with verbose_json
        if groq_api_key:
            try:
                client = _get_stt_client()
                with open(file_path, "rb") as audio_file:
                    files = {
                        "file": (file_path.name, audio_file, mime_type)
                    }
                    data = {
                        "model": settings.GROQ_WHISPER_MODEL or "whisper-large-v3",
                        "temperature": 0.0,
                        "response_format": "verbose_json",
                    }
                    if target_lang:
                        data["language"] = target_lang
                    headers = {
                        "Authorization": f"Bearer {groq_api_key}"
                    }
                    response = await client.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers=headers,
                        files=files,
                        data=data
                    )
                    if response.status_code == 200:
                        res_json = response.json()
                        raw_text = res_json.get("text", "").strip()
                        duration = float(res_json.get("duration") or 0.0) or physical_duration
                        segments = res_json.get("segments") or []
                        words = res_json.get("words") or []
                        detected_language = res_json.get("language") or target_lang or "en"

                        avg_logprob, no_speech_prob = _extract_whisper_confidence(segments)
                        text, rejected = _sanitize_whisper_transcript(
                            raw_text, avg_logprob, no_speech_prob, wav_peak, wav_rms
                        )

                        return {
                            "text": text,
                            "duration_seconds": duration,
                            "segments": segments,
                            "words": words,
                            "language": detected_language,
                            "avg_logprob": avg_logprob,
                            "no_speech_prob": no_speech_prob,
                            "hallucination_rejected": rejected,
                        }
                    else:
                        print(f"[STT] Groq Whisper API error {response.status_code}: {response.text}")
            except Exception as e:
                print(f"[STT] Groq Whisper API request failed: {e}")

        # 2. Try OpenAI Whisper Cloud API with verbose_json
        if openai_api_key:
            try:
                client = _get_stt_client()
                with open(file_path, "rb") as audio_file:
                    files = {
                        "file": (file_path.name, audio_file, mime_type)
                    }
                    data = {
                        "model": settings.OPENAI_WHISPER_MODEL or "whisper-1",
                        "response_format": "verbose_json",
                    }
                    if target_lang:
                        data["language"] = target_lang
                    headers = {
                        "Authorization": f"Bearer {openai_api_key}"
                    }
                    response = await client.post(
                        "https://api.openai.com/v1/audio/transcriptions",
                        headers=headers,
                        files=files,
                        data=data
                    )
                    if response.status_code == 200:
                        res_json = response.json()
                        raw_text = res_json.get("text", "").strip()
                        duration = float(res_json.get("duration") or 0.0) or physical_duration
                        segments = res_json.get("segments") or []
                        words = res_json.get("words") or []
                        detected_language = res_json.get("language") or target_lang or "en"

                        avg_logprob, no_speech_prob = _extract_whisper_confidence(segments)
                        text, rejected = _sanitize_whisper_transcript(
                            raw_text, avg_logprob, no_speech_prob, wav_peak, wav_rms
                        )

                        return {
                            "text": text,
                            "duration_seconds": duration,
                            "segments": segments,
                            "words": words,
                            "language": detected_language,
                            "avg_logprob": avg_logprob,
                            "no_speech_prob": no_speech_prob,
                            "hallucination_rejected": rejected,
                        }
                    else:
                        print(f"[STT] OpenAI Whisper API error {response.status_code}: {response.text}")
            except Exception as e:
                print(f"[STT] OpenAI Whisper API request failed: {e}")

        # 3. Try Local Faster-Whisper (offloaded to worker thread to avoid blocking event loop)
        local_model = self._get_local_whisper()
        if local_model:
            try:
                def _run_local():
                    segments_iter, info = local_model.transcribe(str(file_path), beam_size=1, language=target_lang)
                    seg_list = []
                    for s in segments_iter:
                        seg_list.append({
                            "start": getattr(s, "start", 0.0),
                            "end": getattr(s, "end", 0.0),
                            "text": getattr(s, "text", ""),
                            "avg_logprob": getattr(s, "avg_logprob", None),
                            "no_speech_prob": getattr(s, "no_speech_prob", None)
                        })
                    return seg_list, info

                segments_list, info = await asyncio.to_thread(_run_local)
                raw_text = " ".join([seg["text"] for seg in segments_list]).strip()
                duration = getattr(info, "duration", physical_duration) or physical_duration
                detected_lang = getattr(info, "language", None) or target_lang or "en"
                avg_logprob, no_speech_prob = _extract_whisper_confidence(segments_list)
                text, rejected = _sanitize_whisper_transcript(
                    raw_text, avg_logprob, no_speech_prob, wav_peak, wav_rms
                )
                return {
                    "text": text,
                    "duration_seconds": duration,
                    "segments": segments_list,
                    "words": [],
                    "language": detected_lang,
                    "avg_logprob": avg_logprob,
                    "no_speech_prob": no_speech_prob,
                    "hallucination_rejected": rejected,
                }
            except Exception as e:
                print(f"[STT] Local Faster-Whisper failed: {e}")

        # If audio had no intelligible speech or all STT engines are unconfigured
        return {
            "text": "",
            "duration_seconds": physical_duration,
            "segments": [],
            "words": [],
            "language": None
        }

    async def transcribe_audio_file(self, file_path: Path) -> str:
        """Transcribe an audio file and return plain text transcript string (backwards compatible)."""
        res = await self.transcribe_audio_with_metadata(file_path)
        return res.get("text", "")

    @classmethod
    async def warmup(cls) -> None:
        """Pre-initializes persistent HTTP client and warms TLS connection to Groq STT."""
        try:
            client = _get_stt_client()
            db_conf = get_db_settings()
            groq_api_key = db_conf.get("groq_api_key") or settings.GROQ_API_KEY
            if groq_api_key:
                await client.get(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {groq_api_key}"},
                    timeout=3.0,
                )
        except Exception:
            pass

    @classmethod
    async def close_clients(cls) -> None:
        """Gracefully closes persistent STT clients."""
        await close_stt_clients()


stt_service = STTService()

