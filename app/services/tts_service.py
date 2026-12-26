import os
import io
import re
import wave
import uuid
import struct
import asyncio
import edge_tts
from pathlib import Path
from typing import Optional, Tuple
from app.config import settings
from app.db.database import get_db_settings


def map_tts_pronunciation(text: str) -> str:
    """
    Substitutes pronunciation-friendly phonetic representation strictly for the TTS audio generator.
    The canonical project name 'Mizo' is preserved in all user-facing UI, databases, transcripts, and logs.
    Edge-TTS pronounces 'Meezo' consistently and naturally as /ˈmiːzoʊ/ ('Mee-zo').
    Also removes markdown formatting, symbols (checkmarks, hyphens), and tables so speech sounds natural.
    """
    if not text:
        return ""

    def _replace_mizo(match):
        w = match.group(0)
        if w.isupper():
            return "MEEZO"
        if w[0].isupper():
            return "Meezo"
        return "meezo"

    cleaned = re.sub(r'\b[Mm][Ii][Zz][Oo]\b', _replace_mizo, text)

    # Clean symbols that TTS engines pronounce awkwardly or literally
    cleaned = cleaned.replace("✓", " Covered: ").replace("⚠", " Partially covered: ").replace("✗", " Missing: ")
    # Strip markdown headers, asterisks, bullet dashes, and dividers
    cleaned = re.sub(r'[*_#`~]', '', cleaned)
    cleaned = re.sub(r'^[ \t]*[-•][ \t]+', '', cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'[-=]{3,}', '', cleaned)
    # Collapse excess whitespace while preserving sentence boundaries
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    cleaned = re.sub(r'\n+', '. ', cleaned).strip()

    return cleaned


import logging

logger = logging.getLogger("mizo.tts")


_DSP_COEFFS_CACHE = {}


def _get_dsp_coeffs(sample_rate: int = 16000):
    """Pre-computes and caches 4th-order 200Hz HPF and vocal clarity EQ coefficients."""
    if sample_rate in _DSP_COEFFS_CACHE:
        return _DSP_COEFFS_CACHE[sample_rate]
    try:
        import numpy as np
        import scipy.signal as signal

        nyq = sample_rate * 0.5
        hp_cutoff = min(200.0, nyq * 0.45)
        sos_hp = signal.butter(4, hp_cutoff, btype='highpass', fs=sample_rate, output='sos')

        def _peaking_eq(f0: float, gain_db: float, Q: float):
            freq = min(f0, nyq * 0.85)
            A = 10.0 ** (gain_db / 40.0)
            w0 = 2.0 * np.pi * freq / sample_rate
            alpha = np.sin(w0) / (2.0 * Q)
            b0 = 1.0 + alpha * A
            b1 = -2.0 * np.cos(w0)
            b2 = 1.0 - alpha * A
            a0 = 1.0 + alpha / A
            a1 = -2.0 * np.cos(w0)
            a2 = 1.0 - alpha / A
            b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float32)
            a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float32)
            return b, a

        b_mid, a_mid = _peaking_eq(1800.0, 1.8, 0.9)
        b_pres, a_pres = _peaking_eq(2900.0, 3.0, 1.1)
        coeffs = (sos_hp, b_mid, a_mid, b_pres, a_pres)
        _DSP_COEFFS_CACHE[sample_rate] = coeffs
        return coeffs
    except Exception:
        return None


class TTSService:
    """Text-to-Speech service using Edge-TTS with 16kHz 16-bit Mono WAV output for ESP32 and browser."""

    _cache_write_count: int = 0

    @staticmethod
    def _create_wav_header(sample_rate: int = 16000, bits_per_sample: int = 16, channels: int = 1, data_size: int = 0) -> bytes:
        """Create standard 44-byte RIFF WAV header."""
        byte_rate = sample_rate * channels * (bits_per_sample // 8)
        block_align = channels * (bits_per_sample // 8)
        chunk_size = 36 + data_size

        header = struct.pack(
            '<4sI4s4sIHHIIHH4sI',
            b'RIFF',
            chunk_size,
            b'WAVE',
            b'fmt ',
            16,              # Subchunk1Size for PCM
            1,               # AudioFormat 1 = PCM
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            b'data',
            data_size
        )
        return header

    @classmethod
    async def synthesize_to_file(cls, text: str, voice: Optional[str] = None, rate: Optional[str] = None, pitch: Optional[str] = None, volume: Optional[str] = None) -> Tuple[str, str]:
        """
        Synthesizes text into a WAV file with maximized acoustic volume and clarity.
        Returns: (relative_audio_url, absolute_file_path)
        """
        db_conf = get_db_settings()
        selected_voice = voice or db_conf.get("tts_voice") or settings.DEFAULT_TTS_VOICE
        selected_rate = rate or db_conf.get("tts_rate") or settings.DEFAULT_TTS_RATE
        selected_pitch = pitch or db_conf.get("tts_pitch") or settings.DEFAULT_TTS_PITCH
        selected_volume = volume or db_conf.get("tts_volume") or getattr(settings, "DEFAULT_TTS_VOLUME", "+0%")

        filename = f"mizo_reply_{uuid.uuid4().hex[:10]}.wav"
        output_path = settings.AUDIO_CACHE_DIR / filename
        mp3_temp_path = settings.AUDIO_CACHE_DIR / f"temp_{uuid.uuid4().hex[:8]}.mp3"

        spoken_text = map_tts_pronunciation(text)

        # High-Speed Audio Cache: Return immediately for previously synthesized phrases
        import hashlib
        import shutil
        phrase_hash = hashlib.md5(f"v5_{spoken_text.strip().lower()}_{selected_voice}_{selected_rate}_{selected_pitch}_{selected_volume}".encode()).hexdigest()[:12]
        cached_static_path = settings.AUDIO_CACHE_DIR / f"tts_cache_v5_{phrase_hash}.wav"
        if cached_static_path.exists() and cached_static_path.stat().st_size > 1000:
            logger.info(f"[TTS:CACHE_HIT] Serving cached audio for: '{spoken_text[:30]}...' -> {cached_static_path.name}")
            audio_url = f"/api/v1/esp32/audio/cache/{cached_static_path.name}"
            return audio_url, str(cached_static_path)

        try:
            # 1. Synthesize via Edge-TTS with maximum output volume
            communicate = edge_tts.Communicate(
                text=spoken_text,
                voice=selected_voice,
                rate=selected_rate,
                volume=selected_volume,
                pitch=selected_pitch
            )
            await asyncio.wait_for(communicate.save(str(mp3_temp_path)), timeout=10.0)

            # 2. Convert or package as WAV for ESP32 MAX98357A and browser (offloaded from event loop)
            await asyncio.to_thread(cls._convert_mp3_to_wav, mp3_temp_path, output_path)

            if mp3_temp_path.exists():
                try:
                    mp3_temp_path.unlink()
                except Exception:
                    pass

            size = output_path.stat().st_size if output_path.exists() else 0
            # Cache recurring short phrases atomically for zero-latency subsequent playback
            if output_path.exists() and size > 1000 and len(spoken_text) < 220:
                try:
                    tmp_cache = cached_static_path.with_suffix(".wav.tmp")
                    shutil.copy2(output_path, tmp_cache)
                    os.replace(tmp_cache, cached_static_path)
                    cls._cache_write_count += 1
                    if cls._cache_write_count % 20 == 1:
                        cls._prune_audio_cache()
                except Exception:
                    pass

            logger.info(f"[TTS] Edge-TTS successfully synthesized speech ({len(spoken_text)} chars) -> {output_path} ({size} bytes)")
            audio_url = f"/api/v1/esp32/audio/cache/{filename}"
            return audio_url, str(output_path)

        except Exception as e:
            logger.warning(f"[TTS] Edge-TTS synthesis failed: {e}. Attempting local offline speech synthesis...")
            if mp3_temp_path.exists():
                try:
                    mp3_temp_path.unlink()
                except Exception:
                    pass

            # 3. Attempt local offline speech synthesis (pyttsx3)
            local_success = await cls._synthesize_local_pyttsx3(spoken_text, output_path)
            if local_success:
                size = output_path.stat().st_size if output_path.exists() else 0
                logger.info(f"[TTS] Local offline speech synthesis (pyttsx3) succeeded for '{spoken_text[:35]}...' -> {output_path} ({size} bytes)")
                audio_url = f"/api/v1/esp32/audio/cache/{filename}"
                return audio_url, str(output_path)

            # 4. Fallback: Generate a clean PCM tone/WAV if all synthesis engines fail
            logger.error("[TTS] All speech synthesis methods failed. Generating diagnostic fallback tone.")
            cls._generate_fallback_wav(output_path, text)
            audio_url = f"/api/v1/esp32/audio/cache/{filename}"
            return audio_url, str(output_path)

    @classmethod
    async def _synthesize_local_pyttsx3(cls, text: str, wav_path: Path) -> bool:
        """Fallback local offline TTS using pyttsx3 when Edge-TTS is unavailable."""
        temp_raw_path = wav_path.parent / f"pyttsx3_raw_{uuid.uuid4().hex[:8]}.wav"
        try:
            def _run_pyttsx3():
                import pyttsx3
                engine = pyttsx3.init()
                engine.save_to_file(text, str(temp_raw_path))
                engine.runAndWait()

            await asyncio.to_thread(_run_pyttsx3)

            if not temp_raw_path.exists() or temp_raw_path.stat().st_size == 0:
                return False

            await asyncio.to_thread(cls._convert_mp3_to_wav, temp_raw_path, wav_path)
            return wav_path.exists() and wav_path.stat().st_size > 44
        except Exception as err:
            logger.warning(f"[TTS] pyttsx3 local fallback failed: {err}")
            return False
        finally:
            if temp_raw_path.exists():
                try:
                    temp_raw_path.unlink()
                except Exception:
                    pass

    @staticmethod
    def enhance_speech_audio(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
        """
        Enhances raw 16-bit Mono PCM speech audio for maximum clean speaker loudness,
        intelligibility, and minimal cone vibration on MAX98357A small-enclosure speakers.

        Pipeline:
        1. DC offset removal + 5ms anti-pop edge ramps.
        2. 4th-order High-Pass Filter (200Hz) to strip sub-bass rumble and enclosure buzz.
        3. Gentle intelligibility (+1.8 dB @ 1800Hz) + presence (+3.0 dB @ 2900Hz) EQ.
        4. RMS envelope detector (5ms attack / 75ms release) + 3.0:1 soft-knee compressor.
        5. Controlled makeup gain targeting -11.5 to -12.0 dBFS active speech RMS.
        6. 2ms lookahead peak limiter + soft safety ceiling at 29,000 (-1.06 dBFS), zero clipping.
        """
        if not pcm_bytes or len(pcm_bytes) < 64:
            return pcm_bytes

        try:
            import numpy as np
            import scipy.signal as signal
            from scipy.ndimage import maximum_filter1d

            coeffs = _get_dsp_coeffs(sample_rate)
            if coeffs is None:
                return pcm_bytes
            sos_hp, b_mid, a_mid, b_pres, a_pres = coeffs

            samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
            n = len(samples)
            if n < 64:
                return pcm_bytes

            # 1. Remove DC offset and taper boundaries to prevent start/end pops
            x = samples - float(np.mean(samples))
            fade = min(int(0.005 * sample_rate), n // 4)
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32) if fade > 0 else None
            if fade > 0:
                x[:fade] *= ramp
                x[-fade:] *= ramp[::-1]

            # 2. 4th-order 200Hz High-Pass Filter + Vocal Clarity EQ
            x = signal.sosfilt(sos_hp, x)
            x = signal.lfilter(b_mid, a_mid, x)
            x = signal.lfilter(b_pres, a_pres, x)

            # 3. Speech-activity check so pure silence or attenuated sub-bass isn't boosted
            global_rms = float(np.sqrt(np.mean(x * x)))
            act = x[np.abs(x) > 300.0]
            has_speech = len(act) >= max(64, int(0.05 * n)) and global_rms > 200.0

            if has_speech:
                act_rms_in = float(np.sqrt(np.mean(act * act)))
                pre_gain = max(0.8, min(2.5, 6500.0 / act_rms_in))
                x = x * pre_gain

                # 4. Block-rate (2ms hop) RMS envelope follower (5ms attack, 75ms release)
                hop = max(1, int(0.002 * sample_rate))
                win = max(1, int(0.020 * sample_rate))
                sq = np.convolve(x * x, np.ones(win, dtype=np.float32) / win, mode='same')
                block_rms = np.sqrt(np.maximum(sq[::hop], 0.0))

                dt = hop / float(sample_rate)
                atk_c = float(np.exp(-dt / 0.005))
                rel_c = float(np.exp(-dt / 0.075))
                env_b = np.empty_like(block_rms)
                cur = 0.0
                for idx in range(len(block_rms)):
                    val = float(block_rms[idx])
                    cur = atk_c * cur + (1.0 - atk_c) * val if val > cur else rel_c * cur + (1.0 - rel_c) * val
                    env_b[idx] = cur

                sample_idx = np.arange(n, dtype=np.float32)
                block_idx = np.arange(len(env_b), dtype=np.float32) * hop
                env = np.interp(sample_idx, block_idx, env_b)

                # Soft-knee 3.0:1 compressor (threshold = 2200 ~ -23.5 dBFS, knee width = 1200)
                thresh = 2200.0
                knee = 1200.0
                ratio = 3.0
                half_k = knee * 0.5
                slope = 1.0 / ratio - 1.0
                diff = env - thresh
                comp_env = np.copy(env)
                in_knee = (diff > -half_k) & (diff < half_k)
                above = diff >= half_k
                comp_env[in_knee] = env[in_knee] + slope * ((diff[in_knee] + half_k) ** 2) / (2.0 * knee)
                comp_env[above] = thresh + (env[above] - thresh) / ratio

                y = x * np.where(env > 1.0, comp_env / np.maximum(env, 1.0), 1.0)

                # 5. Controlled makeup gain targeting ~ -11.0 to -12.0 dBFS active RMS
                act_y = y[np.abs(y) > 400.0]
                if len(act_y) >= 64:
                    act_rms_y = float(np.sqrt(np.mean(act_y * act_y)))
                    if act_rms_y > 300.0:
                        makeup = max(0.85, min(3.8, 12800.0 / act_rms_y))
                        y = y * makeup

                # Pre-tame extreme millisecond spikes transparently before lookahead limiter
                # so the limiter does not duck adjacent spoken syllables
                soft_k = np.abs(y) > 21000.0
                if np.any(soft_k):
                    ex_k = np.abs(y[soft_k]) - 21000.0
                    y[soft_k] = np.sign(y[soft_k]) * (21000.0 + 9500.0 * np.tanh(ex_k / 9500.0))

                # 6. Fast 1ms symmetric lookahead true-peak limiter (ceiling = 28,800 ~ -1.1 dBFS)
                la = max(1, int(0.001 * sample_rate))
                pk_win = maximum_filter1d(np.abs(y), size=2 * la + 1)
                lim_raw = np.minimum(1.0, 28800.0 / np.maximum(pk_win, 1.0))

                lim_b = lim_raw[::hop]
                r_lim = float(np.exp(-dt / 0.008))
                lim_sb = np.empty_like(lim_b)
                cur_g = 1.0
                for idx in range(len(lim_b)):
                    g = float(lim_b[idx])
                    cur_g = g if g < cur_g else (r_lim * cur_g + (1.0 - r_lim) * g)
                    lim_sb[idx] = cur_g
                lim_g = np.minimum(lim_raw, np.interp(sample_idx, block_idx, lim_sb))
                y = y * lim_g

                # Smooth safety saturation ceiling at 29,500 (never reaches 32,767 hard clip)
                mask = np.abs(y) > 28200.0
                if np.any(mask):
                    excess = np.abs(y[mask]) - 28200.0
                    y[mask] = np.sign(y[mask]) * (28200.0 + 1300.0 * np.tanh(excess / 1300.0))
            else:
                y = x

            # Remove any residual asymmetric limiting DC bias before edge taper
            y = y - float(np.mean(y))
            if fade > 0:
                y[:fade] *= ramp
                y[-fade:] *= ramp[::-1]

            out_samples = np.clip(y, -32768, 32767).astype(np.int16)
            return out_samples.tobytes()
        except Exception as e:
            logger.warning(f"[TTS] Audio enhancement filter bypassed: {e}")
            return pcm_bytes

    @classmethod
    def _prune_audio_cache(cls, max_files: int = 200):
        """Bound disk growth in AUDIO_CACHE_DIR by pruning oldest generated files beyond max_files."""
        try:
            cache_dir = settings.AUDIO_CACHE_DIR
            if not cache_dir.exists():
                return
            files = [
                p for p in cache_dir.iterdir()
                if p.is_file() and (p.name.startswith("mizo_reply_") or p.name.startswith("tts_cache_")) and p.suffix == ".wav"
            ]
            if len(files) <= max_files:
                return
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for old_f in files[max_files:]:
                try:
                    old_f.unlink()
                except Exception:
                    pass
        except Exception:
            pass

    @classmethod
    def _convert_mp3_to_wav(cls, mp3_path: Path, wav_path: Path):
        """Convert MP3/WAV to 16kHz Mono 16-bit PCM WAV using av or save directly with clarity DSP."""
        converted = False
        container = None
        conversion_error = "unknown conversion error"
        try:
            import av
            import numpy as np
            container = av.open(str(mp3_path))
            resampler = av.AudioResampler(format='s16', layout='mono', rate=settings.AUDIO_SAMPLE_RATE)
            pcm_bytes = bytearray()

            def _append_resampled(rf):
                # Never read raw rf.planes[0] bytes directly: FFmpeg planes include SIMD linesize
                # alignment padding (garbage samples) after rf.samples that create a periodic ~36 Hz buzz.
                arr = rf.to_ndarray()
                valid_samples = int(getattr(rf, "samples", 0) or arr.shape[-1])
                mono_i16 = np.ascontiguousarray(arr.reshape(-1)[:valid_samples], dtype='<i2')
                pcm_bytes.extend(mono_i16.tobytes())

            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    _append_resampled(rf)
            for rf in resampler.resample(None):
                _append_resampled(rf)

            # Apply DSP speech clarity filter & peak volume normalization
            enhanced_bytes = cls.enhance_speech_audio(bytes(pcm_bytes), settings.AUDIO_SAMPLE_RATE)

            with wave.open(str(wav_path), 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(settings.AUDIO_SAMPLE_RATE)
                wf.writeframes(enhanced_bytes)
            converted = True
        except Exception as e:
            conversion_error = str(e)
            logger.warning(f"[TTS] Audio resampling conversion failed: {conversion_error}. Synthesizing fallback WAV.")
            converted = False
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass

        if not converted:
            logger.error(f"[TTS] PyAV MP3->WAV conversion failed ({conversion_error}); synthesizing valid fallback WAV instead of copying MP3.")
            cls._generate_fallback_wav(wav_path, "")

    @classmethod
    def _generate_fallback_wav(cls, wav_path: Path, text: str):
        """Generates simple silence / notification beep WAV when offline."""
        import math
        sample_rate = 16000
        duration = 1.0  # seconds
        num_samples = int(sample_rate * duration)
        fade_samples = int(sample_rate * 0.02)
        with wave.open(str(wav_path), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for i in range(num_samples):
                env = 1.0
                if i < fade_samples:
                    env = i / fade_samples
                elif i > num_samples - fade_samples:
                    env = (num_samples - i) / fade_samples
                val = int(32767.0 * 0.45 * env * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
                frames.extend(struct.pack('<h', val))
            wf.writeframes(frames)

    @classmethod
    def warmup(cls):
        """Pre-computes DSP filter coefficients and pre-imports heavy audio libraries (av, numpy, scipy)."""
        try:
            import av  # noqa: F401 - avoids ~850ms cold import spike on first voice turn
            import numpy as np  # noqa: F401
            import scipy.signal as signal  # noqa: F401
            from scipy.ndimage import maximum_filter1d  # noqa: F401
            _get_dsp_coeffs(settings.AUDIO_SAMPLE_RATE)
        except Exception:
            pass


tts_service = TTSService()
