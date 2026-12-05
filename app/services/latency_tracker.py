"""
Mizo Latency Tracking & Performance Instrumentation Service
===========================================================
Measures, records, and calculates latency metrics across all pipeline stages:
- Input capture & audio preprocessing
- Speech-to-Text (STT) transcription
- Agent routing & intent classification
- Database & long-term memory retrieval
- RAG knowledge retrieval
- LLM Time to First Token (TTFT) & total generation time
- Text-to-Speech (TTS) synthesis
- Audio playback startup & end-to-end response time

Calculates statistical summaries:
- Average, P50 (median), P90, P95 latencies
- Time to first response / audio
- Stage-by-stage percentage breakdowns
"""

import time
import math
import logging
import threading
from typing import Dict, Any, List, Optional
from collections import deque
from dataclasses import dataclass, field, asdict

logger = logging.getLogger("mizo.latency")


@dataclass
class TurnLatencyRecord:
    turn_id: str
    timestamp: float = field(default_factory=time.time)
    mode: str = "coach"
    input_type: str = "audio"  # "audio" | "text"
    
    # Stage latencies in milliseconds
    input_capture_ms: float = 0.0
    audio_processing_ms: float = 0.0
    stt_ms: float = 0.0
    intent_routing_ms: float = 0.0
    db_memory_ms: float = 0.0
    rag_retrieval_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    llm_total_ms: float = 0.0
    tts_ms: float = 0.0
    audio_playback_startup_ms: float = 0.0
    total_e2e_ms: float = 0.0
    
    # Provider & model info
    llm_provider: str = ""
    llm_model: str = ""
    is_cache_hit: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LatencyTracker:
    """
    In-memory rolling performance buffer keeping up to 200 recent interaction turns
    for low-overhead, zero-DB statistical monitoring.
    """

    def __init__(self, max_history: int = 200):
        self._lock = threading.RLock()
        self._history: deque = deque(maxlen=max_history)
        self._current_records: Dict[str, TurnLatencyRecord] = {}

    def start_turn(self, turn_id: str, input_type: str = "audio", mode: str = "coach") -> TurnLatencyRecord:
        record = TurnLatencyRecord(
            turn_id=turn_id,
            timestamp=time.time(),
            mode=mode,
            input_type=input_type
        )
        with self._lock:
            self._current_records[turn_id] = record
        return record

    def record_stage(self, turn_id: str, stage: str, duration_ms: float):
        with self._lock:
            rec = self._current_records.get(turn_id)
            if rec and hasattr(rec, stage):
                setattr(rec, stage, round(float(duration_ms), 2))

    def finish_turn_if_active(self, turn_id: str, total_e2e_ms: Optional[float] = None) -> Optional[TurnLatencyRecord]:
        with self._lock:
            if turn_id not in self._current_records:
                return None
        return self.finish_turn(turn_id, total_e2e_ms=total_e2e_ms)

    def finish_turn(self, turn_id: str, total_e2e_ms: Optional[float] = None) -> Optional[TurnLatencyRecord]:
        with self._lock:
            rec = self._current_records.pop(turn_id, None)
            if not rec:
                return None

            if total_e2e_ms is not None:
                rec.total_e2e_ms = round(float(total_e2e_ms), 2)
            elif rec.total_e2e_ms <= 0:
                rec.total_e2e_ms = round((time.time() - rec.timestamp) * 1000.0, 2)

            self._history.append(rec)

        # Output structured log for observability
        print(
            f"[PERF:LATENCY] turn={turn_id[:8]} | type={rec.input_type} | "
            f"STT={rec.stt_ms:.1f}ms | Route={rec.intent_routing_ms:.1f}ms | "
            f"Mem={rec.db_memory_ms:.1f}ms | RAG={rec.rag_retrieval_ms:.1f}ms | "
            f"LLM(TTFT={rec.llm_ttft_ms:.1f}ms, Total={rec.llm_total_ms:.1f}ms) | "
            f"TTS={rec.tts_ms:.1f}ms | E2E={rec.total_e2e_ms:.1f}ms",
            flush=True
        )
        return rec

    @staticmethod
    def _percentile(values: List[float], p: float) -> float:
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        k = (len(sorted_vals) - 1) * (p / 100.0)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return round(sorted_vals[int(k)], 2)
        d0 = sorted_vals[int(f)] * (c - k)
        d1 = sorted_vals[int(c)] * (k - f)
        return round(d0 + d1, 2)

    def get_statistics(self) -> Dict[str, Any]:
        """Calculates mean, median (P50), P90, P95 latencies and stage breakdowns."""
        with self._lock:
            records = list(self._history)
        count = len(records)
        if count == 0:
            return {
                "total_recorded_turns": 0,
                "message": "No interactions recorded yet."
            }

        e2e_list = [r.total_e2e_ms for r in records if r.total_e2e_ms > 0]
        stt_list = [r.stt_ms for r in records if r.stt_ms > 0]
        llm_list = [r.llm_total_ms for r in records if r.llm_total_ms > 0]
        llm_ttft_list = [r.llm_ttft_ms for r in records if r.llm_ttft_ms > 0]
        tts_list = [r.tts_ms for r in records if r.tts_ms > 0]
        routing_list = [r.intent_routing_ms for r in records if r.intent_routing_ms > 0]
        memory_list = [r.db_memory_ms for r in records if r.db_memory_ms > 0]
        rag_list = [r.rag_retrieval_ms for r in records if r.rag_retrieval_ms > 0]

        def _calc(vals: List[float]) -> Dict[str, float]:
            if not vals:
                return {"avg": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
            return {
                "avg": round(sum(vals) / len(vals), 2),
                "p50": self._percentile(vals, 50.0),
                "p90": self._percentile(vals, 90.0),
                "p95": self._percentile(vals, 95.0),
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
            }

        return {
            "total_recorded_turns": count,
            "end_to_end_ms": _calc(e2e_list),
            "stt_transcription_ms": _calc(stt_list),
            "intent_and_routing_ms": _calc(routing_list),
            "db_and_memory_lookup_ms": _calc(memory_list),
            "rag_retrieval_ms": _calc(rag_list),
            "llm_time_to_first_token_ms": _calc(llm_ttft_list),
            "llm_total_generation_ms": _calc(llm_list),
            "tts_generation_ms": _calc(tts_list),
            "recent_turns": [r.to_dict() for r in records[-10:]]
        }


# Singleton latency tracker
latency_tracker = LatencyTracker()
