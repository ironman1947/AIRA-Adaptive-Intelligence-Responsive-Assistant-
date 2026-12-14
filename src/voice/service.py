"""Voice Service and Session Manager for AIRA.

Provides high-level audio transcription, speech synthesis, spoken text
summarization (avoiding reading code/tables aloud), audio caching,
and privacy-aware provider dispatch.
"""

import os
import re
import hashlib
import logging
from collections import OrderedDict
from typing import Optional, Dict, Any, Tuple
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger("aira.voice.service")

from src.config import (
    AIRA_TTS_PROVIDER,
    ELEVENLABS_API_KEY,
    ELEVENLABS_VOICE_ID,
    ELEVENLABS_TTS_MODEL,
    AIRA_KOKORO_MODEL,
    AIRA_KOKORO_VOICE,
    AIRA_KOKORO_SPEED,
    AIRA_KOKORO_LANGUAGE,
)

from src.voice.interfaces import (
    AudioChunk,
    TranscriptionResult,
    VoiceState,
    SpeechToTextProvider,
    TextToSpeechProvider,
)
from src.voice.providers import (
    GoogleSpeechRecognitionSTTProvider,
    FasterWhisperSTTProvider,
    MacOSTextToSpeechProvider,
    ElevenLabsTextToSpeechProvider,
    KokoroTextToSpeechProvider,
    FallbackTTSProvider,
)

def clean_text_for_speech(text: str, max_spoken_chars: int = 600) -> str:
    """Transforms written markdown into natural, speakable dialogue.

    Removes code blocks, markdown tables, URLs, excessive punctuation,
    and technical routing metadata so AIRA sounds natural when speaking aloud.
    """
    clean = text.strip()

    # 1. Replace multi-line code blocks with a natural spoken cue
    clean = re.sub(r"```[a-zA-Z]*\n[\s\S]*?```", " I've provided the code in our chat (code block omitted). ", clean)

    # 2. Replace markdown tables
    clean = re.sub(r"(\|.*\|\n)+", " I've formatted the data in our chat (data table omitted). ", clean)

    # 3. Replace Markdown links [Title](URL) with just Title
    clean = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", clean)

    # 4. Remove bare URLs
    clean = re.sub(r"https?://[^\s\)]+", "", clean)

    # 5. Remove bold / italic / strike markdown symbols
    clean = re.sub(r"[*_~`#]", "", clean)

    # 6. Replace bullet points with pauses
    clean = re.sub(r"^\s*[-*]\s+", ". ", clean, flags=re.MULTILINE)

    # 7. Collapse multiple spaces and newlines
    clean = re.sub(r"\s+", " ", clean).strip()

    # 8. If text is excessively long, condense gently at sentence boundary
    if len(clean) > max_spoken_chars:
        cutoff = max(40, max_spoken_chars - 70)
        truncated = clean[:cutoff]
        last_period = truncated.rfind(". ")
        if last_period != -1 and last_period > 30:
            clean = truncated[:last_period + 1] + " I have prepared the complete detailed response in our chat."
        else:
            clean = truncated.strip() + "... I have prepared the complete detailed response in our chat."

    return clean

class VoiceService:
    """Coordinates STT and TTS across local and cloud providers with privacy enforcement."""

    def __init__(
        self,
        local_stt: Optional[SpeechToTextProvider] = None,
        remote_stt: Optional[SpeechToTextProvider] = None,
        tts_provider: Optional[TextToSpeechProvider] = None,
    ):
        self.local_stt = local_stt or FasterWhisperSTTProvider(model_size="tiny")
        try:
            self.remote_stt = remote_stt or GoogleSpeechRecognitionSTTProvider()
        except Exception:
            self.remote_stt = self.local_stt

        # TTS Provider: Kokoro (local MLX) or ElevenLabs Neural TTS if configured, else macOS say or fallback
        tts_pref = (os.getenv("AIRA_TTS_PROVIDER") or AIRA_TTS_PROVIDER or "elevenlabs").strip().lower()
        api_key = (os.getenv("ELEVENLABS_API_KEY") or ELEVENLABS_API_KEY or "").strip()
        if tts_provider:
            self.tts = tts_provider
        elif tts_pref == "kokoro":
            if KokoroTextToSpeechProvider.is_available():
                try:
                    speed_env = os.getenv("AIRA_KOKORO_SPEED")
                    kokoro_speed = float(speed_env) if speed_env is not None else AIRA_KOKORO_SPEED
                except ValueError:
                    kokoro_speed = AIRA_KOKORO_SPEED
                try:
                    self.tts = KokoroTextToSpeechProvider(
                        model_id=os.getenv("AIRA_KOKORO_MODEL") or AIRA_KOKORO_MODEL,
                        voice_id=os.getenv("AIRA_KOKORO_VOICE") or AIRA_KOKORO_VOICE,
                        speed=kokoro_speed,
                        lang_code=os.getenv("AIRA_KOKORO_LANGUAGE") or AIRA_KOKORO_LANGUAGE,
                    )
                except Exception as exc:
                    msg = f"Kokoro initialization failed ({exc}); falling back."
                    logger.warning("[VoiceService] %s", msg)
                    print(f"⚠️ [VoiceService] {msg}")
                    self.tts = MacOSTextToSpeechProvider() if os.path.exists("/usr/bin/say") else FallbackTTSProvider()
            else:
                msg = (
                    "AIRA_TTS_PROVIDER=kokoro requested, but Kokoro MLX-Audio dependencies "
                    "are unavailable on this platform/environment; falling back."
                )
                logger.warning("[VoiceService] %s", msg)
                print(f"⚠️ [VoiceService] {msg}")
                self.tts = MacOSTextToSpeechProvider() if os.path.exists("/usr/bin/say") else FallbackTTSProvider()
        elif tts_pref == "elevenlabs" and api_key:
            self.tts = ElevenLabsTextToSpeechProvider(
                api_key=api_key,
                voice_id=os.getenv("ELEVENLABS_VOICE_ID") or ELEVENLABS_VOICE_ID,
                model_id=os.getenv("ELEVENLABS_TTS_MODEL") or ELEVENLABS_TTS_MODEL,
            )
        elif os.path.exists("/usr/bin/say"):
            self.tts = MacOSTextToSpeechProvider()
        else:
            self.tts = FallbackTTSProvider()

        # Bounded in-memory audio cache: cache_key -> AudioChunk (preserves sample rate & metadata)
        self._tts_cache: "OrderedDict[str, AudioChunk]" = OrderedDict()
        self._max_tts_cache_entries: int = 64

    async def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        language: Optional[str] = None,
        privacy_mode: str = "standard",
    ) -> TranscriptionResult:
        """Transcribes incoming audio bytes to text, respecting privacy constraints."""
        if not audio_bytes:
            return TranscriptionResult(text="", confidence=0.0, is_final=True)

        audio_chunk = AudioChunk(data=audio_bytes, sample_rate=16000, channels=1, format="wav")

        # In Local-Only privacy mode, strictly use the local Whisper engine
        if privacy_mode == "local_only":
            print("🔒 [VoiceService] Enforcing Local-Only STT via Faster-Whisper")
            return await self.local_stt.transcribe(audio_chunk, language=language)

        # Standard mode: attempt remote provider first for fast multilingual latency, fallback to local
        try:
            return await self.remote_stt.transcribe(audio_chunk, language=language)
        except Exception as e:
            print(f"⚠️ [VoiceService] Remote STT failed ({e}); falling back to local Whisper...")
            return await self.local_stt.transcribe(audio_chunk, language=language)

    def _build_tts_cache_key(self, spoken_text: str, voice_style: Optional[str]) -> str:
        """Builds a cache key scoped to provider, model, voice, speed, language, and text."""
        provider_name = type(self.tts).__name__
        model_id = getattr(self.tts, "model_id", "")
        if hasattr(self.tts, "_resolve_voice"):
            effective_voice = self.tts._resolve_voice(voice_style)
        else:
            effective_voice = voice_style or getattr(self.tts, "voice_id", None) or getattr(self.tts, "default_voice", "")
        speed = getattr(self.tts, "speed", getattr(self.tts, "rate", ""))
        lang_code = getattr(self.tts, "lang_code", "")
        raw_key = f"{provider_name}:{model_id}:{effective_voice}:{speed}:{lang_code}:{spoken_text}"
        return hashlib.md5(raw_key.encode()).hexdigest()

    async def synthesize_speech(
        self,
        text: str,
        voice_style: Optional[str] = None,
        privacy_mode: str = "standard",
    ) -> AudioChunk:
        """Synthesizes text into spoken audio, using conversational text cleanup and caching."""
        spoken_text = clean_text_for_speech(text)
        if not spoken_text:
            return AudioChunk(
                data=b"",
                sample_rate=getattr(self.tts, "sample_rate", 16000),
                channels=1,
                format="wav",
            )

        cache_key = self._build_tts_cache_key(spoken_text, voice_style)
        if cache_key in self._tts_cache:
            self._tts_cache.move_to_end(cache_key)
            cached_entry = self._tts_cache[cache_key]
            cached_chunk = cached_entry["chunk"]
            if hasattr(self.tts, "last_provider_used") and cached_entry.get("provider_used") is not None:
                self.tts.last_provider_used = cached_entry["provider_used"]
            if hasattr(self.tts, "last_metrics") and cached_entry.get("metrics") is not None:
                self.tts.last_metrics = dict(cached_entry["metrics"])
            if hasattr(self.tts, "last_status") and cached_entry.get("status") is not None:
                self.tts.last_status = dict(cached_entry["status"])
            return AudioChunk(
                data=cached_chunk.data,
                sample_rate=cached_chunk.sample_rate,
                channels=cached_chunk.channels,
                format=cached_chunk.format,
            )

        audio_chunk = await self.tts.synthesize(spoken_text, voice_style=voice_style)
        fallback_used = bool(getattr(self.tts, "last_status", {}).get("fallback_used", False))
        if audio_chunk.data and not fallback_used:
            self._tts_cache[cache_key] = {
                "chunk": audio_chunk,
                "provider_used": getattr(self.tts, "last_provider_used", None),
                "metrics": dict(getattr(self.tts, "last_metrics", {})),
                "status": dict(getattr(self.tts, "last_status", {})),
            }
            while len(self._tts_cache) > self._max_tts_cache_entries:
                self._tts_cache.popitem(last=False)

        return audio_chunk

    def stop_speech(self) -> None:
        """Immediately stops ongoing speech playback and cancels background say processes."""
        if hasattr(self.tts, "stop_all_speech"):
            self.tts.stop_all_speech()
        elif hasattr(MacOSTextToSpeechProvider, "stop_all_speech"):
            MacOSTextToSpeechProvider.stop_all_speech()

    def clear_cache(self) -> None:
        self._tts_cache.clear()

class VoiceSessionManager:
    """Manages active user voice states, pending transcripts, and language preferences."""

    def __init__(self, voice_service: Optional[VoiceService] = None):
        self.service = voice_service or VoiceService()
        self.state = VoiceState()
        self.selected_language: str = "auto"
        self.preferred_voice: str = "Samantha"
        self.voice_output_enabled: bool = True

    def set_language_preference(self, lang_code: str) -> None:
        self.selected_language = lang_code

    def set_voice_preference(self, voice_name: str) -> None:
        self.preferred_voice = voice_name

    def toggle_voice_output(self, enabled: bool) -> None:
        self.voice_output_enabled = enabled

    def interrupt_and_stop(self) -> None:
        """Cancels active speech output and resets voice state."""
        self.service.stop_speech()
        self.state.is_speaking = False
        self.state.is_listening = False


_shared_voice_service: Optional[VoiceService] = None

def get_voice_service() -> VoiceService:
    global _shared_voice_service
    if _shared_voice_service is None:
        _shared_voice_service = VoiceService()
    return _shared_voice_service
