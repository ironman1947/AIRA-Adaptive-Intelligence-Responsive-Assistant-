"""Unit tests for KokoroTextToSpeechProvider, VoiceService integration, and API metadata.

All MLX-Audio inference calls are mocked so these tests run hermetically on any OS/CI
without downloading checkpoints or requiring Apple GPU hardware.
"""

import io
import time
import wave
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.main as main
from src.voice.interfaces import AudioChunk
from src.voice.providers import (
    KokoroTextToSpeechProvider,
    ElevenLabsTextToSpeechProvider,
    MacOSTextToSpeechProvider,
    FallbackTTSProvider,
)
from src.voice.service import VoiceService


def _make_fake_kokoro_model(sample_rate: int = 24000, duration_sec: float = 0.25):
    """Creates a lightweight fake Kokoro MLX model recording calls and concurrency."""
    calls = []
    state = {"active": 0, "max_concurrent": 0, "lock": threading.Lock()}

    def fake_generate(text: str, voice: str = "af_heart", speed: float = 1.0, lang_code: str = "a"):
        with state["lock"]:
            state["active"] += 1
            state["max_concurrent"] = max(state["max_concurrent"], state["active"])
        try:
            time.sleep(0.03)
            n = int(sample_rate * duration_sec)
            t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
            audio = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            calls.append({"text": text, "voice": voice, "speed": speed, "lang_code": lang_code})
            yield SimpleNamespace(audio=audio, sample_rate=sample_rate)
        finally:
            with state["lock"]:
                state["active"] -= 1

    model = MagicMock()
    model.sample_rate = sample_rate
    model.generate.side_effect = fake_generate
    model._recorded_calls = calls
    model._concurrency_state = state
    return model


def test_kokoro_initialization_is_lazy_and_sets_defaults():
    provider = KokoroTextToSpeechProvider()
    assert provider.model_id == "mlx-community/Kokoro-82M-bf16"
    assert provider.voice_id == "af_heart"
    assert provider.speed == 1.0
    assert provider.lang_code == "a"
    assert provider.sample_rate == 24000
    assert provider._model is None


@pytest.mark.asyncio
async def test_kokoro_lazy_load_reuses_single_model_instance():
    fake_model = _make_fake_kokoro_model(sample_rate=24000)
    provider = KokoroTextToSpeechProvider()

    with patch.object(provider, "_load_kokoro_model", return_value=fake_model) as mock_load:
        assert provider._model is None
        chunk1 = await provider.synthesize("First sentence.")
        chunk2 = await provider.synthesize("Second sentence.")

        assert mock_load.call_count == 1
        assert provider._model is fake_model
        assert len(chunk1.data) > 44
        assert len(chunk2.data) > 44


@pytest.mark.asyncio
async def test_kokoro_default_and_override_voice_and_speed_and_wav_metadata():
    fake_model = _make_fake_kokoro_model(sample_rate=24000, duration_sec=0.2)
    provider = KokoroTextToSpeechProvider(speed=1.15)

    with patch.object(provider, "_load_kokoro_model", return_value=fake_model):
        # Default voice when voice_style is None or legacy Samantha
        chunk_default = await provider.synthesize("Hello AIRA.")
        chunk_legacy = await provider.synthesize("Hello again.", voice_style="Samantha")
        # Explicit voice override
        chunk_override = await provider.synthesize("Hello Sarah.", voice_style="af_sarah")

    assert fake_model._recorded_calls[0]["voice"] == "af_heart"
    assert fake_model._recorded_calls[0]["speed"] == 1.15
    assert fake_model._recorded_calls[0]["lang_code"] == "a"
    assert fake_model._recorded_calls[1]["voice"] == "af_heart"
    assert fake_model._recorded_calls[2]["voice"] == "af_sarah"

    for chunk in (chunk_default, chunk_legacy, chunk_override):
        assert chunk.sample_rate == 24000
        assert chunk.channels == 1
        assert chunk.format == "wav"
        assert chunk.data[:4] == b"RIFF"
        assert chunk.data[8:12] == b"WAVE"
        with wave.open(io.BytesIO(chunk.data), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 24000
            assert wf.getnframes() > 0


@pytest.mark.asyncio
async def test_kokoro_concurrent_inference_is_serialized():
    fake_model = _make_fake_kokoro_model(sample_rate=24000, duration_sec=0.1)
    provider = KokoroTextToSpeechProvider()

    with patch.object(provider, "_load_kokoro_model", return_value=fake_model):
        results = await asyncio.gather(
            provider.synthesize("Concurrent request one.", voice_style="af_heart"),
            provider.synthesize("Concurrent request two.", voice_style="af_bella"),
        )

    assert len(results) == 2
    assert fake_model._concurrency_state["max_concurrent"] == 1
    assert {c["voice"] for c in fake_model._recorded_calls} == {"af_heart", "af_bella"}


@pytest.mark.asyncio
async def test_kokoro_runtime_failure_falls_back_visibly_without_reporting_kokoro_voice():
    fallback = FallbackTTSProvider()
    provider = KokoroTextToSpeechProvider(fallback_provider=fallback)

    with patch.object(provider, "_load_kokoro_model", side_effect=RuntimeError("Offline checkpoint missing")):
        chunk = await provider.synthesize("Fallback check.", voice_style="af_heart")

    assert len(chunk.data) > 44
    assert provider.last_status["fallback_used"] is True
    assert provider.last_provider_used == "fallback_tts"
    assert provider.last_metrics["voice_id"] != "af_heart"
    assert provider.last_metrics["model_id"] != "mlx-community/Kokoro-82M-bf16"
    assert "Offline checkpoint missing" in provider.last_metrics["fallback_reason"]


def test_voice_service_selects_kokoro_when_configured_and_available(monkeypatch):
    monkeypatch.setenv("AIRA_TTS_PROVIDER", "kokoro")
    monkeypatch.setenv("AIRA_KOKORO_VOICE", "af_heart")
    monkeypatch.setenv("AIRA_KOKORO_SPEED", "1.05")
    with patch.object(KokoroTextToSpeechProvider, "is_available", return_value=True):
        svc = VoiceService()

    assert isinstance(svc.tts, KokoroTextToSpeechProvider)
    assert svc.tts.model_id == "mlx-community/Kokoro-82M-bf16"
    assert svc.tts.voice_id == "af_heart"
    assert svc.tts.speed == 1.05


def test_voice_service_falls_back_visibly_when_kokoro_unavailable(monkeypatch):
    monkeypatch.setenv("AIRA_TTS_PROVIDER", "kokoro")
    with patch.object(KokoroTextToSpeechProvider, "is_available", return_value=False):
        svc = VoiceService()

    assert not isinstance(svc.tts, KokoroTextToSpeechProvider)
    assert isinstance(svc.tts, (MacOSTextToSpeechProvider, FallbackTTSProvider))


def test_voice_service_preserves_elevenlabs_selection(monkeypatch):
    monkeypatch.setenv("AIRA_TTS_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test_elevenlabs_key_12345")
    svc = VoiceService()
    assert isinstance(svc.tts, ElevenLabsTextToSpeechProvider)
    assert svc.tts.api_key == "test_elevenlabs_key_12345"


@pytest.mark.asyncio
async def test_voice_service_cache_preserves_24khz_metadata_and_distinguishes_settings():
    fake_model = _make_fake_kokoro_model(sample_rate=24000, duration_sec=0.15)
    provider = KokoroTextToSpeechProvider()
    svc = VoiceService(tts_provider=provider)

    with patch.object(provider, "_load_kokoro_model", return_value=fake_model):
        first = await svc.synthesize_speech("Cache me cleanly.", voice_style="af_heart")
        second = await svc.synthesize_speech("Cache me cleanly.", voice_style="af_heart")
        third = await svc.synthesize_speech("Cache me cleanly.", voice_style="af_sarah")

    assert first.sample_rate == 24000
    assert second.sample_rate == 24000
    assert second.channels == 1
    assert second.format == "wav"
    assert first.data == second.data
    assert len(fake_model._recorded_calls) == 2  # third call used different voice key
    assert len(svc._tts_cache) == 2

    # Different speed setting must yield distinct cache key
    provider.speed = 1.2
    with patch.object(provider, "_load_kokoro_model", return_value=fake_model):
        fourth = await svc.synthesize_speech("Cache me cleanly.", voice_style="af_heart")
    assert fourth.sample_rate == 24000
    assert len(fake_model._recorded_calls) == 3
    assert len(svc._tts_cache) == 3


def test_voice_api_endpoints_with_kokoro_provider(monkeypatch):
    fake_model = _make_fake_kokoro_model(sample_rate=24000, duration_sec=0.15)
    provider = KokoroTextToSpeechProvider()
    kokoro_service = VoiceService(tts_provider=provider)
    monkeypatch.setattr(main, "voice_service", kokoro_service)

    client = TestClient(main.app)

    cfg_resp = client.get("/api/voice/config")
    assert cfg_resp.status_code == 200
    cfg = cfg_resp.json()
    assert cfg["current_provider"] == "kokoro"
    assert cfg["default_voice"] == "af_heart"
    assert cfg["tts_sample_rate"] == 24000
    assert any(v["id"] == "af_heart" and v.get("provider") == "kokoro" for v in cfg["available_voices"])

    with patch.object(provider, "_load_kokoro_model", return_value=fake_model):
        syn_resp = client.post(
            "/api/voice/synthesize",
            json={"text": "Testing Kokoro API output.", "voice_id": "af_heart", "request_id": "req_k_1"},
        )

    assert syn_resp.status_code == 200
    assert syn_resp.headers["content-type"] == "audio/wav"
    assert syn_resp.headers["x-tts-provider"] == "kokoro"
    assert syn_resp.headers["x-generation-status"] == "success"
    assert syn_resp.headers["x-voice-id"] == "af_heart"
    assert syn_resp.headers["x-model-id"] == "mlx-community/Kokoro-82M-bf16"
    assert syn_resp.headers["x-sample-rate"] == "24000"
    assert syn_resp.headers["x-channels"] == "1"
    with wave.open(io.BytesIO(syn_resp.content), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2


def test_voice_api_synthesize_fallback_headers_do_not_claim_kokoro(monkeypatch):
    fallback = FallbackTTSProvider()
    provider = KokoroTextToSpeechProvider(fallback_provider=fallback)
    kokoro_service = VoiceService(tts_provider=provider)
    monkeypatch.setattr(main, "voice_service", kokoro_service)

    client = TestClient(main.app)
    with patch.object(provider, "_load_kokoro_model", side_effect=RuntimeError("Model cache missing")):
        resp = client.post(
            "/api/voice/synthesize",
            json={"text": "Testing fallback headers.", "voice_id": "af_heart"},
        )

    assert resp.status_code == 200
    assert resp.headers["x-tts-provider"] == "fallback_tts"
    assert resp.headers["x-generation-status"] == "fallback"
    assert resp.headers["x-voice-id"] != "af_heart"
    assert resp.headers["x-model-id"] != "mlx-community/Kokoro-82M-bf16"


def test_voice_service_preserves_macos_or_fallback_when_requested(monkeypatch):
    monkeypatch.setenv("AIRA_TTS_PROVIDER", "macos")
    svc = VoiceService()
    assert isinstance(svc.tts, (MacOSTextToSpeechProvider, FallbackTTSProvider))
