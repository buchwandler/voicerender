from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from voicerender.engines.base import SpeechRequest
from voicerender.engines.catalog import CatalogRequest
from voicerender.engines.mimosynth import MimoSynthEngineAdapter, MimoSynthSession
from voicerender.engines.registry import normalize_engine_id
from voicerender.engines.selection import EngineRequest
from voicerender.errors import EngineBackendError, EngineSelectionError

mimosynth = pytest.importorskip("mimosynth")


def test_probe_discovery_and_registry():
    adapter = MimoSynthEngineAdapter()
    probe = adapter.probe_api()
    assert probe.compatible
    assert (
        probe.details["request_api_contract"]["supports_request_measurement"] is False
    )
    assert adapter.capabilities().supports_request_measurement is False
    assert normalize_engine_id("mimosynth") == "mimo"
    targets = adapter.discover(CatalogRequest())
    assert {t.id for t in targets} == set(mimosynth.TTS_MODELS)
    assert "Chloe" in targets[0].voices


def test_selection_modes():
    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(
            target_id=mimosynth.PRESET_MODEL,
            voice="Chloe",
            options={"instruction": "calm"},
        )
    )
    assert selection.voice == "Chloe"
    for request in [
        EngineRequest(target_id=mimosynth.VOICE_CLONE_MODEL),
        EngineRequest(target_id=mimosynth.VOICE_DESIGN_MODEL),
        EngineRequest(target_id=mimosynth.PRESET_MODEL, options={"api_key": "secret"}),
        EngineRequest(
            target_id=mimosynth.VOICE_DESIGN_MODEL,
            options={"voice_description": "warm", "instruction": "slow"},
        ),
    ]:
        with pytest.raises(EngineSelectionError):
            adapter.resolve(request)
    adapter.resolve(
        EngineRequest(
            target_id=mimosynth.VOICE_DESIGN_MODEL,
            options={"voice_description": "warm"},
        )
    )


def test_exact_text_measure_and_result():
    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(voice="Chloe", options={"instruction": "calm"})
    )
    seen = []

    class Synth:
        def measure_request(self, request):
            seen.append(request)
            return SimpleNamespace(
                amount=len(request.text), unit="characters", source="local"
            )

        def synthesize(self, request):
            seen.append(request)
            return SimpleNamespace(
                id=request.id,
                audio=np.zeros(4, dtype=np.float32),
                sample_rate=24000,
                diagnostics=(),
                metadata={},
            )

    session = MimoSynthSession(mimosynth, Synth(), selection)
    request = SpeechRequest(id="x", text="  Hello!\n", language="en")
    measure = session.measure(request)
    assert measure.unit == "unknown"
    assert measure.amount is None
    assert measure.maximum is None
    assert measure.fits is None
    assert measure.details["native_amount"] == len(request.text)
    assert measure.details["native_unit"] == "characters"
    assert measure.details["provider_limit_known"] is False
    assert measure.details["authoritative"] is False
    result = session.synthesize(request)
    assert result.sample_rate == 24000 and result.audio.dtype == np.float32
    assert all(
        item.text == request.text and item.instruction == "calm" for item in seen
    )


def test_identity_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("MIMO_API_KEY", "secret")
    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(voice="Chloe", options={"instruction": "calm"})
    )
    identity = adapter.canonical_synthesis_identity(selection)
    assert "secret" not in str(identity)
    assert identity == adapter.canonical_synthesis_identity(
        replace(selection, options={**selection.options, "max_retries": 9})
    )
    assert identity != adapter.canonical_synthesis_identity(
        replace(selection, options={**selection.options, "instruction": "different"})
    )

    class Synth:
        def synthesize(self, request):
            raise mimosynth.AuthenticationError("secret")

    with pytest.raises(EngineBackendError) as caught:
        MimoSynthSession(mimosynth, Synth(), selection).synthesize(
            SpeechRequest(id="x", text="hello", language="en")
        )
    assert "secret" not in str(caught.value)
    assert caught.value.code == "mimo.authentication"


@pytest.mark.parametrize(
    ("native", "code", "expected"),
    [
        ("EmptyTextError", "empty_text", "EmptySpeechTextError"),
        ("InvalidModelError", "invalid_model", "InvalidEngineModelError"),
        ("InvalidVoiceError", "invalid_voice", "InvalidEngineVoiceError"),
        (
            "UnsupportedFeatureError",
            "unsupported_feature",
            "UnsupportedSynthesisFeatureError",
        ),
        ("SynthesisInputTooLongError", "input_too_long", "SpeechRequestTooLongError"),
        ("InvalidRequestError", "invalid_request", "InvalidSpeechRequestError"),
        ("AuthenticationError", "authentication", "EngineBackendError"),
        ("BillingError", "billing", "EngineBackendError"),
        ("RateLimitError", "rate_limited", "EngineBackendError"),
        ("ServiceUnavailableError", "service_unavailable", "EngineBackendError"),
        ("BackendError", "backend", "EngineBackendError"),
        ("ConfigurationError", "configuration", "EngineUnavailableError"),
    ],
)
def test_native_errors_are_translated_without_secrets(native, code, expected):
    from voicerender import errors
    from voicerender.engines.mimosynth import _error

    selection, _ = MimoSynthEngineAdapter().resolve(EngineRequest())
    translated = _error(
        getattr(mimosynth, native)("secret", status_code=429), selection
    )
    assert isinstance(translated, getattr(errors, expected))
    assert translated.code == f"mimo.{code}"
    assert translated.details["status_code"] == 429
    assert "secret" not in repr(translated.details) + str(translated)


def test_clone_source_pinning_and_native_reference(tmp_path, monkeypatch):
    from voicerender.voice_sources import local_reference_source

    path = tmp_path / "voice.wav"
    import soundfile as sf

    sf.write(path, np.zeros(2400, dtype=np.float32), 24000)
    source = local_reference_source(path)
    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(
            target_id=mimosynth.VOICE_CLONE_MODEL, options={"voice_source": source}
        )
    )
    captured = []

    class Synth:
        def measure_request(self, request):
            captured.append(request)
            return SimpleNamespace(
                amount=len(request.text), unit="characters", source="local"
            )

    session = MimoSynthSession(mimosynth, Synth(), selection)
    request = SpeechRequest(id="x", text=" unchanged ", language="en")
    session.measure(request)
    assert captured[0].voice is None
    native = session._request(request)
    assert isinstance(native.voice, mimosynth.ReferenceAudio)
    assert native.voice.path == path
    assert native.text == " unchanged "
    monkeypatch.setenv("MIMO_API_KEY", "secret")
    identity = adapter.canonical_synthesis_identity(selection)
    assert source["sha256"] in str(identity) and str(path) not in str(identity)
    path.write_bytes(b"changed")
    with pytest.raises(EngineSelectionError):
        adapter.resolve(
            EngineRequest(
                target_id=mimosynth.VOICE_CLONE_MODEL, options={"voice_source": source}
            )
        )


def test_probe_rejects_bad_api(monkeypatch):
    adapter = MimoSynthEngineAdapter()
    monkeypatch.setattr(mimosynth, "REQUEST_API_VERSION", 999)
    assert not adapter.probe_api().compatible
    monkeypatch.setattr(mimosynth, "REQUEST_API_VERSION", 1)
    monkeypatch.delattr(mimosynth, "ReferenceAudio")
    assert not adapter.probe_api().compatible


def test_design_identity_and_endpoint(monkeypatch):
    monkeypatch.setenv("MIMO_API_KEY", "secret")
    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(
            target_id=mimosynth.VOICE_DESIGN_MODEL,
            options={"voice_description": "warm"},
        )
    )
    identity = adapter.canonical_synthesis_identity(selection)
    assert identity != adapter.canonical_synthesis_identity(
        replace(selection, options={"voice_description": "cool"})
    )
    assert identity != adapter.canonical_synthesis_identity(
        replace(
            selection,
            options={"voice_description": "warm", "base_url": "https://example.com/v1"},
        )
    )
    assert identity == adapter.canonical_synthesis_identity(
        replace(
            selection,
            options={
                "voice_description": "warm",
                "config_path": "/tmp/nonexistent-mimo-config",
                "read_timeout": 30,
            },
        )
    )


def test_probe_rejects_malformed_contract(monkeypatch):
    monkeypatch.setattr(mimosynth, "request_api_contract", lambda: None)
    assert not MimoSynthEngineAdapter().probe_api().compatible


def test_managed_reference_uses_existing_resolver(tmp_path, monkeypatch):
    import soundfile as sf

    import voicerender.engines.mimosynth as adapter_module

    path = tmp_path / "reference.wav"
    sf.write(path, np.zeros(2400, dtype=np.float32), 24000)
    source = {
        "kind": "managed_reference",
        "resolver": "voicefolio",
        "value": "catalog:voice-id",
        "sha256": "a" * 64,
        "source_revision": "revision-1",
        "source_repository": "repo",
        "source_path": "voice.wav",
    }
    resolved = []
    monkeypatch.setattr(adapter_module, "validate_voice_source", lambda *a, **k: ())
    monkeypatch.setattr(
        adapter_module,
        "resolve_reference_audio",
        lambda source, **kwargs: resolved.append(source) or SimpleNamespace(path=path),
    )
    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(
            target_id=mimosynth.VOICE_CLONE_MODEL, options={"voice_source": source}
        )
    )

    class Synth:
        def measure_request(self, request):
            assert request.voice is None
            return SimpleNamespace(amount=1, unit="characters", source="fake")

    session = MimoSynthSession(mimosynth, Synth(), selection)
    request = SpeechRequest(id="x", text="x", language="en")
    session.measure(request)
    assert resolved == []
    assert session._request(request).voice.path == path
    assert resolved == [source]


def test_model_specific_rejections():
    adapter = MimoSynthEngineAdapter()
    requests = [
        EngineRequest(
            target_id=mimosynth.PRESET_MODEL,
            options={"voice_source": {"kind": "reference"}},
        ),
        EngineRequest(
            target_id=mimosynth.VOICE_CLONE_MODEL,
            voice="Chloe",
            options={"voice_source": {"kind": "reference"}},
        ),
        EngineRequest(
            target_id=mimosynth.VOICE_CLONE_MODEL,
            options={"voice_source": {"kind": "prepared"}},
        ),
        EngineRequest(
            target_id=mimosynth.VOICE_DESIGN_MODEL,
            voice="Chloe",
            options={"voice_description": "warm"},
        ),
        EngineRequest(
            target_id=mimosynth.VOICE_DESIGN_MODEL,
            options={
                "voice_description": "warm",
                "voice_source": {"kind": "reference"},
            },
        ),
        EngineRequest(target_id=mimosynth.PRESET_MODEL, speaker="one"),
    ]
    for request in requests:
        with pytest.raises(EngineSelectionError):
            adapter.resolve(request)


def test_session_opens_and_closes_without_network(monkeypatch):
    calls = []

    class FakeSynth:
        def __init__(self, config, **kwargs):
            calls.append((config, kwargs))

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(mimosynth, "MimoSynthesizer", FakeSynth)
    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(options={"connection_profile": "payg", "read_timeout": 42})
    )
    with adapter.open(selection):
        assert calls[0][0].read_timeout == 42
        assert calls[0][1]["profile"] == "payg"
    assert calls[-1] == "closed"


def test_design_native_request_and_json_metadata():
    import json

    adapter = MimoSynthEngineAdapter()
    selection, _ = adapter.resolve(
        EngineRequest(
            target_id=mimosynth.VOICE_DESIGN_MODEL,
            options={"voice_description": "gentle"},
        )
    )

    class Synth:
        def synthesize(self, request):
            assert request.voice_description == "gentle"
            assert request.voice is None and request.instruction is None
            assert request.text == " Exact text. "
            return SimpleNamespace(
                id=request.id,
                audio=np.zeros(4, dtype=np.float32),
                sample_rate=24000,
                diagnostics=("warning",),
                metadata={"request": "ok"},
            )

    rendered = MimoSynthSession(mimosynth, Synth(), selection).synthesize(
        SpeechRequest(id="x", text=" Exact text. ", language="en")
    )
    assert rendered.warnings == ("warning",)
    json.dumps(rendered.metadata)
