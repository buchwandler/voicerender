from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from voicerender.engines.base import (
    PCM_RANGE_POLICY,
    EngineSelection,
    RenderedSpeech,
    SayAsSpan,
    SpeechRequest,
    validate_rendered_speech,
)
from voicerender.engines.catalog import SynthesisTarget, TargetVoice
from voicerender.engines.kokoro import (
    PYKOKORO_REQUEST_API_VERSION,
    PYKOKORO_REQUIRED,
    PyKokoroEngineAdapter,
    _normalize_short_sentence,
    _normalize_voice_level,
    _pykokoro_discovery,
    _pykokoro_request,
    _target_from_capabilities,
    _translate_pykokoro_error,
    _version_supported,
    _voice_languages,
)
from voicerender.engines.selection import EngineRequest
from voicerender.errors import (
    EngineBackendError,
    EngineSelectionError,
    InvalidSpeechRequestError,
)
from voicerender.models import ModelDiscoveryError, ModelInfo
from voicerender.storage import atomic_wav
from voicerender.voice_sources import local_reference_source


def test_pykokoro_minimum_version_is_01014() -> None:
    assert not _version_supported("0.10.10")
    assert not _version_supported("0.10.12")
    assert not _version_supported("0.10.13")
    assert _version_supported("0.10.14")
    assert not _version_supported("0.11.0")


def test_pykokoro_validated_g2lex_inspection_adds_explicit_validity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("pykokoro")
    module.inspect_g2lex_file = lambda _path: SimpleNamespace(
        sha256="sha256:" + "a" * 64,
        logical_sha256="sha256:" + "b" * 64,
        metadata={"language": "en-US", "phoneme_encoding": "ipa"},
    )
    monkeypatch.setitem(sys.modules, "pykokoro", module)

    inspection = PyKokoroEngineAdapter().inspect_g2lex_file("local.g2lex")

    assert inspection["valid"] is True
    assert inspection["sha256"] == "sha256:" + "a" * 64


def test_pykokoro_explicit_invalid_g2lex_inspection_stays_invalid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("pykokoro")
    module.inspect_g2lex_file = lambda _path: SimpleNamespace(
        valid=False,
        sha256="sha256:" + "a" * 64,
        logical_sha256="sha256:" + "b" * 64,
        metadata={"language": "en-US", "phoneme_encoding": "ipa"},
    )
    monkeypatch.setitem(sys.modules, "pykokoro", module)

    inspection = PyKokoroEngineAdapter().inspect_g2lex_file("invalid.g2lex")

    assert inspection["valid"] is False


def test_akinvox_voice_languages_are_projected_from_discovery() -> None:
    english_voices = (
        "AV_ariala",
        "AV_brody",
        "AV_david",
        "AV_elliott",
        "AV_ralph",
        "AV_cori",
        "AV_phil",
        "AV_helen",
    )
    german_voices = (
        "AV_thorsten",
        "AV_bernd",
        "AV_eva_k",
        "AV_karlsson",
        "AV_kerstin",
        "AV_mucky",
        "AV_hokuspokus",
        "AV_julia",
    )
    languages = ("en", "en-us", "en-gb", "de", "de-de", "de-at", "de-ch")
    voices = english_voices + german_voices
    details = tuple(
        SimpleNamespace(
            name=voice,
            gender="female" if voice == "AV_ariala" else "unknown",
            language=language,
            locale=language,
            language_label="English" if language == "en" else "German",
        )
        for language, names in (("en", english_voices), ("de", german_voices))
        for voice in names
    )
    target = _target_from_capabilities(
        SimpleNamespace(
            model_id="akinvox-multispeaker-v1",
            languages=languages,
            voices=voices,
            voice_details=details,
            default_voice="AV_ariala",
            qualities=("fp32",),
            aliases=(),
            status="ready",
            runtime_available=True,
            sample_rate=24000,
            source="github",
            g2p_backend="akinvox-multispeaker-v1",
            frontend="akinvox-multispeaker-v1",
            lexicons=(),
            experimental=False,
            redistribution_allowed=True,
            voice_mode="static",
            supports_reference_enrollment=False,
            supports_voice_enrollment=False,
            voice_enrollers=(),
        )
    )
    projected = {detail.id: detail for detail in target.voice_details}

    assert len(target.voices) == 16
    assert len(projected) == 16
    assert target.default_voice == "AV_ariala"
    assert "named_voices" in target.capabilities
    assert projected["AV_ariala"].languages == ("en", "en-us", "en-gb")
    assert projected["AV_thorsten"].languages == ("de", "de-de", "de-at", "de-ch")
    assert projected["AV_ariala"].gender == "female"
    assert projected["AV_ariala"].language == "en"
    assert projected["AV_ariala"].locale == "en"
    assert projected["AV_ariala"].language_label == "English"
    assert sum(detail.language == "en" for detail in projected.values()) == 8
    assert sum(detail.language == "de" for detail in projected.values()) == 8


def test_voice_language_projection_prefers_explicit_and_locale_tags() -> None:
    languages = ("en", "en-us", "en-gb", "de", "de-de", "de-at", "de-ch")

    assert _voice_languages(
        SimpleNamespace(languages=("EN_us", "de_AT"), language="unknown"), languages
    ) == ("en-us", "de-at")
    assert _voice_languages(SimpleNamespace(language="de_AT"), languages) == ("de-at",)
    assert _voice_languages(SimpleNamespace(language="unknown"), languages) == ()


def test_pykokoro_incompatibility_diagnostic_matches_package_requirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata_path = Path(__file__).parents[1] / "pyproject.toml"
    metadata = tomllib.loads(metadata_path.read_text(encoding="utf-8"))
    declared_requirement = metadata["project"]["optional-dependencies"]["kokoro"][0]
    assert declared_requirement == f"pykokoro{PYKOKORO_REQUIRED}"

    module = ModuleType("pykokoro")
    module.__version__ = "0.10.5"
    module.__file__ = "/fake/pykokoro/__init__.py"
    monkeypatch.setitem(sys.modules, "pykokoro", module)

    with pytest.raises(ModelDiscoveryError) as caught:
        _pykokoro_discovery()

    assert caught.value.code == "pykokoro.version_unsupported"
    assert f"required: {PYKOKORO_REQUIRED}" in str(caught.value)


def _model(
    *,
    voice_mode: str = "static",
    reference_enrollment: bool = False,
    enrollers: tuple[dict[str, Any], ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        id="kokoro-test",
        source="github",
        languages=("en", "fr"),
        voices=("af_heart",) if voice_mode == "static" else (),
        default_voice="af_heart" if voice_mode == "static" else "",
        voice_details=(),
        qualities=("fp32",),
        sample_rate=24000,
        max_tokens=512,
        distribution_id="kokoro-test-r1",
        metadata={
            "voice_mode": voice_mode,
            "supports_reference_enrollment": reference_enrollment,
            "supports_voice_enrollment": reference_enrollment or bool(enrollers),
            "voice_enrollers": enrollers,
        },
    )


def _managed_source() -> dict[str, str]:
    return {
        "kind": "managed_reference",
        "resolver": "voicefolio",
        "value": "catalog:demo",
        "sha256": "b" * 64,
        "source_revision": "voice-r4",
        "source_repository": "voice-donations",
        "source_path": "voices/demo.wav",
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    model: SimpleNamespace,
) -> tuple[PyKokoroEngineAdapter, dict[str, Any]]:
    from voicerender import models

    monkeypatch.setattr(models, "get_model_info", lambda *args, **kwargs: (model, ()))
    state: dict[str, Any] = {
        "config": None,
        "audio": np.ones(24, dtype=np.float32),
        "diagnostics": (),
        "trace": None,
        "voice_level_applications": (),
        "short_sentence_mode": None,
        "measurements": [],
        "measure_error": None,
        "enrollments": [],
        "syntheses": [],
        "closed": 0,
    }
    module = ModuleType("pykokoro")
    module.__version__ = "0.10.13"
    module.__file__ = "/fake/pykokoro/__init__.py"

    class FakeSynthesisRequest:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    class FakeSayAsSpan:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    class FakeConfig:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    class FakeSynthesisConfig(FakeConfig):
        def __init__(self, *, audio_output_policy: Any, **values: Any) -> None:
            super().__init__(audio_output_policy=audio_output_policy, **values)

    class FakeInnoOptions:
        def __init__(self, *, fmax: float | None = None) -> None:
            self.fmax = fmax

    class FakeSynthesizer:
        def __init__(self, config: Any) -> None:
            state["config"] = config

        def prepare(self, request: Any) -> None:
            raise AssertionError("measurement must not prepare or enroll a voice")

        def measure_request(self, request: Any, *, maximum: int | None = None) -> Any:
            state["measurements"].append((request, maximum))
            if state["measure_error"] is not None:
                raise state["measure_error"]
            return SimpleNamespace(amount=9, maximum=maximum)

        def enroll_voice(
            self,
            audio: str | Path,
            reference_text: str | None = None,
            *,
            engine: str,
            sample_rate: int | None = None,
            language: str,
            name: str | None = None,
            options: Any = None,
        ) -> Any:
            voice = SimpleNamespace(enrolled=len(state["enrollments"]) + 1)
            state["enrollments"].append(
                {
                    "audio": audio,
                    "reference_text": reference_text,
                    "engine": engine,
                    "sample_rate": sample_rate,
                    "language": language,
                    "name": name,
                    "options": options,
                    "voice": voice,
                }
            )
            return voice

        def synthesize(self, request: Any) -> Any:
            state["syntheses"].append(request)
            return SimpleNamespace(
                id=request.id,
                audio=state["audio"],
                sample_rate=24000,
                diagnostics=state["diagnostics"],
                word_timings=(),
                language=request.language,
                voice=request.voice,
                phonemes="t e s t",
                token_ids=(1, 2),
                trace=state["trace"],
                short_sentence_mode=state["short_sentence_mode"],
                voice_level_applications=state["voice_level_applications"],
            )

        def close(self) -> None:
            state["closed"] += 1

    module.SynthesisRequest = FakeSynthesisRequest
    module.SayAsSpan = FakeSayAsSpan
    module.GenerationConfig = FakeConfig
    module.TokenizerConfig = FakeConfig
    module.ShortSentenceConfig = FakeConfig
    module.SynthesisConfig = FakeSynthesisConfig
    module.AudioOutputPolicy = SimpleNamespace(
        PRESERVE_SILENCE=SimpleNamespace(value="preserve_silence"),
        RAW=SimpleNamespace(value="raw"),
    )
    module.VoiceLevelConfig = FakeConfig
    module.InnoEnrollmentOptions = FakeInnoOptions
    module.KokoroSynthesizer = FakeSynthesizer
    monkeypatch.setitem(sys.modules, "pykokoro", module)
    return PyKokoroEngineAdapter(), state


def _api_probe_module(
    *,
    api_version: int = 2,
    supports_say_as: bool = True,
    say_as_characters_semantics_version: int | None = 1,
) -> ModuleType:
    module = ModuleType("pykokoro")
    module.__version__ = "0.10.14"
    module.__file__ = "/fake/pykokoro/__init__.py"

    class FakeSynthesizer:
        pass

    for method in ("prepare", "measure_request", "enroll_voice", "synthesize", "close"):
        setattr(FakeSynthesizer, method, lambda *args, **kwargs: None)
    module.KokoroSynthesizer = FakeSynthesizer
    for name in (
        "SynthesisConfig",
        "SynthesisRequest",
        "PronunciationOverride",
        "LinguisticToken",
        "VoiceLevelConfig",
        "SynthesisInputTooLongError",
        "ShortSentenceConfig",
        "RequestMeasure",
        "ReferenceVoice",
        "KokoroVoicePack",
        "InnoEnrollmentOptions",
        "SayAsSpan",
    ):
        setattr(module, name, type(name, (), {}))
    module.SynthesisConfig.__annotations__ = {"audio_output_policy": object}
    module.AudioOutputPolicy = SimpleNamespace(
        PRESERVE_SILENCE=SimpleNamespace(value="preserve_silence"),
        RAW=SimpleNamespace(value="raw"),
    )
    module.REQUEST_API_VERSION = api_version
    contract_fields: dict[str, Any] = {
        "supports_request_measurement": True,
        "supports_reference_voice": True,
        "supports_voice_enrollment": True,
        "supports_say_as": supports_say_as,
        "say_as_interpretations": ("characters",),
    }
    if say_as_characters_semantics_version is not None:
        contract_fields["say_as_characters_semantics_version"] = (
            say_as_characters_semantics_version
        )
    module.request_api_contract = lambda: SimpleNamespace(**contract_fields)
    return module


def test_kokoro_probe_requires_request_api_v2_and_say_as_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_api = _api_probe_module(api_version=1)
    monkeypatch.setitem(sys.modules, "pykokoro", old_api)
    old_probe = PyKokoroEngineAdapter().probe_api()
    assert not old_probe.compatible
    assert old_probe.expected_api_version == PYKOKORO_REQUEST_API_VERSION == 2
    assert old_probe.api_version == 1

    no_say_as = _api_probe_module(supports_say_as=False)
    monkeypatch.setitem(sys.modules, "pykokoro", no_say_as)
    missing_capability = PyKokoroEngineAdapter().probe_api()
    assert not missing_capability.compatible
    assert (
        missing_capability.details["capability_mismatches"]["supports_say_as"]["actual"]
        is False
    )

    for semantics_version in (None, 0):
        module = _api_probe_module(
            say_as_characters_semantics_version=semantics_version
        )
        monkeypatch.setitem(sys.modules, "pykokoro", module)
        probe = PyKokoroEngineAdapter().probe_api()
        assert not probe.compatible
        assert probe.status == "api_incompatible"
        assert probe.failed_stage == "request_capability_contract"
        assert probe.failed_symbol == "say_as_characters_semantics_version"
        assert probe.details["capability_mismatches"][
            "say_as_characters_semantics_version"
        ] == {"expected": ">=1", "actual": semantics_version}
        assert ">=0.10.14" in (probe.error_message or "")


def test_kokoro_capabilities_require_character_semantics_contract_v1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = PyKokoroEngineAdapter()
    for semantics_version, expected in ((None, False), (0, False), (1, True)):
        module = _api_probe_module(
            say_as_characters_semantics_version=semantics_version
        )
        monkeypatch.setitem(sys.modules, "pykokoro", module)

        capabilities = adapter.capabilities()

        assert capabilities.supports_say_as is expected
        assert capabilities.say_as_interpretations == (
            frozenset({"characters"}) if expected else frozenset()
        )


@pytest.mark.parametrize(
    "output_policy",
    [
        SimpleNamespace(RAW=SimpleNamespace(value="raw")),
        SimpleNamespace(
            RAW=SimpleNamespace(value="raw"),
            PROCESSED=SimpleNamespace(value="processed"),
        ),
        SimpleNamespace(
            PRESERVE_SILENCE=SimpleNamespace(value="raw"),
            RAW=SimpleNamespace(value="raw"),
        ),
    ],
    ids=("raw-only", "raw-and-processed", "wrong-preserve-value"),
)
def test_pykokoro_preserve_silence_output_policy_is_required(
    monkeypatch: pytest.MonkeyPatch, output_policy: SimpleNamespace
) -> None:
    module = _api_probe_module()
    module.AudioOutputPolicy = output_policy
    monkeypatch.setitem(sys.modules, "pykokoro", module)

    adapter = PyKokoroEngineAdapter()
    probe = adapter.probe_api()
    assert not probe.compatible
    assert (
        probe.details["capability_mismatches"][
            "supports_preserve_silence_output_policy"
        ]["actual"]
        is False
    )

    selection = EngineSelection(
        engine="kokoro", target_id="kokoro-test", language="en-US", voice="af_heart"
    )
    with pytest.raises(
        EngineBackendError,
        match="preserve-silence audio output policy is required",
    ) as caught:
        adapter.open(selection)
    assert caught.value.code == "pykokoro.preserve_silence_output_policy_unsupported"

    expected_message = (
        "PyKokoro preserve-silence audio output policy is required by VoiceRender but is "
        "not supported by the installed PyKokoro version."
    )
    assert probe.error_message == expected_message


def test_kokoro_measurement_reports_preserve_silence_policy_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model()
    adapter, _ = _install(monkeypatch, model)
    selection = EngineSelection(
        engine="kokoro", target_id=model.id, language="en-US", voice="af_heart"
    )

    with adapter.open(selection) as session:
        measured = session.measure(
            SpeechRequest(
                id="preserve-silence-measurement",
                text="measure preserve-silence policy",
                language="en-US",
            )
        )

    detail = measured.details["preflight_detail"]
    assert "renderer output policy: preserve_silence" in detail
    assert "preserve-silence capability: supported" in detail
    assert "generic silence trim: disabled" in detail
    assert "short-sentence processing: allowed/configured" in detail
    assert "narration-context processing: allowed" in detail
    assert "voice-level processing: allowed/configured" in detail


def test_pykokoro_request_forwards_say_as_without_changing_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _install(monkeypatch, _model())
    del adapter
    module = sys.modules["pykokoro"]
    text = "Because someone called A R T finally."
    start = text.index("A R T")
    request = SpeechRequest(
        id="say-as-request",
        text=text,
        language="en-US",
        say_as=(SayAsSpan(start, start + len("A R T"), "characters"),),
    )

    native = _pykokoro_request(request, module)

    assert native.text == text
    assert len(native.say_as) == 1
    forwarded = native.say_as[0]
    assert (forwarded.start, forwarded.end, forwarded.interpret_as) == (
        start,
        start + len("A R T"),
        "characters",
    )
    assert native.text[forwarded.start : forwarded.end] == "A R T"
    assert "A- R- T" not in native.text


def test_pykokoro_request_forwards_parenthesized_characters_span_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _install(monkeypatch, _model())
    del adapter
    module = sys.modules["pykokoro"]
    text = "Because someone (A R T) finally."
    start = text.index("(A R T)")
    end = start + len("(A R T)")
    request = SpeechRequest(
        id="parenthesized-say-as-request",
        text=text,
        language="en-US",
        say_as=(SayAsSpan(start, end, "characters"),),
    )

    native = _pykokoro_request(request, module)

    assert native.text == text
    assert native.say_as[0].start == start
    assert native.say_as[0].end == end
    assert native.text[start:end] == "(A R T)"


def test_real_pykokoro_prepare_spells_controlled_character_names_without_inference() -> (
    None
):
    pykokoro = pytest.importorskip("pykokoro")
    text = "Hi, I D child."
    start = text.index("I D")
    request = SpeechRequest(
        id="character-spelling",
        text=text,
        language="en-us",
        voice="af_heart",
        say_as=(SayAsSpan(start, start + len("I D"), "characters"),),
    )
    native = _pykokoro_request(request, pykokoro)

    class NoInferenceRenderer:
        render_calls = 0

        def render(self, *_args: Any, **_kwargs: Any) -> Any:
            self.render_calls += 1
            raise AssertionError("prepare must not invoke acoustic inference")

        def close(self) -> None:
            pass

    renderer = NoInferenceRenderer()
    config = pykokoro.SynthesisConfig(
        tokenizer_config=pykokoro.TokenizerConfig(
            lexicons=(), lexicon_data_policy="installed-only"
        )
    )
    synthesizer = pykokoro.KokoroSynthesizer(config, renderer=renderer)
    try:
        prepared = synthesizer.prepare(native)
    finally:
        synthesizer.close()

    assert native.text == text
    assert native.say_as[0].start == start
    assert native.say_as[0].end == start + len("I D")
    assert native.say_as[0].interpret_as == "characters"
    assert prepared.text == text
    characters = tuple(
        (item.text, item.phonemes, item.char_start, item.char_end)
        for item in prepared.alignment_tokens
        if item.char_start is not None
        and item.char_end is not None
        and start <= item.char_start
        and item.char_end <= start + len("I D")
    )
    assert [item[0] for item in characters] == ["I", "D"]
    assert all(item[1] for item in characters)
    assert [(item[2], item[3]) for item in characters] == [
        (start, start + 1),
        (start + 2, start + 3),
    ]
    assert prepared.phonemes
    assert renderer.render_calls == 0


def test_measurement_request_validation_error_preserves_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, state = _install(monkeypatch, _model())
    selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        voice="af_heart",
    )

    class InvalidRequestError(ValueError):
        pass

    state["measure_error"] = InvalidRequestError("invalid say_as request")
    with (
        adapter.open(selection) as session,
        pytest.raises(InvalidSpeechRequestError) as caught,
    ):
        session.measure(
            SpeechRequest(id="invalid-measurement", text="A R T", language="en-US")
        )

    assert getattr(caught.value, "source", None) == "pykokoro.measure_request"


def test_discovered_capabilities_preserve_reference_and_enroller_metadata() -> None:
    static = _target_from_capabilities(
        SimpleNamespace(
            model_id="static-v1",
            languages=("en",),
            voices=("af_heart",),
            voice_details=(),
            default_voice="af_heart",
            qualities=("fp32",),
            aliases=(),
            status="ready",
            runtime_available=True,
            sample_rate=24000,
            source="github",
            g2p_backend="espeak",
            frontend="kokoro",
            lexicons=(),
            experimental=False,
            redistribution_allowed=True,
            voice_mode="static",
            supports_reference_enrollment=False,
            supports_voice_enrollment=True,
            voice_enrollers=(
                SimpleNamespace(
                    id="inno-v0.2",
                    kind="zero-shot-tuner",
                    transcript_required=False,
                    min_seconds=2.0,
                    max_seconds=15.0,
                    recommended_seconds=8.0,
                    output_format="voice-pack",
                ),
            ),
        )
    )
    reference = _target_from_capabilities(
        SimpleNamespace(
            model_id="en-akinvox-cloning-v1",
            languages=("en",),
            voices=(),
            voice_details=(),
            default_voice=None,
            qualities=("fp32",),
            aliases=(),
            status="ready",
            runtime_available=True,
            sample_rate=24000,
            source="github",
            g2p_backend="espeak",
            frontend="kokoro",
            lexicons=(),
            experimental=False,
            redistribution_allowed=True,
            voice_mode="reference",
            supports_reference_enrollment=True,
            supports_voice_enrollment=True,
            voice_enrollers=(),
        )
    )

    assert "named_voices" in static.capabilities
    assert static.metadata["voice_enrollers"][0]["kind"] == "zero-shot-tuner"
    assert "reference_voice" in reference.capabilities
    assert "named_voices" not in reference.capabilities
    assert reference.metadata["voice_mode"] == "reference"


def _multilingual_target() -> SynthesisTarget:
    english_languages = ("en", "en-us", "en-gb")
    german_languages = ("de", "de-de", "de-at", "de-ch")
    voice_details = (
        TargetVoice(
            id="AV_ariala",
            language="en",
            locale="en",
            language_label="English",
            languages=english_languages,
        ),
        TargetVoice(
            id="AV_cori",
            language="en",
            locale="en",
            language_label="English",
            languages=english_languages,
        ),
        TargetVoice(
            id="AV_thorsten",
            language="de",
            locale="de",
            language_label="German",
            languages=german_languages,
        ),
        TargetVoice(
            id="AV_julia",
            language="de",
            locale="de",
            language_label="German",
            languages=german_languages,
        ),
        TargetVoice(
            id="AV_bernd",
            language="de",
            locale="de",
            language_label="German",
            languages=german_languages,
        ),
    )
    return SynthesisTarget(
        engine="kokoro",
        id="akinvox-multispeaker-v1",
        display_name="AKinVox English/German Multispeaker",
        languages=("en", "en-us", "en-gb", "de", "de-de", "de-at", "de-ch"),
        status="ready",
        runtime_available=True,
        voices=tuple(detail.id for detail in voice_details),
        voice_details=voice_details,
        default_voice="AV_ariala",
        qualities=("fp32",),
        metadata={
            "source": "github",
            "g2p_backend": "akinvox-multispeaker-v1",
            "frontend": "akinvox-multispeaker-v1",
            "voice_mode": "static",
            "max_tokens": 510,
        },
    )


def _validate_multilingual_selection(
    monkeypatch: pytest.MonkeyPatch,
    *,
    language: str,
    voice: str | None,
) -> tuple[ModelInfo, tuple[Any, ...]]:
    target = _multilingual_target()
    model = ModelInfo.from_target(target)
    monkeypatch.setattr(
        "voicerender.models.get_model_info",
        lambda *_args, **_kwargs: (model, target),
    )
    adapter = PyKokoroEngineAdapter()
    monkeypatch.setattr(adapter, "_pronunciation_diagnostics", lambda _selection: [])
    diagnostics = adapter.validate_selection(
        EngineSelection(
            engine="kokoro",
            target_id=target.id,
            language=language,
            voice=voice,
        )
    )
    return model, diagnostics


def test_model_info_preserves_neutral_discovered_voice_details() -> None:
    target = _multilingual_target()
    model = ModelInfo.from_target(target)

    assert model.voice_details == target.voice_details
    assert model.default_voice == "AV_ariala"


def test_explicit_cross_language_voice_is_rejected_in_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, diagnostics = _validate_multilingual_selection(
        monkeypatch, language="de-DE", voice="AV_cori"
    )
    mismatch = next(
        item
        for item in diagnostics
        if item.code == "pykokoro.voice_language_incompatible"
    )

    assert mismatch.severity == "error"
    assert mismatch.field == "render.target.voice"
    assert mismatch.details == {
        "voice": "AV_cori",
        "language": "de-DE",
        "supported_languages": ["en", "en-us", "en-gb"],
        "available_voices": ["AV_thorsten", "AV_julia", "AV_bernd"],
        "implicit_default": False,
    }


def test_german_selection_rejects_the_implicit_english_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, diagnostics = _validate_multilingual_selection(
        monkeypatch, language="de-DE", voice=None
    )
    mismatch = next(
        item
        for item in diagnostics
        if item.code == "pykokoro.voice_language_incompatible"
    )

    assert mismatch.details["voice"] == "AV_ariala"
    assert mismatch.details["implicit_default"] is True
    assert mismatch.details["available_voices"] == [
        "AV_thorsten",
        "AV_julia",
        "AV_bernd",
    ]
    assert "default voice is English" in mismatch.message


@pytest.mark.parametrize(
    ("language", "voice"),
    (
        ("en-US", "AV_ariala"),
        ("en-GB", "AV_cori"),
        ("de-DE", "AV_thorsten"),
        ("de-AT", "AV_julia"),
        ("de-CH", "AV_bernd"),
    ),
)
def test_compatible_multilingual_voice_language_pairs_validate(
    monkeypatch: pytest.MonkeyPatch, language: str, voice: str
) -> None:
    _, diagnostics = _validate_multilingual_selection(
        monkeypatch, language=language, voice=voice
    )

    assert not any(
        item.code == "pykokoro.voice_language_incompatible" for item in diagnostics
    )


@pytest.mark.parametrize(
    ("language", "voice"),
    (
        ("en-US", "AV_ariala"),
        ("en-GB", "AV_cori"),
        ("de-DE", "AV_thorsten"),
        ("de-AT", "AV_julia"),
    ),
)
def test_akinvox_requests_preserve_explicit_language_target_and_voice(
    monkeypatch: pytest.MonkeyPatch, language: str, voice: str
) -> None:
    adapter, state = _install(monkeypatch, _model())
    selection = EngineSelection(
        engine="kokoro",
        target_id="akinvox-multispeaker-v1",
        language=language,
        voice=voice,
    )
    request = SpeechRequest(
        id="akinvox-request",
        text="An explicit multilingual request.",
        language=language,
        voice=voice,
    )

    with adapter.open(selection) as session:
        session.synthesize(request)

    assert state["config"].model_variant == "akinvox-multispeaker-v1"
    assert state["config"].voice == voice
    assert state["config"].generation.lang == language
    native_request = state["syntheses"][0]
    assert native_request.language == language
    assert native_request.voice == voice


def test_inno_reference_is_lazily_enrolled_reused_and_measured_without_enrollment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _model(
        enrollers=(
            {
                "id": "inno-v0.2",
                "kind": "zero-shot-tuner",
                "transcript_required": False,
            },
        )
    )
    adapter, state = _install(monkeypatch, model)
    audio = tmp_path / "reference.wav"
    audio.write_bytes(b"pinned local reference audio")
    source = local_reference_source(audio)
    selection, diagnostics = adapter.resolve(
        EngineRequest(
            engine="kokoro",
            target_id="kokoro-test",
            language="en-US",
            options={
                "voice_source": source,
                "voice_enrollment": {"engine": "auto", "fmax": 19000},
            },
        )
    )

    assert diagnostics == ()
    assert selection.options["voice_enrollment"] == {
        "engine": "inno",
        "fmax": 19000.0,
    }
    assert adapter.validate_selection(selection) == ()
    identity_json = json.dumps(
        adapter.canonical_synthesis_identity(selection), sort_keys=True
    )
    assert str(audio) not in identity_json
    assert source["sha256"] in identity_json

    with adapter.open(selection) as session:
        measured = session.measure(
            SpeechRequest(id="measure", text="measure this", language="en-US")
        )
        assert measured.amount == 9
        assert measured.source == "pykokoro.measure_request"
        assert state["enrollments"] == []
        first = session.synthesize(
            SpeechRequest(id="one", text="First request", language="en-US")
        )
        second = session.synthesize(
            SpeechRequest(id="two", text="Second request", language="en-US")
        )

    assert len(state["enrollments"]) == 1
    enrollment = state["enrollments"][0]
    assert enrollment["audio"] == audio.resolve()
    assert enrollment["engine"] == "inno"
    assert enrollment["language"] == "en-US"
    assert enrollment["reference_text"] is None
    assert enrollment["options"].fmax == 19000.0
    assert state["syntheses"][0].voice is enrollment["voice"]
    assert state["syntheses"][1].voice is enrollment["voice"]
    assert first.metadata["reference_voice_identity"]["sha256"] == source["sha256"]
    assert second.id == "two"
    assert state["closed"] == 1


def test_akinvox_managed_source_is_not_fetched_in_preflight_and_identity_hashes_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voicerender.engines import kokoro

    model = _model(voice_mode="reference", reference_enrollment=True)
    adapter, state = _install(monkeypatch, model)
    source = _managed_source()
    validation_calls: list[Any] = []
    resolution_calls: list[Any] = []
    resolved_path = Path("/cache/voicefolio/demo.wav")
    monkeypatch.setattr(
        kokoro,
        "validate_voice_source",
        lambda *args, **kwargs: validation_calls.append((args, kwargs)) or (),
    )

    def resolve_reference(*args: Any, **kwargs: Any) -> Any:
        resolution_calls.append((args, kwargs))
        return SimpleNamespace(path=resolved_path)

    monkeypatch.setattr(kokoro, "resolve_reference_audio", resolve_reference)
    transcript = "Exact reference transcript, including punctuation!"
    selection, diagnostics = adapter.resolve(
        EngineRequest(
            engine="kokoro",
            target_id="kokoro-test",
            language="en-US",
            options={
                "voice_source": source,
                "voice_enrollment": {
                    "engine": "auto",
                    "reference_text": transcript,
                },
            },
        )
    )

    assert diagnostics == ()
    assert selection.options["voice_enrollment"]["engine"] == "akinvox"
    assert adapter.validate_selection(selection) == ()
    assert len(validation_calls) == 1
    assert resolution_calls == []
    identity = adapter.canonical_synthesis_identity(selection)
    identity_json = json.dumps(identity, sort_keys=True)
    assert transcript not in identity_json
    assert hashlib.sha256(transcript.encode("utf-8")).hexdigest() in identity_json
    assert "voices/demo.wav" not in identity_json

    with adapter.open(selection) as session:
        measured = session.measure(
            SpeechRequest(id="measure", text="ready", language="en-US")
        )
        assert measured.amount == 9
        assert resolution_calls == []
        output = session.synthesize(
            SpeechRequest(id="speech", text="Speak this", language="en-US")
        )

    assert len(resolution_calls) == 1
    enrollment = state["enrollments"][0]
    assert enrollment["audio"] == resolved_path
    assert enrollment["engine"] == "akinvox"
    assert enrollment["language"] == "en-US"
    assert enrollment["reference_text"] == transcript
    assert enrollment["options"] is None
    assert state["syntheses"][0].voice is enrollment["voice"]
    assert output.metadata["reference_enrollment_identity"]


def test_akinvox_requires_english_and_nonempty_reference_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(voice_mode="reference", reference_enrollment=True)
    adapter, _ = _install(monkeypatch, model)
    source = _managed_source()
    from voicerender.engines import kokoro

    monkeypatch.setattr(kokoro, "validate_voice_source", lambda *args, **kwargs: ())

    selection, _ = adapter.resolve(
        EngineRequest(
            engine="kokoro",
            target_id="kokoro-test",
            language="fr",
            options={
                "voice_source": source,
                "voice_enrollment": {"engine": "akinvox", "reference_text": "texte"},
            },
        )
    )
    diagnostics = adapter.validate_selection(selection)
    assert [item.code for item in diagnostics] == [
        "pykokoro.reference_text_invalid_language"
    ]

    selection, _ = adapter.resolve(
        EngineRequest(
            engine="kokoro",
            target_id="kokoro-test",
            language="en",
            options={"voice_source": source, "voice_enrollment": {"engine": "akinvox"}},
        )
    )
    diagnostics = adapter.validate_selection(selection)
    assert [item.code for item in diagnostics] == ["pykokoro.reference_text_required"]


def _synthesize_pcm_audio(
    monkeypatch: pytest.MonkeyPatch,
    audio: Any,
    *,
    diagnostics: tuple[str, ...] = (),
    trace: Any = None,
) -> Any:
    adapter, state = _install(monkeypatch, _model())
    state["audio"] = audio
    state["diagnostics"] = diagnostics
    state["trace"] = trace
    selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        voice="af_heart",
    )
    with adapter.open(selection) as session:
        return session.synthesize(
            SpeechRequest(id="pcm", text="PCM regression", language="en-US")
        )


def test_kokoro_adapter_preserves_pykokoro_returned_samples_and_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = np.random.default_rng(1).uniform(-1, 1, 61_800).astype(np.float32)
    rendered = _synthesize_pcm_audio(monkeypatch, source)

    np.testing.assert_array_equal(rendered.audio, source)
    assert rendered.warnings == ()
    assert rendered.metadata["pykokoro_returned_frames"] == 61_800
    assert rendered.metadata["voicerender_adapter_frames"] == 61_800
    assert rendered.metadata["renderer_output_policy"] == "preserve_silence"
    assert rendered.metadata["pcm_range"] == {
        "policy": PCM_RANGE_POLICY,
        "peak_before_clip": pytest.approx(float(np.max(np.abs(source)))),
        "clipped_samples": 0,
    }


def test_kokoro_accepts_semantic_crop_before_final_waveform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = np.concatenate(
        (np.full(52_200, 0.25, dtype=np.float32), np.zeros(9_600, dtype=np.float32))
    )
    trace = {
        "model": {
            "inference_samples": 100_000,
            "narration_context_applied": True,
            "short_sentence_mode": "randomized-phrase",
            "short_sentence_cut_applied": True,
        }
    }

    rendered = _synthesize_pcm_audio(monkeypatch, source, trace=trace)

    np.testing.assert_array_equal(rendered.audio, source)
    assert rendered.metadata["trace"]["model"]["inference_samples"] == 100_000
    assert rendered.metadata["pykokoro_returned_frames"] == 61_800
    assert rendered.metadata["voicerender_adapter_frames"] == 61_800


def test_kokoro_adapter_preserves_exact_zero_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = np.concatenate(
        (np.full(24_000, 0.25, dtype=np.float32), np.zeros(9_600, dtype=np.float32))
    )
    rendered = _synthesize_pcm_audio(monkeypatch, source)

    np.testing.assert_array_equal(rendered.audio, source)
    assert rendered.metadata["voicerender_adapter_frames"] == 33_600
    assert np.count_nonzero(rendered.audio[-9_600:]) == 0


def test_kokoro_adapter_preserves_distinctive_final_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = np.array([0.2, -0.31, 0.47, -0.82, 0.93], dtype=np.float32)
    rendered = _synthesize_pcm_audio(monkeypatch, source)

    np.testing.assert_array_equal(rendered.audio[-5:], source[-5:])


def test_kokoro_adapter_clamps_finite_full_scale_overshoot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = np.array([0.0, -1.07402, 0.5, 1.02], dtype=np.float32)
    rendered = _synthesize_pcm_audio(monkeypatch, source)

    np.testing.assert_array_equal(
        rendered.audio,
        np.array([0.0, -1.0, 0.5, 1.0], dtype=np.float32),
    )
    assert rendered.audio.dtype == np.float32
    assert rendered.audio.size == source.size
    assert rendered.metadata["pcm_range"] == {
        "policy": PCM_RANGE_POLICY,
        "peak_before_clip": pytest.approx(1.07402),
        "clipped_samples": 2,
    }
    assert "clamped 2 sample(s)" in rendered.warnings[-1]


def test_kokoro_adapter_output_persists_as_pcm16(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = np.array([0.0, -1.07402, 0.5, 1.02], dtype=np.float32)
    rendered = _synthesize_pcm_audio(monkeypatch, source)
    output = tmp_path / "kokoro.wav"

    info = atomic_wav(output, rendered.audio, rendered.sample_rate)

    assert info["frames"] == source.size
    assert sf.info(output).subtype == "PCM_16"
    assert sf.info(output).frames == source.size


def test_kokoro_adapter_rejects_frame_count_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voicerender.engines import kokoro

    adapter, _ = _install(monkeypatch, _model())
    original_validate = kokoro.validate_rendered_speech

    def drop_frame(*args: Any, **kwargs: Any) -> RenderedSpeech:
        validated = original_validate(*args, **kwargs)
        validated.audio = validated.audio[:-1]
        return validated

    monkeypatch.setattr(kokoro, "validate_rendered_speech", drop_frame)
    selection = EngineSelection(
        engine="kokoro", target_id="kokoro-test", language="en-US", voice="af_heart"
    )
    request = SpeechRequest(
        id="frame-mutation", text="Frame mutation", language="en-US"
    )

    with (
        adapter.open(selection) as session,
        pytest.raises(EngineBackendError) as caught,
    ):
        session.synthesize(request)

    assert caught.value.code == "audio.frame_count_changed"
    assert caught.value.details == {
        "source_frames": 24,
        "adapted_frames": 23,
        "stage": "engine_adapter",
        "engine": "kokoro",
        "target_id": "kokoro-test",
        "request_id": "frame-mutation",
    }


@pytest.mark.parametrize("bad_sample", [np.nan, np.inf])
def test_kokoro_pcm_does_not_sanitize_nonfinite_audio(
    monkeypatch: pytest.MonkeyPatch, bad_sample: float
) -> None:
    with pytest.raises(EngineBackendError, match="finite"):
        _synthesize_pcm_audio(monkeypatch, np.array([0.0, bad_sample]))


def test_kokoro_pcm_does_not_hide_empty_or_multidimensional_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(EngineBackendError, match="non-empty"):
        _synthesize_pcm_audio(monkeypatch, np.array([], dtype=np.float32))
    with pytest.raises(EngineBackendError, match="mono"):
        _synthesize_pcm_audio(monkeypatch, np.ones((2, 2), dtype=np.float32))


def test_kokoro_pcm_does_not_hide_nonconvertible_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(EngineBackendError, match="audio must convert to float32"):
        _synthesize_pcm_audio(monkeypatch, object())


def test_common_validator_keeps_full_scale_contract_strict() -> None:
    request = SpeechRequest(id="strict", text="strict", language="en-US")
    result = RenderedSpeech(
        id="strict",
        audio=np.array([1.008497], dtype=np.float32),
        sample_rate=24000,
    )
    with pytest.raises(EngineBackendError, match="exceeds PCM full-scale range"):
        validate_rendered_speech(request, result, engine="kokoro")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            "off",
            {
                "enabled": False,
                "resolve_mode": "randomized-phrase",
                "min_phoneme_length": 30,
                "phoneme_pretext": "—",
                "phrase_fallback_tries": 1,
            },
        ),
        (
            "phrase",
            {
                "enabled": True,
                "resolve_mode": "phrase",
                "min_phoneme_length": 30,
                "phoneme_pretext": "—",
                "phrase_fallback_tries": 1,
            },
        ),
        (
            {
                "enabled": True,
                "resolve_mode": "wrap",
                "min_phoneme_length": 45,
                "phoneme_pretext": "—",
                "phrase_fallback_tries": 2,
            },
            {
                "enabled": True,
                "resolve_mode": "wrap",
                "min_phoneme_length": 45,
                "phoneme_pretext": "—",
                "phrase_fallback_tries": 2,
            },
        ),
    ],
)
def test_short_sentence_options_normalize_shorthand_and_tables(
    value: Any, expected: dict[str, Any]
) -> None:
    assert _normalize_short_sentence(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        True,
        "invalid-mode",
        {"resolve_mode": "off"},
        {"resolve_mode": "typo"},
        {"min_phoneme_length": -1},
        {"min_phoneme_length": True},
        {"phrase_fallback_tries": -1},
        {"phrase_fallback_tries": False},
        {"enabled": 1},
        {"phoneme_pretext": ""},
        {"unknown": 1},
    ],
)
def test_short_sentence_options_reject_invalid_values(value: Any) -> None:
    from voicerender.errors import InvalidEngineOptionError

    with pytest.raises(InvalidEngineOptionError, match="short_sentence"):
        _normalize_short_sentence(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, {"mode": "off"}),
        ("off", {"mode": "off"}),
        ("calibrated", {"mode": "calibrated"}),
        ({"mode": "off"}, {"mode": "off"}),
        ({"mode": "off", "gain_db": None}, {"mode": "off"}),
        ({"mode": "off", "gain_db": 0}, {"mode": "off", "gain_db": 0.0}),
        (
            {"mode": "calibrated", "gain_db": 1.5},
            {"mode": "calibrated", "gain_db": 1.5},
        ),
        ({"mode": "off", "gain_db": -1.5}, {"mode": "off", "gain_db": -1.5}),
    ],
)
def test_voice_level_options_normalize_gain_and_preserve_shorthand(
    value: Any, expected: dict[str, Any]
) -> None:
    assert _normalize_voice_level(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "unknown",
        {"mode": "unknown"},
        {"gain_db": True},
        {"gain_db": float("nan")},
        {"gain_db": float("inf")},
        {"gain_db": float("-inf")},
        {"unknown": 1},
    ],
)
def test_voice_level_options_reject_invalid_values(value: Any) -> None:
    from voicerender.errors import InvalidEngineOptionError

    with pytest.raises(InvalidEngineOptionError, match="voice_level"):
        _normalize_voice_level(value)


def test_kokoro_shorthand_and_equivalent_tables_share_synthesis_identity() -> None:
    adapter = PyKokoroEngineAdapter()
    shorthand = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={"short_sentence": "phrase", "voice_level": "calibrated"},
    )
    tables = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={
            "short_sentence": {"enabled": True, "resolve_mode": "phrase"},
            "voice_level": {"mode": "calibrated"},
        },
    )
    assert (
        adapter.canonical_synthesis_identity(shorthand)["options"]
        == adapter.canonical_synthesis_identity(tables)["options"]
    )


def test_kokoro_opens_with_structured_short_sentence_and_voice_level_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, state = _install(monkeypatch, _model())
    selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={
            "short_sentence": {
                "resolve_mode": "randomized-phrase",
                "min_phoneme_length": 45,
                "phoneme_pretext": "—",
                "phrase_fallback_tries": 2,
            },
            "voice_level": {"mode": "off", "gain_db": -1.5},
        },
    )
    state["short_sentence_mode"] = "randomized-phrase"
    with adapter.open(selection) as session:
        config = state["config"]
        rendered = session.synthesize(
            SpeechRequest(id="structured", text="Configured speech", language="en-US")
        )
    assert config.short_sentence_config.enabled is True
    assert config.audio_output_policy.value == "preserve_silence"
    assert config.short_sentence_config.resolve_mode == "randomized-phrase"
    assert config.short_sentence_config.min_phoneme_length == 45
    assert config.short_sentence_config.phoneme_pretext == "—"
    assert config.short_sentence_config.phrase_fallback_tries == 2
    assert config.voice_level.mode == "off"
    assert config.voice_level.gain_db == -1.5
    assert rendered.metadata["voice_level"]["mode"] == "off"
    assert rendered.metadata["short_sentence_mode"] == "randomized-phrase"


def test_kokoro_preserves_voice_level_application_under_preserve_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, state = _install(monkeypatch, _model())
    state["voice_level_applications"] = (
        {
            "mode": "calibrated",
            "applied": True,
            "gain_db": -2.5,
            "source": "static_catalog",
            "key": "fixture-calibration",
            "corpus": "fixture-r1",
        },
    )
    selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        voice="af_heart",
        options={"voice_level": {"mode": "calibrated"}},
    )

    with adapter.open(selection) as session:
        config = state["config"]
        rendered = session.synthesize(
            SpeechRequest(id="voice-level", text="Calibrated voice", language="en-US")
        )

    assert config.audio_output_policy.value == "preserve_silence"
    assert config.voice_level.mode == "calibrated"
    assert rendered.metadata["voice_level"] == {
        "mode": "calibrated",
        "applied": True,
        "gain_db": -2.5,
        "source": "static_catalog",
        "reason": None,
        "calibration_identity": "fixture-calibration",
        "calibration_revision": "fixture-r1",
    }


def test_kokoro_omitted_short_sentence_stays_off_and_reports_resolved_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, state = _install(monkeypatch, _model())
    selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={},
    )
    request = SpeechRequest(id="short-mode", text="A short line.", language="en-US")

    with adapter.open(selection) as session:
        omitted_config = state["config"]
        off_rendered = session.synthesize(request)
    assert omitted_config.short_sentence_config is None
    assert getattr(omitted_config.generation, "enable_short_sentence", None) is None
    assert off_rendered.metadata["short_sentence_mode"] == "off"

    state["short_sentence_mode"] = "wrap"
    with adapter.open(selection) as session:
        wrap_rendered = session.synthesize(request)
    assert wrap_rendered.metadata["short_sentence_mode"] == "wrap"

    explicit_off = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={"short_sentence": "off"},
    )
    with adapter.open(explicit_off):
        assert state["config"].short_sentence_config.enabled is False

    state["short_sentence_mode"] = None
    configured = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={"short_sentence": "randomized-phrase"},
    )
    with adapter.open(configured) as session:
        fallback_rendered = session.synthesize(request)
    assert state["config"].short_sentence_config.enabled is True
    assert fallback_rendered.metadata["short_sentence_mode"] == "randomized-phrase"


def test_kokoro_forwards_persisted_g2lex_tables_as_public_file_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, state = _install(monkeypatch, _model())
    module = sys.modules["pykokoro"]

    class FakeG2LexFileRef:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    module.G2LexFileRef = FakeG2LexFileRef
    selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={
            "lexicons": ["lexhint"],
            "g2lex_files": [
                {
                    "path": "/tmp/custom.g2lex",
                    "sha256": "sha256:" + "a" * 64,
                    "logical_sha256": "sha256:" + "b" * 64,
                    "language": "en-us",
                    "phoneme_encoding": "ipa",
                }
            ],
        },
    )

    with adapter.open(selection):
        pass

    refs = state["config"].tokenizer_config.g2lex_files
    assert len(refs) == 1
    assert refs[0].path == "/tmp/custom.g2lex"
    assert refs[0].sha256 == "sha256:" + "a" * 64
    assert refs[0].logical_sha256 == "sha256:" + "b" * 64


def test_validate_selection_rejects_unusable_local_g2lex_sources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter, _ = _install(monkeypatch, _model())
    valid_path = tmp_path / "valid.g2lex"
    valid_path.write_bytes(b"valid source")
    malformed_path = tmp_path / "malformed.g2lex"
    malformed_path.write_bytes(b"broken source")
    missing_path = tmp_path / "missing.g2lex"
    actual_sha = "sha256:" + hashlib.sha256(valid_path.read_bytes()).hexdigest()

    def inspect(path: str) -> Any:
        if Path(path) == malformed_path.resolve():
            raise ValueError("invalid G2Lex manifest")
        return SimpleNamespace(
            path=path,
            sha256=actual_sha,
            logical_sha256="sha256:" + "b" * 64,
            metadata={"language": "en-us", "phoneme_encoding": "ipa"},
        )

    monkeypatch.setattr(adapter, "inspect_g2lex_file", inspect)

    def diagnostics_for(sources: list[dict[str, Any]]) -> set[str]:
        selection = EngineSelection(
            engine="kokoro",
            target_id="kokoro-test",
            language="en-US",
            options={"g2lex_files": sources},
        )
        return {item.code for item in adapter.validate_selection(selection)}

    assert diagnostics_for([{"path": str(missing_path)}]) == {
        "pykokoro.g2lex_file_missing"
    }
    assert diagnostics_for([{"path": str(malformed_path)}]) == {
        "pykokoro.g2lex_file_invalid"
    }
    assert diagnostics_for(
        [{"path": str(valid_path), "sha256": "sha256:" + "a" * 64}]
    ) == {"pykokoro.g2lex_sha256_mismatch"}
    assert "pykokoro.g2lex_file_duplicate" in diagnostics_for(
        [{"path": str(valid_path)}, {"path": str(valid_path)}]
    )

    def incompatible_inspection(path: str) -> Any:
        return SimpleNamespace(
            path=path,
            sha256=actual_sha,
            logical_sha256=None,
            metadata={"language": "fr", "phoneme_encoding": "x-unknown"},
        )

    monkeypatch.setattr(adapter, "inspect_g2lex_file", incompatible_inspection)
    incompatible = diagnostics_for([{"path": str(valid_path)}])
    assert "pykokoro.g2lex_language_mismatch" in incompatible
    assert "pykokoro.g2lex_encoding_unsupported" in incompatible


def test_validate_selection_checks_named_sources_and_installed_only_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _install(monkeypatch, _model())
    entry = SimpleNamespace(
        selector="gold",
        default=True,
        installed=False,
        model_support="unsupported",
        phoneme_encoding="x-unknown",
    )
    monkeypatch.setattr(
        adapter, "discover_lexicons", lambda **_kwargs: ((entry,), None)
    )

    def codes(options: dict[str, Any]) -> set[str]:
        selection = EngineSelection(
            engine="kokoro",
            target_id="kokoro-test",
            language="en-US",
            options=options,
        )
        return {item.code for item in adapter.validate_selection(selection)}

    unavailable = codes({"lexicons": ["missing"]})
    assert "pykokoro.lexicon_unavailable" in unavailable
    unsupported = codes({"lexicons": ["gold"]})
    assert "pykokoro.lexicon_model_unsupported" in unsupported
    assert "pykokoro.lexicon_encoding_unsupported" in unsupported
    assert "pykokoro.lexicon_not_installed" in codes(
        {"lexicons": ["gold"], "lexicon_data_policy": "installed-only"}
    )
    assert "pykokoro.lexicon_duplicate" in codes({"lexicons": ["gold", "gold"]})


def test_local_g2lex_content_hash_changes_synthesis_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter, _ = _install(monkeypatch, _model())
    path = tmp_path / "mutable.g2lex"
    path.write_bytes(b"first")

    def inspect(source_path: str) -> Any:
        resolved = Path(source_path).resolve()
        return SimpleNamespace(
            path=str(resolved),
            sha256="sha256:" + hashlib.sha256(resolved.read_bytes()).hexdigest(),
            logical_sha256=None,
            metadata={"language": "en-us", "phoneme_encoding": "ipa"},
        )

    monkeypatch.setattr(adapter, "inspect_g2lex_file", inspect)
    selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={"g2lex_files": [{"path": str(path)}]},
    )
    first = adapter.canonical_synthesis_identity(selection)
    moved_path = tmp_path / "moved.g2lex"
    moved_path.write_bytes(b"first")
    moved_selection = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={"g2lex_files": [{"path": str(moved_path)}]},
    )
    moved_identity = adapter.canonical_synthesis_identity(moved_selection)
    path.write_bytes(b"second")
    second = adapter.canonical_synthesis_identity(selection)

    assert first == moved_identity
    assert first["local_pronunciation_sources"] != second["local_pronunciation_sources"]


def test_pronunciation_stack_reports_effective_sources_and_local_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = PyKokoroEngineAdapter()
    path = tmp_path / "editorial.g2lex"
    path.write_bytes(b"editorial source")
    digest = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    inspection = SimpleNamespace(
        path=str(path.resolve()),
        sha256=digest,
        logical_sha256="sha256:" + "b" * 64,
        metadata={"language": "en-us", "phoneme_encoding": "ipa"},
    )
    entry = SimpleNamespace(
        selector="gold",
        default=True,
        installed=True,
        model_support="supported",
        phoneme_encoding="ipa",
    )
    monkeypatch.setattr(adapter, "inspect_g2lex_file", lambda _path: inspection)
    monkeypatch.setattr(
        adapter, "discover_lexicons", lambda **_kwargs: ((entry,), None)
    )

    stack = adapter.pronunciation_stack(
        language="en-US",
        target_id="kokoro-test",
        options={
            "lexicons": ["gold"],
            "g2lex_files": [{"path": str(path), "sha256": digest}],
        },
    )

    assert stack["lexicon_catalog_available"] is True
    assert stack["local_g2lex"][0]["status"] == "valid"
    assert stack["named_lexicons"][0]["available"] is True
    assert stack["precedence"] == [
        "local G2Lex file 1",
        "contextual heteronym rules",
        "gold",
        "espeak",
    ]


@pytest.mark.parametrize(
    ("seed_options", "expected_seed"),
    [({}, None), ({"random_seed": 17}, 17)],
)
def test_akinvox_reference_generation_preserves_optional_seed(
    monkeypatch: pytest.MonkeyPatch,
    seed_options: dict[str, int],
    expected_seed: int | None,
) -> None:
    from voicerender.engines import kokoro

    adapter, state = _install(
        monkeypatch, _model(voice_mode="reference", reference_enrollment=True)
    )
    reference_audio = Path("/cache/reference.wav")
    monkeypatch.setattr(
        kokoro,
        "resolve_reference_audio",
        lambda *args, **kwargs: SimpleNamespace(path=reference_audio),
    )
    options = {
        "voice_source": _managed_source(),
        "voice_enrollment": {
            "engine": "akinvox",
            "reference_text": "Reference transcript",
        },
        **seed_options,
    }
    selection = EngineSelection(
        engine="kokoro",
        target_id="en-akinvox-cloning-v1",
        language="en-US",
        voice="akinvox",
        options=options,
    )

    with adapter.open(selection) as session:
        session.synthesize(
            SpeechRequest(
                id="reference",
                text="Reference-conditioned speech",
                language="en-US",
            )
        )

    config = state["config"]
    assert config.model_variant == "en-akinvox-cloning-v1"
    assert config.voice is None
    assert config.generation.random_seed == expected_seed
    assert len(state["enrollments"]) == 1
    enrollment = state["enrollments"][0]
    assert enrollment["engine"] == "akinvox"
    assert enrollment["reference_text"] == "Reference transcript"
    assert state["syntheses"][0].voice is enrollment["voice"]


def test_kokoro_invalid_option_is_reported_before_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, _ = _install(monkeypatch, _model())
    selection, _ = adapter.resolve(
        EngineRequest(
            engine="kokoro",
            target_id="kokoro-test",
            language="en-US",
            options={"short_sentence": {"resolve_mode": "typo"}},
        )
    )
    diagnostics = adapter.validate_selection(selection)
    assert any(item.code == "pykokoro.invalid_options" for item in diagnostics)
    with pytest.raises(Exception, match="short_sentence.resolve_mode"):
        adapter.open(selection)


def test_voice_level_gain_changes_synthesis_identity() -> None:
    adapter = PyKokoroEngineAdapter()
    first = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={"voice_level": {"mode": "off", "gain_db": 0}},
    )
    second = EngineSelection(
        engine="kokoro",
        target_id="kokoro-test",
        language="en-US",
        options={"voice_level": {"mode": "off", "gain_db": 2}},
    )
    assert (
        adapter.canonical_synthesis_identity(first)["options"]
        != adapter.canonical_synthesis_identity(second)["options"]
    )


def test_akinvox_rejects_non_unit_speed_during_selection_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(voice_mode="reference", reference_enrollment=True)
    adapter, _ = _install(monkeypatch, model)
    selection, _ = adapter.resolve(
        EngineRequest(
            engine="kokoro",
            target_id="kokoro-test",
            language="en-US",
            options={
                "voice_source": _managed_source(),
                "voice_enrollment": {
                    "engine": "akinvox",
                    "reference_text": "Exact transcript.",
                },
                "speed": 1.2,
            },
        )
    )

    diagnostics = adapter.validate_selection(selection)

    speed_diagnostic = next(
        item
        for item in diagnostics
        if item.code == "pykokoro.reference_speed_unsupported"
    )
    assert speed_diagnostic.field == "render.options.speed"


def test_akinvox_binding_rejects_missing_transcript_before_profile_persistence() -> (
    None
):
    adapter = PyKokoroEngineAdapter()
    with pytest.raises(
        EngineSelectionError, match="requires non-empty reference_text"
    ) as caught:
        adapter.bind_reference_voice(
            target=_model(voice_mode="reference", reference_enrollment=True),
            language="en-US",
            voice_source=_managed_source(),
            transcript=None,
            options={"voice_enrollment": {"engine": "auto"}},
        )
    assert caught.value.code == "pykokoro.reference_text_required"


def test_kokoro_reference_binding_uses_transcript_and_preserves_advanced_options() -> (
    None
):
    adapter = PyKokoroEngineAdapter()
    akinvox_target = _model(voice_mode="reference", reference_enrollment=True)
    bound = adapter.bind_reference_voice(
        target=akinvox_target,
        language="en-US",
        voice_source=_managed_source(),
        transcript="Catalog or fallback transcript.",
        options={"voice_enrollment": {"engine": "auto"}, "speed": 1.0},
    )
    assert bound["voice_enrollment"] == {
        "engine": "akinvox",
        "reference_text": "Catalog or fallback transcript.",
    }
    assert bound["speed"] == 1.0

    inno_target = _model(enrollers=({"id": "inno-v0.2", "transcript_required": False},))
    inno_bound = adapter.bind_reference_voice(
        target=inno_target,
        language="en-US",
        voice_source=_managed_source(),
        transcript=None,
        options={"voice_enrollment": {"engine": "inno", "fmax": 19000}},
    )
    assert inno_bound["voice_enrollment"] == {"engine": "inno", "fmax": 19000.0}


def test_akinvox_binding_rejects_conflicting_explicit_transcript() -> None:
    model = _model(voice_mode="reference", reference_enrollment=True)
    adapter = PyKokoroEngineAdapter()

    with pytest.raises(EngineSelectionError, match="Conflicting transcript") as caught:
        adapter.bind_reference_voice(
            target=model,
            language="en-US",
            voice_source={},
            transcript="Clone transcript.",
            options={
                "voice_enrollment": {
                    "engine": "akinvox",
                    "reference_text": "Explicit nested transcript.",
                }
            },
        )
    assert caught.value.code == "pykokoro.reference_text_conflict"


def test_inno_binding_rejects_clone_transcript() -> None:
    model = _model(enrollers=({"id": "inno-v0.2", "transcript_required": False},))
    adapter = PyKokoroEngineAdapter()

    with pytest.raises(
        EngineSelectionError, match="does not accept reference_text"
    ) as caught:
        adapter.bind_reference_voice(
            target=model,
            language="en-US",
            voice_source={},
            transcript="Transcript is not accepted by Inno.",
            options={"voice_enrollment": {"engine": "auto"}},
        )
    assert caught.value.code == "pykokoro.reference_text_unsupported"


def test_real_pykokoro_public_api_contract_smoke_without_runtime_load() -> None:
    pykokoro = pytest.importorskip("pykokoro")
    adapter = PyKokoroEngineAdapter()

    probe = adapter.probe_api()
    contract = pykokoro.request_api_contract()

    assert pykokoro.REQUEST_API_VERSION == 2
    assert probe.compatible, probe
    assert probe.api_version == 2
    assert contract.supports_request_measurement is True
    assert contract.supports_reference_voice is True
    assert contract.supports_voice_enrollment is True
    assert contract.supports_say_as is True
    assert "characters" in contract.say_as_interpretations
    assert contract.say_as_characters_semantics_version == 1


class BackendError(Exception):
    stage = "inference"
    native_error_message = "bad shape"


def _translation_selection(*, options: dict[str, Any] | None = None) -> EngineSelection:
    return EngineSelection(
        engine="kokoro",
        target_id="en-akinvox-cloning-v1",
        language="en-US",
        voice="akinvox",
        speaker=1,
        options=options or {},
    )


@pytest.mark.parametrize(
    ("seed_options", "expected_configured", "expected_seed"),
    [({}, False, None), ({"random_seed": 17}, True, 17)],
)
def test_translate_pykokoro_error_preserves_native_diagnostics_and_cause(
    monkeypatch: pytest.MonkeyPatch,
    seed_options: dict[str, int],
    expected_configured: bool,
    expected_seed: int | None,
) -> None:
    from voicerender.engines import kokoro

    versions = {
        "pykokoro": "0.10.6",
        "onnxvoice": "0.2.12",
        "onnxruntime": "1.20.1",
    }
    monkeypatch.setattr(kokoro, "distribution_version", lambda name: versions.get(name))
    module = ModuleType("pykokoro")
    module.BackendError = BackendError
    native_diagnostic = {
        "schema": "pykokoro.error-diagnostic.v1",
        "type": "BackendError",
        "stage": "inference",
        "cause": {"type": "RuntimeContractError", "message": "bad shape"},
    }
    module.error_diagnostic = lambda _error: native_diagnostic
    monkeypatch.setitem(sys.modules, "pykokoro", module)

    native = BackendError(
        "Kokoro model inference failed: RuntimeContractError: bad shape"
    )
    native.__cause__ = RuntimeError("provider execution failed")
    selection = _translation_selection(
        options={
            "voice_source": {
                "kind": "managed_reference",
                "resolver": "voicefolio",
                "value": "catalog:private-source",
                "access_token": "private-token",
                "path": "/private/reference.wav",
            },
            "voice_enrollment": {
                "engine": "akinvox",
                "reference_text": "private transcript",
            },
            **seed_options,
        }
    )
    translated = _translate_pykokoro_error(native, selection)

    assert isinstance(translated, EngineBackendError)
    assert translated.code == "synthesis.backend_error"
    assert str(translated) == str(native)
    assert translated.native_error_type == "BackendError"
    assert translated.details["native_stage"] == "inference"
    assert translated.details["native_error_message"] == "bad shape"
    assert translated.details["native_diagnostic"] == native_diagnostic
    assert translated.details["pykokoro_version"] == "0.10.6"
    assert translated.details["onnxvoice_version"] == "0.2.12"
    assert translated.details["onnxruntime_version"] == "1.20.1"
    assert translated.details["python_version"]
    assert translated.details["platform_system"]
    assert translated.details["platform_machine"]
    assert translated.details["target_id"] == "en-akinvox-cloning-v1"
    assert translated.details["reference_conditioning"] is True
    assert translated.details["random_seed_configured"] is expected_configured
    assert translated.details["random_seed"] == expected_seed
    assert translated.details["backend_boundary"] == "pykokoro->onnxvoice"
    serialized = repr(translated.details)
    for secret in (
        "catalog:private-source",
        "private-token",
        "/private/reference.wav",
        "private transcript",
    ):
        assert secret not in serialized
    with pytest.raises(EngineBackendError) as caught:
        raise translated from native
    assert caught.value.__cause__ is native
    assert caught.value.__cause__.__cause__.__str__() == "provider execution failed"


def test_translate_pykokoro_reference_enrollment_error_keeps_specific_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("pykokoro")
    module.BackendError = BackendError
    module.error_diagnostic = lambda _error: {"stage": "reference_enrollment"}
    monkeypatch.setitem(sys.modules, "pykokoro", module)

    native = BackendError("Kokoro reference enrollment failed")
    native.stage = "reference_enrollment"
    translated = _translate_pykokoro_error(
        native,
        _translation_selection(),
        failure_code="pykokoro.reference_enrollment_failed",
    )

    assert translated.code == "pykokoro.reference_enrollment_failed"
    assert translated.details["native_stage"] == "reference_enrollment"
    assert translated.details["native_diagnostic"]["stage"] == "reference_enrollment"


def test_translate_pykokoro_error_falls_back_without_public_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("pykokoro")
    module.BackendError = BackendError
    monkeypatch.setitem(sys.modules, "pykokoro", module)

    native = BackendError("older PyKokoro backend message")
    translated = _translate_pykokoro_error(native, _translation_selection())

    assert str(translated) == "older PyKokoro backend message"
    assert translated.code == "synthesis.backend_error"
    assert translated.details["native_stage"] == "inference"
    assert "native_diagnostic" not in translated.details
