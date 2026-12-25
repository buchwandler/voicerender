from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from renderplan import (
    CapacityConstraint,
    RenderPlan,
    SourceSpan,
    SpeechControl,
    SpeechItem,
    TokenBundle,
    load_manifest,
    load_preflight,
    save_plan,
)

from voicerender.cli import main
from voicerender.engines.api_probe import EngineApiProbe
from voicerender.engines.base import (
    EngineCapabilities,
    EngineDiagnostic,
    EngineSelection,
    EngineSession,
    RenderedSpeech,
    RenderProfileFragment,
    RequestMeasure,
    SpeechRequest,
)
from voicerender.engines.catalog import SynthesisTarget, TargetVoice
from voicerender.engines.kittensynth import KittenSynthEngineAdapter
from voicerender.engines.kokoro import PyKokoroEngineAdapter
from voicerender.engines.phononsynth import PhononSynthEngineAdapter
from voicerender.engines.pipersynth import PiperSynthEngineAdapter
from voicerender.engines.registry import _ADAPTERS, get_adapter
from voicerender.engines.selection import EngineRequest
from voicerender.errors import EngineUnavailableError, SpeechRequestTooLongError
from voicerender.events import RenderEvent, RenderEventKind
from voicerender.lexicons import G2LexInspection
from voicerender.preflight import (
    preflight_exit_code,
    preflight_render_plan,
    preflight_summary,
)
from voicerender.renderplan_render import render_renderplan

_ENGINE_ID = "preflight-test-engine"
_TARGET_ID = "preflight-target-v1"
_BINDING: dict[str, Any] = {
    "renderer": _ENGINE_ID,
    "target_id": _TARGET_ID,
    "voice": "voice-a",
    "options": {"speed": 1.0},
    "renderer_metadata": {"frontend": "fake-v1"},
}


class _Session:
    def __init__(self, adapter: _Adapter) -> None:
        self.adapter = adapter

    def measure(self, request: SpeechRequest) -> RequestMeasure:
        self.adapter.measured_texts.append(request.text)
        value = self.adapter.measurements.get(request.text)
        if isinstance(value, Exception):
            raise value
        if value is not None:
            return value
        return RequestMeasure(
            fits=True,
            amount=len(request.text),
            maximum=100,
            unit="model_tokens",
            source="fake.frontend_measure",
        )

    def synthesize(self, request: SpeechRequest) -> RenderedSpeech:
        self.adapter.synthesized_texts.append(request.text)
        raise AssertionError("preflight must never synthesize")


class _Adapter:
    id = _ENGINE_ID
    package_name = _ENGINE_ID

    def __init__(self, *, supports_request_measurement: bool = True) -> None:
        self.supports_request_measurement = supports_request_measurement
        self.open_count = 0
        self.close_count = 0
        self.measured_texts: list[str] = []
        self.synthesized_texts: list[str] = []
        self.measurements: dict[str, RequestMeasure | Exception] = {}
        self.open_error: Exception | None = None
        self.session = _Session(self)

    def probe_api(self) -> EngineApiProbe:
        return EngineApiProbe(
            engine=self.id,
            package=self.package_name,
            compatible=True,
            status="ready",
            expected_api_version=1,
            api_version=1,
            contract_source="explicit",
        )

    def version(self) -> str:
        return "1.0"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            id=self.id,
            supports_request_measurement=self.supports_request_measurement,
        )

    def resolve(
        self, request: EngineRequest
    ) -> tuple[EngineSelection, tuple[EngineDiagnostic, ...]]:
        return (
            EngineSelection(
                engine=self.id,
                target_id=request.target_id or _TARGET_ID,
                language=request.language or "en-US",
                voice=request.voice,
                speaker=request.speaker,
                options=request.options,
            ),
            (),
        )

    def validate_selection(
        self, selection: EngineSelection
    ) -> tuple[EngineDiagnostic, ...]:
        if selection.target_id != _TARGET_ID:
            return (
                EngineDiagnostic(
                    code="test.target_unknown",
                    severity="error",
                    message="unknown test target",
                ),
            )
        return ()

    def target_metadata(self, selection: EngineSelection) -> dict[str, Any]:
        return {"source_revision": "fake-r1"}

    def canonical_synthesis_identity(
        self, selection: EngineSelection
    ) -> dict[str, Any]:
        return {
            "target_id": selection.target_id,
            "voice": selection.voice,
            "options": dict(selection.options),
            "revision": "fake-r1",
        }

    def renderprofile_fragment(
        self, selection: EngineSelection
    ) -> RenderProfileFragment:
        return RenderProfileFragment(
            binding={
                "renderer": self.id,
                "target_id": selection.target_id,
                "voice": selection.voice,
                "options": dict(selection.options),
            },
            token_fields=(),
            frontend="fake-v1",
            pronunciation="fake-v1",
            renderer_capacity=CapacityConstraint(
                "model_tokens", maximum=100, guarantee="hard"
            ),
        )

    @contextmanager
    def open(self, selection: EngineSelection) -> Iterator[EngineSession]:
        self.open_count += 1
        if self.open_error is not None:
            raise self.open_error
        try:
            yield self.session
        finally:
            self.close_count += 1


def _install(
    monkeypatch: pytest.MonkeyPatch, *, supports_request_measurement: bool = True
) -> _Adapter:
    adapter = _Adapter(supports_request_measurement=supports_request_measurement)
    monkeypatch.setitem(_ADAPTERS, adapter.id, adapter)
    return adapter


def _install_fake_pipersynth(
    monkeypatch: pytest.MonkeyPatch,
    *,
    amount: int,
    maximum: int | None,
    fits: bool | None,
    allow_synthesis: bool = False,
) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    metadata = SimpleNamespace(
        id="piper-test-model",
        name="Piper test model",
        language_code="en-US",
        language_family="en",
        quality="medium",
        sample_rate=22050,
        speaker_id_map={},
    )

    class FakeVoice:
        config = SimpleNamespace(
            espeak_voice="en-us", phoneme_type=SimpleNamespace(value="espeak")
        )

        @classmethod
        def from_pretrained(cls, target_id: str, **kwargs: Any) -> FakeVoice:
            return cls()

        def measure(self, native: Any) -> Any:
            events.append(("measure", native))
            return SimpleNamespace(
                fits=fits,
                phoneme_count=amount,
                max_phonemes=maximum,
                model_id="piper-test-model",
                metadata={"frontend": "fake-piper-g2p"},
            )

        def synthesize(self, *args: Any, **kwargs: Any) -> Any:
            if not allow_synthesis:
                raise AssertionError("preflight must never call PiperVoice.synthesize")
            native = args[0]
            events.append(("synthesize", native))
            return SimpleNamespace(
                id=native.id,
                audio=[0.0, 0.2, -0.2, 0.1],
                sample_rate=22050,
                metadata={},
                warnings=(),
            )

        def close(self) -> None:
            events.append(("close", None))

    class FakeVoiceAssetManager:
        def __init__(self, *, offline: bool = False) -> None:
            pass

        def list_voices(self, language: str | None = None, refresh: bool = False):
            return ()

        def get_voice_metadata(self, target_id: str, refresh: bool = False):
            return metadata

    module = ModuleType("pipersynth")
    module.__version__ = "0.2.5"
    module.__file__ = "/fake/pipersynth/__init__.py"
    module.REQUEST_API_VERSION = 1
    module.request_api_contract = lambda: {
        "version": 1,
        "supports_request_measurement": True,
    }
    module.PiperVoice = FakeVoice
    module.VoiceAssetManager = FakeVoiceAssetManager
    module.SynthesisRequest = lambda **kwargs: SimpleNamespace(**kwargs)
    module.SynthesisResult = object
    module.SynthesisConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    module.LinguisticToken = lambda **kwargs: SimpleNamespace(**kwargs)
    module.PronunciationOverride = lambda **kwargs: SimpleNamespace(**kwargs)
    module.VoiceLevelConfig = lambda mode: SimpleNamespace(mode=mode)
    module.SynthesisInputTooLongError = type(
        "SynthesisInputTooLongError", (Exception,), {}
    )
    monkeypatch.setitem(sys.modules, "pipersynth", module)
    monkeypatch.setitem(_ADAPTERS, "piper", PiperSynthEngineAdapter())
    return events


def _install_fake_kittensynth(
    monkeypatch: pytest.MonkeyPatch,
    *,
    amount: int,
    maximum: int | None,
    fits: bool | None,
    open_error: Exception | None = None,
    measure_error: Exception | None = None,
) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    model = SimpleNamespace(
        id="kitten-test-model",
        language="en-US",
        quality="medium",
        voice_ids=("Jasper",),
        display_name="Kitten test model",
        version="0.1",
        metadata={},
        runtime_available=True,
        sample_rate=24000,
        voices=(
            SimpleNamespace(
                id="Jasper",
                gender="unknown",
                language="en-US",
                locale="en-US",
                language_label="English",
            ),
        ),
        default_voice="Jasper",
        aliases=(),
    )

    class FakeVoice:
        @classmethod
        def from_pretrained(cls, target_id: str, **kwargs: Any) -> FakeVoice:
            assert target_id == "kitten-test-model"
            if open_error is not None:
                events.append(("open", target_id))
                raise open_error
            return cls()

        def measure_prepared(self, text: str, **kwargs: Any) -> Any:
            events.append(
                (
                    "measure",
                    SimpleNamespace(
                        text=text,
                        tokens=kwargs.get("tokens", ()),
                        pronunciation_overrides=kwargs.get(
                            "pronunciation_overrides", ()
                        ),
                    ),
                )
            )
            if measure_error is not None:
                raise measure_error
            return SimpleNamespace(
                token_count=amount,
                max_tokens=maximum,
                fits=fits,
                model_id="kitten-test-model",
                metadata={"frontend": "fake-kitteng2p"},
            )

        def synthesize_prepared(self, *args: Any, **kwargs: Any) -> Any:
            events.append(("synthesize", args))
            raise AssertionError("preflight must never synthesize")

        def close(self) -> None:
            events.append(("close", None))

    FakeVoice.from_local = classmethod(lambda cls, *args, **kwargs: cls())
    module = ModuleType("kittensynth")
    module.__version__ = "0.1.4"
    module.__file__ = "/fake/kittensynth/__init__.py"
    module.REQUEST_API_VERSION = 3
    module.request_api_contract = lambda: {
        "version": 3,
        "supports_request_measurement": True,
        "measurement_entrypoint": "KittenVoice.measure_prepared",
        "measurement_metric": "model_tokens",
        "supports_linguistic_tokens": True,
        "supports_pronunciation_overrides": True,
        "supports_say_as_characters": True,
        "supports_lexicons": True,
    }
    module.KittenVoice = FakeVoice
    if open_error is not None:
        setattr(module, type(open_error).__name__, type(open_error))
    module.SynthesisMeasure = object
    module.SynthesisConfig = object
    module.SynthesisResult = object
    module.KittenG2PConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    module.G2LexFileRef = object
    module.PronunciationTrace = object
    module.LinguisticToken = lambda **kwargs: SimpleNamespace(**kwargs)
    module.PronunciationOverride = lambda **kwargs: SimpleNamespace(**kwargs)
    module.SayAsSpan = object
    module.discover_lexicons = lambda **kwargs: ()
    module.inspect_g2lex_file = lambda path: {}
    module.discover_models = lambda **kwargs: (model,)
    module.runtime_identity = lambda: {"engine_version": "0.1.4"}
    monkeypatch.setitem(sys.modules, "kittensynth", module)
    monkeypatch.setitem(_ADAPTERS, "kitten", KittenSynthEngineAdapter())
    return events


def _plan(
    *texts: tuple[str, bool, str],
    binding: dict[str, Any] | None = None,
    source_count: int = 1,
    language: str = "en-US",
) -> RenderPlan:
    flow: list[SpeechItem] = []
    for number, (text, required, level) in enumerate(texts, start=1):
        source = tuple(
            SourceSpan(
                locator=f"f{number:06d}.s{index:03d}",
                start=0,
                end=len(text),
            )
            for index in range(source_count)
        )
        item_binding = dict(binding or _BINDING)
        token_bundle = None
        if item_binding.get("renderer") == "kitten" and text:
            token_bundle = TokenBundle(
                span=((0, len(text)),),
                pos=("NOUN",),
                tag=("NN",),
                lemma=((0, text),),
                morph=((0, "Number=Sing"),),
            )
        flow.append(
            SpeechItem(
                number=number,
                text=text,
                language=language,
                role="narrator",
                binding=item_binding,
                source=source,
                planning_level=level,
                preflight_required=required,
                tokens=token_bundle,
            )
        )
    return RenderPlan(
        source_plan_id="sha256:" + "1" * 64,
        render_profile_id="sha256:" + "2" * 64,
        flow=tuple(flow),
    ).with_identity()


def _install_fake_phononsynth(
    monkeypatch: pytest.MonkeyPatch,
    *,
    amount: int = 23,
    maximum: int | None = None,
    fits: bool = True,
) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    model = SimpleNamespace(
        id="phonon-test-model",
        display_name="Phonon test model",
        languages=("en-US",),
        quality_choices=(),
        sample_rate=24000,
        voices=(
            SimpleNamespace(
                id="voice-a",
                gender="unknown",
                language="en-US",
                locale="en-US",
                languages=("en-US",),
                display_name="Voice A",
            ),
        ),
        default_voice="voice-a",
    )

    class FakeVoice:
        @classmethod
        def from_pretrained(cls, target_id: str, **_kwargs: Any) -> FakeVoice:
            events.append(("open", target_id))
            return cls()

        def measure_prepared(self, text: str) -> Any:
            events.append(("measure", text))
            return SimpleNamespace(
                token_count=amount,
                max_tokens=maximum,
                fits=fits,
                model_id="phonon-test-model",
            )

        def synthesize_prepared(self, *_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("preflight must never synthesize")

        def close(self) -> None:
            events.append(("close", None))

    class SynthesisConfig:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def validated(self) -> SynthesisConfig:
            return self

    module = ModuleType("phononsynth")
    module.__version__ = "0.1.2"
    module.REQUEST_API_VERSION = 2
    module.request_api_contract = lambda: {
        "version": 2,
        "engine": "phonon",
        "entrypoint": "PhononVoice.synthesize_prepared",
        "measure_entrypoint": "PhononVoice.measure_prepared",
        "input": "prepared_text",
        "measurement_unit": "model_tokens",
        "measurement_fit_is_authoritative": True,
        "features": {
            "named_voices": True,
            "voice_cloning": False,
            "word_timings": False,
            "automatic_chunking": False,
        },
    }
    module.PhononVoice = FakeVoice
    module.SynthesisConfig = SynthesisConfig
    module.SynthesisResult = object
    module.SynthesisMeasure = object
    module.DiscoveredModel = object
    module.DescribedVoice = object
    module.discover_models = lambda **_kwargs: (model,)
    module.runtime_identity = lambda: {"runtime": "phonon-test-runtime"}
    monkeypatch.setitem(sys.modules, "phononsynth", module)
    monkeypatch.setitem(_ADAPTERS, "phonon", PhononSynthEngineAdapter())
    return events


def test_phonon_preflight_accepts_authoritative_fit_without_maximum(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_phononsynth(monkeypatch)
    binding = {
        "renderer": "phonon",
        "target_id": "phonon-test-model",
        "voice": "voice-a",
    }
    plan = _plan(("Phonon prepared text", True, "sentence"), binding=binding)

    report = preflight_render_plan(plan, tmp_path / "phonon-authoritative-fit.toml")

    check = report.checks[0]
    assert report.status == "ok"
    assert check.status == "ok"
    assert check.metric == "model_tokens"
    assert check.measured == 23
    assert check.maximum is None
    assert check.source == "phononsynth.measure_prepared"
    assert [event[0] for event in events] == ["open", "measure", "close"]
    assert events[1][1] == "Phonon prepared text"


def test_phonon_preflight_defers_emphasis_with_authoritative_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_phononsynth(monkeypatch)
    binding = {
        "renderer": "phonon",
        "target_id": "phonon-test-model",
        "voice": "voice-a",
    }
    plan = _plan(("Phonon emphasis", True, "sentence"), binding=binding)
    item = replace(
        plan.speech[0],
        segment_id=None,
        controls=(SpeechControl(start=0, end=5, name="emphasis", params={}),),
    )
    plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    report = preflight_render_plan(
        plan,
        tmp_path / "phonon-emphasis-deferred.toml",
        emphasis_policy="defer-to-compose",
    )

    check = report.checks[0]
    assert report.status == "ok"
    assert check.status == "ok"
    assert "audiocompose.emphasis.gain.v1" in check.detail
    assert "pending composition" in check.detail
    assert check.source == "phononsynth.measure_prepared"
    assert [event[0] for event in events] == ["open", "measure", "close"]


@pytest.mark.parametrize(
    ("amount", "maximum", "fits", "expected_status"),
    ((180, 256, True, "ok"), (109, None, True, "ok"), (300, 256, False, "replan")),
)
def test_piper_preflight_uses_frontend_measurement_without_synthesis(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    amount: int,
    maximum: int | None,
    fits: bool | None,
    expected_status: str,
) -> None:
    events = _install_fake_pipersynth(
        monkeypatch, amount=amount, maximum=maximum, fits=fits
    )
    binding = {"renderer": "piper", "target_id": "piper-test-model"}
    plan = _plan(("Piper preflight", True, "sentence"), binding=binding)

    report = preflight_render_plan(plan, tmp_path / f"piper-{expected_status}.toml")

    check = report.checks[0]
    assert report.status == expected_status
    assert check.metric == "phoneme_ids"
    assert check.measured == amount
    assert check.maximum == maximum
    assert check.source == "pipersynth.measure"
    assert [event[0] for event in events] == ["measure", "close"]
    assert events[0][1].id == check.segment_id
    assert events[0][1].text == "Piper preflight"
    if expected_status == "replan":
        assert report.replan[0].metric == "phoneme_ids"
        assert report.replan[0].measured == amount
        assert report.replan[0].maximum == maximum


def test_piper_preflight_rejects_unknown_capacity_without_synthesis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_pipersynth(monkeypatch, amount=109, maximum=None, fits=None)
    binding = {"renderer": "piper", "target_id": "piper-test-model"}
    plan = _plan(("Piper unknown capacity", True, "sentence"), binding=binding)

    report = preflight_render_plan(plan, tmp_path / "piper-unknown-capacity.toml")

    check = report.checks[0]
    assert report.status == "reject"
    assert check.status == "error"
    assert check.metric == "phoneme_ids"
    assert check.measured == 109
    assert check.maximum is None
    assert check.source == "pipersynth.measure"
    assert check.detail == (
        "Engine measured the exact request size but did not provide an "
        "authoritative maximum/fit result"
    )
    assert report.replan == ()
    assert [event[0] for event in events] == ["measure", "close"]


def test_piper_preflight_keeps_emphasis_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_pipersynth(monkeypatch, amount=20, maximum=None, fits=None)
    binding = {"renderer": "piper", "target_id": "piper-test-model"}
    plan = _plan(("emphasis", True, "sentence"), binding=binding)
    item = replace(
        plan.speech[0],
        segment_id=None,
        controls=(SpeechControl(start=0, end=4, name="emphasis", params={}),),
    )
    plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    report = preflight_render_plan(plan, tmp_path / "piper-emphasis.toml")

    assert report.status == "reject"
    assert report.checks[0].status == "error"
    assert report.checks[0].source == "synthesis.unsupported_feature"
    assert "explicitly declared downstream handler" in report.checks[0].detail
    assert events == []


def test_piper_preflight_defers_emphasis_with_declared_compose_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_pipersynth(monkeypatch, amount=20, maximum=256, fits=True)
    binding = {"renderer": "piper", "target_id": "piper-test-model"}
    plan = _plan(("Piper emphasis", True, "sentence"), binding=binding)
    item = replace(
        plan.speech[0],
        segment_id=None,
        controls=(SpeechControl(start=0, end=5, name="emphasis", params={}),),
    )
    plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    report = preflight_render_plan(
        plan,
        tmp_path / "piper-emphasis-deferred.toml",
        emphasis_policy="defer-to-compose",
    )

    check = report.checks[0]
    assert report.status == "ok"
    assert check.status == "ok"
    assert "audiocompose.emphasis.gain.v1" in check.detail
    assert "pending composition" in check.detail
    assert [event[0] for event in events] == ["measure", "close"]
    assert events[0][1].text == item.text
    assert events[0][1].id == item.computed_id()
    assert item.controls[0].name == "emphasis"
    assert report.render_plan_id == plan.plan_id


def test_kitten_preflight_accepts_real_g2p_with_punctuation_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kittensynth = pytest.importorskip("kittensynth")
    import numpy as np

    from voicerender.engines.catalog import SynthesisTarget

    class TextBackend:
        def phonemize(self, text: str, *, language: str) -> str:
            assert language == "en-us"
            return "həloʊ"

        def close(self) -> None:
            pass

    class NoInferenceRuntime:
        def __init__(self) -> None:
            self.infer_calls = 0

        def infer(self, *args: Any, **kwargs: Any) -> Any:
            self.infer_calls += 1
            raise AssertionError(
                "preflight measurement must not run acoustic inference"
            )

        def close(self) -> None:
            pass

    voices_path = tmp_path / "kitten-voices.npz"
    np.savez(
        voices_path,
        **{"expr-voice-2-m": np.arange(40, dtype=np.float32).reshape(10, 4)},
    )
    runtime = NoInferenceRuntime()
    g2p = kittensynth.KittenG2P(backend=TextBackend())
    voice = kittensynth.KittenVoice(
        runtime=runtime,
        voices_path=voices_path,
        metadata={"voice_aliases": {"Jasper": "expr-voice-2-m"}},
        model_ref=None,
        g2p=g2p,
        model_id="nano-0.8-int8",
    )
    monkeypatch.setattr(
        kittensynth.KittenVoice,
        "from_pretrained",
        classmethod(lambda cls, target_id, **kwargs: voice),
    )

    target = SynthesisTarget(
        engine="kitten",
        id="nano-0.8-int8",
        display_name="Kitten integration test model",
        languages=("en-US",),
        sample_rate=24000,
        voices=("Jasper",),
        default_voice="Jasper",
    )
    adapter = KittenSynthEngineAdapter()
    monkeypatch.setattr(adapter, "discover", lambda request: (target,))
    monkeypatch.setitem(_ADAPTERS, "kitten", adapter)

    text = "Hello, bow!"
    binding = {"renderer": "kitten", "target_id": target.id, "voice": "Jasper"}
    plan = _plan((text, True, "sentence"), binding=binding)
    item = replace(
        plan.flow[0],
        segment_id=None,
        tokens=TokenBundle(
            span=((0, 5), (5, 6), (7, 10), (10, 11)),
            pos=("INTJ", "PUNCT", "NOUN", "PUNCT"),
            tag=("UH", "PUNCT", "NN", "PUNCT"),
            lemma=((0, "hello"), (2, "bow")),
            morph=((2, "Number=Sing"),),
        ),
    )
    plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    try:
        report = preflight_render_plan(
            plan, tmp_path / "kitten-real-g2p-preflight.toml"
        )
    finally:
        g2p.close()

    check = report.checks[0]
    assert report.status == "ok"
    assert check.status == "ok"
    assert check.source == "kittensynth.measure_prepared"
    assert check.metric == "model_tokens"
    assert check.measured is not None and check.measured > 0
    assert runtime.infer_calls == 0
    assert "must align to one source word" not in (check.detail or "")


def test_kitten_preflight_uses_exact_frontend_measurement_without_synthesis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_kittensynth(monkeypatch, amount=180, maximum=256, fits=True)
    binding = {
        "renderer": "kitten",
        "target_id": "kitten-test-model",
        "voice": "Jasper",
    }
    plan = _plan(("Kitten preflight", True, "sentence"), binding=binding)

    sparse_item = replace(
        plan.flow[0],
        tokens=TokenBundle(
            span=((0, 6), (7, 16)),
            lemma=((0, "kitten"), (1, "preflight")),
            morph=(),
        ),
        segment_id=None,
    )
    plan = replace(plan, flow=(sparse_item,), plan_id=None).with_identity()
    report = preflight_render_plan(plan, tmp_path / "kitten-preflight.toml")

    check = report.checks[0]
    assert report.status == "ok"
    assert check.status == "ok"
    assert check.metric == "model_tokens"
    assert check.measured == 180
    assert check.maximum == 256
    assert check.source == "kittensynth.measure_prepared"
    assert [event[0] for event in events] == ["measure", "close"]
    assert events[0][1].text == "Kitten preflight"
    assert [
        (token.text, token.lemma, token.morph) for token in events[0][1].tokens
    ] == [("Kitten", "kitten", None), ("preflight", "preflight", None)]


def test_kitten_measurement_failure_reports_native_provenance_in_preflight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    native_error = ValueError("linguistic token span [7, 8) cannot be projected")
    events = _install_fake_kittensynth(
        monkeypatch,
        amount=180,
        maximum=256,
        fits=True,
        measure_error=native_error,
    )
    binding = {
        "renderer": "kitten",
        "target_id": "kitten-test-model",
        "voice": "Jasper",
    }
    plan = _plan(("Kitten alignment failure", True, "sentence"), binding=binding)

    report = preflight_render_plan(plan, tmp_path / "kitten-measurement-error.toml")

    check = report.checks[0]
    assert report.status == "reject"
    assert check.status == "error"
    assert check.source == "kittensynth.measure_prepared"
    assert "target=kitten-test-model" in (check.detail or "")
    assert f"request/segment={check.segment_id}" in (check.detail or "")
    assert "native_exception=ValueError" in (check.detail or "")
    assert "kitten.engine_error during measure" in (check.detail or "")
    assert "linguistic token span [7, 8) cannot be projected" in (check.detail or "")
    assert [event[0] for event in events] == ["measure", "close"]


def test_kitten_managed_dependency_error_rejects_preflight_before_measurement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    native_error_type = type("ManagedModelDependencyError", (Exception,), {})
    native_error = native_error_type("managed download transport unavailable")
    events = _install_fake_kittensynth(
        monkeypatch,
        amount=180,
        maximum=256,
        fits=True,
        open_error=native_error,
    )
    binding = {
        "renderer": "kitten",
        "target_id": "kitten-test-model",
        "voice": "Jasper",
    }
    plan = _plan(
        ("Kitten preflight dependency failure", True, "sentence"), binding=binding
    )

    report = preflight_render_plan(plan, tmp_path / "kitten-dependency-error.toml")

    check = report.checks[0]
    assert report.status == "reject"
    assert check.status == "error"
    assert check.source == "kitten.runtime_dependency_error"
    assert report.replan == ()
    assert [event[0] for event in events] == ["open"]


def test_kitten_model_download_failure_is_memoized_and_rejects_every_occurrence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transport_error_type = type("AssetTransportError", (RuntimeError,), {})
    transport_error = transport_error_type(
        "The Hub Xet/hf_xet transport failed; pinned HTTPS fallback failed: "
        "timeout https://example.test/model?X-Amz-Signature=secret-query"
    )
    transport_error.stage = "xet_fallback"
    transport_error.native_error_type = "TimeoutError"
    transport_error.fallback_attempted = True
    transport_error.fallback_failed = True
    transport_error.fallback_outcome = "failed"
    download_error_type = type("ModelDownloadError", (RuntimeError,), {})
    download_error = download_error_type(
        f"Managed Kitten model download failed: {transport_error}"
    )
    download_error.__cause__ = transport_error
    binding = {
        "renderer": "kitten",
        "target_id": "kitten-test-model",
        "voice": "Jasper",
    }
    events = _install_fake_kittensynth(
        monkeypatch,
        amount=180,
        maximum=256,
        fits=True,
        open_error=download_error,
    )
    plan = _plan(
        ("First shared Kitten occurrence", True, "sentence"),
        ("Second shared Kitten occurrence", True, "sentence"),
        binding=binding,
    )
    output = tmp_path / "kitten-model-download-error.toml"

    report = preflight_render_plan(plan, output)

    assert report.status == "reject"
    assert [check.status for check in report.checks] == ["error", "error"]
    assert [check.source for check in report.checks] == [
        "kitten.model_download_error",
        "kitten.model_download_error",
    ]
    assert [check.metric for check in report.checks] == ["unknown", "unknown"]
    assert [check.measured for check in report.checks] == [None, None]
    assert [check.maximum for check in report.checks] == [None, None]
    assert report.replan == ()
    assert report.checks[0].detail == report.checks[1].detail
    assert "Xet/hf_xet transport failed" in report.checks[0].detail
    assert "pinned HTTPS fallback failed" in report.checks[0].detail
    assert "secret-query" not in report.checks[0].detail
    assert events == [("open", "kitten-test-model")]

    persisted = load_preflight(output)
    assert persisted.status == "reject"
    assert [check.source for check in persisted.checks] == [
        "kitten.model_download_error",
        "kitten.model_download_error",
    ]


def test_kitten_preflight_defers_emphasis_to_composition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_kittensynth(monkeypatch, amount=180, maximum=256, fits=True)
    binding = {
        "renderer": "kitten",
        "target_id": "kitten-test-model",
        "voice": "Jasper",
    }
    plan = _plan(("Kitten emphasis", True, "sentence"), binding=binding)
    item = replace(
        plan.speech[0],
        segment_id=None,
        controls=(SpeechControl(start=0, end=5, name="emphasis", params={}),),
    )
    plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    report = preflight_render_plan(
        plan,
        tmp_path / "kitten-emphasis-deferred.toml",
        emphasis_policy="defer-to-compose",
    )

    check = report.checks[0]
    assert report.status == "ok"
    assert check.status == "ok"
    assert check.metric == "model_tokens"
    assert check.measured == 180
    assert "audiocompose.emphasis.gain.v1" in check.detail
    assert "pending composition" in check.detail
    assert [event[0] for event in events] == ["measure", "close"]
    assert events[0][1].text == item.text


def test_piper_render_defers_emphasis_to_composition_without_native_option(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = _install_fake_pipersynth(
        monkeypatch,
        amount=20,
        maximum=256,
        fits=True,
        allow_synthesis=True,
    )
    binding = {"renderer": "piper", "target_id": "piper-test-model"}
    plain_plan = _plan(("Piper raw speech", True, "sentence"), binding=binding)
    plain_preflight = preflight_render_plan(plain_plan, tmp_path / "plain.toml")
    plain_result = render_renderplan(
        plain_plan,
        preflight=plain_preflight,
        output_dir=tmp_path / "plain",
        cache_dir=tmp_path / "cache",
    )

    item = replace(
        plain_plan.speech[0],
        segment_id=None,
        controls=(SpeechControl(start=0, end=5, name="emphasis", params={}),),
    )
    plan = replace(plain_plan, flow=(item,), plan_id=None).with_identity()
    original_segment_id = item.computed_id()
    preflight = preflight_render_plan(
        plan,
        tmp_path / "emphasis.toml",
        emphasis_policy="defer-to-compose",
    )
    events.clear()

    result = render_renderplan(
        plan,
        preflight=preflight,
        output_dir=tmp_path / "emphasis",
        cache_dir=tmp_path / "cache",
        emphasis_policy="defer-to-compose",
    )

    assert not result.failed
    assert result.rendered_count == 1
    assert [name for name, _ in events] == [
        "measure",
        "synthesize",
        "close",
    ]
    native_request = next(value for name, value in events if name == "synthesize")
    assert native_request.text == item.text
    assert native_request.id == original_segment_id
    assert not hasattr(native_request, "renderplan_controls")
    manifest = load_manifest(result.manifest_path)
    manifest.validate_against(plan)
    assert manifest.render_plan_id == plan.plan_id
    assert manifest.speech[0].segment_id == original_segment_id
    assert manifest.speech[0].sha256 == plain_result.manifest.speech[0].sha256
    assert (tmp_path / "emphasis" / item.wav).is_file()


@pytest.mark.parametrize("voice", ("AV_cori", None), ids=("explicit", "default"))
def test_kokoro_preflight_rejects_cross_language_voice_before_runtime_open(
    monkeypatch: pytest.MonkeyPatch,
    voice: str | None,
) -> None:
    voices = (
        TargetVoice(
            id="AV_ariala",
            language="en",
            language_label="English",
            languages=("en", "en-us"),
        ),
        TargetVoice(
            id="AV_cori",
            language="en",
            language_label="English",
            languages=("en", "en-us"),
        ),
        TargetVoice(
            id="AV_thorsten",
            language="de",
            language_label="German",
            languages=("de", "de-de"),
        ),
    )
    target = SynthesisTarget(
        engine="kokoro",
        id="akinvox-multispeaker-v1",
        display_name="AKinVox English/German Multispeaker",
        languages=("en", "en-us", "de", "de-de"),
        voices=tuple(voice.id for voice in voices),
        voice_details=voices,
        default_voice="AV_ariala",
        qualities=("fp32",),
        metadata={"source": "test", "frontend": "akinvox-multispeaker-v1"},
    )
    monkeypatch.setattr(
        "voicerender.engines.kokoro._discover_targets",
        lambda **_kwargs: (target,),
    )
    adapter = get_adapter("kokoro")
    monkeypatch.setattr(
        adapter,
        "probe_api",
        lambda: EngineApiProbe(
            engine="kokoro",
            package="pykokoro",
            compatible=True,
            status="ready",
            expected_api_version=2,
            api_version=2,
            contract_source="explicit",
        ),
    )
    monkeypatch.setattr(adapter, "version", lambda: "0.10.11")
    monkeypatch.setattr(adapter, "_pronunciation_diagnostics", lambda _selection: [])
    monkeypatch.setattr(
        adapter,
        "open",
        lambda *_args, **_kwargs: pytest.fail(
            "incompatible bindings must fail before runtime open"
        ),
    )
    binding = {
        "renderer": "kokoro",
        "target_id": target.id,
        "options": {"quality": "fp32"},
    }
    if voice is not None:
        binding["voice"] = voice
    plan = _plan(
        ("German request with an English voice", True, "sentence"),
        binding=binding,
        language="de-DE",
    )

    report = preflight_render_plan(plan)

    assert report.status == "reject"
    assert report.checks[0].status == "error"
    assert "pykokoro.voice_language_incompatible" in (report.checks[0].detail or "")
    assert "AV_thorsten" in (report.checks[0].detail or "")
    if voice is None:
        assert "default voice is English" in (report.checks[0].detail or "")


def test_validation_only_preflight_skips_session_and_reports_unknown_capacity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch, supports_request_measurement=False)
    plan = _plan(
        ("validation only", True, "sentence"),
        ("not required", False, "sentence"),
    )
    item = replace(
        plan.speech[0],
        segment_id=None,
        controls=(SpeechControl(start=0, end=3, name="emphasis", params={}),),
    )
    plan = replace(plan, flow=(item, *plan.speech[1:]), plan_id=None).with_identity()
    output = tmp_path / "validation-only.preflight.toml"

    report = preflight_render_plan(plan, output, emphasis_policy="defer-to-compose")

    assert report.status == "ok"
    assert len(report.checks) == 1
    check = report.checks[0]
    assert check.status == "ok"
    assert check.metric == "unknown"
    assert check.measured is None
    assert check.maximum is None
    assert check.source == "voicerender.preflight.measurement_not_supported"
    assert "provider fit was not verified" in check.detail
    assert "audiocompose.emphasis.gain.v1" in check.detail
    assert "pending composition" in check.detail
    assert adapter.open_count == 0
    assert adapter.measured_texts == []
    assert output.is_file()
    persisted = load_preflight(output)
    persisted.validate_against(plan)
    assert persisted.checks == report.checks


@pytest.mark.parametrize("invalid", ("binding", "control"))
def test_validation_only_preflight_still_rejects_invalid_semantics(
    monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    adapter = _install(monkeypatch, supports_request_measurement=False)
    if invalid == "binding":
        binding = {**_BINDING, "target_id": "missing-target"}
    else:
        binding = None
    plan = _plan(("invalid semantics", True, "sentence"), binding=binding)
    if invalid == "control":
        item = replace(
            plan.speech[0],
            segment_id=None,
            controls=(
                SpeechControl(
                    start=0,
                    end=4,
                    name="say_as",
                    params={"interpret_as": "characters"},
                ),
            ),
        )
        plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    report = preflight_render_plan(plan)

    assert report.status == "reject"
    assert report.checks[0].status == "error"
    assert adapter.open_count == 0
    assert adapter.measured_texts == []


def test_preflight_persists_all_fit_report_reuses_session_and_never_synthesizes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(
        (" first ", True, "sentence"),
        ("second", True, "clause"),
        ("skip", False, "sentence"),
    )
    output = tmp_path / "reports" / "chapter.preflight.toml"

    report = preflight_render_plan(plan, output)

    assert report.status == "ok"
    assert preflight_exit_code(report) == 0
    assert [check.status for check in report.checks] == ["ok", "ok"]
    assert adapter.measured_texts == [" first ", "second"]
    assert adapter.open_count == 1
    assert adapter.close_count == 1
    assert adapter.synthesized_texts == []
    assert output.is_file()
    loaded = load_preflight(output)
    loaded.validate_against(plan)
    assert loaded.report_id == report.report_id
    summary = preflight_summary(report, output)
    assert summary["exit_code"] == 0
    assert summary["checks"] == {"ok": 2, "too_long": 0, "error": 0}


def test_too_long_preflight_preserves_source_and_planning_level(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(("too long", True, "clause"), source_count=2)
    adapter.measurements["too long"] = RequestMeasure(
        fits=False,
        amount=101,
        maximum=100,
        unit="model_tokens",
        source="fake.frontend_measure",
    )
    output = tmp_path / "replan.toml"

    report = preflight_render_plan(plan, output)

    assert report.status == "replan"
    assert preflight_exit_code(report) == 2
    assert len(report.replan) == 1
    item = plan.speech[0]
    replan = report.replan[0]
    assert replan.source == item.source
    assert replan.current_level == item.planning_level == "clause"
    assert replan.metric == "model_tokens"
    assert replan.measured == 101
    assert replan.maximum == 100
    assert output.is_file()
    assert adapter.synthesized_texts == []


def test_preflight_failure_message_groups_distinct_causes_and_preserves_details() -> (
    None
):
    from voicerender.cli import _preflight_payload
    from voicerender.preflight import preflight_failure_message

    detail = "Chatterbox target 'turbo' requires quality 'q4f16'."
    report = SimpleNamespace(
        status="reject",
        render_plan_id="sha256:" + "1" * 64,
        render_profile_id="sha256:" + "2" * 64,
        replan=(),
        checks=(
            SimpleNamespace(
                status="error",
                source="chatterbox.model_not_installed",
                detail=detail,
                segment_number=1,
                segment_id="segment-1",
            ),
            SimpleNamespace(
                status="error",
                source="chatterbox.model_not_installed",
                detail=detail,
                segment_number=2,
                segment_id="segment-2",
            ),
            SimpleNamespace(
                status="error",
                source="other.failure",
                detail="A later distinct failure.",
                segment_number=3,
                segment_id="segment-3",
            ),
        ),
    )

    summary = preflight_failure_message(report)  # type: ignore[arg-type]
    assert "RenderPlan preflight rejected this plan (3 error checks)." in summary
    assert "Primary causes:" in summary
    assert "affected speech items: 2" in summary
    assert "A later distinct failure." in summary
    payload = _preflight_payload(report)
    assert payload["error"] == summary
    assert payload["failure_groups"][0]["affected_count"] == 2
    assert len(payload["check_details"]) == 3


def test_preflight_failure_message_identifies_single_affected_speech_item() -> None:
    from voicerender.preflight import preflight_failure_message

    report = SimpleNamespace(
        status="reject",
        checks=(
            SimpleNamespace(
                status="error",
                source="pykokoro.measure_request",
                detail="say_as characters span has unsupported surface '(A R T)'",
                segment_number=10,
                segment_id="sha256:" + "a" * 64,
            ),
        ),
    )

    summary = preflight_failure_message(report)  # type: ignore[arg-type]

    assert "Primary cause:" in summary
    assert "Affected speech item: segment 10" in summary
    assert "  id: sha256:" + "a" * 64 in summary
    assert "Because someone (A R T) finally." not in summary


def test_preflight_failure_message_without_segment_metadata_keeps_compact_cause() -> (
    None
):
    from voicerender.preflight import preflight_failure_message

    report = SimpleNamespace(
        status="reject",
        checks=(
            SimpleNamespace(
                status="error",
                source="fake.measure_request",
                detail="request rejected",
                segment_number=None,
                segment_id=None,
            ),
        ),
    )

    summary = preflight_failure_message(report)  # type: ignore[arg-type]

    assert summary == (
        "RenderPlan preflight rejected this plan (1 error checks).\n"
        "Primary cause: request rejected"
    )


def test_preflight_failure_message_summarizes_165_identical_checks() -> None:
    from voicerender.cli import _preflight_payload
    from voicerender.preflight import preflight_failure_message

    detail = "Chatterbox target 'turbo' requested quality 'fp32', but only 'q4f16' is installed."
    checks = tuple(
        SimpleNamespace(
            status="error",
            source="chatterbox.model_not_installed",
            detail=detail,
            segment_number=index,
            segment_id=f"segment-{index}",
        )
        for index in range(1, 166)
    )
    report = SimpleNamespace(
        status="reject",
        render_plan_id="sha256:" + "1" * 64,
        render_profile_id="sha256:" + "2" * 64,
        replan=(),
        checks=checks,
    )

    summary = preflight_failure_message(report)  # type: ignore[arg-type]
    assert "Affected speech items: 165/165." in summary
    assert "First affected segment: 1 (segment-1)." in summary
    payload = _preflight_payload(report)
    assert len(payload["failure_groups"]) == 1
    assert payload["failure_groups"][0]["affected_count"] == 165
    assert len(payload["check_details"]) == 165


def test_fully_unknown_measurement_rejects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(("unknown capacity", True, "sentence"))
    adapter.measurements["unknown capacity"] = RequestMeasure(
        fits=None,
        amount=None,
        maximum=None,
        unit="unknown",
        source="fake.no_measurement",
    )

    report_path = tmp_path / "reject.toml"
    report = preflight_render_plan(plan, report_path)

    assert report.status == "reject"
    assert preflight_exit_code(report) == 1
    assert report.checks[0].status == "error"
    assert report.checks[0].source == "fake.no_measurement"
    assert (
        report.checks[0].detail == "Engine did not provide an exact request measurement"
    )
    assert report.replan == ()
    assert adapter.synthesized_texts == []


def test_exact_measurement_without_hard_maximum_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(("measured without maximum", True, "sentence"))
    adapter.measurements["measured without maximum"] = RequestMeasure(
        fits=None,
        amount=42,
        maximum=None,
        unit="model_tokens",
        source="fake.measure_prepared",
    )
    output = tmp_path / "exact-without-maximum.toml"

    report = preflight_render_plan(plan, output)

    assert report.status == "reject"
    assert report.checks[0].status == "error"
    assert report.checks[0].metric == "model_tokens"
    assert report.checks[0].measured == 42
    assert report.checks[0].maximum is None
    assert report.checks[0].source == "fake.measure_prepared"
    assert report.checks[0].detail == (
        "Engine measured the exact request size but did not provide an "
        "authoritative maximum/fit result"
    )
    persisted = load_preflight(output)
    assert persisted.checks[0].status == "error"
    assert persisted.checks[0].measured == 42
    assert persisted.checks[0].maximum is None
    assert report.replan == ()
    assert adapter.synthesized_texts == []


@pytest.mark.parametrize(
    ("fits", "amount", "maximum"),
    ((True, 101, 100), (False, 100, 100)),
)
def test_contradictory_known_measurements_reject(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fits: bool,
    amount: int,
    maximum: int,
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(("contradictory measurement", True, "sentence"))
    adapter.measurements["contradictory measurement"] = RequestMeasure(
        fits=fits,
        amount=amount,
        maximum=maximum,
        unit="phoneme_ids",
        source="fake.measure",
    )

    report = preflight_render_plan(plan, tmp_path / "contradictory.toml")

    assert report.status == "reject"
    assert report.checks[0].status == "error"
    assert (
        report.checks[0].detail
        == "Engine capacity measurement contradicts its fit result"
    )
    assert report.replan == ()
    assert adapter.synthesized_texts == []


def test_invalid_binding_is_a_reported_reject_for_each_occurrence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    binding = {**_BINDING, "target_id": "unknown"}
    plan = _plan(("one", True, "sentence"), ("two", True, "sentence"), binding=binding)

    report = preflight_render_plan(plan, tmp_path / "binding-reject.toml")

    assert report.status == "reject"
    assert preflight_exit_code(report) == 1
    assert [check.status for check in report.checks] == ["error", "error"]
    assert len({check.segment_number for check in report.checks}) == 2
    assert adapter.measured_texts == []
    persisted = load_preflight(tmp_path / "binding-reject.toml")
    assert len(persisted.checks) == len(plan.speech) == 2
    assert [check.status for check in persisted.checks] == ["error", "error"]
    assert adapter.open_count == 0


def test_engine_unavailable_measurement_error_is_reject(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(("throws capacity", True, "sentence"))
    adapter.measurements["throws capacity"] = EngineUnavailableError(
        "too long",
        amount=101,
        maximum=100,
        unit="model_tokens",
        source="fake.frontend_measure",
    )

    report = preflight_render_plan(plan, tmp_path / "typed-too-long.toml")

    assert report.status == "reject"
    assert report.checks[0].status == "error"
    assert report.replan == ()
    assert adapter.synthesized_texts == []


def test_typed_too_long_measurement_error_creates_replan_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(("throws capacity", True, "sentence"))
    adapter.measurements["throws capacity"] = SpeechRequestTooLongError(
        "request exceeds model capacity",
        amount=101,
        maximum=100,
        unit="model_tokens",
        source="fake.frontend_measure",
    )

    report = preflight_render_plan(plan, tmp_path / "typed-too-long.toml")

    assert report.status == "replan"
    assert report.checks[0].status == "too_long"
    assert report.replan[0].measured == 101
    assert report.replan[0].maximum == 100
    assert adapter.synthesized_texts == []


def test_preflight_cli_writes_report_and_emits_json_exit_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    adapter = _install(monkeypatch)
    adapter.pronunciation_stack = lambda **_kwargs: {
        "engine": adapter.id,
        "precedence": ["local G2Lex file 1", "named lexicon gold"],
        "local_g2lex": [
            {
                "path": "fixture.g2lex",
                "sha256": "sha256:" + "a" * 64,
                "status": "valid",
            }
        ],
    }
    plan = _plan(("too long", True, "sentence"))
    adapter.measurements["too long"] = RequestMeasure(
        fits=False,
        amount=101,
        maximum=100,
        unit="model_tokens",
        source="fake.frontend_measure",
    )
    plan_path = tmp_path / "chapter.renderplan.toml"
    report_path = tmp_path / "chapter.preflight.toml"
    save_plan(plan, plan_path)

    exit_code = main(
        ["preflight", str(plan_path), "--output", str(report_path), "--json"]
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert payload["status"] == "replan"
    assert payload["pronunciation_stacks"][0]["stack"]["precedence"] == [
        "local G2Lex file 1",
        "named lexicon gold",
    ]
    assert payload["exit_code"] == 2
    assert payload["checks"] == {"ok": 0, "too_long": 1, "error": 0}
    assert payload["output"] == str(report_path)
    assert report_path.is_file()
    assert adapter.synthesized_texts == []


def test_preflight_cli_refuses_to_overwrite_input_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch)
    plan_path = tmp_path / "input.renderplan.toml"
    save_plan(_plan(("keep me", True, "sentence")), plan_path)
    original = plan_path.read_bytes()

    exit_code = main(
        ["preflight", str(plan_path), "--output", str(plan_path), "--json"]
    )

    assert exit_code == 1
    assert "must not overwrite" in capsys.readouterr().err
    assert plan_path.read_bytes() == original


def test_preflight_events_count_required_items_including_terminal_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _install(monkeypatch)
    plan = _plan(
        ("not required", False, "sentence"),
        ("too long", True, "sentence"),
        ("measurement error", True, "sentence"),
    )
    adapter.measurements["too long"] = RequestMeasure(
        fits=False,
        amount=101,
        maximum=100,
        unit="model_tokens",
        source="fake.frontend_measure",
    )
    adapter.measurements["measurement error"] = RuntimeError("measurement failed")
    events: list[RenderEvent] = []

    report = preflight_render_plan(
        plan,
        tmp_path / "events-preflight.toml",
        on_event=events.append,
    )

    assert report.status == "reject"
    assert events[0].kind is RenderEventKind.PREFLIGHT_STARTED
    assert events[0].total_count == 2
    assert events[0].completed_count == 0
    finished = [
        event
        for event in events
        if event.kind is RenderEventKind.PREFLIGHT_ITEM_FINISHED
    ]
    assert [event.status for event in finished] == ["too_long", "error"]
    assert [event.completed_count for event in finished] == [1, 2]
    assert [event.progress for event in finished] == [0.5, 1.0]
    assert all(event.total_count == 2 for event in finished)
    assert all(event.eta_confidence == "unavailable" for event in finished)
    assert events[-1].kind is RenderEventKind.PREFLIGHT_FINISHED
    assert events[-1].status == "reject"
    assert events[-1].progress == 1.0
    assert adapter.synthesized_texts == []


def test_kokoro_preflight_reports_preserve_silence_policy_details(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from voicerender.audio_artifacts import AUDIO_ARTIFACT_POLICY_ID

    adapter = _Adapter()
    adapter.id = "kokoro"
    adapter.package_name = "pykokoro"
    detail = (
        f"audio policy: {AUDIO_ARTIFACT_POLICY_ID}; "
        "renderer output policy: preserve_silence; "
        "preserve-silence capability: supported; "
        "generic silence trim: disabled; "
        "short-sentence processing: allowed/configured; "
        "narration-context processing: allowed; "
        "voice-level processing: allowed/configured"
    )
    adapter.measurements["Kokoro preserve-silence policy"] = RequestMeasure(
        fits=True,
        amount=17,
        maximum=100,
        unit="model_tokens",
        source="pykokoro.measure_request",
        details={"preflight_detail": detail},
    )
    monkeypatch.setitem(_ADAPTERS, "kokoro", adapter)
    plan = _plan(
        ("Kokoro preserve-silence policy", True, "sentence"),
        binding={"renderer": "kokoro", "target_id": _TARGET_ID, "voice": "voice-a"},
    )

    report = preflight_render_plan(
        plan, tmp_path / "kokoro-preserve-silence-policy.toml"
    )

    assert report.status == "ok"
    assert report.checks[0].detail == detail


def test_kokoro_preflight_rejects_missing_preserve_silence_output_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    adapter.id = "kokoro"
    adapter.package_name = "pykokoro"
    message = (
        "PyKokoro preserve-silence audio output policy is required by VoiceRender but "
        "is not supported by the installed PyKokoro version."
    )
    adapter.probe_api = lambda: EngineApiProbe(
        engine="kokoro",
        package="pykokoro",
        compatible=False,
        status="api_incompatible",
        expected_api_version=2,
        api_version=2,
        error_message=message,
        details={
            "capability_mismatches": {
                "supports_preserve_silence_output_policy": {
                    "expected": True,
                    "actual": False,
                }
            }
        },
    )
    monkeypatch.setitem(_ADAPTERS, "kokoro", adapter)
    plan = _plan(
        ("Kokoro preserve-silence policy", True, "sentence"),
        binding={"renderer": "kokoro", "target_id": _TARGET_ID, "voice": "voice-a"},
    )

    report = preflight_render_plan(
        plan, tmp_path / "kokoro-no-preserve-silence-policy.toml"
    )

    assert report.status == "reject"
    assert report.checks[0].detail == message
    assert adapter.open_count == 0


def test_kokoro_preflight_rejects_missing_character_semantics_before_synthesis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = _Adapter()
    adapter.id = "kokoro"
    adapter.package_name = "pykokoro"
    message = (
        "Kokoro engine is unavailable: installed PyKokoro advertises "
        "say_as=characters but does not provide character-semantics contract v1. "
        "Upgrade PyKokoro to >=0.10.14."
    )
    adapter.probe_api = lambda: EngineApiProbe(
        engine="kokoro",
        package="pykokoro",
        compatible=False,
        status="api_incompatible",
        expected_api_version=2,
        api_version=2,
        failed_stage="request_capability_contract",
        failed_symbol="say_as_characters_semantics_version",
        error_message=message,
        details={
            "capability_mismatches": {
                "say_as_characters_semantics_version": {
                    "expected": ">=1",
                    "actual": None,
                }
            }
        },
    )
    monkeypatch.setitem(_ADAPTERS, "kokoro", adapter)

    text = "Hi, I D child."
    start = text.index("I D")
    plan = _plan(
        (text, True, "sentence"),
        binding={"renderer": "kokoro", "target_id": _TARGET_ID, "voice": "voice-a"},
    )
    item = replace(
        plan.flow[0],
        segment_id=None,
        controls=(
            SpeechControl(
                start=start,
                end=start + len("I D"),
                name="say_as",
                params={"interpret_as": "characters"},
            ),
        ),
    )
    plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    report = preflight_render_plan(
        plan, tmp_path / "kokoro-missing-character-semantics.toml"
    )

    assert report.status == "reject"
    assert report.checks[0].status == "error"
    assert report.checks[0].detail == message
    assert adapter.open_count == 0
    assert adapter.measured_texts == []
    assert adapter.synthesized_texts == []


def test_preflight_rechecks_pinned_g2lex_content_without_repinning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from voicerender import models

    source = tmp_path / "pinned.g2lex"
    source.write_bytes(b"first content")
    pinned_sha = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    model = SimpleNamespace(
        id=_TARGET_ID,
        source="github",
        languages=("en", "fr"),
        voices=("voice-a",),
        default_voice="voice-a",
        voice_details=(),
        qualities=("fp32",),
        sample_rate=24000,
        max_tokens=512,
        distribution_id="preflight-test-r1",
        metadata={},
    )
    monkeypatch.setattr(models, "get_model_info", lambda *args, **kwargs: (model, ()))

    adapter = PyKokoroEngineAdapter()
    probe = EngineApiProbe(
        engine="kokoro",
        package="pykokoro",
        compatible=True,
        status="ready",
        expected_api_version=1,
        api_version=1,
        contract_source="explicit",
    )
    monkeypatch.setattr(adapter, "probe_api", lambda: probe)
    monkeypatch.setattr(
        adapter,
        "capabilities",
        lambda: EngineCapabilities(
            id="kokoro",
            supports_request_measurement=False,
            supports_linguistic_tokens=True,
        ),
    )
    monkeypatch.setattr(
        adapter,
        "resolve",
        lambda request: (
            EngineSelection(
                engine="kokoro",
                target_id=request.target_id or _TARGET_ID,
                language=request.language or "en-US",
                voice=request.voice,
                options=request.options,
            ),
            (),
        ),
    )
    monkeypatch.setattr(adapter, "target_metadata", lambda _selection: {})

    def inspect(path: str) -> G2LexInspection:
        resolved = Path(path).resolve()
        return G2LexInspection(
            engine="kokoro",
            path=resolved,
            valid=True,
            compatible=True,
            sha256="sha256:" + hashlib.sha256(resolved.read_bytes()).hexdigest(),
            language="en-US",
            phoneme_encoding="ipa",
            metadata={"language": "en-US", "phoneme_encoding": "ipa"},
        )

    monkeypatch.setattr(adapter, "inspect_g2lex_file", inspect)
    monkeypatch.setitem(_ADAPTERS, "kokoro", adapter)
    binding = {
        "renderer": "kokoro",
        "target_id": _TARGET_ID,
        "voice": "voice-a",
        "options": {"g2lex_files": [{"path": source.as_posix(), "sha256": pinned_sha}]},
    }
    plan = _plan(("Pinned source", True, "sentence"), binding=binding)
    item = replace(
        plan.flow[0],
        segment_id=None,
        tokens=TokenBundle(
            span=((0, len("Pinned source")),),
            pos=("NOUN",),
            tag=("NN",),
            lemma=((0, "Pinned source"),),
            morph=((0, "Number=Sing"),),
        ),
    )
    plan = replace(plan, flow=(item,), plan_id=None).with_identity()

    unchanged = preflight_render_plan(plan, tmp_path / "unchanged-pin.toml")
    assert unchanged.status == "ok", unchanged.checks

    source.write_bytes(b"changed content")
    changed = preflight_render_plan(plan, tmp_path / "changed-pin.toml")
    assert changed.status == "reject"
    assert changed.checks[0].status == "error"
    assert "pykokoro.g2lex_sha256_mismatch" in changed.checks[0].detail
