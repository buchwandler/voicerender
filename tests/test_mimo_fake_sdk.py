"""MiMo adapter contract tests that do not require the optional SDK."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from renderplan import RenderPlan, SourceSpan, SpeechItem

from voicerender.engines.base import SpeechRequest
from voicerender.engines.catalog import CatalogRequest
from voicerender.engines.mimosynth import MimoSynthEngineAdapter
from voicerender.engines.registry import _ADAPTERS
from voicerender.engines.selection import EngineRequest
from voicerender.preflight import preflight_render_plan
from voicerender.renderplan_render import render_renderplan_memory


@pytest.fixture
def fake_mimo(monkeypatch):
    module = ModuleType("mimosynth")
    module.__version__ = "0.1.0"
    module.REQUEST_API_VERSION = 1
    module.PRESET_MODEL = "mimo-v2.5-tts"
    module.VOICE_CLONE_MODEL = "mimo-v2.5-tts-voiceclone"
    module.VOICE_DESIGN_MODEL = "mimo-v2.5-tts-voicedesign"
    module.PRESET_VOICES = ("mimo_default", "Chloe")
    module.request_api_contract = lambda: SimpleNamespace(
        version=1,
        caller_owns_text_boundaries=True,
        supports_named_voices=True,
        supports_reference_voice=True,
        supports_voice_design=True,
        supports_request_measurement=False,
    )
    models = [
        SimpleNamespace(
            model_id=model,
            voices=module.PRESET_VOICES if index == 0 else (),
            voice_details=(),
            supports_reference_voice=index == 1,
            supports_voice_design=index == 2,
        )
        for index, model in enumerate(
            (module.PRESET_MODEL, module.VOICE_CLONE_MODEL, module.VOICE_DESIGN_MODEL)
        )
    ]
    module.discover_models = lambda: SimpleNamespace(models=models)
    module.resolve_connection_settings = lambda **kwargs: SimpleNamespace(
        base_url=kwargs.get("base_url") or "https://example.test/v1"
    )
    module.MimoSynthError = type("MimoSynthError", (Exception,), {})
    module.ReferenceAudio = type(
        "ReferenceAudio",
        (),
        {"__init__": lambda self, path: setattr(self, "path", path)},
    )
    module.SynthesisRequest = type(
        "SynthesisRequest",
        (),
        {"__init__": lambda self, **kwargs: self.__dict__.update(kwargs)},
    )
    module.SynthesisConfig = type(
        "SynthesisConfig",
        (),
        {"__init__": lambda self, **kwargs: self.__dict__.update(kwargs)},
    )
    module.RenderedSegment = type("RenderedSegment", (), {})
    module.requests = []
    module.closed = False

    class Synth:
        def __init__(self, config, **kwargs):
            self.config = config

        def measure_request(self, request):
            module.requests.append(request)
            return SimpleNamespace(
                amount=len(request.text), unit="characters", source="fake"
            )

        def synthesize(self, request):
            module.requests.append(request)
            return SimpleNamespace(
                id=request.id,
                audio=np.zeros(4, dtype=np.float32),
                sample_rate=24000,
                diagnostics=(),
                metadata={},
            )

        def close(self):
            module.closed = True

    module.MimoSynthesizer = Synth
    monkeypatch.setitem(sys.modules, "mimosynth", module)
    return module


def test_fake_sdk_contract_discovery_and_synthesis(fake_mimo):
    adapter = MimoSynthEngineAdapter()
    probe = adapter.probe_api()
    assert probe.compatible
    assert (
        probe.details["request_api_contract"]["supports_request_measurement"] is False
    )
    assert adapter.capabilities().supports_request_measurement is False
    assert len(adapter.discover(CatalogRequest())) == 3
    selection, _ = adapter.resolve(
        EngineRequest(voice="Chloe", options={"instruction": "calm"})
    )
    with adapter.open(selection) as session:
        request = SpeechRequest(id="x", text="  Exact text!  ", language="en")
        measure = session.measure(request)
        result = session.synthesize(request)
    assert measure.unit == "unknown"
    assert measure.amount is None
    assert measure.fits is None
    assert measure.maximum is None
    assert measure.details["native_amount"] == len(request.text)
    assert measure.details["native_unit"] == "characters"
    assert result.sample_rate == 24000 and result.audio.dtype == np.float32
    assert fake_mimo.requests[-1].text == request.text
    assert fake_mimo.requests[-1].voice == "Chloe"
    assert fake_mimo.requests[-1].instruction == "calm"
    assert fake_mimo.closed


def test_non_authoritative_mimo_preflight_reaches_synthesis(fake_mimo, monkeypatch):
    adapter = MimoSynthEngineAdapter()
    monkeypatch.setitem(_ADAPTERS, "mimo", adapter)
    text = "Who is there?"
    plan = RenderPlan(
        source_plan_id="sha256:" + "a" * 64,
        render_profile_id="sha256:" + "b" * 64,
        flow=(
            SpeechItem(
                number=1,
                text=text,
                language="en-US",
                role="narrator",
                binding={
                    "renderer": "mimo",
                    "target_id": fake_mimo.PRESET_MODEL,
                    "voice": "Chloe",
                },
                source=(SourceSpan(locator="f000001.s000", start=0, end=len(text)),),
                planning_level="sentence",
            ),
        ),
    ).with_identity()

    report = preflight_render_plan(plan)

    assert report.status == "ok"
    assert len(report.checks) == 1
    check = report.checks[0]
    assert check.status == "ok"
    assert check.metric == "unknown"
    assert check.measured is None
    assert check.maximum is None
    assert check.source == "voicerender.preflight.measurement_not_supported"
    assert "provider fit was not verified" in check.detail
    assert fake_mimo.requests == []
    assert not fake_mimo.closed

    result = render_renderplan_memory(plan, preflight=report)

    assert result.selection_complete
    assert result.rendered_count == 1
    assert len(fake_mimo.requests) == 1
    request = fake_mimo.requests[0]
    assert request.text == text
    assert request.voice == "Chloe"
    assert request.language == "en-US"
    assert fake_mimo.closed


def test_fake_sdk_api_contract_rejections(fake_mimo):
    adapter = MimoSynthEngineAdapter()
    fake_mimo.REQUEST_API_VERSION = 2
    assert not adapter.probe_api().compatible
    fake_mimo.REQUEST_API_VERSION = 1
    fake_mimo.request_api_contract = lambda: None
    assert not adapter.probe_api().compatible
    del fake_mimo.ReferenceAudio
    assert not adapter.probe_api().compatible
