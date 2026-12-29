from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from voicerender.engines.base import EngineSelection
from voicerender.engines.catalog import CatalogRequest
from voicerender.engines.pocketsynth import PocketSynthEngineAdapter
from voicerender.voice_sources import local_reference_source


def _fake_pocketsynth(api_version: int) -> ModuleType:
    module = ModuleType("pocketsynth")
    module.__version__ = "0.2.8"
    module.__file__ = "/fake/pocketsynth/__init__.py"
    module.REQUEST_API_VERSION = api_version

    class Runtime:
        @classmethod
        def from_resolved(cls, *_args: Any, **_kwargs: Any) -> Runtime:
            return cls()

        def prepare_voice(self, _source: Any) -> Any:
            return object()

        def synthesize(self, *_args: Any, **_kwargs: Any) -> Any:
            return object()

        def measure_request(self, *_args: Any, **_kwargs: Any) -> Any:
            return object()

        def close(self) -> None:
            pass

    class BundleAssetManager:
        def resolve_bundle(self, *_args: Any, **_kwargs: Any) -> Any:
            return object()

    module.PocketRuntime = Runtime
    module.SynthesisRequest = type("SynthesisRequest", (), {})
    module.SynthesisResult = type("SynthesisResult", (), {})
    module.GenerationConfig = lambda **kwargs: SimpleNamespace(**kwargs)
    module.VoiceLevelConfig = type("VoiceLevelConfig", (), {})
    module.SynthesisInputTooLongError = type(
        "SynthesisInputTooLongError", (Exception,), {}
    )
    module.BundleAssetManager = BundleAssetManager
    module.PreparedVoice = type("PreparedVoice", (), {})
    module.RequestMeasure = type("RequestMeasure", (), {})
    module.PocketSynthError = type("PocketSynthError", (Exception,), {})
    module.discover_bundles = lambda **_kwargs: ()
    module.runtime_identity = dict
    module.request_api_contract = lambda: SimpleNamespace(
        version=api_version,
        supports_named_voices=True,
        supports_reference_voice=False,
        supports_managed_reference_voice=False,
        supports_voice_level=True,
        supports_request_measurement=True,
    )
    return module


@pytest.mark.parametrize(
    ("api_version", "compatible", "status"),
    [
        (2, True, "ready"),
        (1, False, "api_version_incompatible"),
    ],
)
def test_pocket_api_probe_requires_request_api_v2(
    monkeypatch: pytest.MonkeyPatch,
    api_version: int,
    compatible: bool,
    status: str,
) -> None:
    monkeypatch.setitem(sys.modules, "pocketsynth", _fake_pocketsynth(api_version))

    probe = PocketSynthEngineAdapter().probe_api()

    assert probe.compatible is compatible
    assert probe.status == status
    assert probe.expected_api_version == 2
    assert probe.api_version == api_version


def test_pocket_api_probe_requires_an_explicit_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _fake_pocketsynth(2)
    del module.REQUEST_API_VERSION
    monkeypatch.setitem(sys.modules, "pocketsynth", module)

    probe = PocketSynthEngineAdapter().probe_api()

    assert not probe.compatible
    assert probe.status == "api_incompatible"
    assert "REQUEST_API_VERSION" in probe.missing_symbols


def test_pocket_capabilities_advertise_only_predefined_voices() -> None:
    capabilities = PocketSynthEngineAdapter().capabilities()

    assert capabilities.supports_named_voices is True
    assert capabilities.supports_reference_voice is False


def test_pocket_discovery_and_selection_reject_reference_voices(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    module = _fake_pocketsynth(2)
    module.discover_bundles = lambda **_kwargs: (
        SimpleNamespace(
            id="english_2026-10",
            ref="pocket:english_2026-10",
            display_name="Pocket English",
            language="en-US",
            predefined_voices=("alba",),
            precisions=("int8",),
            sample_rate=24000,
            max_tokens=128,
            aliases=(),
            metadata={},
        ),
    )
    monkeypatch.setitem(sys.modules, "pocketsynth", module)
    adapter = PocketSynthEngineAdapter()
    targets = adapter.discover(CatalogRequest(language="en-US"))
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"not a real wav")
    selection = EngineSelection(
        engine="pocket",
        target_id="english_2026-10",
        language="en-US",
        metadata={"voice_source": local_reference_source(reference)},
    )

    diagnostics = adapter.validate_selection(selection)

    assert targets[0].capabilities == frozenset({"predefined_voice"})
    assert [item.code for item in diagnostics] == ["pocket.reference_voice_unsupported"]
