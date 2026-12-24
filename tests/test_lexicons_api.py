from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from voicerender.errors import EngineSelectionError
from voicerender.lexicons import (
    G2LexFileRef,
    G2LexInspection,
    LexiconCatalogEntry,
    LexiconDiscoveryResult,
    PronunciationStack,
    PronunciationStackSource,
)
from voicerender.lexicons_api import (
    discover_lexicons,
    inspect_g2lex_file,
    inspect_lexicon,
    inspect_pronunciation_stack,
    pin_g2lex_files,
    resolve_pronunciation_options,
)


def test_lexicon_discovery_projection_preserves_unknown_metadata() -> None:
    entry = LexiconCatalogEntry(
        selector="public-en",
        engine="kitten",
        language="en-US",
        locale="en-US",
        asset_id="asset-v1",
        data_backend="huggingface",
        default=False,
        installed=None,
        model_support="unknown",
        display_name="Public English",
        compatibility_reason="Not checked by this catalog.",
    )
    result = LexiconDiscoveryResult(
        engine="kitten",
        language="en-US",
        target="mini-0.8",
        entries=(entry,),
        catalog_available=True,
        provenance={"catalog": "community", "revision": 4},
    )

    payload = result.to_dict()
    json.dumps(payload)

    assert payload["entries"][0]["installed"] is None
    assert payload["entries"][0]["model_support"] == "unknown"
    assert (
        payload["entries"][0]["compatibility_reason"] == "Not checked by this catalog."
    )
    assert payload["provenance"] == {"catalog": "community", "revision": 4}
    with pytest.raises(FrozenInstanceError):
        result.engine = "kokoro"  # type: ignore[misc]


def test_g2lex_records_project_canonical_path_and_keep_invalid_files_invalid(
    tmp_path: Path,
) -> None:
    path = tmp_path / "local.g2lex"
    ref = G2LexFileRef(
        path=path,
        sha256="sha256:" + "a" * 64,
        logical_sha256="sha256:" + "b" * 64,
        language="en-us",
        phoneme_encoding="ipa",
    )
    inspection = G2LexInspection(
        engine="kokoro",
        path=path,
        valid=False,
        compatible=False,
        metadata={"format_version": 3, "language": "en-us"},
        diagnostics=("Manifest checksum failed.",),
    )

    assert ref.to_dict() == {
        "path": path.as_posix(),
        "sha256": "sha256:" + "a" * 64,
        "logical_sha256": "sha256:" + "b" * 64,
        "language": "en-us",
        "phoneme_encoding": "ipa",
    }
    payload = inspection.to_dict()
    json.dumps(payload)
    assert payload["valid"] is False
    assert payload["compatible"] is False
    assert payload["metadata"]["format_version"] == 3
    assert payload["diagnostics"] == ["Manifest checksum failed."]


def test_pronunciation_stack_projection_keeps_order_and_selected_effective_state() -> (
    None
):
    stack = PronunciationStack(
        engine="kokoro",
        language="en-US",
        target="v1.0",
        sources=(
            PronunciationStackSource(
                kind="local_g2lex",
                path="/data/editorial.g2lex",
                selected=True,
                effective=True,
                status="valid",
            ),
            PronunciationStackSource(
                kind="fallback",
                selector="espeak",
                selected=False,
                effective=None,
                status="available",
            ),
        ),
        precedence=("local G2Lex", "eSpeak"),
        fallback=("eSpeak",),
        unresolved=False,
    )

    payload = stack.to_dict()
    json.dumps(payload)

    assert [item["kind"] for item in payload["sources"]] == [
        "local_g2lex",
        "fallback",
    ]
    assert payload["sources"][0]["selected"] is True
    assert payload["sources"][0]["effective"] is True
    assert payload["sources"][1]["selected"] is False
    assert payload["sources"][1]["effective"] is None
    assert payload["precedence"] == ["local G2Lex", "eSpeak"]


class _DiscoveryAdapter:
    id = "kokoro"

    def __init__(self, *, supports_lexicons: bool = True) -> None:
        self.supports_lexicons = supports_lexicons
        self.discovery_args: dict[str, object] | None = None
        self.catalog: Any = SimpleNamespace(
            available=True,
            source="upstream",
            revision="r1",
            diagnostics=("Catalog fallback used.",),
        )
        self.entries: tuple[LexiconCatalogEntry, ...] = ()
        self.error: Exception | None = None

    def capabilities(self) -> SimpleNamespace:
        return SimpleNamespace(supports_lexicons=self.supports_lexicons)

    def discover_lexicons(
        self, **kwargs: object
    ) -> tuple[tuple[LexiconCatalogEntry, ...], Any]:
        self.discovery_args = kwargs
        if self.error is not None:
            raise self.error
        return self.entries, self.catalog


def test_discover_lexicons_forwards_catalog_arguments_and_projects_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DiscoveryAdapter()
    entry = LexiconCatalogEntry(
        selector="public-en",
        engine="kokoro",
        language="en-US",
        locale="en-US",
        asset_id="asset-v1",
        data_backend="github",
        default=False,
        installed=None,
    )
    adapter.entries = (entry,)
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    result = discover_lexicons(
        engine="pykokoro",
        language="en-US",
        target="v1.0",
        offline=True,
        refresh=True,
        preference="github",
    )

    assert adapter.discovery_args == {
        "language": "en-US",
        "model": "v1.0",
        "offline": True,
        "refresh": True,
        "preference": "github",
    }
    assert result.engine == "kokoro"
    assert result.entries == (entry,)
    assert result.catalog_available is True
    assert result.diagnostics == ("Catalog fallback used.",)
    assert result.provenance == {"source": "upstream", "revision": "r1"}


def test_discover_lexicons_distinguishes_empty_catalog_from_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DiscoveryAdapter()
    adapter.catalog = SimpleNamespace(available=False)
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    result = discover_lexicons(engine="kokoro")

    assert result.entries == ()
    assert result.catalog_available is False
    assert result.diagnostics == ()

    failure = RuntimeError("private catalog failure details")
    adapter.error = failure
    with pytest.raises(EngineSelectionError) as error:
        discover_lexicons(engine="kokoro")

    assert error.value.code == "pronunciation.discovery_failed"
    assert error.value.__cause__ is failure
    assert "private catalog failure details" not in str(error.value)


def test_discover_lexicons_rejects_unsupported_and_invalid_adapter_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsupported = _DiscoveryAdapter(supports_lexicons=False)
    monkeypatch.setattr(
        "voicerender.lexicons_api.get_adapter", lambda _engine: unsupported
    )
    with pytest.raises(EngineSelectionError) as error:
        discover_lexicons(engine="kokoro")
    assert error.value.code == "pronunciation.unsupported_capability"

    malformed = _DiscoveryAdapter()
    malformed.entries = (object(),)  # type: ignore[assignment]
    monkeypatch.setattr(
        "voicerender.lexicons_api.get_adapter", lambda _engine: malformed
    )
    with pytest.raises(EngineSelectionError) as error:
        discover_lexicons(engine="kokoro")
    assert error.value.code == "pronunciation.discovery_failed"


def test_inspect_lexicon_returns_unique_selector_and_forwards_discovery_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DiscoveryAdapter()
    entry = LexiconCatalogEntry(
        selector="public-en",
        engine="kokoro",
        language="en-US",
        locale="en-US",
        asset_id="asset-v1",
        data_backend="github",
        default=False,
        installed=True,
    )
    adapter.entries = (entry,)
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    inspected = inspect_lexicon(
        "public-en",
        engine="kokoro",
        language="en-US",
        target="v1.0",
        offline=True,
        refresh=True,
        preference="huggingface",
    )

    assert inspected is entry
    assert adapter.discovery_args == {
        "language": "en-US",
        "model": "v1.0",
        "offline": True,
        "refresh": True,
        "preference": "huggingface",
    }


def test_inspect_lexicon_rejects_unknown_blank_and_ambiguous_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _DiscoveryAdapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    with pytest.raises(EngineSelectionError) as error:
        inspect_lexicon("missing", engine="kokoro")
    assert error.value.code == "pronunciation.selector_unknown"
    assert "available selectors: none" in str(error.value)

    with pytest.raises(EngineSelectionError) as error:
        inspect_lexicon(" ", engine="kokoro")
    assert error.value.code == "pronunciation.selector_unknown"

    first = LexiconCatalogEntry(
        selector="public-en",
        engine="kokoro",
        language="en-US",
        locale="en-US",
        asset_id="asset-v1",
        data_backend="github",
        default=False,
        installed=True,
    )
    adapter.entries = (first, first)
    with pytest.raises(EngineSelectionError) as error:
        inspect_lexicon("public-en", engine="kokoro")
    assert error.value.code == "pronunciation.selector_ambiguous"


def test_inspect_g2lex_file_projects_metadata_and_resolves_symlinks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.g2lex"
    source.write_bytes(b"valid manifest")
    alias = tmp_path / "alias.g2lex"
    alias.symlink_to(source)
    inspected_paths: list[str] = []

    def inspect(path: str) -> dict[str, object]:
        inspected_paths.append(path)
        return {
            "valid": True,
            "compatible": True,
            "sha256": "sha256:" + "a" * 64,
            "logical_sha256": "sha256:" + "b" * 64,
            "metadata": {"language": "en-US", "phoneme_encoding": "ipa"},
        }

    adapter = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(supports_lexicons=True),
        inspect_g2lex_file=inspect,
    )
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    result = inspect_g2lex_file(alias, engine="pykokoro")

    assert result.valid is True
    assert result.compatible is True
    assert result.path == source.resolve()
    assert result.language == "en-US"
    assert result.phoneme_encoding == "ipa"
    assert result.sha256 == "sha256:" + "a" * 64
    assert inspected_paths == [source.resolve().as_posix()]


def test_inspect_g2lex_file_never_marks_invalid_or_missing_files_valid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "invalid.g2lex"
    source.write_bytes(b"invalid manifest")
    adapter = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(supports_lexicons=True),
        inspect_g2lex_file=lambda _path: {
            "valid": False,
            "compatible": False,
            "reason": "Manifest checksum failed.",
        },
    )
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    invalid = inspect_g2lex_file(source, engine="kokoro")
    missing = inspect_g2lex_file(tmp_path / "missing.g2lex", engine="kokoro")

    assert invalid.valid is False
    assert invalid.reason == "Manifest checksum failed."
    assert invalid.diagnostics == ("Manifest checksum failed.",)
    assert missing.valid is False
    assert missing.reason == "G2Lex file does not exist."


def test_inspect_g2lex_file_requires_explicit_validity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "unknown-validity.g2lex"
    source.write_bytes(b"manifest")
    adapter = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(supports_lexicons=True),
        inspect_g2lex_file=lambda _path: {"metadata": {"language": "en-US"}},
    )
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    inspection = inspect_g2lex_file(source, engine="kokoro")

    assert inspection.valid is False


def test_inspect_g2lex_file_reports_unsupported_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(supports_lexicons=False),
    )
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    with pytest.raises(EngineSelectionError) as error:
        inspect_g2lex_file("local.g2lex", engine="piper")

    assert error.value.code == "pronunciation.unsupported_capability"


class _PinAdapter:
    def __init__(self) -> None:
        self.inspected_paths: list[str] = []
        self.details: dict[str, object] = {
            "valid": True,
            "compatible": True,
            "sha256": "sha256:" + "a" * 64,
            "logical_sha256": "sha256:" + "b" * 64,
            "metadata": {
                "language": "en-US",
                "phoneme_encoding": "ipa",
                "models": ["v1.0"],
            },
        }

    def capabilities(self) -> SimpleNamespace:
        return SimpleNamespace(
            supports_lexicons=True,
            pronunciation_alphabets=frozenset({"ipa"}),
        )

    def inspect_g2lex_file(self, path: str) -> dict[str, object]:
        self.inspected_paths.append(path)
        return self.details


def test_pin_g2lex_files_returns_ordered_verified_references(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.g2lex"
    second = tmp_path / "second.g2lex"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    adapter = _PinAdapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    refs = pin_g2lex_files(
        [first, second],
        engine="kokoro",
        language="en_US",
        target="v1.0",
    )

    assert [ref.path for ref in refs] == [first.resolve(), second.resolve()]
    assert all(ref.sha256 == "sha256:" + "a" * 64 for ref in refs)
    assert all(ref.logical_sha256 == "sha256:" + "b" * 64 for ref in refs)
    assert all(ref.language == "en-us" for ref in refs)
    assert all(ref.phoneme_encoding == "ipa" for ref in refs)
    assert adapter.inspected_paths == [
        first.resolve().as_posix(),
        second.resolve().as_posix(),
    ]


def test_pin_g2lex_files_checks_existing_pins_and_duplicate_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "local.g2lex"
    source.write_bytes(b"valid")
    adapter = _PinAdapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    ref = pin_g2lex_files(
        {"path": source, "sha256": "sha256:" + "a" * 64},
        engine="kokoro",
        language="en-US",
    )[0]
    assert ref.path == source.resolve()

    with pytest.raises(EngineSelectionError) as error:
        pin_g2lex_files(
            {"path": source, "sha256": "sha256:" + "c" * 64},
            engine="kokoro",
            language="en-US",
        )
    assert error.value.code == "pronunciation.changed_content"

    with pytest.raises(EngineSelectionError) as error:
        pin_g2lex_files([source, source], engine="kokoro", language="en-US")
    assert error.value.code == "pronunciation.duplicate_source"


def test_pin_g2lex_files_checks_language_encoding_and_model_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "local.g2lex"
    source.write_bytes(b"valid")
    adapter = _PinAdapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    adapter.details["metadata"] = {
        "language": "de-DE",
        "phoneme_encoding": "ipa",
    }
    with pytest.raises(EngineSelectionError) as error:
        pin_g2lex_files(source, engine="kokoro", language="en-US")
    assert error.value.code == "pronunciation.incompatible_language"

    adapter.details["metadata"] = {
        "language": "en-US",
        "phoneme_encoding": "arpabet",
    }
    with pytest.raises(EngineSelectionError) as error:
        pin_g2lex_files(source, engine="kokoro", language="en-US")
    assert error.value.code == "pronunciation.incompatible_encoding"

    adapter.details["metadata"] = {
        "language": "en-US",
        "phoneme_encoding": "ipa",
        "models": ["different-target"],
    }
    with pytest.raises(EngineSelectionError) as error:
        pin_g2lex_files(source, engine="kokoro", language="en-US", target="v1.0")
    assert error.value.code == "pronunciation.incompatible_model"


def test_resolve_pronunciation_options_clears_explicitly_and_preserves_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _PinAdapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)
    options = {
        "lexicons": None,
        "g2lex_files": None,
        "lexicon_data_policy": None,
        "heteronym_policy": "off",
        "custom": {"nested": [1, 2]},
    }

    resolved = resolve_pronunciation_options(
        engine="kokoro",
        language="en-US",
        options=options,
        lexicons=[],
        g2lex_files=[],
        lexicon_data_policy="installed-only",
    )

    assert options == {
        "lexicons": None,
        "g2lex_files": None,
        "lexicon_data_policy": None,
        "heteronym_policy": "off",
        "custom": {"nested": [1, 2]},
    }
    assert resolved["lexicons"] == []
    assert resolved["g2lex_files"] == []
    assert resolved["lexicon_data_policy"] == "installed-only"
    assert resolved["heteronym_policy"] == "off"
    assert resolved["custom"] == {"nested": [1, 2]}


def test_resolve_pronunciation_options_canonicalizes_generic_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "local.g2lex"
    source.write_bytes(b"valid")
    adapter = _PinAdapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)
    options = {
        "lexicons": " public-en ",
        "g2lex_files": [{"path": source}],
        "lexicon_data_policy": "auto",
        "heteronym_policy": "off",
    }

    resolved = resolve_pronunciation_options(
        engine="kitten",
        language="en-US",
        target="v1.0",
        options=options,
    )

    assert resolved["lexicons"] == ["public-en"]
    assert resolved["g2lex_files"] == [
        {
            "path": source.resolve().as_posix(),
            "sha256": "sha256:" + "a" * 64,
            "logical_sha256": "sha256:" + "b" * 64,
            "language": "en-us",
            "phoneme_encoding": "ipa",
        }
    ]
    assert resolved["lexicon_data_policy"] == "auto"
    assert resolved["heteronym_policy"] == "off"
    assert options["lexicons"] == " public-en "


def test_resolve_pronunciation_options_rejects_conflicts_duplicates_and_bad_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "local.g2lex"
    source.write_bytes(b"valid")
    adapter = _PinAdapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    with pytest.raises(EngineSelectionError) as error:
        resolve_pronunciation_options(
            engine="kokoro",
            language="en-US",
            options={"lexicons": []},
            lexicons=["public-en"],
        )
    assert error.value.code == "pronunciation.conflicting_options"

    with pytest.raises(EngineSelectionError) as error:
        resolve_pronunciation_options(
            engine="kokoro",
            language="en-US",
            options={"g2lex_files": []},
            g2lex_files=[source],
        )
    assert error.value.code == "pronunciation.conflicting_options"

    with pytest.raises(EngineSelectionError) as error:
        resolve_pronunciation_options(
            engine="kokoro",
            language="en-US",
            lexicons=["public-en", "PUBLIC-EN"],
        )
    assert error.value.code == "pronunciation.duplicate_source"

    with pytest.raises(EngineSelectionError) as error:
        resolve_pronunciation_options(
            engine="kokoro",
            language="en-US",
            lexicon_data_policy="sometimes",
        )
    assert error.value.code == "pronunciation.invalid_policy"


def test_resolve_pronunciation_options_omission_and_unsupported_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsupported = _PinAdapter()
    unsupported.capabilities = lambda: SimpleNamespace(supports_lexicons=False)  # type: ignore[method-assign]
    monkeypatch.setattr(
        "voicerender.lexicons_api.get_adapter", lambda _engine: unsupported
    )

    assert resolve_pronunciation_options(
        engine="piper",
        language="en-US",
        options={"lexicons": None, "g2lex_files": None, "unrelated": True},
    ) == {"unrelated": True}

    with pytest.raises(EngineSelectionError) as error:
        resolve_pronunciation_options(
            engine="piper",
            language="en-US",
            lexicons=[],
        )
    assert error.value.code == "pronunciation.unsupported_capability"


@pytest.mark.parametrize(
    ("engine", "precedence"),
    [
        (
            "kokoro",
            ["local G2Lex file 1", "public-en", "contextual heteronym rules", "espeak"],
        ),
        (
            "kitten",
            [
                "request-local IPA spans",
                "local G2Lex file 1",
                "public-en",
                "contextual heteronym rules",
                "eSpeak fallback",
            ],
        ),
    ],
)
def test_inspect_pronunciation_stack_preserves_engine_order_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    precedence: list[str],
) -> None:
    report = {
        "engine": engine,
        "target_id": "target-v1",
        "precedence": precedence,
        "local_g2lex": [
            {
                "path": "/data/local.g2lex",
                "sha256": "sha256:" + "a" * 64,
                "logical_sha256": "sha256:" + "b" * 64,
                "status": "valid",
            }
        ],
        "named_lexicons": [
            {
                "selector": "public-en",
                "available": True,
                "installed": True,
                "model_support": "supported",
                "asset_id": "asset-public-en",
            }
        ],
        "lexicon_catalog_available": True,
        "g2p_fallback": "espeak",
    }
    adapter = SimpleNamespace(pronunciation_stack=lambda **_kwargs: report)
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    stack = inspect_pronunciation_stack(
        {"renderer": engine, "target_id": "target-v1", "options": {}},
        language="en-US",
    )

    assert stack.precedence == tuple(precedence)
    assert stack.fallback == ("espeak",)
    assert stack.unresolved is False
    assert [source.kind for source in stack.sources] == [
        "request_local",
        "local_g2lex",
        "named_lexicon",
        "contextual_rules",
        "fallback",
    ][-len(precedence) :]
    local = next(source for source in stack.sources if source.kind == "local_g2lex")
    named = next(source for source in stack.sources if source.kind == "named_lexicon")
    assert local.selected is True and local.effective is True
    assert named.selector == "public-en" and named.effective is True


def test_inspect_pronunciation_stack_preserves_unknown_and_unresolved_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = {
        "precedence": ["public-en", "eSpeak fallback"],
        "named_lexicons": [{"selector": "public-en", "available": False}],
        "lexicon_catalog_available": False,
        "lexicon_catalog_error": "catalog unavailable offline",
        "g2p_fallback": "espeak",
    }
    adapter = SimpleNamespace(pronunciation_stack=lambda **_kwargs: report)
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    stack = inspect_pronunciation_stack(
        {"renderer": "kitten", "target_id": "target-v1", "options": {}},
        language="en-US",
    )

    assert stack.sources[0].status == "unknown"
    assert stack.sources[0].effective is None
    assert stack.unresolved is True
    assert stack.diagnostics == ("catalog unavailable offline",)
