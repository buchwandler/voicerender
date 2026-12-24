"""Public APIs for discovering and inspecting pronunciation sources."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .engines.registry import get_adapter, normalize_engine_id
from .errors import EngineError, EngineSelectionError, ProfileError
from .jsonutil import json_value
from .lexicons import (
    G2LexFileRef,
    G2LexInspection,
    LexiconCatalogEntry,
    LexiconDiscoveryResult,
    PronunciationStack,
    PronunciationStackSource,
)


def discover_lexicons(
    *,
    engine: str,
    language: str | None = None,
    target: str | None = None,
    offline: bool = False,
    refresh: bool = False,
    preference: str = "auto",
) -> LexiconDiscoveryResult:
    """Discover named pronunciation sources without opening a synthesis runtime."""
    engine_id = normalize_engine_id(engine)
    adapter = get_adapter(engine_id)
    capabilities = adapter.capabilities()
    discover = getattr(adapter, "discover_lexicons", None)
    if not capabilities.supports_lexicons or not callable(discover):
        raise EngineSelectionError(
            f"Engine {engine_id!r} does not support named lexicon discovery",
            code="pronunciation.unsupported_capability",
            engine=engine_id,
            target_id=target,
            language=language,
            source="lexicon_catalog",
        )

    try:
        raw_entries, catalog = discover(
            language=language,
            model=target,
            offline=offline,
            refresh=refresh,
            preference=preference,
        )
        entries = tuple(raw_entries)
    except Exception as exc:
        raise EngineSelectionError(
            f"Named lexicon discovery failed for engine {engine_id!r}",
            code="pronunciation.discovery_failed",
            engine=engine_id,
            target_id=target,
            language=language,
            source="lexicon_catalog",
            native_error_type=type(exc).__name__,
        ) from exc

    if any(not isinstance(entry, LexiconCatalogEntry) for entry in entries):
        raise EngineSelectionError(
            f"Engine {engine_id!r} returned an invalid lexicon catalog entry",
            code="pronunciation.discovery_failed",
            engine=engine_id,
            target_id=target,
            language=language,
            source="lexicon_catalog",
        )

    return LexiconDiscoveryResult(
        engine=engine_id,
        language=language,
        target=target,
        entries=entries,
        diagnostics=_catalog_diagnostics(catalog),
        catalog_available=_catalog_availability(catalog),
        provenance=_catalog_provenance(catalog),
    )


def inspect_lexicon(
    selector: str,
    *,
    engine: str,
    language: str | None = None,
    target: str | None = None,
    offline: bool = False,
    refresh: bool = False,
    preference: str = "auto",
) -> LexiconCatalogEntry:
    """Return one named lexicon, rejecting unknown and duplicate selectors."""
    if not selector.strip():
        raise EngineSelectionError(
            "A non-empty lexicon selector is required",
            code="pronunciation.selector_unknown",
            engine=normalize_engine_id(engine),
            target_id=target,
            language=language,
            source="lexicon_catalog",
        )

    result = discover_lexicons(
        engine=engine,
        language=language,
        target=target,
        offline=offline,
        refresh=refresh,
        preference=preference,
    )
    matches = tuple(entry for entry in result.entries if entry.selector == selector)
    if len(matches) == 1:
        return matches[0]

    if not matches:
        available = ", ".join(entry.selector for entry in result.entries) or "none"
        raise EngineSelectionError(
            f"Lexicon selector {selector!r} was not found for "
            f"{language or 'all languages'}; available selectors: {available}",
            code="pronunciation.selector_unknown",
            engine=result.engine,
            target_id=target,
            language=language,
            source=selector,
        )

    raise EngineSelectionError(
        f"Lexicon selector {selector!r} is ambiguous for engine {result.engine!r}",
        code="pronunciation.selector_ambiguous",
        engine=result.engine,
        target_id=target,
        language=language,
        source=selector,
    )


def inspect_g2lex_file(path: str | Path, *, engine: str) -> G2LexInspection:
    """Inspect a local G2Lex manifest without loading pronunciation entries."""
    engine_id = normalize_engine_id(engine)
    adapter = get_adapter(engine_id)
    inspector = getattr(adapter, "inspect_g2lex_file", None)
    if not adapter.capabilities().supports_lexicons or not callable(inspector):
        raise EngineSelectionError(
            f"Engine {engine_id!r} does not support local G2Lex inspection",
            code="pronunciation.unsupported_capability",
            engine=engine_id,
            source=str(path),
        )

    if not isinstance(path, (str, Path)) or not str(path).strip():
        return G2LexInspection(
            engine=engine_id,
            path=Path.cwd(),
            valid=False,
            reason="A non-empty G2Lex path is required.",
            diagnostics=("A non-empty G2Lex path is required.",),
        )

    try:
        canonical_path = Path(path).expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        return G2LexInspection(
            engine=engine_id,
            path=Path(path).expanduser(),
            valid=False,
            reason=f"G2Lex path could not be resolved ({type(exc).__name__}).",
            diagnostics=(f"G2Lex path could not be resolved ({type(exc).__name__}).",),
        )

    if not canonical_path.is_file():
        reason = (
            "G2Lex file does not exist."
            if not canonical_path.exists()
            else "G2Lex path is not a regular file."
        )
        return G2LexInspection(
            engine=engine_id,
            path=canonical_path,
            valid=False,
            reason=reason,
            diagnostics=(reason,),
        )

    try:
        raw = inspector(canonical_path.as_posix())
    except (OSError, TypeError, ValueError) as exc:
        reason = f"G2Lex inspection failed ({type(exc).__name__})."
        return G2LexInspection(
            engine=engine_id,
            path=canonical_path,
            valid=False,
            reason=reason,
            diagnostics=(reason,),
        )
    except Exception as exc:
        raise EngineSelectionError(
            f"G2Lex inspection failed for engine {engine_id!r}",
            code="pronunciation.file_inspection_failed",
            engine=engine_id,
            source=canonical_path.as_posix(),
            native_error_type=type(exc).__name__,
        ) from exc

    try:
        details = json_value(raw, label="G2Lex inspection")
    except (TypeError, ValueError) as exc:
        reason = f"Engine returned non-JSON inspection metadata ({type(exc).__name__})."
        return G2LexInspection(
            engine=engine_id,
            path=canonical_path,
            valid=False,
            reason=reason,
            diagnostics=(reason,),
        )
    if not isinstance(details, Mapping):
        reason = "Engine returned an invalid G2Lex inspection record."
        return G2LexInspection(
            engine=engine_id,
            path=canonical_path,
            valid=False,
            reason=reason,
            diagnostics=(reason,),
        )

    raw_valid = details.get("valid", False)
    valid = raw_valid is True
    raw_metadata = details.get("metadata", {})
    metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
    raw_diagnostics = details.get("diagnostics", ())
    diagnostics = (
        [item for item in raw_diagnostics if isinstance(item, str)]
        if isinstance(raw_diagnostics, (tuple, list))
        else []
    )
    reason_value = details.get("reason")
    inspection_reason = reason_value if isinstance(reason_value, str) else None
    if not valid and inspection_reason and inspection_reason not in diagnostics:
        diagnostics.append(inspection_reason)

    def optional_string(value: Any) -> str | None:
        return value if isinstance(value, str) else None

    language = optional_string(details.get("language")) or optional_string(
        metadata.get("language") or metadata.get("locale")
    )
    encoding = optional_string(details.get("phoneme_encoding")) or optional_string(
        metadata.get("phoneme_encoding")
    )
    compatible_value = details.get("compatible")
    compatible = compatible_value if isinstance(compatible_value, bool) else None
    return G2LexInspection(
        engine=engine_id,
        path=canonical_path,
        valid=valid,
        compatible=compatible,
        reason=inspection_reason,
        sha256=optional_string(details.get("sha256")),
        logical_sha256=optional_string(details.get("logical_sha256")),
        language=language,
        phoneme_encoding=encoding,
        metadata=metadata,
        diagnostics=tuple(diagnostics),
    )


def pin_g2lex_files(
    paths: Any,
    *,
    engine: str,
    language: str,
    target: str | None = None,
) -> tuple[G2LexFileRef, ...]:
    """Inspect and pin ordered local G2Lex paths for one engine binding."""
    engine_id = normalize_engine_id(engine)
    if paths is None:
        return ()
    if isinstance(paths, (str, Path, Mapping, G2LexFileRef)):
        entries = (paths,)
    else:
        try:
            entries = tuple(paths)
        except TypeError as exc:
            raise EngineSelectionError(
                "g2lex_files must be a path or a sequence of file references",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source="g2lex_files",
            ) from exc

    requested_language = _normalize_language(language)
    if not requested_language:
        raise EngineSelectionError(
            "A non-empty language is required to pin G2Lex files",
            code="pronunciation.incompatible_language",
            engine=engine_id,
            target_id=target,
            language=language,
            source="g2lex_files",
        )

    adapter = get_adapter(engine_id)
    capabilities = adapter.capabilities()
    if not capabilities.supports_lexicons:
        raise EngineSelectionError(
            f"Engine {engine_id!r} does not support local G2Lex files",
            code="pronunciation.unsupported_capability",
            engine=engine_id,
            target_id=target,
            language=language,
            source="g2lex_files",
        )
    supported_encodings = {
        item.casefold()
        for item in getattr(capabilities, "pronunciation_alphabets", ())
        if isinstance(item, str)
    }

    pinned: list[G2LexFileRef] = []
    seen_paths: set[str] = set()
    for entry in entries:
        raw_path: Any
        expected_sha256: Any
        expected_logical_sha256: Any
        if isinstance(entry, G2LexFileRef):
            raw_path = entry.path
            expected_sha256 = entry.sha256
            expected_logical_sha256 = entry.logical_sha256
        elif isinstance(entry, Mapping):
            raw_path = entry.get("path")
            expected_sha256 = entry.get("sha256")
            expected_logical_sha256 = entry.get("logical_sha256")
        else:
            raw_path = entry
            expected_sha256 = None
            expected_logical_sha256 = None

        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise EngineSelectionError(
                "Each G2Lex reference requires a non-empty path",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source="g2lex_files",
            )
        canonical_path = Path(raw_path).expanduser().resolve(strict=False)
        path_key = canonical_path.as_posix()
        if engine_id == "kitten":
            path_key = path_key.casefold()
        if path_key in seen_paths:
            raise EngineSelectionError(
                f"Duplicate G2Lex file path: {canonical_path}",
                code="pronunciation.duplicate_source",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )
        seen_paths.add(path_key)

        inspection = inspect_g2lex_file(canonical_path, engine=engine_id)
        if not inspection.valid:
            raise EngineSelectionError(
                inspection.reason or f"G2Lex file {canonical_path} is invalid",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )
        if inspection.compatible is False:
            raise EngineSelectionError(
                inspection.reason or f"G2Lex file {canonical_path} is incompatible",
                code="pronunciation.incompatible_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )

        file_language = _normalize_language(inspection.language or "")
        if not file_language:
            raise EngineSelectionError(
                f"G2Lex file {canonical_path} has no language metadata",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )
        if file_language != requested_language:
            raise EngineSelectionError(
                f"G2Lex file {canonical_path} is for {file_language!r}, "
                f"not {requested_language!r}",
                code="pronunciation.incompatible_language",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )

        encoding = (inspection.phoneme_encoding or "").strip().casefold()
        if not encoding:
            raise EngineSelectionError(
                f"G2Lex file {canonical_path} has no phoneme encoding metadata",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )
        if supported_encodings and encoding not in supported_encodings:
            raise EngineSelectionError(
                f"Engine {engine_id!r} does not support G2Lex encoding {encoding!r}",
                code="pronunciation.incompatible_encoding",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )

        models = inspection.metadata.get("models")
        if (
            target is not None
            and isinstance(models, (tuple, list))
            and models
            and all(isinstance(item, str) for item in models)
            and target not in models
        ):
            raise EngineSelectionError(
                f"G2Lex file {canonical_path} does not support target {target!r}",
                code="pronunciation.incompatible_model",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )

        actual_sha256 = inspection.sha256
        actual_sha_key = _sha256_key(actual_sha256)
        if actual_sha_key is None:
            raise EngineSelectionError(
                f"G2Lex inspection for {canonical_path} has no valid content SHA-256",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )
        expected_sha_key = _sha256_key(expected_sha256)
        if expected_sha256 is not None and expected_sha_key is None:
            raise EngineSelectionError(
                f"G2Lex file reference for {canonical_path} has an invalid SHA-256 pin",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )
        if expected_sha_key is not None and expected_sha_key != actual_sha_key:
            raise EngineSelectionError(
                f"G2Lex file {canonical_path} changed since it was pinned",
                code="pronunciation.changed_content",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )

        actual_logical_sha256 = inspection.logical_sha256
        actual_logical_key = _sha256_key(actual_logical_sha256)
        expected_logical_key = _sha256_key(expected_logical_sha256)
        if expected_logical_sha256 is not None and expected_logical_key is None:
            raise EngineSelectionError(
                f"G2Lex file reference for {canonical_path} has an invalid logical SHA-256 pin",
                code="pronunciation.invalid_file",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )
        if (
            expected_logical_key is not None
            and expected_logical_key != actual_logical_key
        ):
            raise EngineSelectionError(
                f"G2Lex logical content changed since it was pinned: {canonical_path}",
                code="pronunciation.changed_content",
                engine=engine_id,
                target_id=target,
                language=language,
                source=canonical_path.as_posix(),
            )

        pinned.append(
            G2LexFileRef(
                path=inspection.path,
                sha256=actual_sha256 or "",
                logical_sha256=actual_logical_sha256,
                language=file_language,
                phoneme_encoding=encoding,
            )
        )
    return tuple(pinned)


def resolve_pronunciation_options(
    *,
    engine: str,
    language: str,
    target: str | None = None,
    options: Mapping[str, Any] | None = None,
    lexicons: str | Sequence[str] | None = None,
    g2lex_files: Any = None,
    lexicon_data_policy: str | None = None,
) -> dict[str, Any]:
    """Return canonical pronunciation options without mutating caller inputs."""
    engine_id = normalize_engine_id(engine)
    if options is not None and not isinstance(options, Mapping):
        raise _pronunciation_error(
            "Pronunciation options must be a mapping",
            code="pronunciation.invalid_option",
            engine=engine_id,
            language=language,
            target=target,
            source="options",
        )
    result = dict(options or {})

    generic_lexicons_raw = result.get("lexicons")
    generic_lexicons = (
        None
        if generic_lexicons_raw is None
        else _normalize_lexicon_selectors(
            generic_lexicons_raw,
            engine=engine_id,
            language=language,
            target=target,
        )
    )
    dedicated_lexicons = (
        None
        if lexicons is None
        else _normalize_lexicon_selectors(
            lexicons,
            engine=engine_id,
            language=language,
            target=target,
        )
    )
    if (
        dedicated_lexicons is not None
        and generic_lexicons is not None
        and dedicated_lexicons != generic_lexicons
    ):
        raise _pronunciation_error(
            "Dedicated lexicons conflict with options['lexicons']",
            code="pronunciation.conflicting_options",
            engine=engine_id,
            language=language,
            target=target,
            source="lexicons",
        )
    effective_lexicons = (
        dedicated_lexicons if dedicated_lexicons is not None else generic_lexicons
    )

    generic_policy = result.get("lexicon_data_policy")
    if generic_policy is not None and not isinstance(generic_policy, str):
        raise _pronunciation_error(
            "lexicon_data_policy must be 'auto' or 'installed-only'",
            code="pronunciation.invalid_policy",
            engine=engine_id,
            language=language,
            target=target,
            source="lexicon_data_policy",
        )
    if (
        lexicon_data_policy is not None
        and generic_policy is not None
        and lexicon_data_policy != generic_policy
    ):
        raise _pronunciation_error(
            "Dedicated lexicon_data_policy conflicts with options['lexicon_data_policy']",
            code="pronunciation.conflicting_options",
            engine=engine_id,
            language=language,
            target=target,
            source="lexicon_data_policy",
        )
    effective_policy = (
        lexicon_data_policy if lexicon_data_policy is not None else generic_policy
    )
    if effective_policy is not None and effective_policy not in {
        "auto",
        "installed-only",
    }:
        raise _pronunciation_error(
            "lexicon_data_policy must be 'auto' or 'installed-only'",
            code="pronunciation.invalid_policy",
            engine=engine_id,
            language=language,
            target=target,
            source="lexicon_data_policy",
        )

    generic_files_raw = result.get("g2lex_files")
    generic_files = (
        None
        if generic_files_raw is None
        else pin_g2lex_files(
            generic_files_raw,
            engine=engine_id,
            language=language,
            target=target,
        )
    )
    dedicated_files = (
        None
        if g2lex_files is None
        else pin_g2lex_files(
            g2lex_files,
            engine=engine_id,
            language=language,
            target=target,
        )
    )
    if (
        dedicated_files is not None
        and generic_files is not None
        and tuple(item.to_dict() for item in dedicated_files)
        != tuple(item.to_dict() for item in generic_files)
    ):
        raise _pronunciation_error(
            "Dedicated g2lex_files conflict with options['g2lex_files']",
            code="pronunciation.conflicting_options",
            engine=engine_id,
            language=language,
            target=target,
            source="g2lex_files",
        )
    effective_files = dedicated_files if dedicated_files is not None else generic_files

    if effective_lexicons is not None or effective_policy is not None:
        adapter = get_adapter(engine_id)
        if not adapter.capabilities().supports_lexicons:
            raise _pronunciation_error(
                f"Engine {engine_id!r} does not support pronunciation lexicons",
                code="pronunciation.unsupported_capability",
                engine=engine_id,
                language=language,
                target=target,
                source="lexicons",
            )

    if effective_lexicons is None:
        result.pop("lexicons", None)
    else:
        result["lexicons"] = list(effective_lexicons)
    if effective_files is None:
        result.pop("g2lex_files", None)
    else:
        result["g2lex_files"] = [item.to_dict() for item in effective_files]
    if effective_policy is None:
        result.pop("lexicon_data_policy", None)
    else:
        result["lexicon_data_policy"] = effective_policy
    return result


def _normalize_lexicon_selectors(
    value: Any,
    *,
    engine: str,
    language: str,
    target: str | None,
) -> tuple[str, ...]:
    if isinstance(value, str):
        entries = (value,)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        entries = tuple(value)
    else:
        raise _pronunciation_error(
            "lexicons must be a selector or ordered sequence of selectors",
            code="pronunciation.invalid_selector",
            engine=engine,
            language=language,
            target=target,
            source="lexicons",
        )

    normalized: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str) or not entry.strip():
            raise _pronunciation_error(
                "Lexicon selectors must be non-empty strings",
                code="pronunciation.invalid_selector",
                engine=engine,
                language=language,
                target=target,
                source="lexicons",
            )
        selector = entry.strip()
        key = selector.casefold()
        if key in seen:
            raise _pronunciation_error(
                f"Duplicate lexicon selector: {selector}",
                code="pronunciation.duplicate_source",
                engine=engine,
                language=language,
                target=target,
                source=selector,
            )
        seen.add(key)
        normalized.append(selector)
    return tuple(normalized)


def _pronunciation_error(
    message: str,
    *,
    code: str,
    engine: str,
    language: str,
    target: str | None,
    source: str,
) -> EngineSelectionError:
    return EngineSelectionError(
        message,
        code=code,
        engine=engine,
        language=language,
        target_id=target,
        source=source,
    )


def _normalize_language(value: str) -> str:
    return value.strip().casefold().replace("_", "-")


def _sha256_key(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    key = value.strip().casefold().removeprefix("sha256:")
    if len(key) != 64 or any(character not in "0123456789abcdef" for character in key):
        return None
    return key


def _catalog_availability(catalog: Any) -> bool | None:
    value = _catalog_field(catalog, "catalog_available")
    if not isinstance(value, bool):
        value = _catalog_field(catalog, "available")
    return value if isinstance(value, bool) else None


def _catalog_diagnostics(catalog: Any) -> tuple[str, ...]:
    raw = _catalog_field(catalog, "diagnostics")
    if not isinstance(raw, (tuple, list)):
        return ()
    return tuple(item for item in raw if isinstance(item, str))


def _catalog_provenance(catalog: Any) -> dict[str, Any] | None:
    fields = ("source", "provider", "preference", "revision", "version")
    values: dict[str, Any] = {}
    for name in fields:
        value = _catalog_field(catalog, name)
        if isinstance(value, Path):
            value = value.as_posix()
        if isinstance(value, (str, bool, int, float)):
            values[name] = value
    return values or None


def _catalog_field(catalog: Any, name: str) -> Any:
    if isinstance(catalog, Mapping):
        return catalog.get(name)
    return getattr(catalog, name, None)


def inspect_pronunciation_stack(
    binding: Mapping[str, Any], *, language: str
) -> PronunciationStack:
    """Inspect an engine-confirmed pronunciation stack for one profile binding."""
    engine_value = binding.get("renderer")
    if not isinstance(engine_value, str) or not engine_value.strip():
        return PronunciationStack(
            engine="unknown",
            language=language,
            target=None,
            sources=(),
            unresolved=True,
            diagnostics=("Binding has no renderer engine id",),
        )

    try:
        engine = normalize_engine_id(engine_value)
    except (TypeError, ValueError) as exc:
        return PronunciationStack(
            engine=engine_value,
            language=language,
            target=None,
            sources=(),
            unresolved=True,
            diagnostics=(str(exc),),
        )
    target_value = binding.get("target_id")
    target = target_value if isinstance(target_value, str) else None
    options = binding.get("options", {})
    if not isinstance(options, Mapping):
        return _unresolved_pronunciation_stack(
            engine, language, target, "Binding options must be a mapping"
        )

    try:
        adapter = get_adapter(engine)
    except (
        EngineError,
        ImportError,
        ProfileError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        return _unresolved_pronunciation_stack(engine, language, target, str(exc))
    reader = getattr(adapter, "pronunciation_stack", None)
    if not callable(reader):
        return _unresolved_pronunciation_stack(
            engine,
            language,
            target,
            "Engine does not expose pronunciation-stack inspection",
        )

    try:
        report = reader(
            language=language,
            target_id=target or "unknown",
            options=options,
        )
    except (
        EngineError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        return _unresolved_pronunciation_stack(engine, language, target, str(exc))
    if not isinstance(report, Mapping):
        return _unresolved_pronunciation_stack(
            engine,
            language,
            target,
            "Engine returned an invalid pronunciation-stack report",
        )
    return _pronunciation_stack_from_report(engine, language, target, report)


def _pronunciation_stack_from_report(
    engine: str,
    language: str,
    target: str | None,
    report: Mapping[str, Any],
) -> PronunciationStack:
    local_records, invalid_local_records = _stack_records(report, "local_g2lex")
    named_records, invalid_named_records = _stack_records(report, "named_lexicons")
    raw_precedence = report.get("precedence")
    if isinstance(raw_precedence, Sequence) and not isinstance(
        raw_precedence, (str, bytes)
    ):
        precedence = tuple(
            item for item in raw_precedence if isinstance(item, str) and item.strip()
        )
        precedence_valid = len(precedence) == len(raw_precedence)
        if not precedence_valid:
            precedence = ()
    else:
        precedence = ()
        precedence_valid = False
    catalog_available = report.get("lexicon_catalog_available")
    catalog_error = report.get("lexicon_catalog_error")
    diagnostics: list[str] = []
    if isinstance(report.get("diagnostics"), Sequence) and not isinstance(
        report.get("diagnostics"), (str, bytes)
    ):
        diagnostics.extend(
            item for item in report["diagnostics"] if isinstance(item, str)
        )
    if catalog_available is False and isinstance(catalog_error, str) and catalog_error:
        diagnostics.append(catalog_error)
    if not precedence_valid or not precedence:
        diagnostics.append("Engine did not provide a complete pronunciation precedence")
    if invalid_local_records or invalid_named_records:
        diagnostics.append("Engine returned malformed pronunciation source records")

    locals_by_index = {
        index: _local_stack_source(record)
        for index, record in enumerate(local_records, start=1)
    }
    named_by_selector = {
        selector.casefold(): _named_stack_source(
            record, catalog_available, catalog_error
        )
        for record in named_records
        if (selector := record.get("selector")) and isinstance(selector, str)
    }
    sources: list[PronunciationStackSource] = []
    source_unresolved = False
    if precedence_valid and precedence:
        for label in precedence:
            folded = label.casefold()
            local_index = _local_stack_index(label)
            if local_index is not None:
                source = locals_by_index.get(local_index)
                if source is None:
                    diagnostics.append(
                        f"Precedence references missing local source: {label}"
                    )
                    source_unresolved = True
                    continue
                sources.append(source)
                source_unresolved = source_unresolved or source.status == "unknown"
                continue
            named = named_by_selector.get(folded)
            if named is not None:
                sources.append(named)
                source_unresolved = source_unresolved or named.status == "unknown"
                continue
            if folded == "request-local ipa spans":
                sources.append(
                    PronunciationStackSource(
                        kind="request_local",
                        status="conditional",
                        selector=label,
                        selected=False,
                    )
                )
                continue
            if "heteronym" in folded and ("rule" in folded or "context" in folded):
                sources.append(
                    PronunciationStackSource(
                        kind="contextual_rules",
                        status="conditional",
                        selector=label,
                    )
                )
                continue
            fallback_name = _stack_fallback_name(report)
            if "fallback" in folded or (
                fallback_name and folded == fallback_name.casefold()
            ):
                sources.append(
                    PronunciationStackSource(
                        kind="fallback",
                        status="available",
                        selector=fallback_name or label,
                        effective=True,
                    )
                )
                continue
            sources.append(
                PronunciationStackSource(
                    kind="engine",
                    status="unknown",
                    selector=label,
                )
            )
            source_unresolved = True

    fallback_names = _stack_fallback_names(report)
    reported_target = report.get("target_id")
    if (
        target is None
        and isinstance(reported_target, str)
        and reported_target != "unknown"
    ):
        target = reported_target
    unresolved = (
        report.get("unresolved") is True
        or catalog_available is False
        or not precedence_valid
        or not precedence
        or invalid_local_records
        or invalid_named_records
        or source_unresolved
    )
    return PronunciationStack(
        engine=engine,
        language=language,
        target=target,
        sources=tuple(sources),
        precedence=precedence,
        fallback=fallback_names,
        unresolved=unresolved,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


def _unresolved_pronunciation_stack(
    engine: str, language: str, target: str | None, diagnostic: str
) -> PronunciationStack:
    return PronunciationStack(
        engine=engine,
        language=language,
        target=target,
        sources=(),
        unresolved=True,
        diagnostics=(diagnostic,),
    )


def _stack_records(
    report: Mapping[str, Any], key: str
) -> tuple[tuple[Mapping[str, Any], ...], bool]:
    value = report.get(key, ())
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return (), value is not None
    records = tuple(item for item in value if isinstance(item, Mapping))
    return records, len(records) != len(value)


def _local_stack_source(record: Mapping[str, Any]) -> PronunciationStackSource:
    status = _stack_text(record.get("status")) or "unknown"
    effective = record.get("effective")
    if not isinstance(effective, bool):
        effective = (
            True
            if status == "valid"
            else False
            if status
            in {
                "missing",
                "invalid",
                "invalid-pin",
                "changed",
                "incompatible",
            }
            else None
        )
    error = record.get("error")
    diagnostics = (error,) if isinstance(error, str) and error else ()
    return PronunciationStackSource(
        kind="local_g2lex",
        status=status,
        path=_stack_text(record.get("path")),
        sha256=_stack_text(record.get("sha256"))
        or _stack_text(record.get("current_sha256")),
        logical_sha256=_stack_text(record.get("logical_sha256"))
        or _stack_text(record.get("current_logical_sha256")),
        selected=_stack_selected(record),
        effective=effective,
        diagnostics=diagnostics,
    )


def _named_stack_source(
    record: Mapping[str, Any],
    catalog_available: Any,
    catalog_error: Any,
) -> PronunciationStackSource:
    selector = _stack_text(record.get("selector"))
    available = record.get("available")
    installed = record.get("installed")
    model_support = record.get("model_support")
    support = (
        model_support.casefold() if isinstance(model_support, str) else model_support
    )
    if available is False:
        status = "unknown" if catalog_available is False else "unavailable"
    elif available is not True:
        status = "unknown"
    elif support in {False, "unsupported", "incompatible"}:
        status = "incompatible"
    elif installed is False:
        status = "not-installed"
    elif installed is True and support in {True, "supported", "compatible"}:
        status = "available"
    else:
        status = "unknown"

    effective = record.get("effective")
    if not isinstance(effective, bool):
        if status in {"unavailable", "incompatible"}:
            effective = False
        elif status == "available":
            effective = True
        else:
            effective = None
    diagnostics: list[str] = []
    reason = record.get("compatibility_reason")
    if isinstance(reason, str) and reason:
        diagnostics.append(reason)
    if (
        status == "unknown"
        and catalog_available is False
        and isinstance(catalog_error, str)
    ):
        diagnostics.append(catalog_error)
    return PronunciationStackSource(
        kind="named_lexicon",
        status=status,
        selector=selector,
        asset_id=_stack_text(record.get("asset_id")),
        sha256=_stack_text(record.get("content_sha256"))
        or _stack_text(record.get("sha256")),
        logical_sha256=_stack_text(record.get("logical_sha256")),
        selected=_stack_selected(record),
        effective=effective,
        diagnostics=tuple(diagnostics),
    )


def _local_stack_index(label: str) -> int | None:
    prefix = "local g2lex file "
    folded = label.casefold()
    if folded == "local g2lex":
        return 1
    if not folded.startswith(prefix):
        return None
    try:
        index = int(folded[len(prefix) :])
    except ValueError:
        return None
    return index if index > 0 else None


def _stack_selected(record: Mapping[str, Any]) -> bool:
    selected = record.get("selected")
    return selected if isinstance(selected, bool) else True


def _stack_text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _stack_fallback_name(report: Mapping[str, Any]) -> str | None:
    value = report.get("g2p_fallback")
    return value if isinstance(value, str) and value else None


def _stack_fallback_names(report: Mapping[str, Any]) -> tuple[str, ...]:
    value = report.get("fallback")
    if isinstance(value, str) and value:
        return (value,)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(item for item in value if isinstance(item, str) and item)
    fallback = _stack_fallback_name(report)
    return (fallback,) if fallback is not None else ()


__all__ = [
    "discover_lexicons",
    "inspect_g2lex_file",
    "inspect_lexicon",
    "inspect_pronunciation_stack",
    "pin_g2lex_files",
    "resolve_pronunciation_options",
]
