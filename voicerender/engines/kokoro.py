"""Request-centric PyKokoro adapter."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
import platform
import re
from collections.abc import Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..audio_artifacts import AUDIO_ARTIFACT_POLICY_ID
from ..errors import (
    EmptySpeechTextError,
    EngineBackendError,
    EngineError,
    EngineSelectionError,
    EngineSynthesisError,
    InvalidEngineLanguageError,
    InvalidEngineModelError,
    InvalidEngineOptionError,
    InvalidEngineVoiceError,
    InvalidSpeechRequestError,
    SpeechRequestTooLongError,
    UnsupportedSynthesisFeatureError,
)
from ..models import ModelDiscoveryError
from ..voice_sources import (
    normalize_voice_source,
    resolve_reference_audio,
    validate_voice_source,
    voice_source_identity,
)
from .api_probe import EngineApiProbe, probe_public_api
from .base import (
    PCM_RANGE_POLICY,
    EngineCapabilities,
    EngineOption,
    EngineSelection,
    PronunciationSpan,
    RenderedSpeech,
    RenderProfileFragment,
    RequestMeasure,
    SayAsSpan,
    SpeechRequest,
    SpeechToken,
    SpeechWordTiming,
    adapt_pcm_full_scale,
    distribution_version,
    validate_rendered_speech,
    voice_level_metadata,
)
from .catalog import SynthesisTarget, TargetVoice
from .metadata import language_base, normalize_language_key
from .profiles import make_renderprofile_fragment
from .registry import normalize_engine_id

logger = logging.getLogger(__name__)


_PYKOKORO_MINIMUM_VERSION = "0.10.14"
PYKOKORO_REQUIRED = f">={_PYKOKORO_MINIMUM_VERSION},<0.11"
PYKOKORO_REQUEST_API_VERSION = 2
_DISCOVERY_PREFERENCES = {"auto", "github", "huggingface", "upstream"}


def validate_discovery_preference(preference: str) -> str:
    if preference not in _DISCOVERY_PREFERENCES:
        choices = ", ".join(sorted(_DISCOVERY_PREFERENCES))
        raise ModelDiscoveryError(
            f"Unknown discovery preference {preference!r}; choose {choices}.",
            code="pykokoro.invalid_options",
        )
    return preference


def _version_supported(version: str) -> bool:
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", version)
    if match is None:
        return False
    major, minor = int(match.group(1)), int(match.group(2))
    patch = int(match.group(3) or 0)
    minimum = tuple(int(part) for part in _PYKOKORO_MINIMUM_VERSION.split("."))
    return (major, minor, patch) >= minimum and (major, minor) == (0, 10)


def _package_metadata() -> str | None:
    try:
        return importlib.metadata.version("pykokoro")
    except importlib.metadata.PackageNotFoundError:
        return None


def _pykokoro_module() -> tuple[Any, str, str | None]:
    try:
        import pykokoro
    except Exception as exc:
        raise ModelDiscoveryError(
            f"Unable to import PyKokoro for model discovery: {exc}",
            code="pykokoro.import_failed",
            distribution_version=_package_metadata(),
        ) from exc
    module_version = str(getattr(pykokoro, "__version__", "unknown"))
    return pykokoro, module_version, _package_metadata()


_PRESERVE_SILENCE_OUTPUT_POLICY_ERROR = (
    "PyKokoro preserve-silence audio output policy is required by VoiceRender but is "
    "not supported by the installed PyKokoro version."
)
_SAY_AS_CHARACTERS_SEMANTICS_ERROR = (
    "Kokoro engine is unavailable: installed PyKokoro advertises "
    "say_as=characters but does not provide character-semantics contract v1. "
    "Upgrade PyKokoro to >=0.10.14."
)


def _supports_preserve_silence_audio_output_policy(module: Any) -> bool:
    policy_type = getattr(module, "AudioOutputPolicy", None)
    preserve_silence_policy = getattr(policy_type, "PRESERVE_SILENCE", None)
    config_type = getattr(module, "SynthesisConfig", None)
    if (
        getattr(preserve_silence_policy, "value", None) != "preserve_silence"
        or config_type is None
    ):
        return False
    parameters: Mapping[str, Any] = {}
    try:
        parameters = inspect.signature(config_type).parameters
    except (TypeError, ValueError):
        pass
    return "audio_output_policy" in parameters or "audio_output_policy" in getattr(
        config_type, "__annotations__", {}
    )


def _require_preserve_silence_audio_output_policy(
    module: Any, selection: EngineSelection
) -> Any:
    if not _supports_preserve_silence_audio_output_policy(module):
        raise EngineBackendError(
            _PRESERVE_SILENCE_OUTPUT_POLICY_ERROR,
            code="pykokoro.preserve_silence_output_policy_unsupported",
            engine="kokoro",
            target_id=selection.target_id,
        )
    return module.AudioOutputPolicy.PRESERVE_SILENCE


def _pykokoro_discovery() -> Any:
    pykokoro, version, distribution_version = _pykokoro_module()
    module_path = getattr(pykokoro, "__file__", None)
    if not _version_supported(version):
        raise ModelDiscoveryError(
            "Installed PyKokoro does not support VoiceRender's model-discovery contract "
            f"(module version: {version}; distribution version: {distribution_version or 'unknown'}; "
            f"required: {PYKOKORO_REQUIRED}).",
            code="pykokoro.version_unsupported",
            installed_version=version,
            distribution_version=distribution_version,
            module_version=version,
            module_path=str(module_path) if module_path else None,
        )
    try:
        discovery = pykokoro.discover_models
    except AttributeError as exc:
        raise ModelDiscoveryError(
            "Installed PyKokoro does not provide the model-discovery API required by "
            f"VoiceRender 0.1.0 (module version: {version}; distribution version: "
            f"{distribution_version or 'unknown'}; module: {module_path or 'unknown'}; "
            f"required: {PYKOKORO_REQUIRED} with discover_models).",
            code="pykokoro.discovery_api_missing",
            installed_version=version,
            distribution_version=distribution_version,
            module_version=version,
            module_path=str(module_path) if module_path else None,
        ) from exc
    except (ImportError, ModuleNotFoundError) as exc:
        missing = getattr(exc, "name", None)
        detail = f" (missing dependency: {missing})" if missing else ""
        raise ModelDiscoveryError(
            f"PyKokoro's public discovery API could not be imported{detail}: {exc}",
            code="pykokoro.discovery_api_import_failed",
            installed_version=version,
            distribution_version=distribution_version,
            module_version=version,
            module_path=str(module_path) if module_path else None,
            missing_dependency=missing,
        ) from exc
    except Exception as exc:
        raise ModelDiscoveryError(
            f"PyKokoro's public discovery API could not be imported: {exc}",
            code="pykokoro.discovery_api_import_failed",
            installed_version=version,
            distribution_version=distribution_version,
            module_version=version,
            module_path=str(module_path) if module_path else None,
        ) from exc
    if not callable(discovery):
        raise ModelDiscoveryError(
            f"Installed PyKokoro exposes a non-callable discover_models value "
            f"(module version: {version}; module: {module_path or 'unknown'}).",
            code="pykokoro.discovery_api_missing",
            installed_version=version,
            distribution_version=distribution_version,
            module_version=version,
            module_path=str(module_path) if module_path else None,
        )
    return discovery


def _registry_error(exc: Exception) -> ModelDiscoveryError:
    message = str(exc) or exc.__class__.__name__
    name = exc.__class__.__name__.lower()
    code = (
        "pykokoro.registry_invalid"
        if "invalid" in name or "schema" in message.lower()
        else "pykokoro.registry_unavailable"
    )
    return ModelDiscoveryError(message, code=code)


def _voice_languages(detail: Any, target_languages: tuple[str, ...]) -> tuple[str, ...]:
    explicit = tuple(getattr(detail, "languages", ()) or ())
    if explicit:
        return tuple(normalize_language_key(item) for item in explicit)

    raw = str(getattr(detail, "language", "") or "")
    normalized = normalize_language_key(raw) if raw else ""
    if not normalized or normalized == "unknown":
        return ()
    if "-" in normalized:
        return (normalized,)

    base = language_base(normalized)
    matched = tuple(item for item in target_languages if language_base(item) == base)
    return matched or (normalized,)


def _target_from_capabilities(capabilities: Any) -> SynthesisTarget:
    languages = tuple(capabilities.languages)
    fallback = languages[0] if languages else "unknown"
    indexed: dict[str, TargetVoice] = {}
    for detail in tuple(getattr(capabilities, "voice_details", ()) or ()):
        name = getattr(detail, "name", None)
        if (
            not isinstance(name, str)
            or name not in capabilities.voices
            or name in indexed
        ):
            raise ValueError(
                f"voice_details contains invalid or duplicate voice {name!r}"
            )
        indexed[name] = TargetVoice(
            id=name,
            gender=str(getattr(detail, "gender", "unknown")),
            language=str(getattr(detail, "language", fallback)),
            locale=str(getattr(detail, "locale", fallback)),
            language_label=str(getattr(detail, "language_label", fallback)),
            languages=_voice_languages(detail, languages),
        )
    voice_details = tuple(
        indexed.get(
            voice,
            TargetVoice(
                id=voice, language=fallback, locale=fallback, language_label=fallback
            ),
        )
        for voice in capabilities.voices
    )
    provider = getattr(capabilities, "provider", None)
    voice_mode = getattr(capabilities, "voice_mode", "static")
    supports_reference = bool(
        getattr(capabilities, "supports_reference_enrollment", False)
    )
    enrollers = tuple(
        {
            "id": str(getattr(item, "id", "")),
            "kind": str(getattr(item, "kind", "")),
            "transcript_required": bool(getattr(item, "transcript_required", False)),
            "min_seconds": getattr(item, "min_seconds", None),
            "max_seconds": getattr(item, "max_seconds", None),
            "recommended_seconds": getattr(item, "recommended_seconds", None),
            "output_format": getattr(item, "output_format", None),
        }
        for item in tuple(getattr(capabilities, "voice_enrollers", ()) or ())
    )
    supports_enrollment = bool(
        getattr(capabilities, "supports_voice_enrollment", False) or enrollers
    )
    target_capabilities = {"pronunciation_overrides", "lexicons"}
    if capabilities.voices:
        target_capabilities.add("named_voices")
    if supports_reference:
        target_capabilities.add("reference_voice")
    if supports_enrollment:
        target_capabilities.add("voice_enrollment")
    return SynthesisTarget(
        engine=normalize_engine_id(getattr(capabilities, "engine", "kokoro")),
        id=capabilities.model_id,
        display_name=capabilities.model_id,
        languages=languages,
        status=capabilities.status,
        runtime_available=capabilities.runtime_available,
        sample_rate=getattr(capabilities, "sample_rate", None),
        voices=tuple(capabilities.voices),
        voice_details=voice_details,
        default_voice=capabilities.default_voice,
        qualities=tuple(capabilities.qualities),
        aliases=getattr(capabilities, "aliases", ()),
        capabilities=frozenset(target_capabilities),
        metadata={
            "source": capabilities.source,
            "g2p_backend": capabilities.g2p_backend,
            "frontend": capabilities.frontend,
            "lexicons": capabilities.lexicons,
            "experimental": capabilities.experimental,
            "redistribution_allowed": capabilities.redistribution_allowed,
            "distribution_id": getattr(capabilities, "distribution_id", None),
            "provider": provider,
            "distribution_provider": getattr(
                capabilities, "distribution_provider", provider
            ),
            "sample_rate": getattr(capabilities, "sample_rate", None),
            "max_tokens": getattr(capabilities, "max_tokens", None),
            "voice_mode": voice_mode,
            "supports_reference_enrollment": supports_reference,
            "supports_voice_enrollment": supports_enrollment,
            "voice_enrollers": enrollers,
            "speed_supported": bool(getattr(capabilities, "speed_supported", True)),
        },
    )


def _metadata_enrollers(model: Any) -> tuple[Mapping[str, Any], ...]:
    metadata = getattr(model, "metadata", {})
    if not isinstance(metadata, Mapping):
        return ()
    raw = metadata.get("voice_enrollers", ())
    if not isinstance(raw, (tuple, list)):
        return ()
    return tuple(item for item in raw if isinstance(item, Mapping))


def _supports_inno(model: Any) -> bool:
    return any(
        (item.get("id") == "inno-v0.2" or item.get("kind") == "inno")
        and item.get("transcript_required") is False
        for item in _metadata_enrollers(model)
    )


def _normalize_enrollment(raw: Any, model: Any, language: str) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise EngineSelectionError(
            "voice_enrollment must be a table",
            code="pykokoro.invalid_enrollment_options",
        )
    unknown = set(raw) - {"engine", "fmax", "reference_text"}
    if unknown:
        raise EngineSelectionError(
            f"Unknown voice_enrollment option(s): {', '.join(sorted(unknown))}",
            code="pykokoro.invalid_enrollment_options",
            details={"fields": sorted(unknown)},
        )
    requested = raw.get("engine", "auto")
    if requested not in {"auto", "inno", "akinvox"}:
        raise EngineSelectionError(
            "voice_enrollment.engine must be 'auto', 'inno', or 'akinvox'",
            code="pykokoro.invalid_enrollment_options",
        )
    metadata = getattr(model, "metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    voice_mode = metadata.get("voice_mode", "static")
    supports_reference = bool(metadata.get("supports_reference_enrollment"))
    if requested == "auto":
        if voice_mode == "reference":
            requested = "akinvox"
        elif voice_mode == "static" and _supports_inno(model):
            requested = "inno"
        else:
            raise EngineSelectionError(
                f"Target {model.id!r} has no supported reference enrollment engine",
                code="pykokoro.enrollment_not_supported",
                target_id=model.id,
            )

    result: dict[str, Any] = {"engine": requested}
    reference_text = raw.get("reference_text")
    fmax = raw.get("fmax")
    if requested == "inno":
        if voice_mode != "static" or not _supports_inno(model):
            raise EngineSelectionError(
                f"Target {model.id!r} does not advertise an Inno voice enroller",
                code="pykokoro.enrollment_not_supported",
                target_id=model.id,
            )
        if reference_text is not None:
            raise EngineSelectionError(
                "Inno enrollment does not accept reference_text",
                code="pykokoro.reference_text_unsupported",
                target_id=model.id,
            )
        if fmax is not None:
            if (
                isinstance(fmax, bool)
                or not isinstance(fmax, (int, float))
                or not math.isfinite(fmax)
                or fmax <= 0
            ):
                raise EngineSelectionError(
                    "Inno fmax must be a finite positive number",
                    code="pykokoro.invalid_enrollment_options",
                    target_id=model.id,
                )
            result["fmax"] = float(fmax)
        return result

    if voice_mode != "reference" or not supports_reference:
        raise EngineSelectionError(
            f"Target {model.id!r} does not support AkinVox reference enrollment",
            code="pykokoro.reference_not_supported",
            target_id=model.id,
        )
    if fmax is not None:
        raise EngineSelectionError(
            "fmax is only supported for Inno enrollment",
            code="pykokoro.invalid_enrollment_options",
            target_id=model.id,
        )
    if not isinstance(reference_text, str) or not reference_text.strip():
        raise EngineSelectionError(
            "AkinVox enrollment requires non-empty reference_text",
            code="pykokoro.reference_text_required",
            target_id=model.id,
        )
    if language_base(language) != "en":
        raise EngineSelectionError(
            "AkinVox reference enrollment currently supports English only",
            code="pykokoro.reference_text_invalid_language",
            target_id=model.id,
            language=language,
        )
    result["reference_text"] = reference_text
    return result


_KOKORO_SHORT_SENTENCE_MODES = frozenset({"off", "wrap", "phrase", "randomized-phrase"})
_SHORT_SENTENCE_FIELDS = frozenset(
    {
        "enabled",
        "resolve_mode",
        "min_phoneme_length",
        "phoneme_pretext",
        "phrase_fallback_tries",
    }
)
_VOICE_LEVEL_FIELDS = frozenset({"mode", "gain_db"})


def _invalid_kokoro_option(message: str) -> InvalidEngineOptionError:
    return InvalidEngineOptionError(message, code="pykokoro.invalid_options")


def _normalize_short_sentence(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value not in _KOKORO_SHORT_SENTENCE_MODES:
            raise _invalid_kokoro_option(
                "short_sentence must be 'off', 'wrap', 'phrase', 'randomized-phrase', or a table"
            )
        config: dict[str, Any] = {
            "enabled": value != "off",
            "resolve_mode": "randomized-phrase" if value == "off" else value,
        }
    elif isinstance(value, Mapping):
        unknown = set(value) - _SHORT_SENTENCE_FIELDS
        if unknown:
            raise _invalid_kokoro_option(
                f"Unknown short_sentence option(s): {', '.join(sorted(map(str, unknown)))}"
            )
        config = {"enabled": value.get("enabled", True)}
        config["resolve_mode"] = value.get("resolve_mode", "randomized-phrase")
        config["min_phoneme_length"] = value.get("min_phoneme_length", 30)
        config["phoneme_pretext"] = value.get("phoneme_pretext", "—")
        config["phrase_fallback_tries"] = value.get("phrase_fallback_tries", 1)
    else:
        raise _invalid_kokoro_option(
            "short_sentence must be a mode string, table, or None"
        )

    config.setdefault("min_phoneme_length", 30)
    config.setdefault("phoneme_pretext", "—")
    config.setdefault("phrase_fallback_tries", 1)
    if not isinstance(config["enabled"], bool):
        raise _invalid_kokoro_option("short_sentence.enabled must be a boolean")
    mode = config["resolve_mode"]
    if not isinstance(mode, str) or mode not in _KOKORO_SHORT_SENTENCE_MODES - {"off"}:
        raise _invalid_kokoro_option(
            "short_sentence.resolve_mode must be 'wrap', 'phrase', or 'randomized-phrase'"
        )
    threshold = config["min_phoneme_length"]
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise _invalid_kokoro_option(
            "short_sentence.min_phoneme_length must be a non-negative integer"
        )
    pretext = config["phoneme_pretext"]
    if not isinstance(pretext, str) or not pretext.strip():
        raise _invalid_kokoro_option(
            "short_sentence.phoneme_pretext must be non-empty text"
        )
    retries = config["phrase_fallback_tries"]
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise _invalid_kokoro_option(
            "short_sentence.phrase_fallback_tries must be a non-negative integer"
        )
    return config


def _normalize_voice_level(value: Any) -> dict[str, Any]:
    config: dict[str, Any]
    if value is None:
        config = {"mode": "off"}
    elif isinstance(value, str):
        config = {"mode": value}
    elif isinstance(value, Mapping):
        unknown = set(value) - _VOICE_LEVEL_FIELDS
        if unknown:
            raise _invalid_kokoro_option(
                f"Unknown voice_level option(s): {', '.join(sorted(map(str, unknown)))}"
            )
        config = {"mode": value.get("mode", "off")}
        if "gain_db" in value:
            config["gain_db"] = value["gain_db"]
    else:
        raise _invalid_kokoro_option(
            "voice_level must be 'off', 'calibrated', a table, or None"
        )

    mode = config["mode"]
    if not isinstance(mode, str) or mode not in {"off", "calibrated"}:
        raise _invalid_kokoro_option("voice_level.mode must be 'off' or 'calibrated'")
    gain = config.get("gain_db")
    if gain is not None:
        if isinstance(gain, bool) or not isinstance(gain, (int, float)):
            raise _invalid_kokoro_option(
                "voice_level.gain_db must be a finite number or None"
            )
        try:
            normalized_gain = float(gain)
        except OverflowError:
            normalized_gain = math.inf
        if not math.isfinite(normalized_gain):
            raise _invalid_kokoro_option(
                "voice_level.gain_db must be a finite number or None"
            )
        config["gain_db"] = normalized_gain
    else:
        config.pop("gain_db", None)
    return config


def _normalize_kokoro_options(options: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(options)
    short_sentence = _normalize_short_sentence(normalized.get("short_sentence"))
    if short_sentence is None:
        normalized.pop("short_sentence", None)
    else:
        normalized["short_sentence"] = short_sentence
    normalized["voice_level"] = _normalize_voice_level(normalized.get("voice_level"))
    return normalized


def _normalize_g2lex_file_refs(pykokoro: Any, value: Any) -> tuple[Any, ...] | None:
    if value is None:
        return None
    ref_type = getattr(pykokoro, "G2LexFileRef", None)
    if ref_type is None:
        raise _invalid_kokoro_option(
            "This PyKokoro version does not support local G2Lex files"
        )
    if isinstance(value, (Mapping, ref_type)):
        values = (value,)
    else:
        try:
            values = tuple(value)
        except TypeError as exc:
            raise _invalid_kokoro_option(
                "g2lex_files must be a sequence of file references"
            ) from exc
    refs: list[Any] = []
    for item in values:
        if isinstance(item, ref_type):
            refs.append(item)
            continue
        if not isinstance(item, Mapping):
            raise _invalid_kokoro_option(
                "g2lex_files entries must be tables or G2LexFileRef values"
            )
        path = item.get("path")
        if not isinstance(path, str) or not path.strip():
            raise _invalid_kokoro_option("g2lex_files entries require a non-empty path")
        refs.append(
            ref_type(
                path=path,
                sha256=item.get("sha256"),
                logical_sha256=item.get("logical_sha256"),
            )
        )
    return tuple(refs)


def _g2lex_file_entries(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if (
        isinstance(value, (Mapping, str, Path))
        or getattr(value, "path", None) is not None
    ):
        return (value,)
    try:
        return tuple(value)
    except TypeError:
        return (value,)


def _g2lex_file_field(source: Any, name: str) -> Any:
    return (
        source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
    )


def _sha256_value(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.removeprefix("sha256:").strip().casefold()
    if len(normalized) != 64 or any(
        char not in "0123456789abcdef" for char in normalized
    ):
        return None
    return normalized


def _selector_names(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return ()
    if isinstance(value, str):
        values = (value,)
    else:
        try:
            values = tuple(value)
        except TypeError:
            return ()
    if not all(isinstance(item, str) for item in values):
        return ()
    return tuple(item.strip() for item in values)


def _reference_text_digest(enrollment: Mapping[str, Any]) -> str | None:
    text = enrollment.get("reference_text")
    if not isinstance(text, str):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reference_source_identity(options: Mapping[str, Any]) -> Mapping[str, str] | None:
    source = options.get("voice_source")
    if not isinstance(source, Mapping):
        return None
    return voice_source_identity(source)


def _discover_targets(
    *,
    language: str | None = None,
    offline: bool = False,
    refresh: bool = False,
    preference: str = "auto",
) -> tuple[SynthesisTarget, ...]:
    from ..models import language_matches

    if offline and refresh:
        raise ModelDiscoveryError(
            "--offline and --refresh cannot be combined",
            code="pykokoro.invalid_options",
        )
    preference = validate_discovery_preference(preference)
    try:
        result = _pykokoro_discovery()(
            offline=offline, refresh=refresh, preference=preference
        )
    except ModelDiscoveryError:
        raise
    except Exception as exc:
        raise _registry_error(exc) from exc
    try:
        targets = tuple(_target_from_capabilities(item) for item in result.models)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ModelDiscoveryError(
            f"PyKokoro returned invalid model discovery data: {exc}",
            code="pykokoro.registry_invalid",
        ) from exc
    requested = normalize_language_key(language) if language else None
    if requested is not None:
        targets = tuple(
            item for item in targets if language_matches(requested, item.languages)
        )
    return targets


def _translate_pykokoro_error(
    error: Exception,
    selection: EngineSelection,
    request: SpeechRequest | None = None,
    *,
    opening: bool = False,
    failure_code: str | None = None,
    source: str | None = None,
) -> EngineError:
    import pykokoro

    error_map = (
        ("SynthesisInputTooLongError", SpeechRequestTooLongError),
        ("EmptyTextError", EmptySpeechTextError),
        ("InvalidModelError", InvalidEngineModelError),
        ("InvalidVoiceError", InvalidEngineVoiceError),
        ("InvalidLanguageError", InvalidEngineLanguageError),
        ("InvalidPronunciationError", InvalidSpeechRequestError),
        ("InvalidLinguisticTokensError", InvalidSpeechRequestError),
        ("ConfigurationError", InvalidEngineOptionError),
        ("UnsupportedFeatureError", UnsupportedSynthesisFeatureError),
        ("BackendError", EngineBackendError),
        ("AlignmentError", EngineBackendError),
        ("SynthesisStateError", EngineBackendError),
    )
    error_type: type[EngineError] = EngineBackendError
    for native_name, mapped_type in error_map:
        native_type = getattr(pykokoro, native_name, None)
        if isinstance(native_type, type) and isinstance(error, native_type):
            error_type = mapped_type
            break
    else:
        if opening and isinstance(error, (TypeError, ValueError)):
            error_type = InvalidEngineOptionError
        elif isinstance(error, (TypeError, ValueError)):
            error_type = InvalidSpeechRequestError

    pykokoro_version = distribution_version("pykokoro")
    if pykokoro_version is None:
        module_version = getattr(pykokoro, "__version__", None)
        pykokoro_version = module_version if isinstance(module_version, str) else None
    options = selection.options
    random_seed = options.get("random_seed")
    runtime_details: dict[str, object] = {
        "pykokoro_version": pykokoro_version,
        "onnxvoice_version": distribution_version("onnxvoice"),
        "onnxruntime_version": distribution_version("onnxruntime"),
        "python_version": platform.python_version(),
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "reference_conditioning": isinstance(options.get("voice_source"), Mapping)
        and isinstance(options.get("voice_enrollment"), Mapping),
        "random_seed_configured": random_seed is not None,
        "random_seed": (
            random_seed
            if isinstance(random_seed, int) and not isinstance(random_seed, bool)
            else None
        ),
        "backend_boundary": "pykokoro->onnxvoice",
    }

    context: dict[str, Any] = {
        "engine": "kokoro",
        "engine_version": pykokoro_version,
        "target_id": selection.target_id,
        "language": request.language if request is not None else selection.language,
        "voice": request.voice if request is not None else selection.voice,
        "speaker": request.speaker if request is not None else selection.speaker,
        "request_id": request.id if request is not None else None,
        "native_error_type": type(error).__name__,
    }
    if source is not None:
        context["source"] = source
    if error_type is SpeechRequestTooLongError:
        context.update(
            amount=getattr(error, "token_count", None),
            maximum=getattr(error, "max_tokens", None),
            unit="model_tokens",
            text_length=getattr(
                error, "text_length", len(request.text) if request else None
            ),
            source="pykokoro.measure_request",
        )
    if failure_code is not None and error_type is EngineBackendError:
        context["code"] = failure_code
    details: dict[str, object] = {}
    details.update(runtime_details)
    for attribute, detail_name in (
        ("stage", "native_stage"),
        ("native_error_message", "native_error_message"),
    ):
        try:
            value = getattr(error, attribute, None)
        except Exception:  # noqa: BLE001 - optional diagnostic fields must not block rendering.
            value = None
        if isinstance(value, str):
            details[detail_name] = value

    native_diagnostic = getattr(pykokoro, "error_diagnostic", None)
    if callable(native_diagnostic):
        try:
            diagnostic = native_diagnostic(error)
        except Exception:  # noqa: BLE001 - diagnostics are best-effort.
            diagnostic = None
        if isinstance(diagnostic, Mapping):
            details["native_diagnostic"] = diagnostic
    if details:
        context["details"] = details
    return error_type(str(error), **context)


def _pykokoro_request(
    request: SpeechRequest, module: Any, *, voice: Any | None = None
) -> Any:
    return module.SynthesisRequest(
        id=request.id,
        text=request.text,
        language=request.language,
        voice=voice if voice is not None else request.voice,
        pronunciation_overrides=tuple(
            _pykokoro_override(item, module) for item in request.pronunciation_overrides
        ),
        tokens=tuple(_pykokoro_token(item, module) for item in request.tokens),
        say_as=tuple(_pykokoro_say_as(item, module) for item in request.say_as),
        phonemes=request.whole_request_phonemes,
    )


class PyKokoroEngineSession:
    """Adapt neutral requests to one open KokoroSynthesizer."""

    def __init__(
        self, synthesizer: Any, selection: EngineSelection | None = None
    ) -> None:
        self._synthesizer = synthesizer
        self._selection = selection or EngineSelection(
            engine="kokoro", target_id="unknown", language="und"
        )
        self._enrolled_voices: dict[str, Any] = {}

    def measure(self, request: SpeechRequest) -> RequestMeasure:
        import pykokoro

        maximum = self._selection.metadata.get("max_tokens")
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            maximum = None
        try:
            measured = self._synthesizer.measure_request(
                _pykokoro_request(request, pykokoro), maximum=maximum
            )
        except EngineSynthesisError:
            raise
        except Exception as exc:
            raise _translate_pykokoro_error(
                exc,
                self._selection,
                request,
                source="pykokoro.measure_request",
            ) from exc
        amount = getattr(measured, "amount", None)
        if isinstance(amount, bool) or not isinstance(amount, int):
            raise EngineBackendError(
                "PyKokoro returned an invalid request measurement",
                engine="kokoro",
                target_id=self._selection.target_id,
                request_id=request.id,
                code="pykokoro.measurement_invalid",
            )
        measured_maximum = getattr(measured, "maximum", maximum)
        if (
            isinstance(measured_maximum, bool)
            or not isinstance(measured_maximum, int)
            or measured_maximum <= 0
        ):
            measured_maximum = maximum
        return RequestMeasure(
            fits=amount <= measured_maximum if measured_maximum is not None else None,
            amount=amount,
            maximum=measured_maximum,
            unit="model_tokens",
            source="pykokoro.measure_request",
            details={
                "preflight_detail": (
                    f"audio policy: {AUDIO_ARTIFACT_POLICY_ID}; "
                    "renderer output policy: preserve_silence; "
                    "preserve-silence capability: supported; "
                    "generic silence trim: disabled; "
                    "short-sentence processing: allowed/configured; "
                    "narration-context processing: allowed; "
                    "voice-level processing: allowed/configured"
                )
            },
        )

    def _reference_voice(
        self, language: str
    ) -> tuple[Any | None, Mapping[str, str] | None, str | None]:
        source = self._selection.options.get("voice_source")
        enrollment = self._selection.options.get("voice_enrollment")
        if not isinstance(source, Mapping) or not isinstance(enrollment, Mapping):
            return None, None, None
        source_identity = voice_source_identity(source)
        identity: dict[str, Any] = {
            "engine": enrollment.get("engine"),
            "target_id": self._selection.target_id,
            "language": normalize_language_key(language),
            "voice_source": dict(source_identity),
        }
        transcript_digest = _reference_text_digest(enrollment)
        if transcript_digest is not None:
            identity["reference_text_sha256"] = transcript_digest
        if "fmax" in enrollment:
            identity["fmax"] = enrollment["fmax"]
        cache_key = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        cached = self._enrolled_voices.get(cache_key)
        if cached is not None:
            return cached, source_identity, cache_key

        import pykokoro

        try:
            resolved = resolve_reference_audio(
                source,
                cache_dir=self._selection.options.get("voice_cache_dir"),
                offline=self._selection.offline,
                catalog_paths=self._selection.options.get("voice_catalog_path"),
            )
            engine = enrollment.get("engine")
            enrollment_options = None
            reference_text = None
            if engine == "inno":
                enrollment_options = pykokoro.InnoEnrollmentOptions(
                    fmax=enrollment.get("fmax")
                )
            elif engine == "akinvox":
                reference_text = enrollment.get("reference_text")
            else:
                raise EngineSelectionError(
                    f"Unsupported PyKokoro enrollment engine {engine!r}",
                    code="pykokoro.invalid_enrollment_options",
                    target_id=self._selection.target_id,
                )
            voice = self._synthesizer.enroll_voice(
                resolved.path,
                reference_text,
                engine=engine,
                language=language,
                options=enrollment_options,
            )
        except EngineError:
            raise
        except Exception as exc:
            raise _translate_pykokoro_error(
                exc,
                self._selection,
                failure_code="pykokoro.reference_enrollment_failed",
            ) from exc
        self._enrolled_voices[cache_key] = voice
        return voice, source_identity, cache_key

    def synthesize(self, request: SpeechRequest) -> RenderedSpeech:
        import pykokoro

        voice, source_identity, enrollment_identity = self._reference_voice(
            request.language
        )
        try:
            result = self._synthesizer.synthesize(
                _pykokoro_request(request, pykokoro, voice=voice)
            )
        except EngineSynthesisError:
            raise
        except Exception as exc:
            raise _translate_pykokoro_error(exc, self._selection, request) from exc
        source_audio = np.asarray(result.audio)
        source_frames = int(source_audio.size)
        adaptation = adapt_pcm_full_scale(
            source_audio,
            engine_label="PyKokoro",
        )

        timings = tuple(
            SpeechWordTiming(
                text=item.text,
                char_start=item.char_start,
                char_end=item.char_end,
                start_sample=item.start_sample,
                end_sample=item.end_sample,
            )
            for item in result.word_timings
        )
        applications = tuple(getattr(result, "voice_level_applications", ()) or ())
        short_sentence_mode = result.short_sentence_mode
        if short_sentence_mode is None:
            configured_short_sentence = _normalize_short_sentence(
                self._selection.options.get("short_sentence")
            )
            short_sentence_mode = (
                configured_short_sentence["resolve_mode"]
                if configured_short_sentence and configured_short_sentence["enabled"]
                else "off"
            )
        metadata: dict[str, Any] = {
            "language": result.language,
            "voice": result.voice,
            "phonemes": result.phonemes,
            "token_ids": tuple(result.token_ids),
            "short_sentence_mode": short_sentence_mode,
            "renderer_output_policy": "preserve_silence",
            "pykokoro_returned_frames": source_frames,
            "pcm_range": {
                "policy": PCM_RANGE_POLICY,
                "peak_before_clip": adaptation.peak_before_clip,
                "clipped_samples": adaptation.clipped_samples,
            },
            "voice_level": voice_level_metadata(
                applications[0] if applications else None,
                _normalize_voice_level(self._selection.options.get("voice_level"))[
                    "mode"
                ],
                identity_keys=("key", "calibration_identity"),
                revision_keys=("corpus", "catalog_revision"),
            ),
        }
        if source_identity is not None:
            metadata["reference_voice_identity"] = dict(source_identity)
            metadata["reference_enrollment_identity"] = enrollment_identity
        if result.trace is not None:
            metadata["trace"] = result.trace
        warnings = tuple(result.diagnostics)
        if adaptation.warning:
            warnings += (adaptation.warning,)
        rendered = RenderedSpeech(
            id=result.id,
            audio=adaptation.audio,
            sample_rate=result.sample_rate,
            warnings=warnings,
            word_timings=timings,
            metadata=metadata,
        )
        validated = validate_rendered_speech(
            request,
            rendered,
            engine="kokoro",
            engine_version=distribution_version("pykokoro"),
            target_id=self._selection.target_id,
        )
        adapted_frames = int(np.asarray(validated.audio).size)
        if source_frames != adapted_frames:
            raise EngineBackendError(
                "VoiceRender adapter changed the PyKokoro frame count",
                code="audio.frame_count_changed",
                engine="kokoro",
                target_id=self._selection.target_id,
                request_id=request.id,
                details={
                    "source_frames": source_frames,
                    "adapted_frames": adapted_frames,
                    "stage": "engine_adapter",
                },
            )
        validated.metadata = {
            **validated.metadata,
            "voicerender_adapter_frames": adapted_frames,
        }
        return validated


def _pykokoro_override(item: PronunciationSpan, module: Any) -> Any:
    return module.PronunciationOverride(
        start=item.start,
        end=item.end,
        phonemes=item.phonemes,
        language=item.language,
    )


def _pykokoro_say_as(item: SayAsSpan, module: Any) -> Any:
    return module.SayAsSpan(
        start=item.start,
        end=item.end,
        interpret_as=item.interpret_as,
        format=item.format,
        detail=item.detail,
    )


def _pykokoro_token(item: SpeechToken, module: Any) -> Any:
    return module.LinguisticToken(
        start=item.start,
        end=item.end,
        text=item.text,
        pos=item.pos,
        tag=item.tag,
        lemma=item.lemma,
        language=item.language,
        morph=item.morph,
    )


class PyKokoroEngineAdapter:
    """PyKokoro implementation of VoiceRender's request-oriented engine contract."""

    id = "kokoro"
    package_name = "pykokoro"

    def version(self) -> str | None:
        return distribution_version(self.package_name)

    def probe_api(self) -> EngineApiProbe:
        probe = probe_public_api(
            engine=self.id,
            package=self.package_name,
            required_symbols=(
                "KokoroSynthesizer",
                "SynthesisConfig",
                "SynthesisRequest",
                "PronunciationOverride",
                "SayAsSpan",
                "LinguisticToken",
                "VoiceLevelConfig",
                "SynthesisInputTooLongError",
                "ShortSentenceConfig",
                "RequestMeasure",
                "ReferenceVoice",
                "KokoroVoicePack",
                "InnoEnrollmentOptions",
            ),
            required_methods={
                "KokoroSynthesizer": (
                    "prepare",
                    "measure_request",
                    "enroll_voice",
                    "synthesize",
                    "close",
                ),
            },
            expected_api_version=PYKOKORO_REQUEST_API_VERSION,
            require_explicit_contract=True,
            contract_required_symbols=("REQUEST_API_VERSION", "request_api_contract"),
            contract_required_methods={
                "KokoroSynthesizer": ("measure_request", "enroll_voice"),
            },
        )
        if not probe.compatible:
            return probe
        try:
            import pykokoro

            contract = pykokoro.request_api_contract()
            required = {
                "supports_request_measurement": True,
                "supports_reference_voice": True,
                "supports_voice_enrollment": True,
                "supports_say_as": True,
                "supports_preserve_silence_output_policy": True,
            }
            actual = {
                name: (
                    contract.get(name)
                    if isinstance(contract, Mapping)
                    else getattr(contract, name, None)
                )
                for name in required
            }
            actual["supports_preserve_silence_output_policy"] = (
                _supports_preserve_silence_audio_output_policy(pykokoro)
            )
            mismatches = {
                name: {"expected": expected, "actual": actual[name]}
                for name, expected in required.items()
                if actual[name] is not expected
            }
            say_as_interpretations = (
                contract.get("say_as_interpretations")
                if isinstance(contract, Mapping)
                else getattr(contract, "say_as_interpretations", None)
            )
            if (
                not isinstance(say_as_interpretations, (tuple, list))
                or "characters" not in say_as_interpretations
            ):
                mismatches["say_as_interpretations"] = {
                    "expected": ["characters"],
                    "actual": say_as_interpretations,
                }
            say_as_semantics_version = (
                contract.get("say_as_characters_semantics_version")
                if isinstance(contract, Mapping)
                else getattr(contract, "say_as_characters_semantics_version", None)
            )
            if (
                isinstance(say_as_semantics_version, bool)
                or not isinstance(say_as_semantics_version, int)
                or say_as_semantics_version < 1
            ):
                mismatches["say_as_characters_semantics_version"] = {
                    "expected": ">=1",
                    "actual": say_as_semantics_version,
                }
        except Exception as exc:  # noqa: BLE001 - API probes must fail closed.
            return replace(
                probe,
                compatible=False,
                status="api_probe_failed",
                failed_stage="request_capability_contract",
                failed_symbol="request_api_contract",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
        preserve_silence_output_unsupported = (
            mismatches.get("supports_preserve_silence_output_policy", {}).get("actual")
            is False
        )
        semantic_mismatch = "say_as_characters_semantics_version" in mismatches
        if mismatches:
            return replace(
                probe,
                compatible=False,
                status="api_incompatible",
                failed_stage=(
                    "request_capability_contract"
                    if semantic_mismatch
                    else "request_capabilities"
                ),
                failed_symbol=(
                    "say_as_characters_semantics_version"
                    if semantic_mismatch
                    else "request_api_contract"
                ),
                error_message=(
                    _SAY_AS_CHARACTERS_SEMANTICS_ERROR
                    if semantic_mismatch
                    else (
                        _PRESERVE_SILENCE_OUTPUT_POLICY_ERROR
                        if preserve_silence_output_unsupported
                        else None
                    )
                ),
                details={**dict(probe.details), "capability_mismatches": mismatches},
            )
        return probe

    def compatible_api(self) -> bool:
        return self.probe_api().compatible

    def option_descriptors(
        self, *, target_id: str | None = None
    ) -> Mapping[str, EngineOption]:
        """Describe supported Kokoro options, including structured table fields."""
        del target_id
        return {
            "short_sentence": EngineOption(
                name="short_sentence",
                value_type="string|table",
                default=None,
                choices=("off", "wrap", "phrase", "randomized-phrase"),
                description=(
                    "Opt-in: omitted leaves short-sentence processing off; supply a mode "
                    "shorthand or table to enable it."
                ),
            ),
            "short_sentence.enabled": EngineOption(
                name="short_sentence.enabled",
                value_type="boolean",
                default=True,
                description=(
                    "Conditional default: true when a short_sentence table is present; "
                    "selecting Kokoro alone does not enable short-sentence processing."
                ),
            ),
            "short_sentence.resolve_mode": EngineOption(
                name="short_sentence.resolve_mode",
                value_type="string",
                default="randomized-phrase",
                choices=("wrap", "phrase", "randomized-phrase"),
                description="Default mode within a supplied short_sentence table.",
            ),
            "short_sentence.min_phoneme_length": EngineOption(
                name="short_sentence.min_phoneme_length",
                value_type="integer",
                default=30,
                minimum=0,
                description="Default threshold within a supplied short_sentence table.",
            ),
            "short_sentence.phoneme_pretext": EngineOption(
                name="short_sentence.phoneme_pretext",
                value_type="string",
                default="—",
                description="Default pretext within a supplied short_sentence table.",
            ),
            "short_sentence.phrase_fallback_tries": EngineOption(
                name="short_sentence.phrase_fallback_tries",
                value_type="integer",
                default=1,
                minimum=0,
                description="Default fallback attempts within a supplied short_sentence table.",
            ),
            "voice_level": EngineOption(
                name="voice_level",
                value_type="string|table",
                default="off",
                choices=("off", "calibrated"),
                description="Mode shorthand or table with mode and optional gain_db.",
            ),
            "voice_level.mode": EngineOption(
                name="voice_level.mode",
                value_type="string",
                default="off",
                choices=("off", "calibrated"),
                description="Use the static PyKokoro calibration catalog when calibrated.",
            ),
            "voice_level.gain_db": EngineOption(
                name="voice_level.gain_db",
                value_type="number",
                default=None,
                description="Explicit PyKokoro gain override, including for enrolled voices.",
            ),
            "random_seed": EngineOption(
                name="random_seed",
                value_type="integer",
                default=None,
                description=(
                    "Optional deterministic PyKokoro/OnnxVoice inference seed; "
                    "leave unset to use the backend default."
                ),
            ),
            "lexicons": EngineOption(
                name="lexicons",
                value_type="string|array[string]",
                default=None,
                description="Ordered named pronunciation sources; local G2Lex files precede these sources.",
            ),
            "lexicon_data_policy": EngineOption(
                name="lexicon_data_policy",
                value_type="string",
                default="auto",
                choices=("auto", "installed-only"),
                description="Provisioning policy for named Lexphon lexicons; local files are never installed.",
            ),
            "g2lex_files": EngineOption(
                name="g2lex_files",
                value_type="array[table]",
                default=None,
                description="Ordered, content-pinned local G2Lex files applied before named lexicons.",
            ),
        }

    def capabilities(self) -> EngineCapabilities:
        supports_say_as = self.probe_api().compatible
        return EngineCapabilities(
            id=self.id,
            voice_binding_namespace="kokoro",
            option_names=frozenset(
                {
                    "lexicons",
                    "g2lex_files",
                    "model_source",
                    "quality",
                    "speed",
                    "random_seed",
                    "voice_level",
                    "short_sentence",
                    "g2p_fallback",
                    "lexicon_data_policy",
                    "waveform_validation",
                    "trace",
                    "allow_experimental_frontend",
                    "voice_source",
                    "voice_enrollment",
                    "voice_catalog_path",
                    "voice_cache_dir",
                }
            ),
            supports_named_voices=True,
            supports_reference_voice=True,
            supports_pronunciation_overrides=True,
            supports_say_as=supports_say_as,
            say_as_interpretations=(
                frozenset({"characters"}) if supports_say_as else frozenset()
            ),
            pronunciation_alphabets=frozenset({"ipa"}),
            supports_linguistic_tokens=True,
            supports_whole_request_phonemes=True,
            supports_lexicons=True,
            supports_model_sources=True,
            supports_qualities=True,
            supports_live=True,
            supports_timestamps=True,
            supports_voice_level_calibration=True,
            supports_request_measurement=True,
        )

    def renderprofile_fragment(
        self, selection: EngineSelection
    ) -> RenderProfileFragment:
        return make_renderprofile_fragment(
            self,
            selection,
            token_fields=("span", "pos", "tag"),
            frontend="pykokoro",
            pronunciation="pykokoro.ipa",
            capacity_key="max_tokens",
            capacity_metric="model_tokens",
        )

    def discover(self, request: Any) -> tuple[SynthesisTarget, ...]:
        return _discover_targets(
            language=getattr(request, "language", None),
            offline=getattr(request, "offline", False),
            preference=getattr(request, "preference", "auto"),
            refresh=getattr(request, "refresh", False),
        )

    def discover_lexicons(
        self,
        *,
        language: str | None = None,
        model: str | None = None,
        offline: bool = False,
        refresh: bool = False,
        preference: str = "auto",
    ) -> tuple[tuple[Any, ...], Any]:
        from pykokoro import discover_lexicons

        from ..lexicons import LexiconCatalogEntry

        result = discover_lexicons(
            language=language,
            model_variant=model,
            offline=offline,
            refresh=refresh,
            preference=preference,
        )
        entries = tuple(
            LexiconCatalogEntry(
                selector=item.selector,
                engine=self.id,
                language=item.language,
                locale=item.locale,
                asset_id=item.asset_id,
                data_backend=item.data_backend,
                default=item.default,
                installed=item.installed,
                models=item.models,
                model_support=item.model_support,
                display_name=item.display_name,
                phoneme_encoding=item.phoneme_encoding,
                data_version=item.data_version,
            )
            for item in result.lexicons
        )
        return entries, result

    def inspect_g2lex_file(self, path: str) -> Any:
        """Inspect a local G2Lex file through PyKokoro's public metadata API."""
        import pykokoro

        inspector = getattr(pykokoro, "inspect_g2lex_file", None)
        if not callable(inspector):
            raise InvalidEngineOptionError(
                "Installed PyKokoro does not expose local G2Lex inspection",
                code="pykokoro.g2lex_inspection_unavailable",
            )
        inspection = inspector(path)
        if isinstance(inspection, Mapping):
            if (
                "valid" in inspection
                or "sha256" not in inspection
                or "metadata" not in inspection
            ):
                return inspection
            return {**inspection, "valid": True}
        if not hasattr(inspection, "sha256") or not hasattr(inspection, "metadata"):
            return inspection

        return {
            "valid": getattr(inspection, "valid", True),
            "path": getattr(inspection, "path", path),
            "sha256": inspection.sha256,
            "logical_sha256": getattr(inspection, "logical_sha256", None),
            "metadata": inspection.metadata,
            "language": getattr(inspection, "language", None),
            "phoneme_encoding": getattr(inspection, "phoneme_encoding", None),
            "compatible": getattr(inspection, "compatible", None),
            "reason": getattr(inspection, "reason", None),
            "diagnostics": getattr(inspection, "diagnostics", ()),
        }

    def bind_reference_voice(
        self,
        *,
        target: SynthesisTarget,
        language: str,
        voice_source: Mapping[str, Any],
        transcript: str | None,
        options: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Bind generic clone input to Kokoro's native enrollment configuration."""
        del (
            voice_source
        )  # The normalized source remains bound by create_render_profile.
        bound = dict(options)
        raw_enrollment = bound.get("voice_enrollment")
        if raw_enrollment is None:
            raw_enrollment = {}
        if not isinstance(raw_enrollment, Mapping):
            raise EngineSelectionError(
                "voice_enrollment must be a table",
                code="pykokoro.invalid_enrollment_options",
                target_id=target.id,
            )
        enrollment = dict(raw_enrollment)
        existing = enrollment.get("reference_text")
        if transcript is not None and existing is not None and existing != transcript:
            raise EngineSelectionError(
                "Conflicting transcript supplied in voice_enrollment.reference_text and clone request",
                code="pykokoro.reference_text_conflict",
                target_id=target.id,
            )
        if transcript is not None:
            enrollment["reference_text"] = transcript
        bound["voice_enrollment"] = _normalize_enrollment(enrollment, target, language)
        return bound

    def resolve(self, request: Any) -> tuple[EngineSelection, tuple[Any, ...]]:
        options = dict(getattr(request, "options", {}) or {})
        options.update(dict(getattr(request, "engine_options", {}) or {}))
        try:
            options = _normalize_kokoro_options(options)
        except InvalidEngineOptionError:
            # Keep invalid input available for structured validation diagnostics.
            pass
        target_id = (
            getattr(request, "target_id", None)
            or options.get("model_variant")
            or "v1.0"
        )
        language = getattr(request, "language", "en-us")
        voice = getattr(request, "voice", None)
        speaker = getattr(request, "speaker", None)
        offline = bool(getattr(request, "offline", False))
        refresh = bool(getattr(request, "refresh", False))
        if "voice_source" in options:
            try:
                if voice is not None or speaker is not None:
                    raise EngineSelectionError(
                        "A reference voice source cannot be combined with a named voice or speaker",
                        code="pykokoro.reference_voice_binding_conflict",
                    )
                source = normalize_voice_source(
                    options["voice_source"], allow_named=False
                )
                options["voice_source"] = source.as_mapping()
                from ..models import ModelDiscoveryError, get_model_info

                try:
                    model, _ = get_model_info(
                        target_id,
                        offline=offline,
                        engine=self.id,
                        refresh=refresh,
                        preference=options.get("model_source", "auto"),
                    )
                except (ModelDiscoveryError, ImportError, OSError, ValueError):
                    pass
                else:
                    options["voice_enrollment"] = _normalize_enrollment(
                        options.get("voice_enrollment"), model, language
                    )
            except EngineError:
                # validate_selection returns structured diagnostics for invalid bindings.
                pass
        return (
            EngineSelection(
                engine=self.id,
                target_id=target_id,
                language=language,
                voice=voice,
                speaker=speaker,
                options=options,
                offline=offline,
                refresh=refresh,
            ),
            (),
        )

    def validate_selection(self, selection: EngineSelection) -> tuple[Any, ...]:
        from ..models import ModelDiscoveryError, get_model_info, language_matches
        from .base import EngineDiagnostic

        try:
            model, _ = get_model_info(
                selection.target_id,
                offline=selection.offline,
                engine=self.id,
                refresh=selection.refresh,
                preference=selection.options.get("model_source", "auto"),
            )
        except (ModelDiscoveryError, ImportError, OSError, ValueError) as exc:
            return (
                EngineDiagnostic(
                    code="pykokoro.model_not_found",
                    severity="error",
                    message=f"PyKokoro target {selection.target_id!r} was not found: {exc}",
                    field="render.target.id",
                ),
            )
        diagnostics: list[Any] = []
        try:
            _normalize_kokoro_options(selection.options)
        except InvalidEngineOptionError as exc:
            diagnostics.append(
                EngineDiagnostic(
                    code=exc.code,
                    severity="error",
                    message=str(exc),
                    field="render.options",
                )
            )
        diagnostics.extend(self._pronunciation_diagnostics(selection))
        if not language_matches(selection.language, model.languages):
            diagnostics.append(
                EngineDiagnostic(
                    code="pykokoro.language_incompatible",
                    severity="error",
                    message=f"Target {selection.target_id!r} does not support {selection.language!r}.",
                    field="render.target.language",
                )
            )
        if selection.voice is not None and selection.voice not in model.voices:
            diagnostics.append(
                EngineDiagnostic(
                    code="pykokoro.voice_unavailable",
                    severity="error",
                    message=f"Voice {selection.voice!r} is not available on {selection.target_id!r}.",
                    field="render.target.voice",
                )
            )
        if "voice_source" not in selection.options and selection.speaker is None:
            effective_voice = selection.voice or model.default_voice
            detail = next(
                (item for item in model.voice_details if item.id == effective_voice),
                None,
            )
            if (
                effective_voice is not None
                and detail is not None
                and detail.languages
                and not language_matches(selection.language, detail.languages)
            ):
                available_voices = [
                    item.id
                    for item in model.voice_details
                    if item.languages
                    and language_matches(selection.language, item.languages)
                ]
                supported_languages = ", ".join(detail.languages)
                if selection.voice is None:
                    default_language = detail.language_label
                    if default_language == "unknown":
                        default_language = supported_languages
                    message = (
                        f"Voice {effective_voice!r} does not support language "
                        f"{selection.language!r} on target {selection.target_id!r}. "
                        f"The target's default voice is {default_language}; select one "
                        f"of the compatible voices: {', '.join(available_voices)}."
                    )
                else:
                    suggestion = (
                        f"Select one of the compatible voices: {', '.join(available_voices)}."
                        if available_voices
                        else "No discovered voices support this language."
                    )
                    message = (
                        f"Voice {effective_voice!r} does not support language "
                        f"{selection.language!r} on target {selection.target_id!r}. "
                        f"Supported language(s): {supported_languages}. {suggestion}"
                    )
                diagnostics.append(
                    EngineDiagnostic(
                        code="pykokoro.voice_language_incompatible",
                        severity="error",
                        message=message,
                        field="render.target.voice",
                        details={
                            "voice": effective_voice,
                            "language": selection.language,
                            "supported_languages": list(detail.languages),
                            "available_voices": available_voices,
                            "implicit_default": selection.voice is None,
                        },
                    )
                )
        source_value = selection.options.get("voice_source")
        enrollment_value = selection.options.get("voice_enrollment")
        if source_value is not None:
            try:
                source = normalize_voice_source(source_value, allow_named=False)
                diagnostics.extend(
                    validate_voice_source(
                        source,
                        offline=selection.offline,
                        catalog_paths=selection.options.get("voice_catalog_path"),
                    )
                )
            except EngineError as exc:
                diagnostics.append(
                    EngineDiagnostic(
                        code=exc.code,
                        severity="error",
                        message=str(exc),
                        field="render.target.voice",
                        details=exc.details,
                    )
                )
            if selection.voice is not None or selection.speaker is not None:
                diagnostics.append(
                    EngineDiagnostic(
                        code="pykokoro.reference_voice_binding_conflict",
                        severity="error",
                        message="A reference voice source cannot be combined with a named voice or speaker.",
                        field="render.target.voice",
                    )
                )
            try:
                normalized_enrollment = _normalize_enrollment(
                    enrollment_value, model, selection.language
                )
            except EngineError as exc:
                diagnostics.append(
                    EngineDiagnostic(
                        code=exc.code,
                        severity="error",
                        message=str(exc),
                        field="render.target.voice",
                        details=exc.details,
                    )
                )
            else:
                if normalized_enrollment["engine"] == "akinvox":
                    speed = selection.options.get("speed", 1.0)
                    try:
                        supported_speed = (
                            not isinstance(speed, bool)
                            and isinstance(speed, (int, float))
                            and math.isfinite(float(speed))
                            and float(speed) == 1.0
                        )
                    except OverflowError:
                        supported_speed = False
                    if not supported_speed:
                        diagnostics.append(
                            EngineDiagnostic(
                                code="pykokoro.reference_speed_unsupported",
                                severity="error",
                                message="AkinVox reference synthesis requires speed == 1.0.",
                                field="render.options.speed",
                            )
                        )
        elif enrollment_value is not None:
            diagnostics.append(
                EngineDiagnostic(
                    code="pykokoro.reference_source_required",
                    severity="error",
                    message="voice_enrollment requires a voice_source reference audio binding.",
                    field="render.target.voice",
                )
            )
        quality = selection.options.get("quality")
        if quality is not None and quality not in model.qualities:
            diagnostics.append(
                EngineDiagnostic(
                    code="pykokoro.quality_unavailable",
                    severity="error",
                    message=f"Quality {quality!r} is not available on {selection.target_id!r}.",
                    field="render.options.quality",
                )
            )
        return tuple(diagnostics)

    def _pronunciation_diagnostics(self, selection: EngineSelection) -> list[Any]:
        from .base import EngineDiagnostic

        options = selection.options
        diagnostics: list[Any] = []

        def add(code: str, message: str, field: str) -> None:
            diagnostics.append(
                EngineDiagnostic(
                    code=code,
                    severity="error",
                    message=message,
                    field=field,
                )
            )

        seen_paths: set[Path] = set()
        for index, source in enumerate(_g2lex_file_entries(options.get("g2lex_files"))):
            field = f"render.options.g2lex_files[{index}]"
            if isinstance(source, (str, Path)):
                add(
                    "pykokoro.g2lex_reference_invalid",
                    "Local G2Lex sources must be G2LexFileRef values or reference tables.",
                    field,
                )
                continue
            path_value = _g2lex_file_field(source, "path")
            if not isinstance(path_value, (str, Path)) or not str(path_value).strip():
                add(
                    "pykokoro.g2lex_reference_invalid",
                    f"Local G2Lex source {index + 1} must include a file path.",
                    field,
                )
                continue
            try:
                path = Path(path_value).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                add(
                    "pykokoro.g2lex_file_missing",
                    f"Local G2Lex file {path_value!s} could not be resolved: {exc}",
                    field,
                )
                continue
            if path in seen_paths:
                add(
                    "pykokoro.g2lex_file_duplicate",
                    f"Local G2Lex file {str(path)!r} is configured more than once.",
                    field,
                )
                continue
            seen_paths.add(path)
            if not path.is_file():
                add(
                    "pykokoro.g2lex_file_missing",
                    f"Local G2Lex path is not a file: {path}",
                    field,
                )
                continue
            try:
                inspection = self.inspect_g2lex_file(str(path))
            except (OSError, TypeError, ValueError, InvalidEngineOptionError) as exc:
                add(
                    "pykokoro.g2lex_file_invalid",
                    f"Local G2Lex file {str(path)!r} is not usable: {exc}",
                    field,
                )
                continue
            metadata = getattr(inspection, "metadata", {})
            if not isinstance(metadata, Mapping):
                metadata = {}
            source_language = metadata.get("language") or metadata.get("locale")
            language_matches_file = False
            if isinstance(source_language, str):
                try:
                    language_matches_file = normalize_language_key(
                        source_language
                    ) == normalize_language_key(selection.language)
                except ValueError:
                    language_matches_file = False
            if not language_matches_file:
                add(
                    "pykokoro.g2lex_language_mismatch",
                    f"Local G2Lex file {str(path)!r} is for {source_language!r}, "
                    f"not {selection.language!r}.",
                    field,
                )
            encoding = metadata.get("phoneme_encoding")
            if not isinstance(encoding, str) or encoding.casefold() not in {
                "ipa",
                "kokoro-v1",
            }:
                add(
                    "pykokoro.g2lex_encoding_unsupported",
                    f"Local G2Lex file {str(path)!r} uses unsupported phoneme encoding "
                    f"{encoding!r}.",
                    field,
                )
            expected_sha = _g2lex_file_field(source, "sha256")
            if expected_sha is not None:
                normalized_expected = _sha256_value(expected_sha)
                actual_sha = _sha256_value(getattr(inspection, "sha256", None))
                if normalized_expected is None:
                    add(
                        "pykokoro.g2lex_sha256_invalid",
                        f"Local G2Lex source {str(path)!r} has an invalid SHA-256 pin.",
                        field,
                    )
                elif actual_sha != normalized_expected:
                    add(
                        "pykokoro.g2lex_sha256_mismatch",
                        f"Local G2Lex file {str(path)!r} no longer matches its pinned SHA-256.",
                        field,
                    )
            expected_logical = _g2lex_file_field(source, "logical_sha256")
            if expected_logical is not None:
                normalized_expected = _sha256_value(expected_logical)
                actual_logical = _sha256_value(
                    getattr(inspection, "logical_sha256", None)
                )
                if normalized_expected is None:
                    add(
                        "pykokoro.g2lex_logical_sha256_invalid",
                        f"Local G2Lex source {str(path)!r} has an invalid logical SHA-256 pin.",
                        field,
                    )
                elif actual_logical != normalized_expected:
                    add(
                        "pykokoro.g2lex_logical_sha256_mismatch",
                        f"Local G2Lex file {str(path)!r} no longer matches its pinned "
                        "logical SHA-256.",
                        field,
                    )

        policy = options.get("lexicon_data_policy", "auto")
        selected = _selector_names(options.get("lexicons"))
        if selected == () and options.get("lexicons") not in ((), []):
            add(
                "pykokoro.lexicon_selection_invalid",
                "Named lexicons must be a string or an ordered sequence of strings.",
                "render.options.lexicons",
            )
            return diagnostics
        needs_inventory = bool(selected) or (
            selected is None and policy == "installed-only"
        )
        if not needs_inventory:
            return diagnostics

        try:
            entries, _ = self.discover_lexicons(
                language=selection.language,
                model=selection.target_id,
                offline=selection.offline,
                refresh=selection.refresh,
                preference=options.get("model_source", "auto"),
            )
        except (
            EngineError,
            ImportError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as first_error:
            try:
                entries, _ = self.discover_lexicons(
                    language=selection.language,
                    offline=selection.offline,
                    refresh=selection.refresh,
                    preference=options.get("model_source", "auto"),
                )
            except (
                EngineError,
                ImportError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                add(
                    "pykokoro.lexicon_catalog_unavailable",
                    f"Cannot validate the selected pronunciation stack: {exc} "
                    f"(model-specific discovery also failed: {first_error}).",
                    "render.options.lexicons",
                )
                return diagnostics
        by_selector = {
            entry.selector.casefold(): entry
            for entry in entries
            if isinstance(getattr(entry, "selector", None), str)
        }
        if selected is None:
            selected = tuple(entry.selector for entry in entries if entry.default)
            if not selected:
                add(
                    "pykokoro.lexicon_default_unavailable",
                    f"No default named lexicon is available for {selection.language!r}.",
                    "render.options.lexicons",
                )
        seen_selectors: set[str] = set()
        for selector in selected:
            key = selector.casefold()
            field = "render.options.lexicons"
            if not selector:
                add(
                    "pykokoro.lexicon_selection_invalid",
                    "Named lexicon selectors must not be empty.",
                    field,
                )
                continue
            if key in seen_selectors:
                add(
                    "pykokoro.lexicon_duplicate",
                    f"Named lexicon {selector!r} is selected more than once.",
                    field,
                )
                continue
            seen_selectors.add(key)
            entry = by_selector.get(key)
            if entry is None:
                add(
                    "pykokoro.lexicon_unavailable",
                    f"Named lexicon {selector!r} is unavailable for {selection.language!r} "
                    f"and target {selection.target_id!r}.",
                    field,
                )
                continue
            if getattr(entry, "model_support", "unknown") == "unsupported":
                add(
                    "pykokoro.lexicon_model_unsupported",
                    f"Named lexicon {selector!r} does not support target "
                    f"{selection.target_id!r}.",
                    field,
                )
            encoding = getattr(entry, "phoneme_encoding", None)
            if isinstance(encoding, str) and encoding.casefold() not in {
                "ipa",
                "kokoro-v1",
            }:
                add(
                    "pykokoro.lexicon_encoding_unsupported",
                    f"Named lexicon {selector!r} uses unsupported phoneme encoding "
                    f"{encoding!r}.",
                    field,
                )
            if (
                policy == "installed-only"
                and getattr(entry, "installed", None) is not True
            ):
                add(
                    "pykokoro.lexicon_not_installed",
                    f"Named lexicon {selector!r} is not installed, but "
                    "lexicon_data_policy is 'installed-only'.",
                    field,
                )
        return diagnostics

    def pronunciation_stack(
        self,
        *,
        language: str,
        target_id: str,
        options: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Describe the ordered, effective pronunciation sources for inspection."""
        selected_options = _normalize_kokoro_options(options or {})
        catalog_available = True
        catalog_error: str | None = None
        try:
            entries, _ = self.discover_lexicons(
                language=language,
                model=target_id,
                offline=True,
                refresh=False,
                preference=selected_options.get("model_source", "auto"),
            )
        except (EngineError, ImportError, OSError, RuntimeError, TypeError, ValueError):
            try:
                entries, _ = self.discover_lexicons(
                    language=language,
                    offline=True,
                    refresh=False,
                    preference=selected_options.get("model_source", "auto"),
                )
            except (
                EngineError,
                ImportError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                entries = ()
                catalog_available = False
                catalog_error = f"{exc}; model-specific discovery also failed"
        by_selector = {entry.selector.casefold(): entry for entry in entries}
        requested = _selector_names(selected_options.get("lexicons"))
        names = (
            requested
            if requested is not None
            else tuple(entry.selector for entry in entries if entry.default)
        )
        named: list[dict[str, Any]] = []
        for selector in names:
            entry = by_selector.get(selector.casefold())
            named.append(
                {
                    "selector": selector,
                    "available": entry is not None,
                    "installed": None if entry is None else entry.installed,
                    "model_support": "unknown"
                    if entry is None
                    else entry.model_support,
                    "phoneme_encoding": None
                    if entry is None
                    else entry.phoneme_encoding,
                }
            )
        local: list[dict[str, Any]] = []
        for source in _g2lex_file_entries(selected_options.get("g2lex_files")):
            raw_path = (
                source
                if isinstance(source, (str, Path))
                else _g2lex_file_field(source, "path")
            )
            record: dict[str, Any] = {
                "path": str(raw_path) if raw_path is not None else None,
                "sha256": _g2lex_file_field(source, "sha256"),
                "logical_sha256": _g2lex_file_field(source, "logical_sha256"),
                "status": "invalid",
            }
            if isinstance(raw_path, (str, Path)):
                try:
                    inspection = self.inspect_g2lex_file(str(raw_path))
                except FileNotFoundError:
                    record["status"] = "missing"
                except (
                    EngineError,
                    ImportError,
                    OSError,
                    TypeError,
                    ValueError,
                ) as exc:
                    record["status"] = "invalid"
                    record["error"] = str(exc)
                else:
                    record["path"] = inspection.path
                    record["current_sha256"] = inspection.sha256
                    record["current_logical_sha256"] = inspection.logical_sha256
                    metadata = getattr(inspection, "metadata", {})
                    if not isinstance(metadata, Mapping):
                        metadata = {}
                    record["language"] = metadata.get("language") or metadata.get(
                        "locale"
                    )
                    record["phoneme_encoding"] = metadata.get("phoneme_encoding")
                    expected = _sha256_value(record["sha256"])
                    actual = _sha256_value(inspection.sha256)
                    expected_logical = _sha256_value(record["logical_sha256"])
                    actual_logical = _sha256_value(inspection.logical_sha256)
                    invalid_pin = (
                        record["sha256"] is not None and expected is None
                    ) or (
                        record["logical_sha256"] is not None
                        and expected_logical is None
                    )
                    changed = (expected is not None and expected != actual) or (
                        expected_logical is not None
                        and expected_logical != actual_logical
                    )
                    source_language = record["language"]
                    language_compatible = False
                    if isinstance(source_language, str):
                        try:
                            language_compatible = normalize_language_key(
                                source_language
                            ) == normalize_language_key(language)
                        except ValueError:
                            language_compatible = False
                    encoding = record["phoneme_encoding"]
                    encoding_compatible = isinstance(
                        encoding, str
                    ) and encoding.casefold() in {
                        "ipa",
                        "kokoro-v1",
                    }
                    record["status"] = (
                        "invalid-pin"
                        if invalid_pin
                        else "changed"
                        if changed
                        else "incompatible"
                        if not language_compatible or not encoding_compatible
                        else "valid"
                    )
            local.append(record)
        precedence = [f"local G2Lex file {index + 1}" for index in range(len(local))]
        if selected_options.get("resolve_heteronyms", True):
            precedence.append("contextual heteronym rules")
        precedence.extend(item["selector"] for item in named)
        precedence.append(selected_options.get("g2p_fallback", "espeak"))
        return {
            "engine": self.id,
            "language": language,
            "target_id": target_id,
            "lexicon_catalog_available": catalog_available,
            "lexicon_catalog_error": catalog_error,
            "local_g2lex": local,
            "named_lexicons": named,
            "lexicon_data_policy": selected_options.get("lexicon_data_policy", "auto"),
            "g2p_fallback": selected_options.get("g2p_fallback", "espeak"),
            "resolve_heteronyms": selected_options.get("resolve_heteronyms", True),
            "precedence": precedence,
        }

    def target_metadata(self, selection: EngineSelection) -> Mapping[str, Any]:
        from ..models import ModelDiscoveryError, get_model_info

        try:
            model, _ = get_model_info(
                selection.target_id,
                offline=selection.offline,
                engine=self.id,
                refresh=selection.refresh,
                preference=selection.options.get("model_source", "auto"),
            )
        except (ModelDiscoveryError, ImportError, OSError, ValueError):
            return {}
        metadata = dict(model.metadata)
        return {
            **metadata,
            "languages": tuple(model.languages),
            "voices": tuple(model.voices),
            "sample_rate": model.sample_rate,
            "max_tokens": model.max_tokens,
            "model_source": model.source,
            "model_identity": model.distribution_id or model.id,
            "distribution_id": model.distribution_id,
        }

    def _local_pronunciation_identity(
        self, options: Mapping[str, Any]
    ) -> tuple[dict[str, Any], ...]:
        identities: list[dict[str, Any]] = []
        for source in _g2lex_file_entries(options.get("g2lex_files")):
            if isinstance(source, (str, Path)):
                raise InvalidEngineOptionError(
                    "Local G2Lex sources must be G2LexFileRef values or reference tables",
                    code="pykokoro.g2lex_reference_invalid",
                )
            raw_path = _g2lex_file_field(source, "path")
            if not isinstance(raw_path, (str, Path)):
                raise InvalidEngineOptionError(
                    "Each local G2Lex source must include a file path",
                    code="pykokoro.g2lex_reference_invalid",
                )
            inspection = self.inspect_g2lex_file(str(raw_path))
            identities.append(
                {
                    "sha256": inspection.sha256,
                    "logical_sha256": inspection.logical_sha256,
                }
            )
        return tuple(identities)

    def canonical_synthesis_identity(
        self, selection: EngineSelection
    ) -> Mapping[str, Any]:
        options = _normalize_kokoro_options(selection.options)
        source_identity = _reference_source_identity(options)
        enrollment = options.get("voice_enrollment")
        safe_options = {
            key: value
            for key, value in options.items()
            if key
            not in {
                "g2lex_files",
                "voice_source",
                "voice_enrollment",
                "voice_catalog_path",
                "voice_cache_dir",
            }
        }
        enrollment_identity: dict[str, Any] | None = None
        if isinstance(enrollment, Mapping):
            enrollment_identity = {"engine": enrollment.get("engine")}
            enrollment_identity["language"] = normalize_language_key(selection.language)
            if "fmax" in enrollment:
                enrollment_identity["fmax"] = enrollment["fmax"]
            transcript_digest = _reference_text_digest(enrollment)
            if transcript_digest is not None:
                enrollment_identity["reference_text_sha256"] = transcript_digest
        local_pronunciation_sources = self._local_pronunciation_identity(options)
        identity: dict[str, Any] = {
            "engine": self.id,
            "pcm_range_policy": PCM_RANGE_POLICY,
            "engine_version": self.version(),
            "target_id": selection.target_id,
            "voice": None if source_identity is not None else selection.voice,
            "speaker": selection.speaker,
            "options": safe_options,
            "metadata": dict(selection.metadata),
            "local_pronunciation_sources": local_pronunciation_sources,
        }
        if source_identity is not None:
            identity["voice_source"] = dict(source_identity)
            identity["voice_enrollment"] = enrollment_identity
        return identity

    def open(
        self, selection: EngineSelection
    ) -> AbstractContextManager[PyKokoroEngineSession]:
        import pykokoro

        audio_output_policy = _require_preserve_silence_audio_output_policy(
            pykokoro, selection
        )
        options = _normalize_kokoro_options(selection.options)
        try:
            generation = pykokoro.GenerationConfig(
                speed=float(options.get("speed", 1.0)),
                lang=selection.language,
                random_seed=options.get("random_seed"),
            )
            tokenizer = pykokoro.TokenizerConfig(
                lexicons=options.get("lexicons"),
                g2lex_files=_normalize_g2lex_file_refs(
                    pykokoro, options.get("g2lex_files")
                ),
                fallback=options.get("g2p_fallback", "espeak"),
                lexicon_data_policy=options.get("lexicon_data_policy", "auto"),
            )
            short_sentence = options.get("short_sentence")
            short_sentence_config = (
                pykokoro.ShortSentenceConfig(**short_sentence)
                if short_sentence is not None
                else None
            )
            config = pykokoro.SynthesisConfig(
                voice=None if "voice_source" in options else selection.voice,
                generation=generation,
                model_quality=options.get("quality"),
                model_source=options.get("model_source"),
                model_variant=selection.target_id,
                tokenizer_config=tokenizer,
                short_sentence_config=short_sentence_config,
                audio_output_policy=audio_output_policy,
                waveform_validation=options.get("waveform_validation", "off"),
                return_trace=bool(options.get("trace", False)),
                allow_experimental_frontend=bool(
                    options.get("allow_experimental_frontend", False)
                ),
                voice_level=pykokoro.VoiceLevelConfig(**options["voice_level"]),
                long_text_split="none",
                long_text_use_spacy=False,
            )
            synthesizer = pykokoro.KokoroSynthesizer(config)
        except Exception as exc:
            raise _translate_pykokoro_error(exc, selection, opening=True) from exc

        @contextmanager
        def session() -> Any:
            try:
                yield PyKokoroEngineSession(synthesizer, selection)
            finally:
                synthesizer.close()

        return session()


__all__ = ["PyKokoroEngineAdapter", "PyKokoroEngineSession"]
