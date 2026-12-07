"""Lazy adapter for the public MimoSynth request API."""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, ClassVar

from .. import errors
from ..voice_sources import (
    normalize_voice_source,
    resolve_reference_audio,
    validate_voice_source,
    voice_source_identity,
)
from .api_probe import EngineApiProbe, probe_public_api
from .base import (
    EngineCapabilities,
    EngineDiagnostic,
    EngineOption,
    EngineSelection,
    RenderedSpeech,
    RenderProfileFragment,
    RequestMeasure,
    SpeechRequest,
    distribution_version,
    validate_rendered_speech,
)
from .catalog import CatalogRequest, SynthesisTarget, TargetVoice
from .profiles import make_renderprofile_fragment
from .selection import EngineRequest

ENGINE_ID = "mimo"
PACKAGE_NAME = "mimosynth"
OPTIONS = frozenset(
    {
        "instruction",
        "voice_description",
        "voice_source",
        "base_url",
        "connection_profile",
        "config_path",
        "connect_timeout",
        "read_timeout",
        "max_retries",
        "retry_backoff",
    }
)


def _module() -> Any:
    return importlib.import_module(PACKAGE_NAME)


def _error(exc: Exception, selection: EngineSelection) -> errors.EngineError:
    module = _module()
    mapping = (
        ("EmptyTextError", errors.EmptySpeechTextError, "empty_text"),
        ("InvalidModelError", errors.InvalidEngineModelError, "invalid_model"),
        ("InvalidVoiceError", errors.InvalidEngineVoiceError, "invalid_voice"),
        (
            "UnsupportedFeatureError",
            errors.UnsupportedSynthesisFeatureError,
            "unsupported_feature",
        ),
        (
            "SynthesisInputTooLongError",
            errors.SpeechRequestTooLongError,
            "input_too_long",
        ),
        ("InvalidRequestError", errors.InvalidSpeechRequestError, "invalid_request"),
        ("AuthenticationError", errors.EngineBackendError, "authentication"),
        ("BillingError", errors.EngineBackendError, "billing"),
        ("RateLimitError", errors.EngineBackendError, "rate_limited"),
        ("ServiceUnavailableError", errors.EngineBackendError, "service_unavailable"),
        ("ConfigurationError", errors.EngineUnavailableError, "configuration"),
        ("BackendError", errors.EngineBackendError, "backend"),
    )
    for name, cls, code in mapping:
        native = getattr(module, name, None)
        if native is not None and isinstance(exc, native):
            return cls(
                f"MiMo {code.replace('_', ' ')}",
                engine=ENGINE_ID,
                target_id=selection.target_id,
                details={"status_code": exc.status_code}
                if isinstance(getattr(exc, "status_code", None), int)
                and not isinstance(exc.status_code, bool)
                else {},
                code=f"mimo.{code}",
            )
    return errors.EngineBackendError(
        "MiMo backend error",
        engine=ENGINE_ID,
        target_id=selection.target_id,
        code="mimo.backend",
    )


class MimoSynthSession:
    def __init__(self, module: Any, synth: Any, selection: EngineSelection) -> None:
        self.module, self.synth, self.selection = module, synth, selection

    def _request(
        self, request: SpeechRequest, *, resolve_reference: bool = True
    ) -> Any:
        selection = self.selection
        if (
            request.speaker is not None
            or request.pronunciation_overrides
            or request.say_as
            or request.tokens
            or request.whole_request_phonemes
            or request.options
        ):
            raise errors.UnsupportedSynthesisFeatureError(
                "MiMo request contains unsupported features",
                engine=ENGINE_ID,
                code="mimo.unsupported_feature",
            )
        if request.voice is not None and request.voice != selection.voice:
            raise errors.InvalidEngineVoiceError(
                "Request voice does not match MiMo selection",
                engine=ENGINE_ID,
                code="mimo.invalid_voice",
            )
        voice = selection.voice
        if selection.target_id == self.module.VOICE_CLONE_MODEL and resolve_reference:
            resolved = resolve_reference_audio(
                selection.options["voice_source"], offline=selection.offline
            )
            voice = self.module.ReferenceAudio(resolved.path)
        return self.module.SynthesisRequest(
            id=request.id,
            text=request.text,
            language=request.language,
            voice=voice,
            instruction=selection.options.get("instruction"),
            voice_description=selection.options.get("voice_description"),
        )

    def measure(self, request: SpeechRequest) -> RequestMeasure:
        try:
            native = self.synth.measure_request(
                self._request(request, resolve_reference=False)
            )
        except self.module.MimoSynthError as exc:
            raise _error(exc, self.selection) from None
        return RequestMeasure(
            fits=None,
            amount=None,
            maximum=None,
            unit="unknown",
            source=native.source,
            details={
                "native_amount": native.amount,
                "native_unit": native.unit,
                "provider_limit_known": False,
                "authoritative": False,
            },
        )

    def synthesize(self, request: SpeechRequest) -> RenderedSpeech:
        try:
            native = self.synth.synthesize(self._request(request))
        except self.module.MimoSynthError as exc:
            raise _error(exc, self.selection) from None
        result = RenderedSpeech(
            id=native.id,
            audio=native.audio,
            sample_rate=native.sample_rate,
            warnings=tuple(native.diagnostics),
            metadata={
                "provider": "xiaomi-mimo",
                "mimosynth_version": getattr(self.module, "__version__", None),
                "native": dict(native.metadata),
            },
        )
        return validate_rendered_speech(
            request, result, engine=ENGINE_ID, target_id=self.selection.target_id
        )


class MimoSynthEngineAdapter:
    id = ENGINE_ID
    package_name = PACKAGE_NAME
    option_descriptors: ClassVar[dict[str, EngineOption]] = {
        name: EngineOption(
            name=name,
            value_type="unknown",
            identity_affecting=name
            not in {
                "config_path",
                "connect_timeout",
                "read_timeout",
                "max_retries",
                "retry_backoff",
            },
            runtime_only=name
            in {
                "config_path",
                "connect_timeout",
                "read_timeout",
                "max_retries",
                "retry_backoff",
            },
        )
        for name in OPTIONS
    }

    def version(self) -> str | None:
        return distribution_version(PACKAGE_NAME)

    def probe_api(self) -> EngineApiProbe:
        probe = probe_public_api(
            engine=ENGINE_ID,
            package=PACKAGE_NAME,
            required_symbols=(
                "REQUEST_API_VERSION",
                "request_api_contract",
                "discover_models",
                "MimoSynthesizer",
                "SynthesisConfig",
                "SynthesisRequest",
                "RenderedSegment",
                "ReferenceAudio",
                "MimoSynthError",
                "resolve_connection_settings",
                "PRESET_MODEL",
                "VOICE_CLONE_MODEL",
                "VOICE_DESIGN_MODEL",
            ),
            required_methods={
                "MimoSynthesizer": ("measure_request", "synthesize", "close"),
                "__module__": (
                    "request_api_contract",
                    "discover_models",
                    "resolve_connection_settings",
                ),
            },
            expected_api_version=1,
            require_explicit_contract=True,
            contract_fields=("supports_request_measurement",),
        )
        if not probe.compatible:
            return probe
        try:
            contract = _module().request_api_contract()
        except Exception as exc:  # noqa: BLE001 - malformed contracts are probe results
            return replace(
                probe,
                compatible=False,
                status="api_probe_failed",
                failed_stage="request_capabilities",
                failed_symbol="request_api_contract",
                error_type=type(exc).__name__,
            )

        def contract_value(name: str) -> Any:
            return (
                contract.get(name)
                if isinstance(contract, Mapping)
                else getattr(contract, name, None)
            )

        if not all(
            contract_value(name) is True
            for name in (
                "caller_owns_text_boundaries",
                "supports_named_voices",
                "supports_reference_voice",
                "supports_voice_design",
            )
        ):
            return replace(
                probe,
                compatible=False,
                status="api_incompatible",
                failed_stage="request_capabilities",
                failed_symbol="request_api_contract",
            )
        return probe

    def compatible_api(self) -> bool:
        return self.probe_api().compatible

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            id=ENGINE_ID,
            option_names=OPTIONS,
            supports_named_voices=True,
            supports_reference_voice=True,
            supports_voice_design=True,
            supports_request_measurement=False,
            supports_synthesis_request=True,
        )

    def renderprofile_fragment(
        self, selection: EngineSelection
    ) -> RenderProfileFragment:
        return make_renderprofile_fragment(
            self, selection, frontend=PACKAGE_NAME, pronunciation="unsupported"
        )

    def discover(self, request: CatalogRequest) -> tuple[SynthesisTarget, ...]:
        module = _module()
        return tuple(
            SynthesisTarget(
                engine=ENGINE_ID,
                id=model.model_id,
                display_name=model.model_id,
                sample_rate=24000,
                voices=model.voices,
                default_voice="mimo_default"
                if model.model_id == module.PRESET_MODEL
                else None,
                voice_details=tuple(
                    TargetVoice(id=v.name, language=v.language, gender=v.gender)
                    for v in model.voice_details
                ),
                capabilities=frozenset(
                    {"reference_voice"}
                    if model.supports_reference_voice
                    else {"voice_design"}
                    if model.supports_voice_design
                    else {"named_voices"}
                ),
            )
            for model in module.discover_models().models
        )

    def resolve(
        self, request: EngineRequest
    ) -> tuple[EngineSelection, tuple[EngineDiagnostic, ...]]:
        module = _module()
        options = {**request.options, **request.engine_options}
        if set(options) - OPTIONS:
            raise errors.EngineSelectionError(
                "Unsupported MiMo option", engine=ENGINE_ID, code="mimo.invalid_option"
            )
        target = request.target_id or module.PRESET_MODEL
        if target not in {m.model_id for m in module.discover_models().models}:
            raise errors.EngineSelectionError(
                "Unknown MiMo target", engine=ENGINE_ID, code="mimo.invalid_model"
            )
        selection = EngineSelection(
            engine=ENGINE_ID,
            target_id=target,
            language=request.language or "en",
            voice=request.voice,
            speaker=request.speaker,
            options=options,
            offline=request.offline,
            refresh=request.refresh,
        )
        diagnostics = self.validate_selection(selection)
        if diagnostics:
            raise errors.EngineSelectionError(
                diagnostics[0].message,
                engine=ENGINE_ID,
                target_id=target,
                code=diagnostics[0].code,
            )
        if target == module.PRESET_MODEL and not selection.voice:
            selection = replace(selection, voice="mimo_default")
        return selection, ()

    def validate_selection(
        self, selection: EngineSelection
    ) -> tuple[EngineDiagnostic, ...]:
        module = _module()
        options = selection.options
        target = selection.target_id
        message = None
        for name in (
            "instruction",
            "voice_description",
            "base_url",
            "connection_profile",
            "config_path",
        ):
            value = options.get(name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                return (
                    EngineDiagnostic(
                        code="mimo.invalid_option",
                        severity="error",
                        message=f"{name} must be a nonempty string",
                    ),
                )
        if set(options) - OPTIONS or selection.speaker is not None:
            message = "Unsupported MiMo option or speaker"
        elif target == module.PRESET_MODEL:
            if (
                options.get("voice_source") is not None
                or options.get("voice_description") is not None
            ):
                message = "Preset mode requires a named voice"
            elif selection.voice and selection.voice not in module.PRESET_VOICES:
                message = "Unknown MiMo preset voice"
        elif target == module.VOICE_CLONE_MODEL:
            source = options.get("voice_source")
            if (
                selection.voice
                or options.get("voice_description") is not None
                or not isinstance(source, Mapping)
            ):
                message = "Clone mode requires a reference voice source"
            else:
                try:
                    normalized = normalize_voice_source(source, allow_named=False)
                    if normalized.kind not in {"reference", "managed_reference"}:
                        message = "Clone mode requires reference audio"
                    else:
                        return validate_voice_source(
                            normalized, offline=selection.offline
                        )
                except (ValueError, errors.EngineError):
                    message = "Invalid reference voice source"
        elif target == module.VOICE_DESIGN_MODEL:
            description = options.get("voice_description")
            if (
                selection.voice
                or options.get("voice_source") is not None
                or options.get("instruction") is not None
                or not isinstance(description, str)
                or not description.strip()
            ):
                message = "Design mode requires a description and no voice, source or instruction"
        else:
            message = "Unknown MiMo target"
        return (
            (
                EngineDiagnostic(
                    code="mimo.invalid_selection", severity="error", message=message
                ),
            )
            if message
            else ()
        )

    def canonical_synthesis_identity(
        self, selection: EngineSelection
    ) -> Mapping[str, Any]:
        module = _module()
        options = selection.options
        try:
            settings = module.resolve_connection_settings(
                base_url=options.get("base_url"),
                profile=options.get("connection_profile"),
                config_path=options.get("config_path"),
            )
        except module.MimoSynthError as exc:
            raise _error(exc, selection) from None

        def digest(value: str | None) -> str | None:
            return (
                hashlib.sha256(value.encode()).hexdigest()
                if value is not None
                else None
            )

        return {
            "engine": ENGINE_ID,
            "engine_version": getattr(module, "__version__", self.version()),
            "request_api_version": 1,
            "provider": "xiaomi-mimo",
            "target_id": selection.target_id,
            "base_url": settings.base_url,
            "language": selection.language,
            "voice": selection.voice,
            "instruction_sha256": digest(options.get("instruction")),
            "voice_description_sha256": digest(options.get("voice_description")),
            "reference": voice_source_identity(options["voice_source"])
            if options.get("voice_source") is not None
            else None,
        }

    @contextmanager
    def open(self, selection: EngineSelection) -> Iterator[MimoSynthSession]:
        module = _module()
        options = selection.options
        try:
            config = module.SynthesisConfig(
                model=selection.target_id,
                **{
                    key: options[key]
                    for key in (
                        "connect_timeout",
                        "read_timeout",
                        "max_retries",
                        "retry_backoff",
                    )
                    if key in options
                },
            )
            synth = module.MimoSynthesizer(
                config,
                base_url=options.get("base_url"),
                profile=options.get("connection_profile"),
                config_path=options.get("config_path"),
            )
        except module.MimoSynthError as exc:
            raise _error(exc, selection) from None
        except (ValueError, TypeError):
            raise errors.EngineSelectionError(
                "Invalid MiMo connection options",
                engine=ENGINE_ID,
                code="mimo.invalid_option",
            ) from None
        try:
            yield MimoSynthSession(module, synth, selection)
        finally:
            synth.close()
