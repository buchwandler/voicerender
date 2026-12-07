"""Exact execution of a preflight-approved shared RenderPlan."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Literal

from renderplan import (
    CodecError,
    PreflightCheck,
    PreflightReport,
    Producer,
    RenderManifest,
    RenderPlan,
    ReplanRequest,
    SpeechArtifact,
    SpeechItem,
    load_manifest,
    load_plan,
    load_preflight,
    save_manifest,
    save_preflight,
)

from .audio_artifacts import AUDIO_ARTIFACT_POLICY_ID
from .engines.base import EngineSelection, RenderedSpeech, SpeechRequest
from .engines.registry import get_adapter
from .error_diagnostics import (
    ERROR_DIAGNOSTIC_SCHEMA,
    diagnostic_summary_fields,
    exception_diagnostic,
)
from .errors import (
    ArtifactError,
    PlanError,
    RenderEventCallbackError,
    SpeechRequestTooLongError,
    UnsupportedSynthesisFeatureError,
)
from .events import RenderEvent, RenderEventCallback, RenderEventKind, emit_render_event
from .jsonutil import json_value
from .preflight import _session_compatibility_key
from .progress import ProgressTracker, TerminalOutcome
from .render_lock import exclusive_render_lock as _exclusive_render
from .renderplan_input import (
    EMPHASIS_COMPOSITION_CAPABILITY,
    EmphasisPolicy,
    MeasurementOutcome,
    PreflightDisposition,
    SpeechRequestConversion,
    classify_measurement,
    engine_selection_from_binding,
    speech_request_conversion_from_renderplan,
)
from .session_pool import (
    EngineSessionPool,
    SessionOpenFailure,
    validate_max_open_sessions,
)
from .storage import atomic_json, atomic_wav, digest, verified_wav, wav_info

RENDER_MANIFEST_FILENAME = "render-manifest.toml"
RENDER_DIAGNOSTICS_FILENAME = "render-diagnostics.json"
_CACHE_SCHEMA = "voicerender.renderplan-cache.v3"


@dataclass(frozen=True, slots=True)
class RenderPlanResult:
    manifest: RenderManifest
    manifest_path: Path
    planned_count: int
    selected_count: int
    available_count: int
    rendered_count: int
    reused_count: int
    selection_complete: bool
    error: str | None = None
    fresh_preflight: PreflightReport | None = None
    error_code: str | None = None
    error_type: str | None = None
    error_diagnostic: Mapping[str, object] | None = None
    diagnostics_path: Path | None = None
    execution_fingerprint: tuple[dict[str, Any], ...] = ()
    pending_composition: bool = False

    elapsed_seconds: float = 0.0
    error_segment_number: int | None = None
    error_segment_id: str | None = None
    error_engine: str | None = None

    @property
    def failed(self) -> bool:
        return self.error is not None or not self.selection_complete


@dataclass(frozen=True, slots=True)
class _PreparedSpeech:
    item: SpeechItem
    request: SpeechRequest
    selection: EngineSelection
    segment_id: str
    cache_key: str
    session_key: str
    supports_request_measurement: bool
    execution_fingerprint: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _RenderFailure:
    message: str
    fresh_preflight: PreflightReport | None = None
    error_code: str = "render.failed"
    error_segment_number: int | None = None
    error_segment_id: str | None = None
    error_engine: str | None = None
    error_type: str | None = None
    error_diagnostic: dict[str, object] | None = None


@dataclass(frozen=True, slots=True)
class RenderedOccurrence:
    """One normalized in-memory speech result, in RenderPlan occurrence order."""

    number: int
    segment_id: str
    speech: RenderedSpeech


@dataclass(frozen=True, slots=True)
class RenderPlanMemoryResult:
    """Non-persisting execution result for a selected RenderPlan speech set."""

    render_plan_id: str
    selected_count: int
    rendered: tuple[RenderedOccurrence, ...]
    warnings: tuple[str, ...] = ()
    fresh_preflight: PreflightReport | None = None
    error: str | None = None
    error_code: str | None = None
    error_segment_number: int | None = None
    error_segment_id: str | None = None
    error_engine: str | None = None
    error_type: str | None = None
    error_diagnostic: Mapping[str, object] | None = None
    pending_composition: bool = False

    @property
    def occurrences(self) -> tuple[RenderedOccurrence, ...]:
        """Compatibility alias for the stable ``rendered`` result field."""
        return self.rendered

    @property
    def rendered_count(self) -> int:
        return len(self.rendered)

    @property
    def selection_complete(self) -> bool:
        return self.rendered_count == self.selected_count and self.error is None

    @property
    def failed(self) -> bool:
        return not self.selection_complete


@dataclass(frozen=True, slots=True)
class _ExecutionContext:
    plan: RenderPlan
    preflight: PreflightReport
    selected_items: tuple[SpeechItem, ...]
    emphasis_policy: EmphasisPolicy
    conversions: Mapping[tuple[int, str], SpeechRequestConversion]
    deferred_controls: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class _SynthesisResult:
    speech: RenderedSpeech
    render_result: dict[str, Any]
    synthesis_seconds: float


@dataclass(frozen=True, slots=True)
class _SpeechExecution:
    session: Any | None
    outcome: MeasurementOutcome | None
    synthesis: _SynthesisResult | None
    failure: _RenderFailure | None


def _prepare_execution_context(
    plan: RenderPlan | str | Path,
    preflight: PreflightReport | str | Path,
    speech_numbers: Collection[int] | None,
    emphasis_policy: EmphasisPolicy | str,
) -> _ExecutionContext:
    parsed_plan = load_plan(plan) if isinstance(plan, (str, Path)) else plan
    if not isinstance(parsed_plan, RenderPlan):
        raise PlanError("render input must be a RenderPlan")
    selected_items = _select_speech_items(parsed_plan, speech_numbers)
    report = (
        load_preflight(preflight) if isinstance(preflight, (str, Path)) else preflight
    )
    if not isinstance(report, PreflightReport):
        raise PlanError("render requires a shared RenderPlan preflight report")
    if report.status != "ok":
        raise PlanError(
            f"RenderPlan preflight status must be 'ok', got {report.status!r}"
        )
    try:
        report.validate_against(parsed_plan)
    except ValueError as exc:
        raise PlanError(
            f"RenderPlan preflight report does not match the plan: {exc}"
        ) from exc
    checked = {
        (check.segment_number, check.segment_id): check for check in report.checks
    }
    for item in parsed_plan.speech:
        if not item.preflight_required:
            continue
        key = (item.number, item.segment_id or item.computed_id())
        check = checked.get(key)
        if check is None or check.status != "ok":
            raise PlanError(
                f"Speech occurrence {key} does not have a matching OK preflight check"
            )
    try:
        policy = EmphasisPolicy(emphasis_policy)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "emphasis_policy must be 'reject' or 'defer-to-compose'"
        ) from exc
    emphasis_items = tuple(
        item
        for item in parsed_plan.speech
        if any(control.name == "emphasis" for control in item.controls)
    )
    if emphasis_items and policy is not EmphasisPolicy.DEFER_TO_COMPOSE:
        raise UnsupportedSynthesisFeatureError(
            "This RenderPlan contains emphasis controls; explicitly select "
            "emphasis_policy='defer-to-compose' and declare "
            f"{EMPHASIS_COMPOSITION_CAPABILITY}"
        )
    for item in emphasis_items:
        if not item.preflight_required:
            continue
        key = (item.number, item.segment_id or item.computed_id())
        check = checked.get(key)
        if check is None or EMPHASIS_COMPOSITION_CAPABILITY not in (check.detail or ""):
            raise PlanError(
                f"Preflight did not confirm deferred emphasis for speech occurrence {key}"
            )
    conversions = {
        (
            item.number,
            item.segment_id or item.computed_id(),
        ): speech_request_conversion_from_renderplan(item, emphasis_policy=policy)
        for item in selected_items
    }
    deferred_controls = tuple(
        {
            "segment_number": item.number,
            "segment_id": item.segment_id or item.computed_id(),
            "capability": EMPHASIS_COMPOSITION_CAPABILITY,
            "count": sum(control.name == "emphasis" for control in item.controls),
        }
        for item in emphasis_items
        if policy is EmphasisPolicy.DEFER_TO_COMPOSE
    )
    return _ExecutionContext(
        parsed_plan,
        report,
        selected_items,
        policy,
        conversions,
        deferred_controls,
    )


def _measure_prepared_speech(
    current: _PreparedSpeech, session: Any
) -> MeasurementOutcome:
    try:
        measured = session.measure(current.request)
    except Exception as exc:  # noqa: BLE001 - capacity/runtime errors are centrally classified.
        return classify_measurement(exc)
    return classify_measurement(measured)


def _synthesize_prepared_speech(
    current: _PreparedSpeech, session: Any
) -> _SynthesisResult:
    synthesis_started = monotonic()
    rendered_speech = session.synthesize(current.request)
    synthesis_seconds = max(0.0, monotonic() - synthesis_started)
    if rendered_speech.id != current.request.id:
        raise ArtifactError(
            "Renderer returned an artifact for a different speech request"
        )
    render_result: dict[str, Any] = {}
    resolved_mode = rendered_speech.metadata.get("short_sentence_mode")
    if isinstance(resolved_mode, str):
        render_result["short_sentence_mode"] = resolved_mode
    metadata = rendered_speech.metadata
    if metadata.get("renderer_output_policy") == "preserve_silence":
        render_result.update(
            {
                "audio_artifact_policy": AUDIO_ARTIFACT_POLICY_ID,
                "renderer_output_policy": "preserve_silence",
                "pykokoro_returned_frames": metadata.get("pykokoro_returned_frames"),
                "voicerender_adapter_frames": metadata.get(
                    "voicerender_adapter_frames"
                ),
            }
        )
        trace = metadata.get("trace")
        trace_model = (
            trace.get("model")
            if isinstance(trace, Mapping)
            else getattr(trace, "model", None)
        )
        if isinstance(trace_model, Mapping):
            trace_fields = {
                "inference_samples": "pykokoro_inference_frames",
                "duration_count": "pykokoro_duration_count",
                "duration_frames": "pykokoro_duration_frames",
                "samples_per_frame": "pykokoro_samples_per_frame",
                "expected_audio_samples": "pykokoro_expected_duration_samples",
                "actual_audio_samples": "pykokoro_actual_duration_samples",
                "narration_context_applied": "pykokoro_narration_context_applied",
                "short_sentence_mode": "pykokoro_short_sentence_mode",
                "short_sentence_cut_applied": "pykokoro_short_sentence_cut_applied",
                "silence_trim_applied": "pykokoro_silence_trim_applied",
                "voice_level_applied": "pykokoro_voice_level_applied",
                "sample_count_preserved": "pykokoro_sample_count_preserved",
            }
            for source, target in trace_fields.items():
                value = trace_model.get(source)
                if isinstance(value, (str, int, bool)) and not (
                    isinstance(value, bool)
                    and source
                    not in {
                        "narration_context_applied",
                        "short_sentence_cut_applied",
                        "silence_trim_applied",
                        "voice_level_applied",
                        "sample_count_preserved",
                    }
                ):
                    render_result[target] = value
    return _SynthesisResult(
        rendered_speech,
        render_result,
        synthesis_seconds,
    )


def _measurement_failure(
    plan: RenderPlan,
    current: _PreparedSpeech,
    outcome: MeasurementOutcome,
    *,
    original_error: SpeechRequestTooLongError | None = None,
) -> _RenderFailure:
    item = current.item
    fresh = (
        _failure_report(plan, item, current.segment_id, outcome)
        if item.preflight_required
        else None
    )
    return _RenderFailure(
        outcome.error
        or (
            str(original_error)
            if original_error is not None
            else "Immediate renderer remeasurement did not return an exact fit"
        ),
        fresh_preflight=fresh,
        error_code=(
            "preflight.replan"
            if fresh is not None and fresh.status == "replan"
            else "preflight.reject"
            if fresh is not None
            else "engine.measurement_failed"
        ),
        error_segment_number=item.number,
        error_segment_id=current.segment_id,
        error_engine=current.selection.engine,
        error_type=(
            type(original_error).__name__ if original_error is not None else None
        ),
        error_diagnostic=(
            _capture_exception_diagnostic(original_error)
            if original_error is not None
            else None
        ),
    )


def _execute_prepared_speech(
    plan: RenderPlan,
    current: _PreparedSpeech,
    sessions: EngineSessionPool,
    *,
    context: Mapping[str, object],
) -> _SpeechExecution:
    """Run the shared session, measurement, and normalized synthesis path."""
    session = sessions.acquire(current.session_key, current.selection, context=context)
    if isinstance(session, SessionOpenFailure):
        item = current.item
        failure = _RenderFailure(
            f"Cannot open renderer session: {session.error}",
            fresh_preflight=(
                _rejected_report(plan, item, current.segment_id, session.error)
                if item.preflight_required
                else None
            ),
            error_code=(
                "preflight.reject"
                if item.preflight_required
                else "engine.session_failed"
            ),
            error_segment_number=item.number,
            error_segment_id=current.segment_id,
            error_engine=current.selection.engine,
            error_type=type(session.error).__name__,
            error_diagnostic=_capture_exception_diagnostic(session.error),
        )
        return _SpeechExecution(None, None, None, failure)

    outcome = None
    if current.supports_request_measurement:
        outcome = _measure_prepared_speech(current, session)
        if outcome.disposition is not PreflightDisposition.OK:
            return _SpeechExecution(
                session,
                outcome,
                None,
                _measurement_failure(plan, current, outcome),
            )
    try:
        synthesis = _synthesize_prepared_speech(current, session)
    except SpeechRequestTooLongError as exc:
        classified = classify_measurement(exc)
        outcome = MeasurementOutcome(
            classified.disposition,
            measurement=classified.measurement,
            error=str(exc) or classified.error,
        )
        return _SpeechExecution(
            session,
            outcome,
            None,
            _measurement_failure(plan, current, outcome, original_error=exc),
        )
    return _SpeechExecution(session, outcome, synthesis, None)


def _capture_exception_diagnostic(error: BaseException) -> dict[str, object]:
    """Capture structured details without allowing diagnostics to mask failures."""
    try:
        return exception_diagnostic(error)
    except Exception:  # noqa: BLE001 - retain the original render failure.
        error_type = type(error)
        return {
            "schema": ERROR_DIAGNOSTIC_SCHEMA,
            "type": error_type.__name__,
            "module": error_type.__module__,
            "message": "[diagnostic serialization failed; original error preserved]",
        }


def _render_progress_event(
    kind: RenderEventKind,
    tracker: ProgressTracker,
    **context: Any,
) -> RenderEvent:
    snapshot = tracker.snapshot()
    fields: dict[str, Any] = {
        "completed_count": snapshot.completed_count,
        "total_count": snapshot.total_count,
        "progress": snapshot.progress,
        "rendered_count": snapshot.rendered_count,
        "reused_count": snapshot.reused_count,
        "failed_count": snapshot.failed_count,
        "selected_count": snapshot.total_count,
        "phase_completed_count": snapshot.completed_count,
        "phase_total_count": snapshot.total_count,
        "phase_progress": snapshot.progress,
        "elapsed_seconds": snapshot.elapsed_seconds,
        "eta_seconds": snapshot.eta_seconds,
        "eta_confidence": snapshot.eta_confidence,
        "progress_snapshot": snapshot,
        "scope": "render",
        "phase": "render",
    }
    fields.update(context)
    return RenderEvent(kind=kind, **fields)


def render_renderplan(
    plan: RenderPlan | str | Path,
    *,
    preflight: PreflightReport | str | Path,
    output_dir: str | Path,
    cache_dir: str | Path | None = None,
    force: bool = False,
    reset_stale_output: bool = False,
    recheck_report_path: str | Path | None = None,
    speech_numbers: Collection[int] | None = None,
    emphasis_policy: EmphasisPolicy | str = EmphasisPolicy.REJECT,
    max_open_sessions: int = 1,
    on_event: RenderEventCallback | None = None,
) -> RenderPlanResult:
    """Render selected speech items, retaining verified artifacts from prior runs."""
    max_open_sessions = validate_max_open_sessions(max_open_sessions)
    context = _prepare_execution_context(
        plan, preflight, speech_numbers, emphasis_policy
    )
    parsed_plan = context.plan
    report = context.preflight
    selected_items = context.selected_items
    policy = context.emphasis_policy
    conversions = context.conversions
    deferred_controls = list(context.deferred_controls)
    diagnostics: dict[str, Any] = {
        "schema": "voicerender.render-diagnostics.v1",
        "audio_artifact_policy": AUDIO_ARTIFACT_POLICY_ID,
        "render_results": {},
        "render_plan_id": parsed_plan.plan_id or parsed_plan.computed_id(),
        "emphasis_policy": policy.value,
        "pending_composition": bool(deferred_controls),
        "deferred_controls": deferred_controls,
        "warnings": (
            [
                "Any WAVs produced contain unchanged speech; emphasis remains pending composition."
            ]
            if deferred_controls
            else []
        ),
    }
    out = Path(output_dir).expanduser().resolve()
    cache = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else out.parent / ".voicerender-cache"
    )
    if cache == out or cache.is_relative_to(out) or out.is_relative_to(cache):
        raise ArtifactError("cache_dir must be outside the RenderPlan output directory")
    manifest_path = out / RENDER_MANIFEST_FILENAME
    report_id = parsed_plan.plan_id or parsed_plan.computed_id()
    producer = Producer(name="voicerender", version=_voicerender_version())
    progress_tracker = ProgressTracker(len(selected_items))
    emit_render_event(
        on_event,
        _render_progress_event(
            RenderEventKind.RENDER_STARTED,
            progress_tracker,
            plan_id=report_id,
        ),
    )

    artifact_map: dict[tuple[int, str], SpeechArtifact] = {}
    rendered = reused = 0
    failure: _RenderFailure | None = None
    execution_fingerprints: dict[tuple[int, str], dict[str, Any]] = {}
    with _exclusive_render(out):
        cache.mkdir(parents=True, exist_ok=True)
        had_preflight = (out / "preflight.toml").exists() or (
            out / "preflight.toml"
        ).is_symlink()
        artifact_map, stale_output_reset = _load_existing_artifacts(
            parsed_plan,
            out,
            manifest_path,
            report_id,
            force=force,
            reset_stale_output=reset_stale_output,
        )
        if not stale_output_reset:
            diagnostics_path = out / RENDER_DIAGNOSTICS_FILENAME
            try:
                previous_diagnostics = json.loads(
                    diagnostics_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                previous_diagnostics = None
            if (
                isinstance(previous_diagnostics, dict)
                and previous_diagnostics.get("audio_artifact_policy")
                == AUDIO_ARTIFACT_POLICY_ID
                and isinstance(previous_diagnostics.get("render_results"), dict)
            ):
                diagnostics["render_results"].update(
                    previous_diagnostics["render_results"]
                )
        if stale_output_reset and reset_stale_output and had_preflight:
            save_preflight(report, out / "preflight.toml")
        atomic_json(out / RENDER_DIAGNOSTICS_FILENAME, diagnostics)
        for item in selected_items:
            key = (item.number, item.segment_id or item.computed_id())
            if not force and key in artifact_map:
                progress_tracker.complete("reused")
                reused += 1
                emit_render_event(
                    on_event,
                    _render_progress_event(
                        RenderEventKind.SEGMENT_REUSED,
                        progress_tracker,
                        plan_id=report_id,
                        segment_number=item.number,
                        segment_id=key[1],
                        role=item.role,
                        status="output_reused",
                    ),
                )
        pending_items = tuple(
            item
            for item in selected_items
            if force
            or (item.number, item.segment_id or item.computed_id()) not in artifact_map
        )
        prepared = tuple(
            _prepare_speech(
                item,
                emphasis_policy=policy,
                conversion=conversions[
                    (item.number, item.segment_id or item.computed_id())
                ],
            )
            for item in pending_items
        )
        current_artifacts = _ordered_artifacts(parsed_plan, artifact_map)
        _persist_manifest(
            parsed_plan,
            manifest_path,
            report_id,
            current_artifacts,
            complete=len(current_artifacts) == len(parsed_plan.speech),
            producer=producer,
        )

        def session_event_callback(kind: RenderEventKind) -> Callable[..., None]:
            def emit_event(
                _key: str,
                selection: EngineSelection,
                context: Mapping[str, object],
                status: str | None = None,
                error: Exception | None = None,
                elapsed: float | None = None,
            ) -> None:
                event_context = dict(context)
                event_context["engine"] = selection.engine
                if status is not None:
                    event_context["status"] = status
                if error is not None:
                    event_context["error_type"] = type(error).__name__
                    event_context["error_code"] = getattr(error, "code", None)
                if elapsed is not None:
                    event_context["phase_elapsed_seconds"] = elapsed
                emit_render_event(
                    on_event,
                    _render_progress_event(kind, progress_tracker, **event_context),
                )

            return emit_event

        with EngineSessionPool(
            max_open_sessions=max_open_sessions,
            on_open_started=session_event_callback(RenderEventKind.ENGINE_OPEN_STARTED),
            on_open_finished=session_event_callback(
                RenderEventKind.ENGINE_OPEN_FINISHED
            ),
            on_close_started=session_event_callback(
                RenderEventKind.ENGINE_CLOSE_STARTED
            ),
            on_close_finished=session_event_callback(
                RenderEventKind.ENGINE_CLOSE_FINISHED
            ),
        ) as sessions:
            for current in prepared:
                item = current.item
                key = (item.number, current.segment_id)
                target = out / item.wav
                fingerprint = dict(current.execution_fingerprint)
                fingerprint["capacity"] = None
                fingerprint["execution_status"] = "not_measured"
                item_context = {
                    "plan_id": report_id,
                    "segment_number": item.number,
                    "segment_id": current.segment_id,
                    "role": item.role,
                    "engine": current.selection.engine,
                }
                emit_render_event(
                    on_event,
                    _render_progress_event(
                        RenderEventKind.SEGMENT_STARTED,
                        progress_tracker,
                        **item_context,
                    ),
                )
                terminal_outcome: TerminalOutcome | None = None
                synthesis_seconds: float | None = None
                try:
                    cached = None if force else _read_cache(cache, current.cache_key)
                    if cached is not None:
                        source, info, render_result = cached
                        _copy_verified(source, target, info)
                        reused += 1
                        terminal_outcome = "reused"
                        fingerprint["execution_status"] = "cache_reused"
                        if render_result:
                            fingerprint["render_result"] = render_result
                            diagnostics["render_results"][current.segment_id] = (
                                render_result
                            )
                    else:
                        fingerprint["execution_status"] = "synthesized"
                        execution = _execute_prepared_speech(
                            parsed_plan,
                            current,
                            sessions,
                            context=item_context,
                        )
                        if (
                            execution.outcome is not None
                            and current.supports_request_measurement
                        ):
                            fingerprint["capacity"] = _measurement_fingerprint(
                                execution.outcome
                            )
                        if execution.failure is not None:
                            failure = execution.failure
                            fingerprint["execution_status"] = (
                                "session_open_failed"
                                if execution.session is None
                                else "capacity_replan"
                                if execution.failure.error_code == "preflight.replan"
                                else "remeasurement_failed"
                            )
                            execution_fingerprints[key] = (
                                _finalize_execution_fingerprint(fingerprint)
                            )
                            progress_tracker.complete("failed")
                            emit_render_event(
                                on_event,
                                _render_progress_event(
                                    RenderEventKind.SEGMENT_FAILED,
                                    progress_tracker,
                                    **item_context,
                                    status="failed",
                                    error_type=failure.error_type or "MeasurementError",
                                    error_code=failure.error_code,
                                    error_message=failure.message,
                                    render_diagnostics=str(
                                        out / RENDER_DIAGNOSTICS_FILENAME
                                    ),
                                    **diagnostic_summary_fields(
                                        failure.error_diagnostic
                                    ),
                                ),
                            )
                            break
                        synthesis_result = execution.synthesis
                        if synthesis_result is None:
                            raise RuntimeError(
                                "speech execution completed without a synthesis result"
                            )
                        synthesis_seconds = synthesis_result.synthesis_seconds
                        rendered_speech = synthesis_result.speech
                        render_result = synthesis_result.render_result
                        if render_result:
                            fingerprint["render_result"] = render_result
                            diagnostics["render_results"][current.segment_id] = (
                                render_result
                            )
                        info = atomic_wav(
                            cache / f"{current.cache_key}.wav",
                            rendered_speech.audio,
                            rendered_speech.sample_rate,
                        )
                        if (
                            render_result.get("renderer_output_policy")
                            == "preserve_silence"
                        ):
                            render_result["persisted_frames"] = int(info["frames"])
                            frame_counts = [
                                render_result.get(name)
                                for name in (
                                    "pykokoro_returned_frames",
                                    "voicerender_adapter_frames",
                                    "persisted_frames",
                                )
                            ]
                            frame_counts = [
                                value
                                for value in frame_counts
                                if isinstance(value, int)
                                and not isinstance(value, bool)
                            ]
                            render_result["frame_count_preserved"] = (
                                len(frame_counts) == 3 and len(set(frame_counts)) == 1
                            )
                        atomic_json(
                            cache / f"{current.cache_key}.json",
                            {
                                "schema": _CACHE_SCHEMA,
                                "audio_artifact_policy": AUDIO_ARTIFACT_POLICY_ID,
                                "renderer_output_policy": "preserve_silence",
                                "key": current.cache_key,
                                "wav": info,
                                "render_result": render_result,
                            },
                        )
                        if not verified_wav(cache / f"{current.cache_key}.wav", info):
                            raise ArtifactError(
                                "New cache WAV failed integrity validation"
                            )
                        _copy_verified(cache / f"{current.cache_key}.wav", target, info)
                        rendered += 1
                        terminal_outcome = "rendered"

                    final_info = wav_info(target)
                    if not verified_wav(target, final_info):
                        raise ArtifactError(
                            f"Materialized WAV failed integrity validation: {target}"
                        )
                    artifact_map[key] = SpeechArtifact(
                        segment_number=item.number,
                        segment_id=current.segment_id,
                        wav=item.wav,
                        sha256=f"sha256:{final_info['sha256']}",
                        frames=int(final_info["frames"]),
                        sample_rate=int(final_info["sample_rate"]),
                        channels=int(final_info["channels"]),
                    )
                    current_artifacts = _ordered_artifacts(parsed_plan, artifact_map)
                    _persist_manifest(
                        parsed_plan,
                        manifest_path,
                        report_id,
                        current_artifacts,
                        complete=len(current_artifacts) == len(parsed_plan.speech),
                        producer=producer,
                    )
                    execution_fingerprints[key] = _finalize_execution_fingerprint(
                        fingerprint
                    )
                    if terminal_outcome is None:
                        raise RuntimeError(
                            "render item reached commit without a terminal outcome"
                        )
                    progress_tracker.complete(
                        terminal_outcome,
                        synthesis_seconds=(
                            synthesis_seconds
                            if terminal_outcome == "rendered"
                            else None
                        ),
                    )
                    terminal_kind = (
                        RenderEventKind.SEGMENT_RENDERED
                        if terminal_outcome == "rendered"
                        else RenderEventKind.SEGMENT_REUSED
                    )
                    emit_render_event(
                        on_event,
                        _render_progress_event(
                            terminal_kind,
                            progress_tracker,
                            **item_context,
                            status=terminal_outcome,
                            synthesis_seconds=(
                                synthesis_seconds
                                if terminal_outcome == "rendered"
                                else None
                            ),
                        ),
                    )
                except RenderEventCallbackError:
                    raise
                except Exception as exc:  # noqa: BLE001 - Persist a valid cumulative partial manifest.
                    error_code = getattr(exc, "code", None)
                    failure = _RenderFailure(
                        str(exc) or "Render failed",
                        error_code=(
                            error_code
                            if isinstance(error_code, str)
                            else "render.failed"
                        ),
                        error_segment_number=item.number,
                        error_segment_id=current.segment_id,
                        error_engine=(
                            getattr(exc, "engine", None) or current.selection.engine
                        ),
                        error_type=type(exc).__name__,
                        error_diagnostic=_capture_exception_diagnostic(exc),
                    )
                    fingerprint["execution_status"] = "render_failed"
                    execution_fingerprints[key] = _finalize_execution_fingerprint(
                        fingerprint
                    )
                    progress_tracker.complete("failed")
                    emit_render_event(
                        on_event,
                        _render_progress_event(
                            RenderEventKind.SEGMENT_FAILED,
                            progress_tracker,
                            **item_context,
                            status="failed",
                            error_type=type(exc).__name__,
                            error_code=(
                                error_code if isinstance(error_code, str) else None
                            ),
                            error_message=failure.message,
                            render_diagnostics=str(out / RENDER_DIAGNOSTICS_FILENAME),
                            **diagnostic_summary_fields(failure.error_diagnostic),
                        ),
                    )
                    break

            sessions.close(
                status="failure_cleanup" if failure is not None else "render_complete"
            )
            diagnostics["session_residency"] = {
                "max_open_sessions": max_open_sessions,
                **sessions.stats.as_dict(),
            }
        if (
            failure is not None
            and failure.fresh_preflight is not None
            and recheck_report_path is not None
        ):
            try:
                save_preflight(failure.fresh_preflight, recheck_report_path)
            except Exception as exc:  # noqa: BLE001 - Keep the generated report available in the result.
                failure = _RenderFailure(
                    f"Cannot persist fresh preflight report {recheck_report_path}: {exc}",
                    fresh_preflight=failure.fresh_preflight,
                    error_code="preflight.report_write_failed",
                    error_segment_number=failure.error_segment_number,
                    error_segment_id=failure.error_segment_id,
                    error_engine=failure.error_engine,
                    error_type=type(exc).__name__,
                    error_diagnostic=_capture_exception_diagnostic(exc),
                )
        if failure is not None:
            diagnostics["error_code"] = failure.error_code
            diagnostics["error_message"] = failure.message
            if failure.error_segment_number is not None:
                diagnostics["error_segment_number"] = failure.error_segment_number
            if failure.error_segment_id is not None:
                diagnostics["error_segment_id"] = failure.error_segment_id
            if failure.error_engine is not None:
                diagnostics["error_engine"] = failure.error_engine
            if failure.error_type is not None:
                diagnostics["error_type"] = failure.error_type
            if failure.error_diagnostic is not None:
                diagnostics["error_diagnostic"] = failure.error_diagnostic
        atomic_json(out / RENDER_DIAGNOSTICS_FILENAME, diagnostics)
        current_artifacts = _ordered_artifacts(parsed_plan, artifact_map)
        manifest = _persist_manifest(
            parsed_plan,
            manifest_path,
            report_id,
            current_artifacts,
            complete=len(current_artifacts) == len(parsed_plan.speech),
            producer=producer,
        )

    selected_complete = all(
        (item.number, item.segment_id or item.computed_id()) in artifact_map
        for item in selected_items
    )
    final_snapshot = progress_tracker.snapshot()
    result = RenderPlanResult(
        manifest=manifest,
        manifest_path=manifest_path,
        planned_count=len(parsed_plan.speech),
        selected_count=len(selected_items),
        available_count=len(manifest.speech),
        rendered_count=rendered,
        reused_count=reused,
        selection_complete=selected_complete,
        error=failure.message if failure is not None else None,
        fresh_preflight=failure.fresh_preflight if failure is not None else None,
        error_code=failure.error_code if failure is not None else None,
        execution_fingerprint=tuple(execution_fingerprints.values()),
        pending_composition=bool(deferred_controls),
        elapsed_seconds=final_snapshot.elapsed_seconds,
        error_segment_number=(
            failure.error_segment_number if failure is not None else None
        ),
        error_segment_id=failure.error_segment_id if failure is not None else None,
        error_engine=failure.error_engine if failure is not None else None,
        error_type=failure.error_type if failure is not None else None,
        error_diagnostic=failure.error_diagnostic if failure is not None else None,
        diagnostics_path=(
            out / RENDER_DIAGNOSTICS_FILENAME
            if (out / RENDER_DIAGNOSTICS_FILENAME).is_file()
            else None
        ),
    )
    emit_render_event(
        on_event,
        _render_progress_event(
            RenderEventKind.RENDER_COMPLETED,
            progress_tracker,
            plan_id=report_id,
            status="failed" if result.failed else "completed",
            error_code=result.error_code,
            error_type=result.error_type,
            error_message=result.error,
            render_diagnostics=(
                str(result.diagnostics_path)
                if result.diagnostics_path is not None
                else None
            ),
            **diagnostic_summary_fields(result.error_diagnostic),
        ),
    )
    return result


def render_renderplan_memory(
    plan: RenderPlan,
    *,
    preflight: PreflightReport,
    speech_numbers: Collection[int] | None = None,
    emphasis_policy: EmphasisPolicy | str = EmphasisPolicy.REJECT,
    max_open_sessions: int = 1,
    on_event: RenderEventCallback | None = None,
) -> RenderPlanMemoryResult:
    """Synthesize selected occurrences without creating or writing any files."""
    max_open_sessions = validate_max_open_sessions(max_open_sessions)
    context = _prepare_execution_context(
        plan, preflight, speech_numbers, emphasis_policy
    )
    parsed_plan = context.plan
    selected_items = context.selected_items
    report_id = parsed_plan.plan_id or parsed_plan.computed_id()
    progress_tracker = ProgressTracker(len(selected_items))
    occurrences: list[RenderedOccurrence] = []
    warnings: list[str] = []
    if context.deferred_controls:
        warnings.append(
            "Rendered speech is unchanged; emphasis remains pending composition."
        )
    failure: _RenderFailure | None = None

    emit_render_event(
        on_event,
        _render_progress_event(
            RenderEventKind.RENDER_STARTED,
            progress_tracker,
            plan_id=report_id,
        ),
    )

    def session_event_callback(kind: RenderEventKind) -> Callable[..., None]:
        def emit_event(
            _key: str,
            selection: EngineSelection,
            event_context: Mapping[str, object],
            status: str | None = None,
            error: Exception | None = None,
            elapsed: float | None = None,
        ) -> None:
            fields = dict(event_context)
            fields["engine"] = selection.engine
            if status is not None:
                fields["status"] = status
            if error is not None:
                fields["error_type"] = type(error).__name__
                fields["error_code"] = getattr(error, "code", None)
            if elapsed is not None:
                fields["phase_elapsed_seconds"] = elapsed
            emit_render_event(
                on_event, _render_progress_event(kind, progress_tracker, **fields)
            )

        return emit_event

    with EngineSessionPool(
        max_open_sessions=max_open_sessions,
        on_open_started=session_event_callback(RenderEventKind.ENGINE_OPEN_STARTED),
        on_open_finished=session_event_callback(RenderEventKind.ENGINE_OPEN_FINISHED),
        on_close_started=session_event_callback(RenderEventKind.ENGINE_CLOSE_STARTED),
        on_close_finished=session_event_callback(RenderEventKind.ENGINE_CLOSE_FINISHED),
    ) as sessions:
        for item in selected_items:
            segment_id = item.segment_id or item.computed_id()
            current = _prepare_speech(
                item,
                emphasis_policy=context.emphasis_policy,
                conversion=context.conversions[(item.number, segment_id)],
            )
            item_context = {
                "plan_id": report_id,
                "segment_number": item.number,
                "segment_id": segment_id,
                "role": item.role,
                "engine": current.selection.engine,
            }
            emit_render_event(
                on_event,
                _render_progress_event(
                    RenderEventKind.SEGMENT_STARTED,
                    progress_tracker,
                    **item_context,
                ),
            )
            try:
                execution = _execute_prepared_speech(
                    parsed_plan,
                    current,
                    sessions,
                    context=item_context,
                )
                failure = execution.failure
                if failure is None:
                    normalized = execution.synthesis
                    if normalized is None:
                        raise RuntimeError(
                            "speech execution completed without a synthesis result"
                        )
                    occurrences.append(
                        RenderedOccurrence(
                            number=item.number,
                            segment_id=segment_id,
                            speech=normalized.speech,
                        )
                    )
                    warnings.extend(normalized.speech.warnings)
            except RenderEventCallbackError:
                raise
            except Exception as exc:  # noqa: BLE001 - keep the memory result inspectable.
                code = getattr(exc, "code", None)
                failure = _RenderFailure(
                    str(exc) or "Render failed",
                    error_code=code if isinstance(code, str) else "render.failed",
                    error_segment_number=item.number,
                    error_segment_id=segment_id,
                    error_engine=getattr(exc, "engine", None)
                    or current.selection.engine,
                    error_type=type(exc).__name__,
                    error_diagnostic=_capture_exception_diagnostic(exc),
                )
            if failure is not None:
                progress_tracker.complete("failed")
                emit_render_event(
                    on_event,
                    _render_progress_event(
                        RenderEventKind.SEGMENT_FAILED,
                        progress_tracker,
                        **item_context,
                        status="failed",
                        error_type=failure.error_type,
                        error_code=failure.error_code,
                        error_message=failure.message,
                        **diagnostic_summary_fields(failure.error_diagnostic),
                    ),
                )
                break
            progress_tracker.complete("rendered")
            emit_render_event(
                on_event,
                _render_progress_event(
                    RenderEventKind.SEGMENT_RENDERED,
                    progress_tracker,
                    **item_context,
                    status="rendered",
                ),
            )
        sessions.close(
            status="failure_cleanup" if failure is not None else "render_complete"
        )

    for _item in selected_items[len(occurrences) + (1 if failure else 0) :]:
        progress_tracker.advance()
    result = RenderPlanMemoryResult(
        render_plan_id=report_id,
        selected_count=len(selected_items),
        rendered=tuple(occurrences),
        warnings=tuple(warnings),
        fresh_preflight=failure.fresh_preflight if failure is not None else None,
        error=failure.message if failure is not None else None,
        error_code=failure.error_code if failure is not None else None,
        error_segment_number=(
            failure.error_segment_number if failure is not None else None
        ),
        error_segment_id=failure.error_segment_id if failure is not None else None,
        error_engine=failure.error_engine if failure is not None else None,
        error_type=failure.error_type if failure is not None else None,
        error_diagnostic=(failure.error_diagnostic if failure is not None else None),
        pending_composition=bool(context.deferred_controls),
    )
    emit_render_event(
        on_event,
        _render_progress_event(
            RenderEventKind.RENDER_COMPLETED,
            progress_tracker,
            plan_id=report_id,
            status="failed" if result.failed else "completed",
            error_code=result.error_code,
            error_type=result.error_type,
            error_message=result.error,
            **diagnostic_summary_fields(result.error_diagnostic),
        ),
    )
    return result


def _select_speech_items(
    plan: RenderPlan, speech_numbers: Collection[int] | None
) -> tuple[SpeechItem, ...]:
    if speech_numbers is None:
        speech_items: tuple[SpeechItem, ...] = plan.speech
        return speech_items
    try:
        requested = tuple(speech_numbers)
    except TypeError as exc:
        raise PlanError(
            "speech_numbers must be a collection of positive integers"
        ) from exc
    if not requested:
        raise PlanError("speech_numbers selection must not be empty")
    if any(type(number) is not int or number <= 0 for number in requested):
        raise PlanError("speech_numbers must contain only positive integers")
    requested_set = set(requested)
    planned_numbers = {item.number for item in plan.speech}
    unknown = requested_set - planned_numbers
    if unknown:
        raise PlanError(
            f"speech_numbers contains unknown plan occurrence(s): {sorted(unknown)}"
        )
    return tuple(item for item in plan.speech if item.number in requested_set)


def _load_existing_artifacts(
    plan: RenderPlan,
    output_dir: Path,
    manifest_path: Path,
    plan_id: str,
    *,
    force: bool,
    reset_stale_output: bool,
) -> tuple[dict[tuple[int, str], SpeechArtifact], bool]:
    if not manifest_path.exists() and not manifest_path.is_symlink():
        return {}, False
    if manifest_path.is_symlink():
        if not force:
            raise ArtifactError(
                "Existing render manifest must not be a symlink",
                code="artifact.invalid",
            )
        _reset_owned_artifacts(output_dir)
        return {}, True
    try:
        manifest = load_manifest(manifest_path)
        if manifest.render_plan_id != plan_id:
            if not (force or reset_stale_output):
                raise ArtifactError(
                    "Stale render output belongs to a different RenderPlan; "
                    "use --reset-stale or --force to reset it",
                    code="output.stale_plan",
                )
            _reset_owned_artifacts(output_dir)
            return {}, True
        manifest.validate_against(plan)
        diagnostics_path = output_dir / RENDER_DIAGNOSTICS_FILENAME
        current_audio_policy = False
        if diagnostics_path.is_file() and not diagnostics_path.is_symlink():
            try:
                diagnostics_data = json.loads(
                    diagnostics_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                diagnostics_data = None
            current_audio_policy = (
                isinstance(diagnostics_data, dict)
                and diagnostics_data.get("audio_artifact_policy")
                == AUDIO_ARTIFACT_POLICY_ID
            )
        if not current_audio_policy:
            if not (force or reset_stale_output):
                raise ArtifactError(
                    "Existing render output predates the current VoiceRender audio artifact policy. "
                    f"Current artifact policy: {AUDIO_ARTIFACT_POLICY_ID}. "
                    "Re-render with --force or reset the stale output.",
                    code="output.stale_audio_artifact",
                )
            _reset_owned_artifacts(output_dir)
            return {}, True
        expected = {
            (item.number, item.segment_id or item.computed_id()): item
            for item in plan.speech
        }
        verified: dict[tuple[int, str], SpeechArtifact] = {}
        for artifact in manifest.speech:
            key = (artifact.segment_number, artifact.segment_id)
            if key in verified or key not in expected:
                raise ArtifactError(
                    "Existing render manifest has duplicate or unknown speech entries"
                )
            item = expected[key]
            if artifact.wav != item.wav:
                raise ArtifactError(
                    "Existing render manifest WAV name does not match the plan"
                )
            metadata = {
                "sha256": artifact.sha256.removeprefix("sha256:"),
                "frames": artifact.frames,
                "sample_rate": artifact.sample_rate,
                "channels": artifact.channels,
            }
            if verified_wav(output_dir / artifact.wav, metadata):
                verified[key] = artifact
        return verified, False
    except ArtifactError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        if not force:
            raise ArtifactError(
                f"Existing render manifest is invalid: {exc}", code="artifact.invalid"
            ) from exc
        _reset_owned_artifacts(output_dir)
        return {}, True


def _verified_manifest_artifact_count(plan: RenderPlan, output_dir: Path) -> int:
    """Count existing manifest artifacts whose output WAVs still verify."""
    try:
        artifacts, _ = _load_existing_artifacts(
            plan,
            output_dir,
            output_dir / RENDER_MANIFEST_FILENAME,
            plan.plan_id or plan.computed_id(),
            force=False,
            reset_stale_output=False,
        )
    except (ArtifactError, OSError, ValueError, TypeError):
        return 0
    return len(artifacts)


def _reset_owned_artifacts(output_dir: Path) -> None:
    """Remove only VoiceRender's well-known chapter output files."""
    for child in output_dir.iterdir():
        owned = child.name in {
            RENDER_MANIFEST_FILENAME,
            RENDER_DIAGNOSTICS_FILENAME,
            "preflight.toml",
            "preflight-recheck.toml",
        } or bool(re.fullmatch(r"\d{6,}\.wav", child.name))
        if not owned:
            continue
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.exists():
            raise ArtifactError(f"Cannot reset owned artifact directory: {child}")


def _ordered_artifacts(
    plan: RenderPlan, artifacts: dict[tuple[int, str], SpeechArtifact]
) -> list[SpeechArtifact]:
    return [
        artifacts[(item.number, item.segment_id or item.computed_id())]
        for item in plan.speech
        if (item.number, item.segment_id or item.computed_id()) in artifacts
    ]


def _prepare_speech(
    item: SpeechItem,
    *,
    emphasis_policy: EmphasisPolicy | str = EmphasisPolicy.REJECT,
    conversion: SpeechRequestConversion | None = None,
) -> _PreparedSpeech:
    try:
        if conversion is None:
            conversion = speech_request_conversion_from_renderplan(
                item, emphasis_policy=emphasis_policy
            )
        request = conversion.request
        selection = engine_selection_from_binding(item.binding, language=item.language)
        adapter = get_adapter(selection.engine)
        supports_request_measurement = (
            adapter.capabilities().supports_request_measurement
        )
        session_key = _session_compatibility_key(adapter, selection)
        adapter_version = adapter.version()
        api_probe = json_value(
            adapter.probe_api(), label=f"engine {adapter.id!r} API probe"
        )
        synthesis_identity = dict(adapter.canonical_synthesis_identity(selection))
        identity = {
            "schema": _CACHE_SCHEMA,
            "audio_artifact_policy": AUDIO_ARTIFACT_POLICY_ID,
            "segment_id": item.segment_id or item.computed_id(),
            "engine": adapter.id,
            "engine_version": adapter_version,
            "api_probe": api_probe,
            "engine_identity": synthesis_identity,
            "language": selection.language,
            "voice": selection.voice,
            "speaker": selection.speaker,
            "options": dict(selection.options),
            "offline": selection.offline,
        }
        execution_fingerprint = {
            "voicerender_version": _voicerender_version(),
            "audio_artifact_policy": AUDIO_ARTIFACT_POLICY_ID,
            "adapter_id": adapter.id,
            "adapter_version": adapter_version,
            "api_probe_signature": digest(api_probe),
            "canonical_synthesis_identity": synthesis_identity,
            "model": selection.target_id,
            "language": selection.language,
            "voice": selection.voice,
            "speaker": selection.speaker,
            "options": dict(selection.options),
            "request_measurement_supported": supports_request_measurement,
        }
        cache_key = digest(identity)
    except Exception as exc:
        raise PlanError(
            f"Cannot prepare speech occurrence {item.number} before rendering: {exc}"
        ) from exc
    return _PreparedSpeech(
        item=item,
        request=request,
        selection=selection,
        segment_id=item.segment_id or item.computed_id(),
        cache_key=cache_key,
        session_key=session_key,
        supports_request_measurement=supports_request_measurement,
        execution_fingerprint=execution_fingerprint,
    )


def _measurement_fingerprint(outcome: MeasurementOutcome) -> dict[str, Any] | None:
    measurement = outcome.measurement
    if measurement is None:
        return None
    fingerprint = {
        "metric": measurement.unit,
        "measured": measurement.amount,
        "maximum": measurement.maximum,
        "source": measurement.source,
    }
    policy_revision = measurement.details.get("capacity_policy_revision")
    if isinstance(policy_revision, str) and policy_revision.strip():
        fingerprint["capacity_policy_revision"] = policy_revision.strip()
    return fingerprint


def _finalize_execution_fingerprint(fingerprint: dict[str, Any]) -> dict[str, Any]:
    result = dict(fingerprint)
    result["fingerprint_id"] = f"sha256:{digest(fingerprint)}"
    return result


def _read_cache(
    cache_dir: Path, key: str
) -> tuple[Path, dict[str, Any], dict[str, Any]] | None:
    wav = cache_dir / f"{key}.wav"
    sidecar = cache_dir / f"{key}.json"
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema") != _CACHE_SCHEMA
        or data.get("key") != key
        or data.get("audio_artifact_policy") != AUDIO_ARTIFACT_POLICY_ID
        or data.get("renderer_output_policy") != "preserve_silence"
    ):
        return None
    info = data.get("wav")
    render_result = data.get("render_result", {})
    if (
        not isinstance(info, dict)
        or not verified_wav(wav, info)
        or not isinstance(render_result, dict)
    ):
        return None
    return wav, info, render_result


def _replace_file(source: Path, target: Path) -> None:
    """Replace a file, tolerating short-lived Windows sharing violations."""
    attempts = 5 if os.name == "nt" else 1
    for attempt in range(attempts):
        try:
            os.replace(source, target)
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            sleep(0.05 * (attempt + 1))
        else:
            return


def _copy_verified(source: Path, target: Path, info: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.tmp-", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary)
        if not verified_wav(temporary, info):
            raise ArtifactError(f"WAV copy failed integrity validation: {source}")
        _replace_file(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _persist_manifest(
    plan: RenderPlan,
    path: Path,
    plan_id: str,
    artifacts: list[SpeechArtifact],
    *,
    complete: bool,
    producer: Producer,
) -> RenderManifest:
    manifest = RenderManifest(
        render_plan_id=plan_id,
        speech=tuple(artifacts),
        complete=complete,
        producer=producer,
    ).with_identity()
    manifest.validate_against(plan)
    _save_manifest(manifest, path)
    return manifest


def _save_manifest(manifest: RenderManifest, path: Path) -> Path:
    """Persist a manifest, tolerating transient Windows sharing violations."""
    attempts = 5 if os.name == "nt" else 1
    for attempt in range(attempts):
        try:
            return Path(save_manifest(manifest, path))
        except CodecError:
            if attempt + 1 == attempts:
                raise
            sleep(0.05 * (attempt + 1))
    raise AssertionError("manifest save retry loop did not return")


def _failure_report(
    plan: RenderPlan,
    item: SpeechItem,
    segment_id: str,
    outcome: MeasurementOutcome,
) -> PreflightReport:
    measurement = outcome.measurement
    status: Literal["ok", "too_long", "error"]
    report_status: Literal["ok", "replan", "reject"]
    if outcome.disposition is PreflightDisposition.TOO_LONG:
        status = "too_long"
        report_status = "replan"
    else:
        status = "error"
        report_status = "reject"
    check = PreflightCheck(
        segment_number=item.number,
        segment_id=segment_id,
        status=status,
        metric=measurement.unit if measurement is not None else "unknown",
        measured=measurement.amount if measurement is not None else None,
        maximum=measurement.maximum if measurement is not None else None,
        source=(
            measurement.source
            if measurement is not None
            and isinstance(measurement.source, str)
            and measurement.source.strip()
            else "voicerender.render.remeasurement"
        ),
        detail=outcome.error,
    )
    requests: tuple[ReplanRequest, ...] = ()
    if report_status == "replan":
        requests = (
            ReplanRequest(
                segment_number=item.number,
                segment_id=segment_id,
                source=item.source,
                current_level=item.planning_level,
                action="split",
                reason="capacity",
                metric=check.metric,
                measured=check.measured,
                maximum=check.maximum,
            ),
        )
    report = PreflightReport(
        render_plan_id=plan.plan_id or plan.computed_id(),
        source_plan_id=plan.source_plan_id,
        render_profile_id=plan.render_profile_id,
        status=report_status,
        checks=(check,),
        replan=requests,
        producer=Producer(name="voicerender", version=_voicerender_version()),
    ).with_identity()
    report.validate_against(plan)
    return report


def _rejected_report(
    plan: RenderPlan,
    item: SpeechItem,
    segment_id: str,
    error: Exception,
) -> PreflightReport:
    raw_code = getattr(error, "code", None)
    source = (
        raw_code
        if isinstance(raw_code, str) and raw_code.strip()
        else "voicerender.render.session"
    )
    check = PreflightCheck(
        segment_number=item.number,
        segment_id=segment_id,
        status="error",
        metric="unknown",
        measured=None,
        maximum=None,
        source=source,
        detail=str(error) or "Renderer session could not be opened",
    )
    report = PreflightReport(
        render_plan_id=plan.plan_id or plan.computed_id(),
        source_plan_id=plan.source_plan_id,
        render_profile_id=plan.render_profile_id,
        status="reject",
        checks=(check,),
        producer=Producer(name="voicerender", version=_voicerender_version()),
    ).with_identity()
    report.validate_against(plan)
    return report


def _voicerender_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("voicerender")
    except PackageNotFoundError:
        return "0+unknown"


__all__ = [
    "RENDER_DIAGNOSTICS_FILENAME",
    "RENDER_MANIFEST_FILENAME",
    "RenderPlanResult",
    "render_renderplan",
]
