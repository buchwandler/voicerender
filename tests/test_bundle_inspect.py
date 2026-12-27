from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import tomlkit
from renderplan import (
    RenderManifest,
    RenderPlan,
    RoleProfile,
    SourceSpan,
    SpeechArtifact,
    SpeechItem,
    load_plan,
    save_manifest,
    save_plan,
    save_profile,
)

from voicerender import cli
from voicerender.audio_artifacts import AUDIO_ARTIFACT_POLICY_ID
from voicerender.bundle_contract import BundleContractError
from voicerender.bundle_inspect import inspect_bundle
from voicerender.bundle_render_inspect import (
    inspect_bundle_audio_artifacts,
    inspect_bundle_render,
)
from voicerender.bundle_roles import BundleRolesError
from voicerender.storage import atomic_wav
from voicerender.variants import list_bundle_variants


def _write_bundle(tmp_path: Path, name: str = "bundle") -> Path:
    root = tmp_path / f"{name}.ssmd-bundle"
    root.mkdir()
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "ssmdconvert.document",
                "schema_version": 1,
                "ssmd_version": "0.9",
                "document": {"id": "document-0001", "path": "document.ssmd.md"},
            }
        ),
        encoding="utf-8",
    )
    source = root / "document.ssmd.md"
    source.write_text("A small document.", encoding="utf-8")
    utterplan = root / "utterplan"
    utterplan.mkdir()
    inventory: dict[str, Any] = {
        "format": "utterplan.bundle-role-inventory",
        "version": 1,
        "bundle_kind": "document",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "uses_default_role": False,
        "implicit_occurrences": 0,
        "roles": [{"name": "narrator", "occurrences": 1}],
        "items": [
            {
                "id": "document-0001",
                "source": "document.ssmd.md",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "plan": "utterplan/document.utterplan.toml",
                "plan_id": "sha256:" + "1" * 64,
                "explicit_roles": ["narrator"],
                "uses_default_role": False,
                "implicit_occurrences": 0,
                "explicit_occurrences": {"narrator": 1},
            }
        ],
    }
    (utterplan / "role-inventory.toml").write_text(
        tomlkit.dumps(inventory), encoding="utf-8"
    )
    return root


def _make_profile(voice: str, *, target: str = "model-a"):
    from renderplan import RenderProfile

    return RenderProfile(
        roles={
            "narrator": RoleProfile(
                language="en-US",
                binding={"renderer": "kokoro", "target_id": target, "voice": voice},
            )
        },
        default_role="narrator",
    ).with_identity()


def _make_quality_profile(quality: str) -> Any:
    from renderplan import RenderProfile

    return RenderProfile(
        roles={
            "narrator": RoleProfile(
                language="en-US",
                binding={
                    "renderer": "chatterbox",
                    "target_id": "turbo",
                    "options": {"quality": quality},
                },
            )
        },
        default_role="narrator",
    ).with_identity()


def _write_variant(
    root: Path, voice: str, *, profile: Any | None = None
) -> tuple[str, Any]:
    profile = profile or _make_profile(voice)
    profile_id = profile.profile_id or profile.computed_id()
    variant_name = f"narration--{profile_id.removeprefix('sha256:')[:12]}"
    variant_dir = root / "renderplan" / variant_name
    variant_dir.mkdir(parents=True)
    save_profile(profile, variant_dir / "renderprofile.toml")
    speech = SpeechItem(
        number=1,
        text="This is a fixture.",
        language="en-US",
        role="narrator",
        binding={"renderer": "kokoro", "target_id": "model-a"},
        source=(SourceSpan(locator="document.ssmd.md", start=1, end=2),),
    )
    plan = RenderPlan(
        source_plan_id="sha256:" + "2" * 64,
        render_profile_id=profile_id,
        flow=(speech,),
    ).with_identity()
    save_plan(plan, variant_dir / "document.renderplan.toml")
    return variant_name, profile


def test_inspect_without_profile_or_variants_is_read_only(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path)
    result = inspect_bundle(root)
    assert result.roles.ready is None
    assert result.roles.coverage is None
    assert result.variants.variants == ()
    assert not (root / "renderplan").exists()
    assert not (root / "voicerender").exists()
    assert result.to_dict()["format"] == "voicerender-bundle-inspect"


def test_inspect_lists_multiple_variants_and_reuses_existing_render_state(
    tmp_path: Path,
) -> None:
    root = _write_bundle(tmp_path)
    first, _ = _write_variant(root, "voice-a")
    second, _ = _write_variant(root, "voice-b")
    invalid = root / "renderplan" / "broken--variant"
    invalid.mkdir()
    output_root = tmp_path / "custom-output-root"

    result = inspect_bundle(root, output_root=output_root)
    assert {variant.name for variant in result.variants.variants} >= {first, second}
    assert result.variants.output_root == output_root.resolve()
    assert all(
        variant.render_status == "not_rendered"
        for variant in result.variants.variants
        if variant.name in {first, second}
    )
    invalid_result = next(
        variant for variant in result.variants.variants if variant.name == invalid.name
    )
    assert invalid_result.plan_status == "invalid"
    assert invalid_result.validation_error
    assert not output_root.exists()
    assert not (root / "voicerender").exists()
    assert (
        result.variants.to_dict()
        == list_bundle_variants(root, output_root=output_root).to_dict()
    )


def test_selected_variant_uses_immutable_profile_snapshot_not_authored_file(
    tmp_path: Path,
) -> None:
    root = _write_bundle(tmp_path)
    variant_name, snapshot = _write_variant(root, "snapshot-voice")
    authored_path = tmp_path / "mutable.renderprofile.toml"
    authored = _make_profile("current-voice", target="current-model")
    save_profile(authored, authored_path)

    selected = inspect_bundle(root, variant=variant_name)
    assert selected.roles.profile_source == "variant"
    assert selected.roles.profile_path == (
        root / "renderplan" / variant_name / "renderprofile.toml"
    )
    assert selected.roles.profile_id == snapshot.profile_id
    assert selected.roles.roles[0].voice_identity is not None
    assert selected.roles.roles[0].voice_identity.voice == "snapshot-voice"
    assert selected.roles.ready is True

    current = inspect_bundle(root, profile=authored_path)
    assert current.roles.profile_source == "profile"
    assert current.roles.roles[0].voice_identity is not None
    assert current.roles.roles[0].voice_identity.voice == "current-voice"


def test_compare_profile_reports_matching_identity_and_is_read_only(
    tmp_path: Path,
) -> None:
    root = _write_bundle(tmp_path)
    variant_name, snapshot = _write_variant(root, "matching-voice")
    authored_path = tmp_path / "authored.renderprofile.toml"
    save_profile(snapshot, authored_path)
    before = authored_path.read_bytes()

    result = inspect_bundle(
        root,
        variant=variant_name,
        compare_profile=authored_path,
    )

    comparison = result.profile_comparison
    assert comparison is not None
    assert comparison.status == "match"
    assert comparison.identity_match is True
    assert comparison.authored_profile_id_valid is True
    assert comparison.differences == ()
    assert authored_path.read_bytes() == before
    assert not (root / "voicerender").exists()


def test_compare_profile_reports_quality_difference_and_stale_id(
    tmp_path: Path,
) -> None:
    root = _write_bundle(tmp_path)
    variant_name, _ = _write_variant(
        root,
        "snapshot-voice",
        profile=_make_quality_profile("fp32"),
    )
    authored = _make_quality_profile("q4f16")
    authored_path = tmp_path / "authored.renderprofile.toml"
    save_profile(authored, authored_path)
    document = tomlkit.parse(authored_path.read_text(encoding="utf-8"))
    document["profile_id"] = "sha256:" + "f" * 64
    authored_path.write_text(tomlkit.dumps(document), encoding="utf-8")

    result = inspect_bundle(
        root,
        variant=variant_name,
        compare_profile=authored_path,
    )

    comparison = result.profile_comparison
    assert comparison is not None
    assert comparison.status == "different"
    assert comparison.identity_match is False
    assert comparison.authored_profile_id_valid is False
    assert comparison.authored_profile_id_stale is True
    quality = [
        difference
        for difference in comparison.differences
        if difference.field == "binding.options.quality"
    ]
    assert len(quality) == 1
    assert quality[0].authored_value == "q4f16"
    assert quality[0].variant_value == "fp32"
    assert comparison.recommended_action is not None
    assert "utterplan bundle render" in comparison.recommended_action


def test_compare_profile_redacts_transcript_and_parse_errors_structurally(
    tmp_path: Path,
) -> None:
    root = _write_bundle(tmp_path)
    variant_name, _ = _write_variant(root, "redacted")
    authored_path = tmp_path / "authored.renderprofile.toml"
    authored = _make_profile("authored")
    authored.roles["narrator"].binding["options"] = {
        "transcript": "secret transcript",
        "voice_source": {"kind": "reference", "sha256": "abc", "transcript": "secret"},
    }
    save_profile(authored, authored_path)

    result = inspect_bundle(root, variant=variant_name, compare_profile=authored_path)
    comparison = result.profile_comparison
    assert comparison is not None
    rendered = json.dumps(comparison.to_dict())
    assert "secret transcript" not in rendered
    assert "secret" not in rendered

    authored_path.write_text("not = [valid", encoding="utf-8")
    errored = inspect_bundle(root, variant=variant_name, compare_profile=authored_path)
    error = errored.profile_comparison
    assert error is not None
    assert error.status == "error"
    assert error.error_code == "profile.compare_invalid"
    assert error.error_message


def test_compare_profile_requires_an_exact_variant(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path)
    authored_path = tmp_path / "authored.renderprofile.toml"
    save_profile(_make_profile("authored"), authored_path)

    with pytest.raises(BundleRolesError) as error:
        inspect_bundle(root, compare_profile=authored_path)
    assert error.value.code == "bundle.roles_invalid"


def test_bundle_inspect_cli_compare_profile_json_and_human(
    tmp_path: Path, capsys
) -> None:
    root = _write_bundle(tmp_path)
    variant_name, snapshot = _write_variant(root, "cli-snapshot")
    authored_path = tmp_path / "authored.renderprofile.toml"
    save_profile(snapshot, authored_path)

    assert (
        cli.main(
            [
                "bundle",
                "inspect",
                str(root),
                "--variant",
                variant_name,
                "--compare-profile",
                str(authored_path),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["profile_comparison"]["status"] == "match"

    assert (
        cli.main(
            [
                "bundle",
                "inspect",
                str(root),
                "--variant",
                variant_name,
                "--compare-profile",
                str(authored_path),
            ]
        )
        == 0
    )
    assert "Profile comparison" in capsys.readouterr().out


def test_inspect_profile_with_no_variants_reports_readiness(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path)
    authored_path = tmp_path / "cast.renderprofile.toml"
    save_profile(_make_profile("ready-without-variant"), authored_path)

    result = inspect_bundle(root, profile=authored_path)
    assert result.roles.ready is True
    assert result.roles.profile_source == "profile"
    assert result.variants.variants == ()
    assert not (root / "renderplan").exists()
    assert not (root / "voicerender").exists()


def test_check_readiness_does_not_require_render_completion(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path)
    variant_name, _ = _write_variant(root, "ready-voice")
    result = inspect_bundle(root, variant=variant_name)
    assert result.roles.ready is True
    assert result.variants.variants[0].render_status == "not_rendered"


def test_invalid_selected_variant_is_actionable(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path)
    with pytest.raises(BundleContractError) as error:
        inspect_bundle(root, variant="missing--variant")
    assert error.value.code == "variant.invalid"
    assert "missing--variant" in str(error.value)


def test_render_state_matches_existing_variants_api(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path)
    _write_variant(root, "same-state")
    inspected = inspect_bundle(root)
    listed = list_bundle_variants(root)
    assert [item.to_dict() for item in inspected.variants.variants] == [
        item.to_dict() for item in listed.variants
    ]


def test_bundle_roles_and_inspect_cli_variant_human_json_and_check(
    tmp_path: Path, capsys
) -> None:
    root = _write_bundle(tmp_path)
    variant_name, _ = _write_variant(root, "cli-snapshot")

    assert (
        cli.main(
            [
                "bundle",
                "roles",
                str(root),
                "--variant",
                variant_name,
                "--check",
                "--json",
            ]
        )
        == 0
    )
    roles_json = capsys.readouterr().out
    roles_payload = json.loads(roles_json)
    assert roles_payload["profile"]["source"] == "variant"
    assert roles_payload["ready"] is True
    assert "VoiceRender bundle roles" not in roles_json

    assert cli.main(["bundle", "inspect", str(root), "--json"]) == 0
    inspect_json = capsys.readouterr().out
    inspect_payload = json.loads(inspect_json)
    assert inspect_payload["format"] == "voicerender-bundle-inspect"
    assert len(inspect_payload["variants"]["variants"]) == 1

    assert cli.main(["bundle", "inspect", str(root)]) == 0
    human = capsys.readouterr().out
    assert "VoiceRender bundle inspect" in human
    assert "Variants" in human
    assert "\nCast\n" not in human

    assert cli.main(["bundle", "inspect", str(root), "--check", "--json"]) == 2
    error = json.loads(capsys.readouterr().out)
    assert error["error_code"] == "bundle.roles_invalid"


def test_bundle_render_inspection_is_selection_aware_and_read_only(
    tmp_path: Path,
) -> None:
    root = _write_bundle(tmp_path)
    variant, _ = _write_variant(root, "render-inspection")
    plan_path = root / "renderplan" / variant / "document.renderplan.toml"
    plan = load_plan(plan_path)
    first = plan.speech[0]
    second = replace(first, number=2, segment_id=None, text="A second sentence.")
    plan = replace(plan, flow=(first, second), plan_id=None).with_identity()
    save_plan(plan, plan_path)

    output_root = tmp_path / "voice-output"
    output = output_root / variant / "document-0001"
    output.mkdir(parents=True)
    info = atomic_wav(output / first.wav, [0.0, 0.1, -0.1], 24000)
    artifact = SpeechArtifact(
        segment_number=first.number,
        segment_id=first.segment_id or first.computed_id(),
        wav=first.wav,
        sha256=f"sha256:{info['sha256']}",
        frames=int(info["frames"]),
        sample_rate=int(info["sample_rate"]),
        channels=int(info["channels"]),
    )
    manifest = RenderManifest(
        render_plan_id=plan.plan_id or plan.computed_id(),
        speech=(artifact,),
        complete=False,
    ).with_identity()
    save_manifest(manifest, output / "render-manifest.toml")
    (output / "render-diagnostics.json").write_text(
        json.dumps({"audio_artifact_policy": AUDIO_ARTIFACT_POLICY_ID}),
        encoding="utf-8",
    )
    before = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }

    inspected = inspect_bundle_render(root, variant=variant, output_root=output_root)

    owner_inventories = inspect_bundle_audio_artifacts(
        root, variant=variant, output_root=output_root
    )
    assert len(owner_inventories) == 1
    assert owner_inventories[0].chapter_id == "document-0001"
    assert owner_inventories[0].render_plan.plan_id == plan.plan_id
    assert owner_inventories[0].inventory.artifacts[0].availability == "available"
    unselected_speech = inspect_bundle_audio_artifacts(
        root, variant=variant, output_root=output_root, speech="2"
    )
    assert not unselected_speech[0].inventory.artifacts
    assert inspected.state == "partial"
    assert [item.state for item in inspected.selected_occurrences] == [
        "reusable",
        "missing",
    ]
    assert inspected.rendered_occurrences[0].number == 1
    assert inspected.missing_occurrences[0].number == 2
    assert not inspected.force_required
    assert inspected.reset_safe
    assert inspected.replacement_safe
    assert inspected.to_dict()["format"] == "voicerender-bundle-render-inspection"
    after = {
        path.relative_to(tmp_path): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert after == before

    (output / first.wav).write_bytes(b"corrupt output")
    corrupted = inspect_bundle_render(root, variant=variant, output_root=output_root)
    assert corrupted.corrupt_occurrences[0].number == 1
    assert not corrupted.force_required


def test_bundle_render_inspection_reports_stale_and_unsafe_reset(
    tmp_path: Path,
) -> None:
    root = _write_bundle(tmp_path)
    variant, _ = _write_variant(root, "stale-render-inspection")
    output_root = tmp_path / "voice-output"
    output = output_root / variant / "document-0001"
    output.mkdir(parents=True)
    (output / "000001.wav").mkdir()
    plan = load_plan(root / "renderplan" / variant / "document.renderplan.toml")
    stale_manifest = RenderManifest(
        render_plan_id=plan.plan_id or plan.computed_id(),
        speech=(),
        complete=False,
    ).with_identity()
    save_manifest(stale_manifest, output / "render-manifest.toml")
    (output / "render-diagnostics.json").write_text(
        json.dumps({"audio_artifact_policy": "voicerender.raw-synthesis.v2"}),
        encoding="utf-8",
    )

    inspected = inspect_bundle_render(root, variant=variant, output_root=output_root)

    assert inspected.state == "stale"
    assert inspected.stale_occurrences
    assert (
        inspected.stale_occurrences[0].detail
        == "render output predates the current VoiceRender audio artifact policy"
    )
    assert inspected.force_required
    assert not inspected.reset_safe
    assert not inspected.replacement_safe
    assert inspected.reset_detail is not None
