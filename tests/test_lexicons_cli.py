from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from renderplan import RenderProfile, RoleProfile

from voicerender import cli
from voicerender.lexicons import LexiconCatalogEntry
from voicerender.renderprofile import load_render_profile


def _entry() -> LexiconCatalogEntry:
    return LexiconCatalogEntry(
        selector="lexhint",
        engine="kokoro",
        language="en",
        locale="en-US",
        asset_id="en-us:lexhint",
        data_backend="lexphon",
        default=False,
        installed=True,
        models=("v1.0",),
        model_support="known",
        display_name="LexHint",
        phoneme_encoding="ipa",
        data_version="2026.1",
    )


class _Adapter:
    id = "kokoro"

    def __init__(self) -> None:
        self.discovery_args = None
        self.inspected_path = None
        self.inspection = {
            "valid": True,
            "path": "/unused.g2lex",
            "sha256": "sha256:" + "a" * 64,
            "logical_sha256": "sha256:" + "b" * 64,
            "metadata": {
                "language": "en-us",
                "phoneme_encoding": "ipa",
                "id": "local-test",
            },
        }

    def capabilities(self):
        return SimpleNamespace(supports_lexicons=True)

    def discover_lexicons(self, **kwargs):
        self.discovery_args = kwargs
        return (_entry(),), SimpleNamespace()

    def inspect_g2lex_file(self, path):
        self.inspected_path = path
        return self.inspection


def test_lexicon_list_and_inspect_json_preserve_catalog_fields(
    monkeypatch, capsys
) -> None:
    adapter = _Adapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    assert (
        cli.main(
            [
                "lexicons",
                "list",
                "--engine",
                "kokoro",
                "--lang",
                "en-US",
                "--target",
                "v1.0",
                "--json",
            ]
        )
        == 0
    )
    rows = json.loads(capsys.readouterr().out)
    assert rows == [_entry().to_dict()]
    assert adapter.discovery_args == {
        "language": "en-US",
        "model": "v1.0",
        "offline": False,
        "refresh": False,
        "preference": "auto",
    }

    assert (
        cli.main(["lexicons", "inspect", "lexhint", "--lang", "en-US", "--json"]) == 0
    )
    assert json.loads(capsys.readouterr().out) == _entry().to_dict()


def test_inspect_file_uses_engine_bridge_and_emits_stable_json(
    monkeypatch, capsys, tmp_path
):
    adapter = _Adapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)
    source = tmp_path / "local.g2lex"
    source.write_bytes(b"fixture")

    assert cli.main(["lexicons", "inspect-file", str(source), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["metadata"] == adapter.inspection["metadata"]
    assert adapter.inspected_path == source.resolve().as_posix()


def test_profile_create_pins_and_persists_ordered_pronunciation_sources(
    monkeypatch, capsys, tmp_path
):
    adapter = _Adapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda engine: adapter)
    source = tmp_path / "custom.g2lex"
    source.write_bytes(b"fixture")
    output = tmp_path / "profile"
    captured = {}

    def fake_create_render_profile(**kwargs):
        captured.update(kwargs)
        role = RoleProfile(
            language=kwargs["language"],
            binding={
                "renderer": kwargs["engine"],
                "target_id": kwargs["target_id"],
                "options": dict(kwargs["options"] or {}),
            },
        )
        return RenderProfile(
            roles={kwargs["role"]: role}, default_role=kwargs["role"]
        ).with_identity()

    monkeypatch.setattr(cli, "create_render_profile", fake_create_render_profile)
    assert (
        cli.main(
            [
                "profile",
                "create",
                "--engine",
                "kokoro",
                "--target",
                "v1.0",
                "--language",
                "en-US",
                "--voice",
                "af_heart",
                "--lexicon",
                "lexhint",
                "--lexicon",
                "gold",
                "--g2lex",
                str(source),
                "--lexicon-data-policy",
                "installed-only",
                "--output",
                str(output),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    options = captured["options"]
    assert options["lexicons"] == ["lexhint", "gold"]
    assert options["lexicon_data_policy"] == "installed-only"
    assert options["g2lex_files"] == [
        {
            "path": source.resolve().as_posix(),
            "sha256": "sha256:" + "a" * 64,
            "logical_sha256": "sha256:" + "b" * 64,
            "language": "en-us",
            "phoneme_encoding": "ipa",
        }
    ]
    saved = load_render_profile(output.with_name("profile.renderprofile.toml"))
    saved_options = saved.roles["narrator"].binding["options"]
    assert saved_options == options
    assert "None" not in (output.with_name("profile.renderprofile.toml").read_text())


def test_profile_pronunciation_flags_reject_duplicates_and_generic_conflicts(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setattr(
        cli,
        "create_render_profile",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("profile should not be created")
        ),
    )
    base = [
        "profile",
        "create",
        "--engine",
        "kokoro",
        "--target",
        "v1.0",
        "--language",
        "en-US",
        "--voice",
        "af_heart",
        "--output",
        str(tmp_path / "failed"),
        "--json",
    ]
    for extra in (
        ["--lexicon", "gold", "--lexicon", "gold"],
        ["--lexicon", "gold", "--option", 'lexicons=["lexhint"]'],
        [
            "--lexicon-data-policy",
            "auto",
            "--option",
            'lexicon_data_policy="installed-only"',
        ],
    ):
        assert cli.main([*base, *extra]) == 1
        assert json.loads(capsys.readouterr().out)["status"] == "error"

    adapter = _Adapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda engine: adapter)
    source = tmp_path / "duplicate.g2lex"
    source.write_bytes(b"fixture")
    assert cli.main([*base, "--g2lex", str(source), "--g2lex", str(source)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_generic_lexicons_option_remains_backward_compatible(
    monkeypatch, capsys, tmp_path
):
    captured = {}

    def fake_create_render_profile(**kwargs):
        captured.update(kwargs)
        role = RoleProfile(
            language=kwargs["language"],
            binding={"renderer": kwargs["engine"], "target_id": kwargs["target_id"]},
        )
        return RenderProfile(
            roles={kwargs["role"]: role}, default_role=kwargs["role"]
        ).with_identity()

    monkeypatch.setattr(cli, "create_render_profile", fake_create_render_profile)
    assert (
        cli.main(
            [
                "profile",
                "create",
                "--engine",
                "kokoro",
                "--target",
                "v1.0",
                "--language",
                "en-US",
                "--voice",
                "af_heart",
                "--option",
                'lexicons=["gold"]',
                "--output",
                str(tmp_path / "generic"),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert captured["options"]["lexicons"] == ["gold"]


def test_cli_and_direct_profile_creation_have_identical_pronunciation_identity(
    monkeypatch, capsys, tmp_path
):
    from voicerender.engines.base import RenderProfileFragment
    from voicerender.engines.selection import EngineRequest
    from voicerender.renderprofile import create_render_profile

    adapter = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(supports_lexicons=True)
    )
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    def resolve_fragment(
        request: EngineRequest,
    ) -> tuple[None, RenderProfileFragment]:
        return None, RenderProfileFragment(
            binding={
                "renderer": request.engine,
                "target_id": request.target_id,
                "voice": request.voice,
                "options": dict(request.options),
            },
            token_fields=(),
            frontend="kokoro",
            pronunciation="native",
        )

    monkeypatch.setattr("voicerender.renderprofile._resolve_fragment", resolve_fragment)
    options = {"g2p_fallback": "espeak", "short_sentence": "off"}
    direct = create_render_profile(
        engine="kokoro",
        target_id="v1.0",
        language="en-US",
        voice="af_heart",
        options=options,
        lexicons=["public-en"],
        lexicon_data_policy="installed-only",
    )
    output = tmp_path / "parity.renderprofile.toml"

    assert (
        cli.main(
            [
                "profile",
                "create",
                "--engine",
                "kokoro",
                "--target",
                "v1.0",
                "--language",
                "en-US",
                "--voice",
                "af_heart",
                "--lexicon",
                "public-en",
                "--lexicon-data-policy",
                "installed-only",
                "--short-sentence",
                "off",
                "--option",
                'g2p_fallback="espeak"',
                "--output",
                str(output),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    loaded = load_render_profile(output)

    assert loaded.profile_id == direct.profile_id == payload["profile_id"]
    assert loaded.roles["narrator"].binding == direct.roles["narrator"].binding


def test_bind_and_role_set_parsers_expose_dedicated_flags(tmp_path: Path) -> None:
    source = str(tmp_path / "profile.renderprofile.toml")
    for command in ("bind", "role"):
        args = ["profile", command]
        if command == "role":
            args.append("set")
        args.extend(
            [
                source,
                "guest",
                "--engine",
                "kokoro",
                "--target",
                "v1.0",
                "--language",
                "en-US",
                "--lexicon",
                "gold",
                "--g2lex",
                "local.g2lex",
                "--lexicon-data-policy",
                "auto",
                "-o",
                str(tmp_path / "out.toml"),
            ]
        )
        parsed = cli.build_parser().parse_args(args)
        assert parsed.lexicon == ["gold"]
        assert parsed.g2lex == [Path("local.g2lex")]
        assert parsed.lexicon_data_policy == "auto"


def test_kitten_profile_create_pins_local_g2lex_and_preserves_policy(
    monkeypatch, capsys, tmp_path
):
    adapter = _Adapter()
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda engine: adapter)
    source = tmp_path / "kitten.g2lex"
    source.write_bytes(b"kitten pronunciation fixture")
    captured = {}

    def fake_create_render_profile(**kwargs):
        captured.update(kwargs)
        role = RoleProfile(
            language=kwargs["language"],
            binding={
                "renderer": kwargs["engine"],
                "target_id": kwargs["target_id"],
                "options": dict(kwargs["options"] or {}),
            },
        )
        return RenderProfile(roles={kwargs["role"]: role}, default_role=kwargs["role"])

    monkeypatch.setattr(cli, "create_render_profile", fake_create_render_profile)
    assert (
        cli.main(
            [
                "profile",
                "create",
                "--engine",
                "kitten",
                "--target",
                "nano-0.8-int8",
                "--language",
                "en-US",
                "--voice",
                "Jasper",
                "--g2lex",
                str(source),
                "--lexicon-data-policy",
                "installed-only",
                "--option",
                'heteronym_policy="off"',
                "--output",
                str(tmp_path / "kitten-profile"),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    options = captured["options"]
    assert options["heteronym_policy"] == "off"
    assert options["lexicon_data_policy"] == "installed-only"
    assert options["g2lex_files"][0]["path"] == source.resolve().as_posix()
    assert options["g2lex_files"][0]["sha256"] == adapter.inspection["sha256"]


def test_kitten_profile_inspection_includes_effective_pronunciation_stack(
    monkeypatch, capsys, tmp_path
):
    class KittenAdapter(_Adapter):
        id = "kitten"

        def pronunciation_stack(self, **kwargs):
            return {
                "engine": "kitten",
                "language": kwargs["language"],
                "precedence": ["local G2Lex", "contextual heteronyms", "eSpeak"],
                "local_g2lex": [{"path": "local.g2lex", "status": "valid"}],
            }

    monkeypatch.setattr(
        "voicerender.lexicons_api.get_adapter", lambda engine: KittenAdapter()
    )
    role = RoleProfile(
        language="en-US",
        binding={
            "renderer": "kitten",
            "target_id": "nano-0.8-int8",
            "voice": "Jasper",
            "options": {"g2lex_files": [{"path": "local.g2lex"}]},
        },
    )
    profile = RenderProfile(
        roles={"narrator": role}, default_role="narrator"
    ).with_identity()
    path = tmp_path / "kitten.renderprofile.toml"
    cli.save_render_profile(profile, path)

    assert cli.main(["profile", "inspect", str(path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    stack = payload["roles"][0]["pronunciation_stack"]
    assert stack["precedence"] == ["local G2Lex", "contextual heteronyms", "eSpeak"]
    assert stack["local_g2lex"][0]["status"] == "valid"


def test_inspect_file_preserves_adapter_invalidity(monkeypatch, capsys, tmp_path):
    adapter = _Adapter()
    adapter.inspection["valid"] = False
    adapter.inspection["compatible"] = False
    adapter.inspection["reason"] = "invalid G2Lex"
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)
    source = tmp_path / "invalid.g2lex"
    source.write_bytes(b"invalid")

    assert cli.main(["lexicons", "inspect-file", str(source), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is False
    assert payload["compatible"] is False
    assert payload["reason"] == "invalid G2Lex"


def test_profile_create_rejects_invalid_local_g2lex_before_pinning(
    monkeypatch, capsys, tmp_path
):
    adapter = _Adapter()
    adapter.inspection["valid"] = False
    adapter.inspection["reason"] = "invalid G2Lex"
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda engine: adapter)
    monkeypatch.setattr(
        cli,
        "create_render_profile",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("invalid G2Lex must stop profile creation")
        ),
    )
    source = tmp_path / "invalid.g2lex"
    source.write_bytes(b"invalid")

    assert (
        cli.main(
            [
                "profile",
                "create",
                "--engine",
                "kitten",
                "--target",
                "nano-0.8-int8",
                "--language",
                "en-US",
                "--g2lex",
                str(source),
                "--output",
                str(tmp_path / "invalid-profile"),
                "--json",
            ]
        )
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert "invalid G2Lex" in payload["error"]


def test_lexicon_list_preserves_typed_unsupported_diagnostics(
    monkeypatch, capsys
) -> None:
    adapter = SimpleNamespace(
        capabilities=lambda: SimpleNamespace(supports_lexicons=False)
    )
    monkeypatch.setattr("voicerender.lexicons_api.get_adapter", lambda _engine: adapter)

    assert cli.main(["lexicons", "list", "--engine", "piper", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["error_code"] == "pronunciation.unsupported_capability"
