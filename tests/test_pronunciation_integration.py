from __future__ import annotations

import os
from pathlib import Path

import pytest

from voicerender import inspect_g2lex_file, pin_g2lex_files


@pytest.mark.native_pronunciation
@pytest.mark.parametrize("engine", ["kokoro", "kitten"])
def test_native_frontend_applies_local_g2lex(engine: str, tmp_path: Path) -> None:
    if os.environ.get("VOICERENDER_RUN_NATIVE_PRONUNCIATION") != "1":
        pytest.skip(
            "set VOICERENDER_RUN_NATIVE_PRONUNCIATION=1 to run native integration"
        )

    g2lex = pytest.importorskip("g2lex")
    source = tmp_path / "pronunciation.tsv"
    asset = tmp_path / "pronunciation.g2lex"
    source.write_text("flibbertigibbet\tmɑːkɪt\n", encoding="utf-8")
    g2lex.pack_file(
        source,
        asset,
        input_format="tsv",
        source_id="voicerender-native-test",
        metadata={"language": "en-US", "phoneme_encoding": "ipa"},
    )

    target = "v1.0" if engine == "kokoro" else "nano-0.8-int8"
    if engine == "kokoro":
        pykokoro = pytest.importorskip("pykokoro")
        kokorog2p = pytest.importorskip("kokorog2p")
        from pykokoro.prepared_g2p import PreparedG2PAdapter

        inspection = inspect_g2lex_file(asset, engine=engine)
        assert inspection.valid, inspection.to_dict()
        pinned = pin_g2lex_files(asset, engine=engine, language="en-US", target=target)[
            0
        ]

        def phonemize(use_local: bool) -> str:
            g2lex_files = (
                ()
                if not use_local
                else (
                    pykokoro.G2LexFileRef(
                        pinned.path,
                        sha256=pinned.sha256,
                        logical_sha256=pinned.logical_sha256,
                    ),
                )
            )
            config = pykokoro.SynthesisConfig(
                tokenizer_config=pykokoro.TokenizerConfig(
                    lexicons=(),
                    use_spacy=False,
                    g2lex_files=g2lex_files,
                )
            )
            result = PreparedG2PAdapter(g2p_module=kokorog2p).phonemize_context(
                "flibbertigibbet", "en-us", config
            )
            return result.phonemes

        baseline = phonemize(False)
        local = phonemize(True)
        assert local != baseline
        assert local == "mɑkɪt"
        return

    kittensynth = pytest.importorskip("kittensynth")
    inspection = inspect_g2lex_file(asset, engine=engine)
    assert inspection.valid, inspection.to_dict()
    pinned = pin_g2lex_files(asset, engine=engine, language="en-US", target=target)[0]

    def phonemize(use_local: bool):
        g2lex_files = (
            ()
            if not use_local
            else (
                kittensynth.G2LexFileRef(
                    pinned.path,
                    sha256=pinned.sha256,
                    logical_sha256=pinned.logical_sha256,
                ),
            )
        )
        config = kittensynth.KittenG2PConfig(
            language="en-us",
            lexicons=(),
            g2lex_files=g2lex_files,
            lexicon_data_policy="installed-only",
            heteronym_policy="off",
        )
        with kittensynth.KittenG2P(config) as frontend:
            return frontend.phonemize_prepared("flibbertigibbet")

    baseline = phonemize(False)
    local = phonemize(True)
    assert local.phonemes != baseline.phonemes
    assert local.phonemes == "mɑːkɪt"
    assert any(trace.source == "local-g2lex" for trace in local.pronunciation_trace)
