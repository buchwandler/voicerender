# Public pronunciation-source API

VoiceRender provides a typed, engine-neutral API for discovering named pronunciation sources, inspecting and pinning local G2Lex files, resolving profile options, and inspecting the engine-reported effective stack. Kokoro and Kitten retain ownership of phonemization and native asset resolution. VoiceRender does not add a G2P implementation.

## Consumer version and imports

The minimum VoiceRender version that provides this contract is **0.2.16**. Consumers can depend on `voicerender>=0.2.16` and install the optional native integration they use:

```bash
python -m pip install "voicerender[kokoro]"
python -m pip install "voicerender[kitten]"
```

Import API functions and records from the `voicerender` package root:

```python
from voicerender import (
    G2LexFileRef,
    G2LexInspection,
    LexiconCatalogEntry,
    LexiconDiscoveryResult,
    PronunciationStack,
    PronunciationStackSource,
    discover_lexicons,
    inspect_g2lex_file,
    inspect_lexicon,
    inspect_pronunciation_stack,
    pin_g2lex_files,
    resolve_pronunciation_options,
)
```

These record types are frozen and provide `to_dict()` projections with JSON-compatible values. Unknown metadata remains unknown rather than being presented as unsupported. Existing `LexiconCatalogEntry` consumers remain supported.

## API stages

1. `discover_lexicons()` lists named selectors and catalog diagnostics without opening a synthesis runtime. `inspect_lexicon()` resolves one selector and rejects unknown or ambiguous selections.
2. `inspect_g2lex_file()` reads a local G2Lex manifest. `pin_g2lex_files()` validates ordered local sources and returns canonical references containing content hashes and known language/encoding metadata.
3. `resolve_pronunciation_options()` canonicalizes the dedicated pronunciation arguments together with generic engine options. It preserves unrelated options, source order, and explicit clears. Omitted values leave generic options available; empty selections explicitly clear them.
4. Profile creation and role updates use the same resolver. Preflight rechecks saved file pins and rejects changed or invalid files; preflight does not synthesize audio. Engine request measurement may still require the selected native integration and its installed assets.
5. `inspect_pronunciation_stack()` reports the source order and precedence confirmed by the engine. A stack can be unresolved when the engine cannot confirm its effective sources; do not infer precedence from profile options alone.

## Local G2Lex example

Inspect and pin the local file before resolving options. This example uses Kitten; use the matching engine and target for another binding:

```python
from pathlib import Path

from voicerender import (
    inspect_g2lex_file,
    inspect_pronunciation_stack,
    pin_g2lex_files,
    resolve_pronunciation_options,
)

engine = "kitten"
target = "nano-0.8-int8"
language = "en-US"
source_path = Path("./custom-pronunciations.g2lex")

inspection = inspect_g2lex_file(source_path, engine=engine)
if not inspection.valid:
    raise ValueError(inspection.reason or "Invalid G2Lex file")

pinned = pin_g2lex_files(
    source_path,
    engine=engine,
    language=language,
    target=target,
)
options = resolve_pronunciation_options(
    engine=engine,
    language=language,
    target=target,
    options={},
    g2lex_files=pinned,
    lexicon_data_policy="installed-only",
)
stack = inspect_pronunciation_stack(
    {"renderer": engine, "target_id": target, "options": options},
    language=language,
)
print(stack.to_dict())
```

For Kitten, use `engine = "kitten"` and the target from the selected Kitten model, for example `"nano-0.8-int8"`. `pin_g2lex_files()` rejects known language or pronunciation-encoding incompatibilities. `compatible=None` in a file inspection means compatibility is unknown, not that the file is invalid.
VoiceRender fails closed for local files: validity must be explicit at the API boundary. Kitten reports `valid` directly; the Kokoro adapter maps a successful PyKokoro inspection through its validated G2Lex reader to `valid=True`. Inspection failures and any explicit `valid=False` remain invalid, and other adapters that omit validity are treated as invalid. Consumers should not bypass this validation by manually constructing a reference.

## Named sources and offline use

Discovery accepts `engine`, `language`, `target`, `offline`, `refresh`, and `preference`. `offline=True` is forwarded to the native catalog provider. It does not initialize a synthesis model or provision named assets. Use local files when catalog metadata is not available offline.

`lexicon_data_policy="installed-only"` requires selected named sources to already be available to the native engine. With `"auto"`, any provisioning of a selected named source remains native-engine behavior. VoiceRender does not download model assets during discovery, local-file inspection, pinning, or option resolution. Local G2Lex files are runtime inputs, not named assets to install.

Example discovery calls for each engine:

```python
kokoro_catalog = discover_lexicons(
    engine="kokoro", language="en-US", target="v1.0", offline=True
)
kitten_catalog = discover_lexicons(
    engine="kitten", language="en-US", target="nano-0.8-int8", offline=True
)

for entry in kokoro_catalog.entries:
    print(entry.selector, entry.installed, entry.model_support)
```

## CLI examples

List and inspect named sources, then inspect a local file:

```bash
voicerender lexicons list --engine kokoro --lang en-US --target v1.0 --offline
voicerender lexicons inspect lexhint --engine kokoro --lang en-US --target v1.0 --offline
voicerender lexicons inspect-file ./custom-pronunciations.g2lex

voicerender lexicons list --engine kitten --lang en-US --target nano-0.8-int8 --offline
voicerender lexicons inspect public-en --engine kitten --lang en-US --target nano-0.8-int8 --offline
```

Create or bind a profile with an ordered named stack and a local source using `--lexicon` and `--g2lex`. The local files are content-pinned when the profile is created or updated. Profile inspection and preflight show the effective stack and reject changed pins before synthesis. Existing generic `options["lexicons"]` bindings remain supported.

## Optional native integration tests

The deterministic default test run skips native frontend integration. To run the marker-gated test with installed Kokoro and Kitten extras:

```bash
VOICERENDER_RUN_NATIVE_PRONUNCIATION=1 pytest -q -m native_pronunciation tests/test_pronunciation_integration.py
```

Each engine case skips when its optional package is unavailable. The test builds a small valid G2Lex asset and checks that native frontend phonemes or trace data reflect the selected local pronunciation; it does not compare generated audio.
