---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: v0.2.14
kind: fixed
summary: Fixed MimoSynth rendering for engines without authoritative request measurement
status: accepted
audience: null
scopes: []
source_refs:
  - tl:task-0064
  - git:10534b1c4f900c97d0e4a0eaca08cb9802fd03ad
paths:
  - .ledger/releaseledger/data/ledgers/main/events/events.jsonl
  - .ledger/releaseledger/data/ledgers/main/releases/v0.2.13/entries/entry-0002.md
  - .ledger/releaseledger/data/ledgers/main/releases/v0.2.13/release.md
  - README.md
  - docs/changelog.md
  - docs/index.md
  - tests/test_mimo_fake_sdk.py
  - tests/test_mimosynth_engine.py
  - tests/test_preflight.py
  - tests/test_renderplan_render.py
  - voicerender/engines/mimosynth.py
  - voicerender/preflight.py
  - voicerender/renderplan_render.py
issues: []
prs: []
sources:
  - git:10534b1c4f900c97d0e4a0eaca08cb9802fd03ad
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
