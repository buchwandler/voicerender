---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0002
release_version: v0.2.13
kind: fixed
summary: Fixed MimoSynth rendering for engines without authoritative request measurement
status: accepted
audience: null
scopes: []
source_refs:
  - tl:task-0064
paths:
  - voicerender/engines/mimosynth.py
  - voicerender/preflight.py
  - voicerender/renderplan_render.py
  - tests/test_mimosynth_engine.py
  - tests/test_mimo_fake_sdk.py
  - tests/test_preflight.py
  - tests/test_renderplan_render.py
  - README.md
  - docs/index.md
  - docs/changelog.md
issues: []
prs: []
sources: []
contributors: []
breaking: false
internal: false
order: 2
---
