---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: v0.2.20
kind: changed
summary:
  Changed PocketSynth integration for API v2, which requires predefined voices
  and no longer supports reference audio
status: accepted
audience: null
scopes: []
source_refs:
  - git:246174cb4e2811c3dafc4bdf74fca55198a04389
paths:
  - README.md
  - docs/index.md
  - docs/renderprofile.md
  - pyproject.toml
  - tests/test_backends.py
  - tests/test_engine_registry.py
  - tests/test_pocketsynth_api.py
  - tests/test_pocketsynth_managed.py
  - voicerender/engines/pocket.py
  - voicerender/engines/pocketsynth.py
  - voicerender/engines/registry.py
issues: []
prs: []
sources:
  - git:246174cb4e2811c3dafc4bdf74fca55198a04389
contributors:
  - "@holgern"
breaking: true
internal: false
order: 1
---
