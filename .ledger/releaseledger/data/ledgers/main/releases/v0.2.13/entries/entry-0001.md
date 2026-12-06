---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: v0.2.13
kind: added
summary:
  Added optional MiMo speech synthesis with preset voices, reference voice
  cloning, and voice design
status: accepted
audience: null
scopes: []
source_refs:
  - git:50c470312a0a2f63a936324cf2d8f2aab8bd0332
paths:
  - README.md
  - pyproject.toml
  - tests/test_engine_registry.py
  - tests/test_mimo_fake_sdk.py
  - tests/test_mimosynth_engine.py
  - tests/wheel_smoke.py
  - voicerender/engines/base.py
  - voicerender/engines/mimosynth.py
  - voicerender/engines/registry.py
issues: []
prs: []
sources:
  - git:50c470312a0a2f63a936324cf2d8f2aab8bd0332
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
