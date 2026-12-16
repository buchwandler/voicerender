---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: v0.2.15
kind: changed
summary:
  Changed Kokoro preflight to require PyKokoro 0.10.14 or newer and verify
  character spelling support
status: accepted
audience: null
scopes: []
source_refs:
  - git:09962d6e4372583d6b8e7dd87e745c9b3da52a40
paths:
  - README.md
  - docs/index.md
  - pyproject.toml
  - tests/test_engine_registry.py
  - tests/test_kokoro_reference.py
  - tests/test_preflight.py
  - voicerender/engines/kokoro.py
issues: []
prs: []
sources:
  - git:09962d6e4372583d6b8e7dd87e745c9b3da52a40
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
