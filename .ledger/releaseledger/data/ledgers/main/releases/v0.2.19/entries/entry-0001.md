---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: v0.2.19
kind: added
summary: Added selected render-artifact inventory and guarded pruning
status: accepted
audience: null
scopes: []
source_refs:
  - tl:task-0066
  - git:30c0735b2036e0f0a3b0c74d6b846996a66560da
paths:
  - voicerender/audio_artifacts.py
  - voicerender/bundle_render_inspect.py
issues: []
prs: []
sources: []
contributors: []
breaking: false
internal: false
order: 1
---

Pruning rechecks manifest ownership and report revision before unlinking; shared synthesis caches and provenance remain protected.
