---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: v0.2.16
kind: fixed
summary:
  Fixed Kokoro rendering to honor VoiceRender's declared PCM full-scale clamp
  policy
status: accepted
audience: null
scopes: []
source_refs:
  - tl:task-0066
paths:
  - voicerender/engines/kokoro.py
  - tests/test_kokoro_reference.py
  - README.md
  - docs/renderprofile.md
issues: []
prs: []
sources: []
contributors: []
breaking: false
internal: false
order: 1
---

Finite PyKokoro overshoots are now clamped with diagnostics before PCM16 persistence instead of aborting otherwise resumable long-form renders.
