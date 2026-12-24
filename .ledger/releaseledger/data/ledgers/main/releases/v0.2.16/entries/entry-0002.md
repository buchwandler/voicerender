---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0002
release_version: v0.2.16
kind: added
summary: Added a public pronunciation-source API for Kokoro and Kitten
status: accepted
audience: null
scopes: []
source_refs:
  - tl:task-0067
paths:
  - voicerender/lexicons_api.py
  - docs/pronunciation.md
issues: []
prs: []
sources: []
contributors: []
breaking: false
internal: false
order: 2
---

Introduces typed discovery, local G2Lex inspection and content pinning, canonical profile-option resolution, and engine-confirmed pronunciation-stack reporting. Local files are accepted only when the selected native inspection explicitly confirms validity.
