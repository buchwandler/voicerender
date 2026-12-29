---
schema_version: 2
object_type: release_entry
versioning:
  schema_version: 1
  revision: 1
entry_id: entry-0001
release_version: v0.2.21
kind: fixed
summary:
  Fixed voice selectors to accept provider-qualified voice names containing
  colons
status: accepted
audience: null
scopes: []
source_refs:
  - git:93d467b82a3b37010e19d7a710b2258fd7669826
paths:
  - tests/test_voice_descriptors.py
  - voicerender/voices_api.py
issues: []
prs: []
sources:
  - git:93d467b82a3b37010e19d7a710b2258fd7669826
contributors:
  - "@holgern"
breaking: false
internal: false
order: 1
---
