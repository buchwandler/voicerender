"""Public neutral metadata type for discovered pronunciation lexicons."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .jsonutil import json_value


@dataclass(frozen=True, slots=True)
class LexiconCatalogEntry:
    """A discovered lexicon selector and its optional asset metadata."""

    selector: str
    engine: str
    language: str
    locale: str
    asset_id: str | None
    data_backend: str | None
    default: bool
    installed: bool | None
    models: tuple[str, ...] = ()
    model_support: str = "unknown"
    display_name: str | None = None
    phoneme_encoding: str | None = None
    data_version: str | None = None
    content_sha256: str | None = None
    logical_sha256: str | None = None
    compatibility_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "selector": self.selector,
            "engine": self.engine,
            "language": self.language,
            "locale": self.locale,
            "asset_id": self.asset_id,
            "data_backend": self.data_backend,
            "default": self.default,
            "installed": self.installed,
            "models": list(self.models),
            "model_support": self.model_support,
            "display_name": self.display_name,
            "phoneme_encoding": self.phoneme_encoding,
            "data_version": self.data_version,
            "content_sha256": self.content_sha256,
            "logical_sha256": self.logical_sha256,
            "compatibility_reason": self.compatibility_reason,
        }


@dataclass(frozen=True, slots=True)
class LexiconDiscoveryResult:
    """Engine-neutral named-lexicon catalog result."""

    engine: str
    language: str | None
    target: str | None
    entries: tuple[LexiconCatalogEntry, ...]
    diagnostics: tuple[str, ...] = ()
    catalog_available: bool | None = None
    provenance: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "language": self.language,
            "target": self.target,
            "entries": [entry.to_dict() for entry in self.entries],
            "diagnostics": list(self.diagnostics),
            "catalog_available": self.catalog_available,
            "provenance": (
                json_value(self.provenance, label="lexicon catalog provenance")
                if self.provenance is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class G2LexInspection:
    """Typed, engine-neutral inspection of one local G2Lex file."""

    engine: str
    path: Path
    valid: bool
    compatible: bool | None = None
    reason: str | None = None
    sha256: str | None = None
    logical_sha256: str | None = None
    language: str | None = None
    phoneme_encoding: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "path": self.path.as_posix(),
            "valid": self.valid,
            "compatible": self.compatible,
            "reason": self.reason,
            "sha256": self.sha256,
            "logical_sha256": self.logical_sha256,
            "language": self.language,
            "phoneme_encoding": self.phoneme_encoding,
            "metadata": json_value(self.metadata, label="G2Lex metadata"),
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True, slots=True)
class G2LexFileRef:
    """Canonical content-pinned reference to a local G2Lex file."""

    path: Path
    sha256: str
    language: str
    phoneme_encoding: str
    logical_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path.as_posix(),
            "sha256": self.sha256,
            "logical_sha256": self.logical_sha256,
            "language": self.language,
            "phoneme_encoding": self.phoneme_encoding,
        }


@dataclass(frozen=True, slots=True)
class PronunciationStackSource:
    """One selected or effective source in an engine pronunciation stack."""

    kind: str
    status: str = "unknown"
    selector: str | None = None
    path: str | None = None
    asset_id: str | None = None
    sha256: str | None = None
    logical_sha256: str | None = None
    selected: bool = True
    effective: bool | None = None
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "selector": self.selector,
            "path": self.path,
            "asset_id": self.asset_id,
            "sha256": self.sha256,
            "logical_sha256": self.logical_sha256,
            "selected": self.selected,
            "effective": self.effective,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True, slots=True)
class PronunciationStack:
    """Ordered pronunciation sources and engine-confirmed precedence details."""

    engine: str
    language: str
    target: str | None
    sources: tuple[PronunciationStackSource, ...]
    precedence: tuple[str, ...] = ()
    fallback: tuple[str, ...] = ()
    unresolved: bool = False
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "language": self.language,
            "target": self.target,
            "sources": [source.to_dict() for source in self.sources],
            "precedence": list(self.precedence),
            "fallback": list(self.fallback),
            "unresolved": self.unresolved,
            "diagnostics": list(self.diagnostics),
        }
