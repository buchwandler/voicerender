"""Owned render-audio inventory and crash-recoverable pruning."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from renderplan import RenderPlan, load_manifest, load_plan

from .errors import ArtifactError
from .render_lock import exclusive_render_lock
from .storage import atomic_json, verified_wav

AUDIO_ARTIFACT_POLICY_ID = "voicerender.preserve-silence.v3"
RETENTION_FILENAME = "voicerender-retention.json"
RETENTION_SCHEMA = "voicerender.audio-retention.v1"

ArtifactAvailability = Literal[
    "available", "pruned", "missing", "invalid", "prune_pending"
]
PruneStatus = Literal["removed", "already_pruned", "protected", "missing", "failed"]
RetentionPolicy = Literal["final"]


@dataclass(frozen=True, slots=True)
class RenderAudioArtifact:
    artifact_id: str
    owner: Literal["voicerender"]
    role: str
    relative_path: str
    size_bytes: int | None
    sha256: str
    scope: str
    availability: ArtifactAvailability

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "owner": self.owner,
            "role": self.role,
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "scope": self.scope,
            "availability": self.availability,
        }


@dataclass(frozen=True, slots=True)
class RenderAudioInventory:
    owner_root: Path
    render_plan_id: str
    manifest_revision: str | None
    artifacts: tuple[RenderAudioArtifact, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": "voicerender",
            "owner_root": str(self.owner_root),
            "render_plan_id": self.render_plan_id,
            "manifest_revision": self.manifest_revision,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }


@dataclass(frozen=True, slots=True)
class RenderPruneOutcome:
    artifact_id: str
    status: PruneStatus
    bytes_unlinked: int = 0
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "status": self.status,
            "bytes_unlinked": self.bytes_unlinked,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class RenderPruneResult:
    owner_root: Path
    manifest_revision: str
    outcomes: tuple[RenderPruneOutcome, ...]
    warnings: tuple[str, ...] = ()

    @property
    def bytes_unlinked(self) -> int:
        return sum(item.bytes_unlinked for item in self.outcomes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": "voicerender",
            "owner_root": str(self.owner_root),
            "manifest_revision": self.manifest_revision,
            "bytes_unlinked": self.bytes_unlinked,
            "outcomes": [item.to_dict() for item in self.outcomes],
            "warnings": list(self.warnings),
        }


class _ProtectedArtifact(Exception):
    """The registered file is no longer safe to remove."""


def _load_plan(value: RenderPlan | str | Path) -> RenderPlan:
    if isinstance(value, RenderPlan):
        return value
    try:
        return load_plan(Path(value).expanduser())
    except (OSError, ValueError, TypeError) as exc:
        raise ArtifactError(
            f"Cannot load RenderPlan for audio inventory: {exc}"
        ) from exc


def _safe_root(value: str | Path) -> Path:
    root = Path(os.path.abspath(Path(value).expanduser()))
    current = Path(root.anchor)
    for part in root.parts[1:]:
        current /= part
        try:
            info = current.lstat()
        except OSError as exc:
            raise ArtifactError(
                f"Render output root is unavailable: {current}: {exc}"
            ) from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise ArtifactError(
                f"Render output root contains an unsafe directory: {current}"
            )
    return root


def _artifact_id(number: int, segment_id: str) -> str:
    return f"{number}:{segment_id}"


def _safe_relative_path(value: str) -> tuple[str, ...]:
    if (
        not value
        or "\\" in value
        or "\x00" in value
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).drive
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ArtifactError(
            "Registered VoiceRender WAV path is not a safe relative path"
        )
    return PurePosixPath(value).parts


def _manifest(root: Path, plan: RenderPlan) -> tuple[Any | None, str | None]:
    path = root / "render-manifest.toml"
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        raise ArtifactError(f"Cannot inspect VoiceRender manifest: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ArtifactError("VoiceRender manifest must be a regular non-symlink file")
    try:
        raw = path.read_bytes()
        manifest = load_manifest(path)
        manifest.validate_against(plan)
    except (OSError, ValueError, TypeError) as exc:
        raise ArtifactError(f"VoiceRender manifest is invalid: {exc}") from exc
    return manifest, "sha256:" + hashlib.sha256(raw).hexdigest()


def _load_state(root: Path) -> dict[str, Any]:
    path = root / RETENTION_FILENAME
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {"schema": RETENTION_SCHEMA, "records": []}
    except OSError as exc:
        raise ArtifactError(
            f"Cannot inspect VoiceRender retention state: {exc}"
        ) from exc
    if not stat.S_ISREG(info.st_mode):
        raise ArtifactError(
            "VoiceRender retention state must be a regular non-symlink file"
        )
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ArtifactError(f"VoiceRender retention state is invalid: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != RETENTION_SCHEMA
        or not isinstance(payload.get("records"), list)
        or any(not isinstance(record, dict) for record in payload["records"])
    ):
        raise ArtifactError("VoiceRender retention state has an unsupported schema")
    for record in payload["records"]:
        digest = record.get("sha256")
        if (
            not isinstance(record.get("artifact_id"), str)
            or not isinstance(record.get("render_plan_id"), str)
            or not isinstance(record.get("path"), str)
            or not isinstance(digest, str)
            or not digest.startswith("sha256:")
            or len(digest.removeprefix("sha256:")) != 64
            or any(
                character not in "0123456789abcdef"
                for character in digest.removeprefix("sha256:")
            )
            or type(record.get("size_bytes")) is not int
            or record["size_bytes"] < 0
            or not isinstance(record.get("role"), str)
            or not isinstance(record.get("scope"), str)
            or record.get("status") not in {"pending", "pruned", "protected"}
            or record.get("policy") != "final"
            or record.get("reason") not in {"retention_policy", "manual"}
            or not isinstance(record.get("author"), str)
            or not isinstance(record.get("authorizing_final_receipt"), str)
            or not record["authorizing_final_receipt"].strip()
            or not isinstance(record.get("operation_id"), str)
            or not isinstance(record.get("created_at"), str)
        ):
            raise ArtifactError(
                "VoiceRender retention state contains an invalid operation record"
            )
        _safe_relative_path(record["path"])
    return payload


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _write_state(root: Path, state: dict[str, Any]) -> None:
    path = root / RETENTION_FILENAME
    if path.is_symlink():
        raise ArtifactError("Refusing to replace symlinked VoiceRender retention state")
    atomic_json(path, state)


def _latest_record(
    state: dict[str, Any], artifact_id: str, sha256: str, render_plan_id: str
) -> dict[str, Any] | None:
    records: list[dict[str, Any]] = state["records"]
    for record in records[::-1]:
        if (
            record.get("artifact_id") == artifact_id
            and record.get("sha256") == sha256
            and record.get("render_plan_id") == render_plan_id
        ):
            return record
    return None


def inspect_render_artifacts(
    render_plan: RenderPlan | str | Path,
    output_dir: str | Path,
    *,
    scope: str = "render",
) -> RenderAudioInventory:
    """Inventory only manifest-owned utterance WAVs, without following symlinks."""
    plan = _load_plan(render_plan)
    root = _safe_root(output_dir)
    plan_id = plan.plan_id or plan.computed_id()
    manifest, revision = _manifest(root, plan)
    if manifest is None:
        return RenderAudioInventory(root, plan_id, None, ())
    if manifest.render_plan_id != plan_id:
        raise ArtifactError("VoiceRender manifest belongs to a different RenderPlan")
    state = _load_state(root)
    plan_items = {
        (item.number, item.segment_id or item.computed_id()): item
        for item in plan.speech
    }
    artifacts: list[RenderAudioArtifact] = []
    for entry in manifest.speech:
        key = (entry.segment_number, entry.segment_id)
        item = plan_items.get(key)
        if item is None or item.wav != entry.wav:
            raise ArtifactError(
                "VoiceRender manifest artifact does not match the RenderPlan"
            )
        parts = _safe_relative_path(entry.wav)
        path = root.joinpath(*parts)
        artifact_id = _artifact_id(entry.segment_number, entry.segment_id)
        try:
            info = path.lstat()
        except FileNotFoundError:
            info = None
        except OSError as exc:
            raise ArtifactError(
                f"Cannot inspect registered WAV {entry.wav}: {exc}"
            ) from exc
        expected = {
            "sha256": entry.sha256.removeprefix("sha256:"),
            "frames": entry.frames,
            "sample_rate": entry.sample_rate,
            "channels": entry.channels,
        }
        if (
            info is not None
            and stat.S_ISREG(info.st_mode)
            and verified_wav(path, expected)
        ):
            availability: ArtifactAvailability = "available"
            size_bytes: int | None = info.st_size
        elif info is not None:
            availability = "invalid"
            size_bytes = info.st_size if stat.S_ISREG(info.st_mode) else None
        else:
            record = _latest_record(state, artifact_id, entry.sha256, plan_id)
            if (
                record is not None
                and record.get("status") == "pruned"
                and record.get("path") == entry.wav
            ):
                availability = "pruned"
            elif (
                record is not None
                and record.get("status") == "pending"
                and record.get("path") == entry.wav
            ):
                availability = "prune_pending"
            else:
                availability = "missing"
            size_bytes = None
        artifacts.append(
            RenderAudioArtifact(
                artifact_id=artifact_id,
                owner="voicerender",
                role=str(getattr(item, "role", "speech")),
                relative_path=entry.wav,
                size_bytes=size_bytes,
                sha256=entry.sha256,
                scope=scope,
                availability=availability,
            )
        )
    return RenderAudioInventory(root, plan_id, revision, tuple(artifacts))


def _safe_parent_fd(root: Path, parts: tuple[str, ...]) -> tuple[int, str]:
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise OSError(
            "safe directory-relative unlink is not supported on this platform"
        )
    required = {os.open, os.stat, os.unlink}
    if not required.issubset(os.supports_dir_fd):
        raise OSError(
            "safe directory-relative unlink is not supported on this platform"
        )
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open(root, flags)
    try:
        for part in parts[:-1]:
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor, parts[-1]
    except BaseException:
        os.close(descriptor)
        raise


def _read_owned_wav(root: Path, path: str) -> tuple[int, int, str]:
    parts = _safe_relative_path(path)
    parent_fd, name = _safe_parent_fd(root, parts)
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode):
            raise _ProtectedArtifact("registered WAV is not a regular file")
        file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
        with os.fdopen(file_fd, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                raise _ProtectedArtifact("registered WAV changed while opening")
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
            after_read = os.fstat(stream.fileno())
            if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
                after_read.st_dev,
                after_read.st_ino,
                after_read.st_size,
                after_read.st_mtime_ns,
            ):
                raise _ProtectedArtifact("registered WAV changed while being checked")
        return size, before.st_nlink, digest.hexdigest()
    finally:
        os.close(parent_fd)


def _unlink_owned_wav(
    root: Path, path: str, expected_sha256: str, expected_size: int
) -> int:
    parts = _safe_relative_path(path)
    parent_fd, name = _safe_parent_fd(root, parts)
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode):
            raise _ProtectedArtifact("registered WAV is not a regular file")
        if before.st_nlink != 1:
            raise _ProtectedArtifact("registered WAV has multiple hard links")
        file_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
        with os.fdopen(file_fd, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
                before.st_dev,
                before.st_ino,
            ):
                raise _ProtectedArtifact("registered WAV changed while opening")
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
            after_read = os.fstat(stream.fileno())
            if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (
                after_read.st_dev,
                after_read.st_ino,
                after_read.st_size,
                after_read.st_mtime_ns,
            ):
                raise _ProtectedArtifact("registered WAV changed while being checked")
        if size != expected_size or digest.hexdigest() != expected_sha256:
            raise _ProtectedArtifact("registered WAV no longer matches its manifest")
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (current.st_dev, current.st_ino, current.st_size, current.st_nlink) != (
            before.st_dev,
            before.st_ino,
            expected_size,
            1,
        ):
            raise _ProtectedArtifact("registered WAV path changed before unlink")
        os.unlink(name, dir_fd=parent_fd)
        os.fsync(parent_fd)
        return size
    finally:
        os.close(parent_fd)


def _record_matches(record: dict[str, Any], artifact: Any) -> bool:
    return (
        record.get("artifact_id")
        == _artifact_id(artifact.segment_number, artifact.segment_id)
        and record.get("sha256") == artifact.sha256
        and record.get("path") == artifact.wav
    )


def _reconcile_pending(
    state: dict[str, Any], manifest: Any, root: Path
) -> tuple[str, ...]:
    warnings: list[str] = []
    artifacts = {
        _artifact_id(item.segment_number, item.segment_id): item
        for item in manifest.speech
    }
    changed = False
    for record in state["records"]:
        if record.get("status") != "pending":
            continue
        artifact = artifacts.get(record.get("artifact_id"))
        if (
            artifact is None
            or record.get("render_plan_id") != manifest.render_plan_id
            or not _record_matches(record, artifact)
        ):
            record["status"] = "protected"
            record["detail"] = "pending record no longer matches the current manifest"
            changed = True
            warnings.append(
                f"{record.get('artifact_id')}: pending prune no longer matches the manifest"
            )
            continue
        try:
            size, _links, digest = _read_owned_wav(root, artifact.wav)
        except FileNotFoundError:
            record["status"] = "pruned"
            record["reconciled_at"] = datetime.now(timezone.utc).isoformat()
            record["bytes_unlinked"] = 0
            changed = True
            continue
        except (_ProtectedArtifact, OSError) as exc:
            warnings.append(
                f"{record.get('artifact_id')}: pending prune protected: {exc}"
            )
            continue
        if size != record.get("size_bytes") or digest != record.get(
            "sha256", ""
        ).removeprefix("sha256:"):
            record["status"] = "protected"
            record["detail"] = "file changed while a prune was pending"
            changed = True
            warnings.append(
                f"{record.get('artifact_id')}: changed file protected during recovery"
            )
    if changed:
        _write_state(root, state)
    return tuple(warnings)


def prune_render_artifacts(
    render_plan: RenderPlan | str | Path,
    output_dir: str | Path,
    artifact_ids: tuple[str, ...] | list[str],
    *,
    expected_manifest_revision: str,
    policy: RetentionPolicy,
    authorizing_final_receipt: str,
    scope: str,
    reason: Literal["retention_policy", "manual"] = "retention_policy",
    author: str = "readio",
) -> RenderPruneResult:
    """Prune explicit manifest-owned WAVs under the render lock and a revision guard."""
    if policy != "final":
        raise ValueError("VoiceRender pruning requires policy 'final'")
    if (
        not isinstance(authorizing_final_receipt, str)
        or not authorizing_final_receipt.strip()
    ):
        raise ValueError("a verified final receipt identity is required to prune audio")
    if not isinstance(
        expected_manifest_revision, str
    ) or not expected_manifest_revision.startswith("sha256:"):
        raise ValueError("expected_manifest_revision must be a sha256 identity")
    if len(set(artifact_ids)) != len(artifact_ids):
        raise ValueError("artifact_ids must not contain duplicates")
    plan = _load_plan(render_plan)
    root = _safe_root(output_dir)
    with exclusive_render_lock(root):
        manifest, revision = _manifest(root, plan)
        if manifest is None or revision is None:
            raise ArtifactError(
                "VoiceRender manifest is unavailable; refusing to prune"
            )
        if revision != expected_manifest_revision:
            raise ArtifactError("VoiceRender manifest changed after cleanup planning")
        if manifest.render_plan_id != (plan.plan_id or plan.computed_id()):
            raise ArtifactError(
                "VoiceRender manifest belongs to a different RenderPlan"
            )
        state = _load_state(root)
        warnings = list(_reconcile_pending(state, manifest, root))
        current = {
            _artifact_id(item.segment_number, item.segment_id): item
            for item in manifest.speech
        }
        outcomes: list[RenderPruneOutcome] = []
        for artifact_id in artifact_ids:
            artifact = current.get(artifact_id)
            if artifact is None:
                outcomes.append(
                    RenderPruneOutcome(
                        artifact_id,
                        "protected",
                        detail="artifact is not in the current manifest",
                    )
                )
                continue
            prior = _latest_record(
                state, artifact_id, artifact.sha256, manifest.render_plan_id
            )
            if prior is not None and prior.get("status") == "pruned":
                try:
                    (root / artifact.wav).lstat()
                except FileNotFoundError:
                    outcomes.append(RenderPruneOutcome(artifact_id, "already_pruned"))
                    continue
                except OSError as exc:
                    outcomes.append(
                        RenderPruneOutcome(artifact_id, "failed", detail=str(exc))
                    )
                    continue
            try:
                size, links, digest = _read_owned_wav(root, artifact.wav)
            except FileNotFoundError:
                outcomes.append(
                    RenderPruneOutcome(
                        artifact_id,
                        "missing",
                        detail="no valid prune intent authorizes absence",
                    )
                )
                continue
            except _ProtectedArtifact as exc:
                outcomes.append(
                    RenderPruneOutcome(artifact_id, "protected", detail=str(exc))
                )
                continue
            except OSError as exc:
                outcomes.append(
                    RenderPruneOutcome(artifact_id, "failed", detail=str(exc))
                )
                continue
            expected_sha = artifact.sha256.removeprefix("sha256:")
            if links != 1:
                outcomes.append(
                    RenderPruneOutcome(
                        artifact_id,
                        "protected",
                        detail="registered WAV has multiple hard links",
                    )
                )
                continue
            if digest != expected_sha or not verified_wav(
                root / artifact.wav,
                {
                    "sha256": expected_sha,
                    "frames": artifact.frames,
                    "sample_rate": artifact.sample_rate,
                    "channels": artifact.channels,
                },
            ):
                outcomes.append(
                    RenderPruneOutcome(
                        artifact_id,
                        "protected",
                        detail="registered WAV no longer matches its manifest",
                    )
                )
                continue
            record = (
                prior
                if prior is not None and prior.get("status") == "pending"
                else None
            )
            if record is None:
                plan_item = next(
                    item
                    for item in plan.speech
                    if _artifact_id(item.number, item.segment_id or item.computed_id())
                    == artifact_id
                )
                record = {
                    "artifact_id": artifact_id,
                    "render_plan_id": manifest.render_plan_id,
                    "path": artifact.wav,
                    "sha256": artifact.sha256,
                    "size_bytes": size,
                    "role": str(getattr(plan_item, "role", "speech")),
                    "scope": scope,
                    "status": "pending",
                    "reason": reason,
                    "policy": policy,
                    "author": author,
                    "authorizing_final_receipt": authorizing_final_receipt,
                    "operation_id": str(uuid.uuid4()),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                state["records"].append(record)
            else:
                record["authorizing_final_receipt"] = authorizing_final_receipt
                record["policy"] = policy
                record["reason"] = reason
                record["author"] = author
                record["scope"] = scope
            _write_state(root, state)
            try:
                removed = _unlink_owned_wav(root, artifact.wav, expected_sha, size)
            except _ProtectedArtifact as exc:
                record["status"] = "protected"
                record["detail"] = str(exc)
                _write_state(root, state)
                outcomes.append(
                    RenderPruneOutcome(artifact_id, "protected", detail=str(exc))
                )
                continue
            except OSError as exc:
                outcomes.append(
                    RenderPruneOutcome(artifact_id, "failed", detail=str(exc))
                )
                continue
            record["status"] = "pruned"
            record["bytes_unlinked"] = removed
            record["pruned_at"] = datetime.now(timezone.utc).isoformat()
            _write_state(root, state)
            outcomes.append(
                RenderPruneOutcome(artifact_id, "removed", bytes_unlinked=removed)
            )
    return RenderPruneResult(
        root, expected_manifest_revision, tuple(outcomes), tuple(warnings)
    )
