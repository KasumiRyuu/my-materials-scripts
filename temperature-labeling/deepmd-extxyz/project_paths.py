"""Project layout and explicit resolution of pre-organization provenance paths.

Historical manifests are never rewritten. Historical producer code is verified
against its archived original when the active script has received path updates.
"""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
CACHE = REPORTS / "cache"
SCRIPTS = ROOT / "scripts"


@lru_cache(maxsize=1)
def migration():
    return json.loads((REPORTS / "organization_manifest.json").read_text(encoding="utf-8"))


def relocated(recorded_path):
    """Resolve an existing path or one explicitly recorded in the move map."""
    path = Path(recorded_path).expanduser()
    if path.exists():
        return path.resolve()
    origin = Path(migration()["project_root"])
    for entry in migration()["moves"]:
        old = origin / entry["old"]
        if path == old:
            return ROOT / entry["new"]
        if entry["directory"] and old in path.parents:
            return ROOT / entry["new"] / path.relative_to(old)
    return path


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def historical_script(recorded_path, expected_sha256):
    """Return code whose bytes actually match a historical producer hash."""
    current = relocated(recorded_path)
    if current.is_file() and _hash(current) == expected_sha256:
        return current
    for entry in migration()["backups"]:
        if relocated(entry["original"]) == current and entry["sha256"] == expected_sha256:
            archived = ROOT / entry["copy"]
            if archived.is_file() and _hash(archived) == expected_sha256:
                return archived
    raise ValueError(f"No original script matches the recorded hash: {recorded_path}")


def result_path(xyz, suffix, current=False):
    """Keep provenance manifests with data, analysis results under reports/."""
    xyz = Path(xyz).resolve()
    folder = REPORTS if xyz.parent == DATA else xyz.parent
    if current:
        folder = folder / "current"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / (xyz.stem + suffix)
