"""Durable links between a governed model generation and the evidence produced for each candidate."""

import hashlib
import json
from pathlib import Path

from app.database.recorder import atomic_write_text


def records(models_root: Path, revision: str) -> list[dict[str, object]]:
    """Read the candidate receipts for this exact content revision."""
    key = hashlib.sha256(revision.encode()).hexdigest()
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((models_root / "generations" / key).glob("*.json"))]


def record_attempt(models_root: Path, revision: str, candidate_id: str, kind: str, target: float, stop: float,
                   result: dict[str, object]) -> None:
    """Record the evidence required to load, explain and reproduce one validation attempt."""
    key = hashlib.sha256(revision.encode()).hexdigest()
    dataset = models_root / "datasets" / str(result["dataset_id"])
    attempt = models_root / "attempts" / f"{result['attempt_id']}.json"
    files = [attempt, dataset / "dataset.jsonl", dataset / "dataset_manifest.json"]
    if result.get("artifact_id"):
        artifact_id = str(result["artifact_id"])
        bundle = models_root / "challengers" / artifact_id
        files.extend([bundle / "model.joblib", bundle / "validation.json", bundle / "bundle_manifest.json",
                      models_root / "registry" / f"{artifact_id}.json"])
    payload = {"revision": revision, "candidate_id": candidate_id, "model_kind": kind,
               "target_ticks": target, "stop_ticks": stop, "attempt_id": result["attempt_id"],
               "dataset_id": result["dataset_id"], "validation_state": result["validation"]["validation_state"],
               "files": {path.relative_to(models_root).as_posix(): path.stat().st_size for path in files}}
    path = models_root / "generations" / key / (hashlib.sha256(candidate_id.encode()).hexdigest() + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(payload, sort_keys=True))


def restore_missing(raw_root: Path, models_root: Path, revision: str, progress: object) -> None:
    """Recover deleted immutable outputs from the same data without changing governance state."""
    from app.machine_learning.challenger_pipeline import build_validated_challenger
    from app.research.autonomous_proposer import dataset_config_for
    for receipt in records(models_root, revision):
        files = receipt["files"]
        if all((models_root / name).is_file() and (models_root / name).stat().st_size == size
               for name, size in files.items()):
            continue
        target, stop = float(receipt["target_ticks"]), float(receipt["stop_ticks"])
        result = build_validated_challenger(raw_root, models_root, config=dataset_config_for(target, stop),
                                           target_ticks=target, stop_ticks=stop, model_kind=str(receipt["model_kind"]),
                                           progress=progress)
        if result["attempt_id"] != receipt["attempt_id"] or any(not (models_root / n).is_file() for n in files):
            raise ValueError("Rebuilt model evidence differs from its recorded validation attempt")
