"""Student bundles (.cid): a zip holding manifest.json and students.json, checked by SHA-256."""
import base64
import hashlib
import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import config

FORMAT, VERSION = "campus-id-bundle", 1
MAX_BYTES = 2 * 1024**3


class BundleError(ValueError):
    pass


@dataclass
class Summary:
    imported: int = 0
    skipped: int = 0
    failed: list = field(default_factory=list)       # "who: reason"
    lookalikes: list = field(default_factory=list)   # imported, but resemble another record


def export_bundle(db, ids, path) -> int:
    ids, path = set(ids), Path(path)
    samples = {}
    for sid, pose, emb in db.load_samples():
        if sid in ids:
            samples.setdefault(sid, []).append([pose, base64.b64encode(emb.tobytes()).decode()])
    students = []
    for sid in sorted(ids):
        s = db.get_student(sid)
        students.append({"name": s.full_name, "school_id": s.school_id, "registered_at": s.registered_at,
                         "photo": base64.b64encode(s.photo).decode(), "samples": samples.get(sid, [])})
    data = json.dumps(students).encode()
    manifest = {"format": FORMAT, "version": VERSION, "model": config.MODEL_NAME,
                "dim": config.EMBEDDING_DIM, "count": len(students),
                "sha256": hashlib.sha256(data).hexdigest()}
    temp = path.with_name(path.name + ".part")       # a pulled drive never leaves a half bundle
    try:
        with open(temp, "wb") as f:
            with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("manifest.json", json.dumps(manifest))
                z.writestr("students.json", data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return len(students)


def read_bundle(path) -> list:
    """Validates the whole file; raises BundleError before anything touches the database."""
    try:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_BYTES:
                raise BundleError("The file is too large.")
            manifest = json.loads(z.read("manifest.json"))
            data = z.read("students.json")
        if manifest["format"] != FORMAT or manifest["version"] != VERSION:
            raise BundleError("This bundle version is not supported.")
        if manifest["model"] != config.MODEL_NAME or manifest["dim"] != config.EMBEDDING_DIM:
            raise BundleError(f"The bundle uses a different face model ({manifest['model']}).")
        if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
            raise BundleError("The file is damaged (checksum mismatch).")
        students = json.loads(data)
        if not isinstance(students, list) or len(students) != manifest["count"]:
            raise BundleError("The file is incomplete.")
        return students
    except BundleError:
        raise
    except Exception as e:
        raise BundleError("This is not a readable CAMPUS ID bundle. It may be damaged.") from e


def _record(s):
    name, school_id = s["name"].strip(), s["school_id"].strip()
    if not 0 < len(name) <= 100 or not school_id.replace("-", "") or len(school_id) > 40:
        raise ValueError("invalid name or School ID")
    photo = base64.b64decode(s["photo"], validate=True)
    if not photo or cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR) is None:
        raise ValueError("unreadable photo")
    samples = []
    for pose, text in s["samples"]:
        emb = np.frombuffer(base64.b64decode(text, validate=True), np.float32).copy()
        if emb.size != config.EMBEDDING_DIM or not np.isfinite(emb).all() or not np.linalg.norm(emb):
            raise ValueError("invalid face data")
        samples.append((str(pose), emb))
    if not samples:
        raise ValueError("no face data")
    return name, school_id, samples, photo, str(s["registered_at"])


def import_bundle(service, path) -> Summary:
    students, summary, records = read_bundle(path), Summary(), []
    seen = set()
    for number, s in enumerate(students, 1):
        try:
            record = _record(s)
        except Exception as e:
            who = s.get("school_id") if isinstance(s, dict) else None
            reason = str(e) if isinstance(e, ValueError) else "missing or malformed field"
            summary.failed.append(f"{who or f'record {number}'}: {reason}")
            continue
        key = record[1].replace("-", "").lower()
        if key in seen or service.db.school_id_exists(record[1]):
            summary.skipped += 1
            continue
        seen.add(key)
        if service.find_duplicate(record[2]):
            summary.lookalikes.append(f"{record[0]} ({record[1]})")
        records.append(record)
    added, skipped = service.db.add_students(records)     # all or nothing
    summary.imported, summary.skipped = len(added), summary.skipped + len(skipped)
    if added:
        service.rebuild_index()                           # recognisable immediately
    return summary
