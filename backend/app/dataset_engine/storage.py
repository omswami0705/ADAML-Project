"""Store dataset records in SQLite and safely materialize bounded CSV, ZIP and ARFF files."""
import hashlib
import json
import shutil
import sqlite3
import stat
from contextlib import closing
from pathlib import Path, PureWindowsPath
from time import time
from uuid import UUID
from zipfile import ZipFile, is_zipfile

import pandas as pd
from scipy.io import arff

from ..ml_engine.engine import write_json


class DatasetError(ValueError):
    """Communicate a missing dataset, invalid file or required user decision."""

    def __init__(self, message, status=422, **details):
        super().__init__(message)
        self.status = status
        self.details = details


class Cache:
    def __init__(self, path: Path, ttl: int):
        if path.resolve() != path:
            raise DatasetError("Dataset cache path must remain inside managed storage.")
        self.path = path
        self.ttl = ttl
        with closing(self.connect()) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS records (kind TEXT, key TEXT, body TEXT, stored REAL, PRIMARY KEY(kind,key))"
            )

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def put(self, kind, key, body):
        with closing(self.connect()) as connection, connection:
            connection.execute("INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?)",
                               (kind, str(key), json.dumps(body, allow_nan=False), time()))

    def get(self, kind, key, fresh=False):
        with closing(self.connect()) as connection:
            row = connection.execute("SELECT body,stored FROM records WHERE kind=? AND key=?", (kind, str(key))).fetchone()
        return json.loads(row[0]) if row and (not fresh or time() - row[1] <= self.ttl) else None

    def list(self, kind, offset=0, limit=50):
        with closing(self.connect()) as connection:
            rows = connection.execute("SELECT body FROM records WHERE kind=? ORDER BY stored DESC LIMIT ? OFFSET ?",
                                      (kind, limit, offset)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def delete(self, kind, key):
        with closing(self.connect()) as connection, connection:
            connection.execute("DELETE FROM records WHERE kind=? AND key=?", (kind, str(key)))


def managed(root: Path, identifier: UUID) -> Path:
    directory = root / str(identifier)
    if root.resolve() != root or directory.resolve() != directory:
        raise DatasetError("Managed dataset location is invalid.")
    return directory


def copy_bounded(source, destination, limit):
    digest = hashlib.sha256()
    total = 0
    with destination.open("xb") as output:
        while block := source.read(1024**2):
            total += len(block)
            if total > limit:
                raise DatasetError("Dataset exceeds the configured byte limit.", 413)
            digest.update(block)
            output.write(block)
    if not total:
        raise DatasetError("Dataset is empty.")
    return digest.hexdigest()


def file_hash(path: Path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def materialize(payload, destination, format_name, member, limit, max_rows=50_000, max_columns=150):
    if is_zipfile(payload):
        with ZipFile(payload) as archive:
            entries = archive.infolist()
            if len(entries) > 100 or sum(entry.file_size for entry in entries) > limit:
                raise DatasetError("Archive exceeds the file count or expanded byte limit.", 413)
            choices = {}
            seen = set()
            for entry in entries:
                name = entry.filename
                path = PureWindowsPath(name)
                mode = stat.S_IFMT(entry.external_attr >> 16)
                if (path.anchor or ".." in path.parts or "\\" in name or ":" in name or "\x00" in entry.orig_filename or
                    not path.parts or any(part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved() for part in path.parts)
                    or mode not in (0, stat.S_IFREG, stat.S_IFDIR) or entry.flag_bits & 1
                    or name.casefold() in seen):
                    raise DatasetError("Archive contains an unsafe entry.")
                seen.add(name.casefold())
                if not entry.is_dir() and path.suffix.lower() == ".csv":
                    choices[name] = entry
            if not choices:
                raise DatasetError("Archive contains no CSV files.")
            if member is None and len(choices) != 1:
                raise DatasetError("Choose a CSV file from the archive.", 409, files=list(choices))
            selected = member if member is not None else next(iter(choices))
            if selected not in choices:
                raise DatasetError("The selected archive member is not an available CSV.")
            with archive.open(choices[selected]) as source:
                copy_bounded(source, destination, limit)
        return
    if member is not None:
        raise DatasetError("A file selection only applies to an archive.")
    if format_name == "arff":
        with payload.open(encoding="utf-8-sig") as source:
            preflight_arff(source, max_rows, max_columns)
            source.seek(0)
            records, _ = arff.loadarff(source)
        if len(records) > max_rows:
            raise DatasetError("ARFF exceeds the row limit.", 413)
        frame = pd.DataFrame(records)
        for name in frame.select_dtypes(include="object"):
            frame[name] = frame[name].map(lambda value: value.decode("utf-8") if isinstance(value, bytes) else value).replace("?", None)
        frame.to_csv(destination, index=False)
        if destination.stat().st_size > limit:
            raise DatasetError("Converted CSV exceeds the byte limit.", 413)
        return
    if format_name not in (None, "csv", "zip"):
        raise DatasetError("Provider file type is unsupported.")
    shutil.copyfile(payload, destination)


def preflight_arff(source, max_rows, max_columns):
    in_data = False
    rows = columns = width = 0
    for line in source:
        value = line.strip()
        if not value or value.startswith("%"):
            continue
        if in_data:
            rows += 1
            if rows > max_rows or rows * width > 128 * 1024**2:
                raise DatasetError("ARFF exceeds the row or estimated memory limit.", 413)
        elif value.casefold() == "@data":
            in_data = True
        elif value.split(maxsplit=1)[0].casefold() == "@attribute":
            columns += 1
            width += max(8, len(value.encode("utf-8")))
            if columns > max_columns or width > 256 * 1024:
                raise DatasetError("ARFF exceeds the column or header limit.", 413)


def save_reports(directory, metadata, validation, profile, source):
    for name, data in (
        ("metadata", metadata), ("validation_report", validation), ("profile", profile), ("source", source)
    ):
        write_json(directory / f"{name}.json", data)
