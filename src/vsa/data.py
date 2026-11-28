"""Download the pinned BIRD release and open its local SQLite databases."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

HF_REPO = "birdsql/bird_mini_dev"
HF_REVISION = "5b256b5a9c17478f06ed6912612e9a14d17065c8"
ANNOTATIONS = "data/mini_dev_sqlite.jsonl"
PROMPTS = "baseline_inference/mini_dev_sqlite.jsonl"
SQLITE_IMAGE = (
    "3036197201/bird-mini-dev-sqlite:20261009@"
    "sha256:f5e2746e284fdf4bc5d7a168a42d951bdf3d429d6db91b9928308e8261d0b75e"
)
# BIRD's early 2026 database image provides the original clean databases.
IMAGE_DB_ROOT = "/bird/mini_dev/dev_databases"
ANNOTATIONS_SHA256 = "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606"
PROMPTS_SHA256 = "b060ee9cb69be62a052f5e40367afeb2cf08f345f15ca318fd9a0f9bf52d53ef"
QUERY_TIMEOUT = "SQLite query timed out"
RESULT_TOO_LARGE = "结果过大"
LEADING_SQL = re.compile(r"(?:\s|--[^\n]*(?:\n|$)|/\*.*?\*/)*([a-z]+)\b", re.I | re.S)
READ_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


@dataclass(frozen=True)
class Question:
    id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str


def json_lines(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_questions(root):
    path = root / ANNOTATIONS
    rows = [
        Question(
            row["question_id"], row["db_id"], row["question"],
            row.get("evidence") or "", row["SQL"], row["difficulty"],
        )
        for row in json_lines(path)
    ]
    if len(rows) != 500 or {question.id for question in rows} != set(range(500)):
        raise ValueError("Expected the 500 BIRD Mini-Dev SQLite question IDs")
    return sorted(rows, key=lambda question: question.id)


def load_prompts(root):
    rows = json_lines(root / PROMPTS)
    prompts = {row["question_id"]: row["prompt"] for row in rows}
    if len(rows) != 500 or set(prompts) != set(range(500)):
        raise ValueError("Expected 500 aligned upstream baseline prompts")
    return prompts


def db_path(root, db_id):
    if not re.fullmatch(r"[a-zA-Z0-9_]+", db_id):
        raise ValueError(f"Invalid BIRD database ID {db_id!r}")
    path = root / "databases" / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _download(root, filename, sha256=None):
    path = root / filename
    if path.is_file() and (sha256 is None or hashlib.sha256(path.read_bytes()).hexdigest() == sha256):
        return
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    try:
        with urlopen(f"{endpoint}/datasets/{HF_REPO}/resolve/{HF_REVISION}/{filename}", timeout=60) as response:
            with partial.open("wb") as target:
                shutil.copyfileobj(response, target)
        if sha256 and hashlib.sha256(partial.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {filename}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _docker(*args):
    return subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True, timeout=1800
    ).stdout.strip()


def download(root, database_source=None, image=SQLITE_IMAGE, image_db_root=IMAGE_DB_ROOT):
    root = root.resolve()
    _download(root, ANNOTATIONS, ANNOTATIONS_SHA256)
    _download(root, PROMPTS, PROMPTS_SHA256)
    load_prompts(root)
    missing = []
    for db_id in sorted({question.db_id for question in load_questions(root)}):
        try:
            db_path(root, db_id)
        except FileNotFoundError as exc:
            missing.append((db_id, exc.args[0]))
    if not missing:
        return

    container = None if database_source else _docker("create", image)
    try:
        for db_id, target in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".part")
            try:
                if database_source:
                    shutil.copyfile(db_path(database_source, db_id), partial)
                else:
                    _docker("cp", f"{container}:{image_db_root}/{db_id}/{target.name}", str(partial))
                with partial.open("rb") as source:
                    if source.read(16) != b"SQLite format 3\0":
                        raise ValueError(f"Invalid SQLite database for {db_id}")
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
    finally:
        if container:
            _docker("rm", container)


@contextmanager
def readonly(path):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        yield conn


def _authorize(action, first, second, _db, _view):
    if action in READ_ACTIONS and (action != sqlite3.SQLITE_FUNCTION or second != "load_extension"):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class ResultTooLarge(ValueError):
    def __init__(self):
        super().__init__(RESULT_TOO_LARGE)


def query(path, sql, *, deadline, preview=False, limits=None):
    """Execute one SELECT or WITH and return a bounded preview or complete rows."""
    start = LEADING_SQL.match(sql)
    if start is None or start.group(1).lower() not in {"select", "with"}:
        raise ValueError("Only a single SELECT or WITH statement is allowed")

    with readonly(path) as conn:
        conn.set_authorizer(_authorize)
        conn.set_progress_handler(lambda: monotonic() >= deadline, 1000)
        rows = []
        count = size = 0
        batch_size = 512
        if limits is not None:
            max_rows, max_bytes = limits
            # A single fetch should never buffer hundreds of large strings or blobs.
            batch_size = 1
            if hasattr(conn, "setlimit"):
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, max_bytes)
        try:
            cursor = conn.execute(sql)
            columns = [column[0] for column in cursor.description]
            while batch := cursor.fetchmany(batch_size):
                count += len(batch)
                if limits is not None:
                    if count > max_rows:
                        raise ResultTooLarge()
                    size += sum(
                        len(value.encode("utf-8")) if isinstance(value, str)
                        else len(value) if isinstance(value, bytes) else 8
                        for value in batch[0]
                    )
                    if size > max_bytes:
                        raise ResultTooLarge()
                if preview:
                    rows.extend(batch[:max(0, 20 - len(rows))])
                else:
                    rows.extend(batch)
                if monotonic() >= deadline:
                    raise TimeoutError(QUERY_TIMEOUT)
            if monotonic() >= deadline:
                raise TimeoutError(QUERY_TIMEOUT)
        except sqlite3.DataError as exc:
            if limits is not None and getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_TOOBIG:
                raise ResultTooLarge() from None
            raise
        except sqlite3.OperationalError:
            if monotonic() >= deadline:
                raise TimeoutError(QUERY_TIMEOUT) from None
            raise
    if preview:
        return {"columns": columns, "rows": rows, "row_count": count}
    return rows


def quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def table_names(conn):
    return [
        name for (name,) in conn.execute(
            "SELECT name FROM sqlite_schema WHERE type IN ('table', 'view') "
            "AND name NOT GLOB 'sqlite_*' ORDER BY name"
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--database-source", type=Path, help="Directory with databases/<id>/<id>.sqlite")
    parser.add_argument("--image", default=SQLITE_IMAGE)
    parser.add_argument("--image-db-root", default=IMAGE_DB_ROOT)
    args = parser.parse_args()
    try:
        download(args.data_dir, args.database_source, args.image, args.image_db_root)
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"Docker command failed: {exc.stderr.strip()}\n")
    print(f"Downloaded 500 SQLite questions to {args.data_dir}")


if __name__ == "__main__":
    main()

