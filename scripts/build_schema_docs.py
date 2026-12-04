"""Build field documents from the official BIRD Mini-Dev archive without extracting databases."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from vsa.demo.core import ROOT
from vsa.retrieval import Document

ARCHIVE = ROOT / "data/downloads/minidev.zip"
OUTPUT = ROOT / "data/schema_docs"
FIELDS = ("original_column_name", "column_name", "column_description", "data_format", "value_description")


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def verified_archive(path):
    actual = sha256(path)
    expected = path.with_suffix(path.suffix + ".sha256").read_text(encoding="utf-8-sig").split()[0]
    if actual != expected.lower():
        raise ValueError("BIRD archive SHA-256 does not match the checksum file")
    return actual


def decode_csv(raw):
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode CSV")


def column_docs(raw, db_id, table):
    reader = csv.DictReader(io.StringIO(decode_csv(raw), newline=""))
    if not reader.fieldnames or "original_column_name" not in {name.strip() for name in reader.fieldnames}:
        raise ValueError(f"Missing original_column_name in {db_id}/{table}")
    reader.fieldnames = [name.strip() for name in reader.fieldnames]
    for row in reader:
        fields = {key: " ".join((row.get(key) or "").split()) for key in FIELDS}
        column = fields["original_column_name"]
        if column:
            values = dict.fromkeys(value for value in fields.values() if value)
            yield Document(f"{table}.{column}", db_id, "column", f"{table} " + " ".join(values),
                           {"table": table, "column": column, **fields})


def bird_schemas(archive):
    member, = [name for name in archive.namelist() if PurePosixPath(name).name == "dev_tables.json"]
    schemas = {}
    for item in json.loads(archive.read(member)):
        tables = item["table_names_original"]
        schema = {table.lower(): {} for table in tables}
        for (index, column), kind in zip(item["column_names_original"], item["column_types"], strict=True):
            if index >= 0:
                schema[tables[index].lower()][column.lower()] = kind
        schemas[item["db_id"]] = schema
    return schemas


def load_archive(path):
    docs = defaultdict(dict)
    with ZipFile(path) as archive:
        schemas = bird_schemas(archive)
        for name in sorted(archive.namelist()):
            item = PurePosixPath(name)
            if item.parent.name != "database_description" or item.suffix.lower() != ".csv":
                continue
            db_id = item.parent.parent.name
            for doc in column_docs(archive.read(name), db_id, item.stem):
                if doc.meta["column"].lower() in schemas[db_id].get(item.stem.lower(), {}):
                    docs[db_id].setdefault(doc.doc_id.lower(), doc)
    for db_id, tables in schemas.items():
        expected = {f"{table}.{column}" for table, columns in tables.items() for column in columns}
        if set(docs[db_id]) != expected:
            raise ValueError(f"Missing field descriptions in {db_id}: {sorted(expected - docs[db_id].keys())}")
    if len(docs) != 11:
        raise ValueError(f"Expected 11 BIRD database descriptions, got {len(docs)}")
    return {db_id: list(columns.values()) for db_id, columns in sorted(docs.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    verified_archive(args.archive)
    docs = load_archive(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    for db_id, columns in docs.items():
        output = "".join(json.dumps(asdict(doc), ensure_ascii=False) + "\n" for doc in columns)
        (args.output / f"{db_id}.jsonl").write_text(output, encoding="utf-8", newline="\n")
        print(f"{db_id}: {len(columns)} columns")


if __name__ == "__main__":
    main()
