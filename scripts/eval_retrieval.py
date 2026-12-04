"""Evaluate per-database field retrieval on the official BIRD Mini-Dev SQLite questions."""

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from statistics import mean
from zipfile import ZipFile

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from build_schema_docs import ARCHIVE, OUTPUT, bird_schemas, verified_archive
from vsa.demo.core import ROOT
from vsa.retrieval import Document, Retriever
from vsa.retrieval.embedding import EmbeddingUnavailable, MODEL_VERSION

RESULT = ROOT / "docs/results/retrieval.md"
MODES = ("bm25", "dense", "hybrid")
QUERY_TYPES = ("问题 + evidence", "只用问题")
TOP_K = (5, 10, 20)


def sql_columns(sql, schema):
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not tree:
        return set()
    tree = qualify(tree, dialect="sqlite", schema=schema, validate_qualify_columns=False)
    labels = set()
    for scope in traverse_scope(tree):
        for column in scope.columns:
            table_alias = column.table.lower()
            name = column.name.lower()
            owner = scope
            while owner is not None:
                if table_alias in owner.sources:
                    source = owner.sources[table_alias]
                    if isinstance(source, exp.Table) and name in schema.get(source.name.lower(), {}):
                        labels.add(f"{source.name.lower()}.{name}")
                    break
                owner = owner.parent if owner.can_be_correlated else None
    return labels


def inputs(archive_path, docs_dir):
    fingerprints = {"数据包 SHA-256": verified_archive(archive_path)}
    with ZipFile(archive_path) as archive:
        member, = [name for name in archive.namelist() if PurePosixPath(name).name == "mini_dev_sqlite.json"]
        source = archive.read(member)
        schemas = bird_schemas(archive)
    questions = json.loads(source)
    if len(questions) != 500:
        raise ValueError("Expected 500 official SQLite question records")
    fingerprints["题目集 SHA-256"] = hashlib.sha256(source).hexdigest()
    corpus = hashlib.sha256()
    docs = []
    for db_id, schema in sorted(schemas.items()):
        raw = (docs_dir / f"{db_id}.jsonl").read_bytes()
        corpus.update(db_id.encode() + b"\0" + hashlib.sha256(raw).digest())
        columns = [Document(**json.loads(line)) for line in raw.splitlines()]
        expected = {f"{table}.{column}" for table, names in schema.items() for column in names}
        if (len(columns) != len(expected) or {doc.doc_id.lower() for doc in columns} != expected
                or any(doc.db_id != db_id or doc.kind != "column" for doc in columns)):
            raise ValueError(f"Field documents do not match the BIRD schema: {db_id}")
        docs.extend(columns)
    fingerprints["字段文档 SHA-256"] = corpus.hexdigest()
    return questions, schemas, docs, fingerprints


def evaluate(questions, schemas, docs):
    labeled = []
    parse_errors = no_columns = 0
    for question in questions:
        try:
            labels = sql_columns(question["SQL"], schemas[question["db_id"]])
        except SqlglotError:
            parse_errors += 1
            continue
        if labels:
            labeled.append((question, labels))
        else:
            no_columns += 1

    retriever = Retriever()
    retriever.add(docs)
    metrics = {}
    for mode in MODES:
        for query_type in QUERY_TYPES:
            scores = []
            try:
                for row, labels in labeled:
                    text = row["question"]
                    if query_type == QUERY_TYPES[0] and row.get("evidence"):
                        text += "\n" + row["evidence"]
                    hits = retriever.search(text, db_id=row["db_id"], kinds={"column"}, mode=mode,
                                            k=sum(len(columns) for columns in schemas[row["db_id"]].values()))
                    ranks = [i for i, hit in enumerate(hits, 1) if hit.doc.doc_id.lower() in labels]
                    scores.append([sum(rank <= k for rank in ranks) / len(labels) for k in TOP_K]
                                  + [1 / ranks[0] if ranks else 0])
            except EmbeddingUnavailable as exc:
                print(exc)
                metrics[query_type, mode] = None
                break
            metrics[query_type, mode] = tuple(map(mean, zip(*scores)))
        if metrics.get((QUERY_TYPES[0], mode), False) is None:
            metrics[QUERY_TYPES[1], mode] = None
    return metrics, len(labeled), parse_errors, no_columns


def render(schemas, fingerprints, duplicates, scores, evaluated, parse_errors, no_columns):
    lines = [
        "# BIRD Mini-Dev 字段检索评测", "",
        "使用官方数据包内 SQLite 题目与字段说明。检索范围为每题所属库。",
        f"共 500 题，纳入 {evaluated} 题，排除 {parse_errors + no_columns} 题"
        f"（SQL 解析或限定失败 {parse_errors} 题、无可定位的字段 {no_columns} 题）。",
        f"题目文件含 {duplicates} 条重复记录，按原始记录逐条计入。",
        "SQLGlot 解析与限定标准 SQL，相关标签为可定位到物理表的去重字段。"
        "Recall 按题计算召回标签比例后取平均，MRR 使用全排序中首个相关字段的倒数。", "",
        "- 构建命令：`python scripts/build_schema_docs.py`",
        "- 评测命令：`python scripts/eval_retrieval.py`",
        f"- 嵌入模型：`{MODEL_VERSION}`",
        f"- SQLGlot：`{sqlglot.__version__}`",
        *[f"- {label}：`{value}`" for label, value in fingerprints.items()], "",
        "| 查询文本 | 方法 | Recall@5 | Recall@10 | Recall@20 | MRR |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for query_type in QUERY_TYPES:
        for mode in MODES:
            value = scores[query_type, mode]
            cells = [f"{metric:.4f}" for metric in value] if value else ["未跑"] * 4
            lines.append("| " + " | ".join([query_type, mode, *cells]) + " |")
    lines.extend(["", "## 全库列数基线", "", "| 数据库 | 列数 |", "| --- | ---: |"])
    for db_id, schema in sorted(schemas.items()):
        lines.append(f"| {db_id} | {sum(len(columns) for columns in schema.values())} |")
    lines.extend(["", "基线给出返回全库需要的字段数。以标准 SQL 可定位列为标签时，全库召回率为 1。", ""])
    return "\n".join(lines)


def check(result, fingerprints, schemas):
    report = result.read_text(encoding="utf-8")
    for label, value in fingerprints.items():
        if f"- {label}：`{value}`" not in report.splitlines():
            raise ValueError(f"Report fingerprint differs: {label}")
    for db_id, schema in schemas.items():
        if f"| {db_id} | {sum(len(columns) for columns in schema.values())} |" not in report.splitlines():
            raise ValueError(f"Report is missing the column baseline for {db_id}")
    count = re.search(r"纳入 (\d+) 题，排除 (\d+) 题（SQL 解析或限定失败 (\d+) 题、无可定位的字段 (\d+) 题）", report)
    if not count:
        raise ValueError("Report is missing question counts")
    evaluated, dropped, errors, no_columns = map(int, count.groups())
    if evaluated + dropped != 500 or dropped != errors + no_columns:
        raise ValueError("Report counts do not add up")
    cell = r" (?:0\.\d{4}|1\.0000|未跑) \|"
    for query_type in QUERY_TYPES:
        for mode in MODES:
            pattern = rf"^\| {re.escape(query_type)} \| {mode} \|" + cell * 4 + "$"
            if len(re.findall(pattern, report, re.MULTILINE)) != 1:
                raise ValueError(f"Report is missing results for {query_type}/{mode}")
    if f"- 嵌入模型：`{MODEL_VERSION}`" not in report.splitlines():
        raise ValueError("Report has a different model version")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--docs", type=Path, default=OUTPUT)
    parser.add_argument("--result", type=Path, default=RESULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    questions, schemas, docs, fingerprints = inputs(args.archive, args.docs)
    if args.check:
        check(args.result, fingerprints, schemas)
        print("Retrieval report and input fingerprints verified.")
    else:
        duplicates = len(questions) - len({json.dumps(question, sort_keys=True) for question in questions})
        text = render(schemas, fingerprints, duplicates, *evaluate(questions, schemas, docs))
        args.result.write_text(text, encoding="utf-8", newline="\n")
        print(text)


if __name__ == "__main__":
    main()
