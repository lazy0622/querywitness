import math
from pathlib import Path

import pytest

from vsa.glossary import match_glossary
from vsa.retrieval import RRF_K, Document, Retriever, tokenize

ROOT = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    def embed(self, texts):
        return [[0, 1] if "second" in text else [1, 0] for text in texts]


def test_bm25_and_tokenization():
    assert tokenize("SQLServer field_name 测试词") == [
        "sql", "server", "field", "name", "测", "试", "词", "测试", "试词",
    ]
    index = Retriever()
    index.add(Document(str(i), "test", "column", text, {}) for i, text in enumerate(
        ("sales sales x", "sales x x", "x x x")
    ))
    hits = index.search("sales", mode="bm25")
    assert [hit.doc.doc_id for hit in hits] == ["0", "1"]
    idf = math.log1p((3 - 2 + 0.5) / (2 + 0.5))
    assert [hit.score for hit in hits] == pytest.approx([idf * 2 * 2.2 / 3.2, idf])


def test_rrf_and_filters():
    index = Retriever(FakeEmbedder())
    index.add([
        Document("a", "target", "column", "sales first", {}),
        Document("b", "target", "column", "sales second", {}),
        Document("c", "target", "metric", "sales second", {}),
        Document("d", "other", "column", "sales second", {}),
    ])
    hits = index.search("sales second", db_id="target", kinds={"column"}, mode="hybrid")
    assert [hit.doc.doc_id for hit in hits] == ["b", "a"]

    assert hits[0].ranks == {"bm25": 1, "dense": 1}
    assert hits[0].scores["dense"] == pytest.approx(1)
    assert hits[0].scores["bm25"] == index.search("sales second", db_id="target", kinds={"column"}, mode="bm25")[0].score

    assert hits[0].score == pytest.approx(2 / (RRF_K + 1))
    assert hits[1].ranks == {"bm25": 2, "dense": 2}
    assert hits[1].score == pytest.approx(2 / (RRF_K + 2))
    assert {hit.doc.doc_id for hit in index.search("sales", kinds={"metric"})} == {"c"}
    assert index.search("sales", db_id="missing") == []


def test_csv_encoding_and_fields(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from build_schema_docs import column_docs

    header = "original_column_name,column_name,column_description,data_format,value_description\n"
    row = 'city,,Café,text,"A, B"\n'
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        doc, = column_docs((header + row).encode(encoding), "db", "places")
        assert (doc.doc_id, doc.db_id, doc.kind) == ("places.city", "db", "column")
        assert doc.meta["value_description"] == "A, B"
        assert "Café" in doc.text


def test_sql_column_resolution(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from eval_retrieval import sql_columns

    schema = {"orders": {"customer_id": "number", "amount": "number", "order_id": "number"},
              "clients": {"id": "number", "region": "text"}}
    sql = """
        WITH totals AS (SELECT customer_id, SUM(amount) AS total FROM orders GROUP BY customer_id)
        SELECT c.region, t.total FROM clients AS c JOIN totals t ON t.customer_id = c.id
        WHERE EXISTS (SELECT 1 FROM orders o WHERE c.id = o.customer_id AND o.order_id > 2)
        ORDER BY total
    """
    assert sql_columns(sql, schema) == {
        "orders.customer_id", "orders.amount", "clients.id", "clients.region", "orders.order_id",
    }
    assert sql_columns("SELECT * FROM clients", schema) == {"clients.id", "clients.region"}
    assert sql_columns("SELECT COUNT(*) FROM clients", schema) == set()


def test_suggestions_do_not_resolve_or_enter_evidence():
    context = match_glossary("cn_ecommerce", "退款相关的收入表现")
    assert context.status == "none" and not context.blocked
    assert 0 < len(context.suggestions) <= 3
    assert all({"id", "name", "score"} == set(suggestion) for suggestion in context.suggestions)
    assert all(suggestion["name"] not in context.evidence for suggestion in context.suggestions)
    assert match_glossary("cn_ecommerce", "净销售额").suggestions == []
    assert match_glossary("cn_ecommerce", "销售额").suggestions == []
