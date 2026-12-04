"""Deterministic session rules and retrieval of approved SQL evidence."""

import hashlib
import json
import re
from dataclasses import dataclass

from ..glossary import TO, MetricContext, match_glossary, normalize, with_selected_metrics
from ..retrieval import RRF_K, Document, Retriever, tokenize
from ..retrieval.embedding import EmbeddingUnavailable, LocalEmbedder

MONTH_NUMBER = r"(?:1[0-2]|0?[1-9])"
MONTH = rf"(?:{MONTH_NUMBER}|十[一二]?|[一二三四五六七八九])\s*月"
QUARTER = r"第?\s*[一二三四1-4]\s*季度"
YEAR = r"\d{4}\s*年"
TIME_EXPRESSION = re.compile(
    rf"(?<!\d)(?:(?:{YEAR}\s*)?{MONTH}(?:\s*{TO}\s*(?:{YEAR}\s*)?{MONTH})?"
    rf"|(?:{YEAR}\s*)?{QUARTER}(?:\s*{TO}\s*(?:{YEAR}\s*)?{QUARTER})?"
    rf"|\d{{4}}[-/]{MONTH_NUMBER}(?:[-/](?:3[01]|[12]\d|0?[1-9]))?(?!\d)"
    rf"|{YEAR})"
)
TIME_FOLLOWUP_WORDS = ("那", "呢", "换成", "改成", "看看", "的", "?", "同样", "也")
TIME_FOLLOWUP_REMAINDER = re.compile(r"(?:" + "|".join(map(re.escape, TIME_FOLLOWUP_WORDS)) + r")*")
QUESTION_LEAD_IN = re.compile(r"^(?:请|再次|再|帮我|查(?:看)?(?:一下)?)+")
MEMORY_THRESHOLD = 1 / (RRF_K + 1)
MEMORY_BM25_MIN = 0.80
MEMORY_COSINE_MIN = 0.55

class MetricSelectionError(ValueError):
    pass


@dataclass
class SessionQuestion:
    question: str
    context: MetricContext | None
    conditions: str
    history_evidence: str
    confirmations: dict[str, str]


def non_time_conditions(question):
    return TIME_EXPRESSION.sub("", " ".join(question.split())).strip(" ，,。！？!?、")


def is_time_followup(question):
    remaining, periods = TIME_EXPRESSION.subn("", normalize(question))
    return periods == 1 and TIME_FOLLOWUP_REMAINDER.fullmatch(remaining) is not None


def conditions_fingerprint(conditions, rules):
    # Keep the effective non-time wording, stripping only formatting and simple request prefixes.
    text = QUESTION_LEAD_IN.sub("", non_time_conditions(normalize(conditions)))
    encoded = json.dumps([text, sorted(map(normalize, rules))], ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def prepare_question(question, db_id, metric_id, history):
    previous = history[0] if history and history[0]["db_id"] == db_id else None
    previous_context = (previous["metric_context"] or {}) if previous else {}
    confirmations = {}
    if metric_id is not None:
        candidate = next((item for item in previous_context.get("candidates", [])
                          if item["id"] == metric_id), None)
        if previous_context.get("status") != "conflict" or candidate is None:
            raise MetricSelectionError("所选口径不在上一轮的冲突候选中。")
        question = previous["question"]
        confirmations = previous_context.get("confirmations", {})
        context = match_glossary(db_id, question, confirmations=confirmations)
        if (not context or context.version != previous_context["version"]
                or not any(item["id"] == metric_id and item["term"] == candidate["term"]
                           for item in context.candidates)):
            raise MetricSelectionError("上一轮口径已变更，请重新提问。")
        confirmations = confirmations | {candidate["term"]: metric_id}
    context = match_glossary(db_id, question, confirmations=confirmations)
    conditions = non_time_conditions(question)
    evidence = []
    if (metric_id is None and previous and is_time_followup(question)
            and previous_context.get("status") != "conflict"
            and not (previous_context.get("out_of_range") or previous_context.get("metric_limit"))
            and (context is None or context.status == "none")
            and (context.version if context else None) == previous_context.get("version")):
        conditions = previous["conditions"]
        selected = previous_context.get("matched", [])
        if context:
            context = match_glossary(db_id, question, rule_conditions=conditions)
            if selected:
                context = with_selected_metrics(context, db_id, selected)
        if conditions:
            evidence.append(f"沿用上一轮非时间条件：{conditions}。时间仅按本轮问题确定。")
        names = "、".join(metric["name"] for metric in selected)
        previous_question = " ".join(previous["question"].split())
        evidence.append(f"上一轮：{previous_question}｜选定口径：{names or '未选定'}")
    return SessionQuestion(question, context, conditions, "\n".join(evidence), confirmations)


class LexicalEmbedder:
    """Local fallback for memory matching when the optional ONNX model is absent."""

    def embed(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 2048
            for token in tokenize(text):
                digest = hashlib.blake2b(token.encode(), digest_size=4).digest()
                index = int.from_bytes(digest, "big")
                vector[index % len(vector)] += 1 if index & 2048 else -1
            vectors.append(vector)
        return vectors


def memory_evidence(store, db_id, context, fingerprint, question, *, conditions):
    version = context.version if context else ""
    metric_ids = {metric["id"] for metric in context.matched} if context else set()
    condition_key = conditions_fingerprint(conditions, context.rules if context else [])
    docs = []
    for row in store.memories(db_id, version, fingerprint):
        saved_ids = row["metric_ids"]
        if (row["conditions_fingerprint"] == condition_key
                and (metric_ids.intersection(saved_ids) or not (metric_ids or saved_ids))):
            docs.append(Document(row["review_id"], db_id, "memory", row["question"], {"sql": row["sql"]}))
    if not docs:
        return ""
    index = Retriever(LocalEmbedder(local_files_only=True))
    index.add(docs)
    try:
        hits = index.search(question, db_id=db_id, kinds={"memory"}, k=1)
    except EmbeddingUnavailable:
        index.embedder = LexicalEmbedder()
        hits = index.search(question, db_id=db_id, kinds={"memory"}, k=1)
    if hits:
        hit = hits[0]
        if hit.score > MEMORY_THRESHOLD and hit.scores.get("dense", 0) > MEMORY_COSINE_MIN:
            # A fixed single-document corpus keeps the BM25 floor independent of memory count.
            pair = Retriever()
            pair.add([hit.doc])
            lexical = pair.search(question, mode="bm25", k=1)
            if lexical and lexical[0].score > MEMORY_BM25_MIN:
                return "相似的已审核 SQL：\n" + hit.doc.meta["sql"]
    return ""
