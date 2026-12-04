"""Deterministic business metric matching for databases with a configured glossary."""

import json
import re
import unicodedata
from dataclasses import InitVar, dataclass, field, replace
from datetime import date
from importlib.resources import files


from ..retrieval import Document, Retriever

MAX_METRICS = 4


@dataclass
class MetricContext:
    status: str
    version: str
    matched: list[dict]
    candidates: list[dict]
    rules: list[str]
    evidence: str
    conflicts: list[str]
    coverage: dict | None = None
    out_of_range: list[str] = field(default_factory=list)

    # Keep the recorded context format stable. Live responses add suggestions explicitly.
    suggestions: InitVar[list[dict] | None] = None

    def __post_init__(self, suggestions):
        self.suggestions = suggestions or []

    @property
    def over_limit(self):
        return len(self.matched) > MAX_METRICS

    @property
    def blocked(self):
        """The question must be confirmed before any model call."""
        return self.over_limit or self.status == "conflict" or bool(self.out_of_range)


class GlossaryError(ValueError):
    """The packaged glossary cannot be loaded or validated."""


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).lower().split())


def strings(values):
    return isinstance(values, list) and bool(values) and all(
        isinstance(value, str) and normalize(value) for value in values
    )


def validate_glossary(config, db_id):
    if not isinstance(config, dict) or config.get("db_id") != db_id:
        raise GlossaryError(f"{db_id}: db_id 与口径文件不一致")

    def require(condition, message):
        if not condition:
            raise GlossaryError(f"{db_id}: {message}")

    require(all(isinstance(config.get(key), str) and config[key].strip() for key in ("version", "source")),
            "缺少 version 或 source")
    metrics = config.get("metrics")
    require(isinstance(metrics, list) and metrics, "缺少 metrics")
    metric_ids = set()
    aliases = {}
    fields = ("id", "name", "category", "definition", "sql_hint", "time_basis")
    for metric in metrics:
        require(isinstance(metric, dict) and all(
            isinstance(metric.get(key), str) and metric[key].strip() for key in fields
        ), "指标字段缺失")
        metric_id = metric["id"]
        require(metric_id not in metric_ids, f"重复指标 id：{metric_id}")
        metric_ids.add(metric_id)
        require(metric["category"] in {"运营口径", "财务口径", "通用"}, f"指标类别无效：{metric_id}")
        require(strings(metric.get("aliases")) and strings(metric.get("tables")), f"指标别名或表无效：{metric_id}")
        for alias in metric["aliases"]:
            key = normalize(alias)
            require(aliases.setdefault(key, metric_id) == metric_id, f"别名重复映射：{alias}")

    ambiguous = config.get("ambiguous_terms")
    require(isinstance(ambiguous, dict), "缺少 ambiguous_terms")
    terms = set()
    for term, candidates in ambiguous.items():
        key = normalize(term)
        require(key and key not in aliases and key not in terms, f"歧义词重复定义：{term}")
        terms.add(key)
        require(strings(candidates) and len(set(candidates)) >= 2 and set(candidates) <= metric_ids,
                f"歧义候选无效：{term}")

    disambiguators = config.get("disambiguators")
    require(isinstance(disambiguators, dict) and set(disambiguators) <= metric_ids
            and all(strings(words) for words in disambiguators.values()),
            "disambiguators 含无效指标或消歧词")
    coverage = config.get("coverage")
    if coverage is not None:
        try:
            start, end = (date.fromisoformat(coverage[key]) for key in ("start", "end"))
        except (KeyError, TypeError, ValueError):
            start = end = None
        require(start is not None and start <= end, "coverage 需要合法的 start 与 end 日期")
    rules = config.get("global_rules")
    require(isinstance(rules, list) and all(
        isinstance(rule, dict) and isinstance(rule.get("definition"), str)
        and rule["definition"].strip() and strings(rule.get("unless")) for rule in rules
    ), "global_rules 含无效规则")


def load_glossary(db_id):
    if not re.fullmatch(r"[a-zA-Z0-9_]+", db_id):
        return None
    resource = files(__package__).joinpath(f"{db_id}.json")
    try:
        config = json.loads(resource.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise GlossaryError(f"{db_id}: 无法读取口径文件") from exc
    validate_glossary(config, db_id)
    return config


def hits(text, phrases):
    spans = []
    for phrase, value in phrases:
        term = normalize(phrase)
        start = text.find(term)
        while start != -1:
            spans.append((start, start + len(term), phrase, value))
            start = text.find(term, start + 1)
    selected = []
    for span in sorted(spans, key=lambda item: (item[0] - item[1], item[0])):
        start, end, _, _ = span
        if all(end <= left or start >= right for left, right, *_ in selected):
            selected.append(span)
    return selected


QUARTERS = {"一": 1, "二": 2, "三": 3, "四": 4, "1": 1, "2": 2, "3": 3, "4": 4}
TO = r"(?:至|到|~|-|—)"
# Year-month (optionally a range whose end may omit the year), year-quarter (optionally a range),
# or a bare month with no year.
PERIOD = re.compile(
    rf"(\d{{4}})年(\d{{1,2}})月(?:{TO}(?:(\d{{4}})年)?(\d{{1,2}})月)?"
    rf"|(\d{{4}})年第?([一二三四1-4])季度(?:{TO}第?([一二三四1-4])季度)?"
    rf"|(?<![\d年])(\d{{1,2}})月"
)


def month_end(year, month):
    following = date(year + (month == 12), month % 12 + 1, 1)
    return date.fromordinal(following.toordinal() - 1)


def periods(text):
    """Explicit time ranges in the normalized question: (label, first day, last day, year known)."""
    for match in PERIOD.finditer(text):
        if match[1]:
            year, first = int(match[1]), int(match[2])
            end_year, last = int(match[3] or year), int(match[4] or first)
        elif match[5]:
            year = end_year = int(match[5])
            first = QUARTERS[match[6]] * 3 - 2
            last = QUARTERS[match[7] or match[6]] * 3
        else:
            first = last = int(match[8])
            if 1 <= first <= 12:
                yield match[0], first, last, None
            continue
        if not (1 <= first <= 12 and 1 <= last <= 12) or (end_year, last) < (year, first):
            continue
        yield match[0], date(year, first, 1), month_end(end_year, last), True


def outside(coverage, text):
    if not coverage:
        return []
    start, end = (date.fromisoformat(coverage[key]) for key in ("start", "end"))
    covered_months = {(year, month) for year in range(start.year, end.year + 1) for month in range(1, 13)
                      if date(year, month, 1) <= end and month_end(year, month) >= start}
    labels = []
    for label, first, last, known in periods(text):
        if known is None:
            # A bare month is out of range only if no covered year has that month at all.
            if not any(month == first for _, month in covered_months):
                labels.append(label)
        elif first < start or last > end:
            labels.append(label)
    return labels


# Words and marks that join separate metric mentions, matched outside parentheses only.
CLAUSE_BREAK = re.compile(r"以及|还有|对比|分别|和|与|及|跟|或|、|,|;|/|\?|!|\.|。|vs")


def clauses(text):
    """Split the question into clauses; a parenthesized qualifier stays with the metric before it."""
    depth, start, spans, position = 0, 0, [], 0
    while position < len(text):
        char = text[position]
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(depth - 1, 0)
        elif depth == 0:
            match = CLAUSE_BREAK.match(text, position)
            if match:
                spans.append((start, position))
                start = position = match.end()
                continue
        position += 1
    spans.append((start, len(text)))
    return spans


def suggest_metrics(config, question):
    index = Retriever()
    index.add(Document(metric["id"], config["db_id"], "metric",
                       " ".join([metric["name"], *metric["aliases"], metric["definition"]]),
                       {"name": metric["name"]}) for metric in config["metrics"])
    return [{"id": hit.doc.doc_id, "name": hit.doc.meta["name"], "score": hit.score}
            for hit in index.search(question, kinds={"metric"}, k=3, mode="bm25")]


def metric_evidence(header, rules, selected):
    evidence = [header] if selected or rules else []
    evidence.extend(rules)
    for metric in selected:
        evidence.append(f"[{metric['category']}] {metric['name']}（命中词：{metric['term']}）"
                        f"\n定义：{metric['definition']}\nSQL 约束：{metric['sql_hint']}")
    return "\n".join(evidence)


def with_selected_metrics(context, db_id, selected):
    config = load_glossary(db_id)
    header = f"业务口径（{config['source']}，版本 {context.version}）"
    return replace(context, status="matched", matched=selected, candidates=[], conflicts=[],
                   evidence=metric_evidence(header, context.rules, selected), suggestions=[])


def match_glossary(db_id, question, *, confirmations=None, rule_conditions=None):
    config = load_glossary(db_id)
    if config is None:
        return None
    text = normalize(question)
    metrics = {metric["id"]: metric for metric in config["metrics"]}
    phrases = [(alias, metric_id) for metric_id, metric in metrics.items() for alias in metric["aliases"]]
    phrases.extend(config["ambiguous_terms"].items())
    disambiguators = [(word, metric_id) for metric_id, words in config["disambiguators"].items()
                      for word in words]
    mentions = hits(text, phrases)
    aliases = [(start, end, value) for start, end, _, value in mentions if isinstance(value, str)]
    # A qualifier inside an explicit alias (the 净 of 净销售额) only names that alias's metric.
    qualifiers = [(start, end, metric_id) for start, end, _, metric_id in hits(text, disambiguators)
                  if not any(left <= start and end <= right for left, right, _ in aliases)]

    # Qualifiers bind to the clause they are in. A clause with qualifiers but no metric
    # (the 运营 of 运营和财务的销售额) passes them on to the next clause that names a metric.
    named = {}
    pending = set()
    last = None
    for left, right in clauses(text):
        inside = {metric_id for start, end, metric_id in qualifiers if left <= start and end <= right}
        if any(left <= start and end <= right for start, end, *_ in mentions):
            named[left, right] = inside | pending
            pending, last = set(), (left, right)
        else:
            pending |= inside
    if pending and last is not None and len(mentions) == 1:
        named[last] |= pending  # 销售额是多少，按财务口径: a trailing qualifier for the only metric

    def resolved(position):
        """Metrics named for one ambiguous mention: its clause's qualifiers and explicit aliases."""
        for (left, right), ids in named.items():
            if left <= position < right:
                return ids | {metric_id for start, end, metric_id in aliases if left <= start and end <= right}
        return set()

    matched = {}
    candidates = {}
    conflicts = []

    def snapshot(metric_id, term):
        return {key: value for key, value in metrics[metric_id].items() if key != "aliases"} | {"term": term}

    for position, _, term, value in mentions:
        if isinstance(value, str):
            matched.setdefault(value, snapshot(value, term))
            continue
        applicable = resolved(position).intersection(value)
        if len(applicable) == 1:
            metric_id = applicable.pop()
            matched.setdefault(metric_id, snapshot(metric_id, term))
        elif confirmations and confirmations.get(term) in value:
            metric_id = confirmations[term]
            matched.setdefault(metric_id, snapshot(metric_id, term))
        else:
            if term not in conflicts:
                conflicts.append(term)
            for metric_id in value:
                candidates.setdefault(metric_id, snapshot(metric_id, term))

    rule_text = normalize(rule_conditions) if rule_conditions is not None else text
    rules = [rule["definition"] for rule in config["global_rules"]
             if not any(normalize(word) in rule_text for word in rule["unless"])]
    status = "conflict" if conflicts else "matched" if matched else "none"
    selected = list(matched.values())
    header = f"业务口径（{config['source']}，版本 {config['version']}）"
    evidence = metric_evidence(header, rules, selected)
    coverage = config.get("coverage")
    suggestions = suggest_metrics(config, question) if status == "none" else []
    return MetricContext(status, config["version"], selected, list(candidates.values()),
                         rules, evidence, conflicts, coverage, outside(coverage, text),
                         suggestions=suggestions)
