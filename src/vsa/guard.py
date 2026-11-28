"""Warn about parent SUM/COUNT repeated by a declared one-to-many join."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope, walk_in_scope

from .data import readonly, table_names


@dataclass(frozen=True)
class Relation:
    parent: str
    child: str
    columns: tuple[tuple[str, str], ...]


@dataclass
class Schema:
    columns: dict[str, set[str]]
    relations: list[Relation]


@lru_cache(maxsize=32)
def _read_schema(path, _modified, _size):
    with readonly(path) as conn:
        columns, primary, unique = {}, {}, {}
        foreign_keys = defaultdict(list)
        for name in table_names(conn):
            table = name.lower()
            info = list(conn.execute("SELECT name, pk FROM pragma_table_info(?)", (name,)))
            columns[table] = {column.lower() for column, _ in info}
            primary[table] = tuple(
                column.lower() for column, rank in sorted(info, key=lambda item: item[1]) if rank
            )
            unique[table] = [set(primary[table])] if primary[table] else []
            for (index,) in conn.execute(
                'SELECT name FROM pragma_index_list(?) WHERE "unique" AND NOT partial', (name,)
            ):
                key = [column for (column,) in conn.execute(
                    "SELECT name FROM pragma_index_info(?)", (index,)
                )]
                if key and all(column is not None for column in key):
                    unique[table].append({column.lower() for column in key})
            for fk_id, seq, parent, child_col, parent_col in conn.execute(
                'SELECT id, seq, "table", "from", "to" FROM pragma_foreign_key_list(?)', (name,)
            ):
                foreign_keys[table, parent.lower(), fk_id].append(
                    (seq, child_col.lower(), parent_col.lower() if parent_col else None)
                )

    relations = []
    for (child, parent, _), key in foreign_keys.items():
        if parent not in columns:
            continue
        parent_pk = primary[parent]
        if any(column is None and seq >= len(parent_pk) for seq, _, column in key):
            continue
        pairs = tuple((column or parent_pk[seq], fk) for seq, fk, column in sorted(key))
        parent_cols = {column for column, _ in pairs}
        child_cols = {column for _, column in pairs}
        if parent_cols not in unique[parent] or any(key <= child_cols for key in unique[child]):
            continue
        relations.append(Relation(parent, child, pairs))
    return Schema(columns, relations)


def _conjuncts(node):
    if isinstance(node, exp.Paren):
        yield from _conjuncts(node.this)
    elif isinstance(node, exp.And):
        yield from _conjuncts(node.this)
        yield from _conjuncts(node.expression)
    elif node is not None:
        yield node


def _column_ref(column, sources):
    name = column.name.lower()
    if column.table:
        alias = column.table.lower()
        return (alias, name) if alias in sources else None
    if any(names is None for names in sources.values()):
        return None
    owners = [alias for alias, names in sources.items() if name in names]
    return (owners[0], name) if len(owners) == 1 else None


def _join_keys(select, sources):
    where = select.args.get("where")
    joins = select.args["joins"]
    conditions = [where.this if where else None, *(join.args.get("on") for join in joins)]
    pairs = set()
    for condition in conditions:
        for predicate in _conjuncts(condition):
            if isinstance(predicate, exp.EQ) and all(
                isinstance(side, exp.Column) for side in (predicate.this, predicate.expression)
            ):
                refs = [_column_ref(side, sources) for side in (predicate.this, predicate.expression)]
                if all(refs) and refs[0][0] != refs[1][0]:
                    pairs.add(frozenset(refs))

    # Resolve USING only when the left-side column has an unambiguous source.
    remaining = list(sources)
    for join in reversed(joins):
        alias = join.this.alias_or_name.lower()
        if alias not in remaining:
            continue
        remaining.remove(alias)
        left_sources = {name: sources[name] for name in remaining}
        for identifier in join.args.get("using") or ():
            column = identifier.name.lower()
            left = _column_ref(exp.column(column), left_sources)
            if left and sources[alias] and column in sources[alias]:
                pairs.add(frozenset((left, (alias, column))))
    return pairs


def _measure_columns(node):
    def condition(expr):
        return isinstance(expr.parent, (exp.Case, exp.If)) and expr.arg_key == "this"

    for expr in walk_in_scope(node, prune=condition):
        if isinstance(expr, exp.Column) and not condition(expr):
            yield expr


def _review_scope(scope, schema):
    select = scope.expression
    if not isinstance(select, exp.Select) or not select.args.get("joins"):
        return None
    sources, tables = {}, defaultdict(list)
    for alias, (_, source) in scope.selected_sources.items():
        alias = alias.lower()
        if isinstance(source, exp.Table):
            table = source.name.lower()
            sources[alias] = schema.columns.get(table)
            tables[table].append(alias)
        else:
            sources[alias] = None

    pairs = _join_keys(select, sources)
    repeated = {}
    for relation in schema.relations:
        for parent in tables[relation.parent]:
            for child in tables[relation.child]:
                if parent != child and all(
                    frozenset(((parent, pk), (child, fk))) in pairs for pk, fk in relation.columns
                ):
                    repeated[parent] = (child, relation)

    if not repeated:
        return None
    for aggregate in walk_in_scope(select):
        if not isinstance(aggregate, (exp.Sum, exp.Count)):
            continue
        if isinstance(aggregate, exp.Count) and isinstance(aggregate.this, exp.Distinct):
            continue
        for column in _measure_columns(aggregate.this):
            ref = _column_ref(column, sources)
            if ref and ref[0] in repeated:
                child, relation = repeated[ref[0]]
                return {
                    "code": "FANOUT_SUM_COUNT",
                    "expression": aggregate.sql(dialect="sqlite"),
                    "parent": relation.parent,
                    "child": relation.child,
                    "reason": f"{child} can repeat rows from {ref[0]} before aggregation.",
                    "next_action": (
                        "If the measure is meant to be counted once per parent, aggregate "
                        "the many side by its foreign key before joining. Preserve the "
                        "question's filters and requested counting grain."
                    ),
                }
    return None


def review(sql, path):
    """Return the first warning, with one outcome per submitted SQL."""
    if not sql:
        return None
    sql = sql.strip()
    if not sql:
        return None
    path = path.resolve()
    stat = path.stat()
    schema = _read_schema(path, stat.st_mtime_ns, stat.st_size)
    if not schema.relations:
        return None
    try:
        tree = parse_one(sql, read="sqlite")
        for scope in traverse_scope(tree):
            warning = _review_scope(scope, schema)
            if warning:
                return warning
    except SqlglotError:
        return None
    return None

