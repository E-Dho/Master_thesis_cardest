"""The cached literal lookups of evaluate_job_light_queries give the old scan's answers.

The reference below is the literal translation of 7c156b2 (linear scans per predicate),
copied verbatim. The cached version must return identical tokens, including the
type of the canonical value (1 versus 1.0 versus True), the first-in-domain-order tie
rule of min()/max(), NaN, sentinels ("__"-prefixed strings) and type mismatches.
"""

from __future__ import annotations

import math
import random
import unittest
from typing import Any

from model.scripts import evaluate_job_light_queries as ejlq
from model.scripts.evaluate_job_light_queries import OP_MAP, RawPredicate, TokenBuild
from model.src.data.schema import ColumnKind, ColumnMetadata
from model.src.predicates.operators import PredicateOp, PredicateToken

_MISSING = object()


def _ref_comparable(column: Any) -> list[Any]:
    return [value for value in column.domain if not (isinstance(value, str) and value.startswith("__"))]


def _ref_match(domain: tuple[Any, ...], literal: Any) -> Any:
    for value in domain:
        if value == literal:
            return value
    return _MISSING


def _ref_range_or_wildcard(domain: list[Any], op: PredicateOp, threshold: Any) -> TokenBuild:
    if op == PredicateOp.GREATER_EQUAL and all(value >= threshold for value in domain):
        return TokenBuild(None, all_values=True)
    if op == PredicateOp.LESS_EQUAL and all(value <= threshold for value in domain):
        return TokenBuild(None, all_values=True)
    return TokenBuild(PredicateToken(op, value=threshold))


def reference_build_token(metadata: Any, predicate: RawPredicate) -> TokenBuild:
    try:
        column = metadata.columns[metadata.column_index(predicate.column)]
    except KeyError:
        return TokenBuild(None, unsupported=f"unknown_column:{predicate.column}")
    if column.kind != ColumnKind.DATA:
        return TokenBuild(None, unsupported=f"non_data_predicate:{predicate.column}")
    op = OP_MAP[predicate.op]
    literal = predicate.literal
    domain = _ref_comparable(column)
    if op == PredicateOp.EQUAL:
        canonical = _ref_match(column.domain, literal)
        if canonical is _MISSING:
            return TokenBuild(None, zero=True, missing_column=predicate.column)
        return TokenBuild(PredicateToken.equal(canonical))
    try:
        _ = [value for value in domain if value == literal or value < literal or value > literal]
    except TypeError:
        return TokenBuild(None, unsupported=f"type_mismatch:{predicate.column}")
    if op == PredicateOp.GREATER_THAN:
        candidates = [value for value in domain if value > literal]
        if not candidates:
            return TokenBuild(None, zero=True, missing_column=predicate.column)
        return _ref_range_or_wildcard(domain, PredicateOp.GREATER_EQUAL, min(candidates))
    if op == PredicateOp.GREATER_EQUAL:
        candidates = [value for value in domain if value >= literal]
        if not candidates:
            return TokenBuild(None, zero=True, missing_column=predicate.column)
        return _ref_range_or_wildcard(domain, PredicateOp.GREATER_EQUAL, min(candidates))
    if op == PredicateOp.LESS_THAN:
        candidates = [value for value in domain if value < literal]
        if not candidates:
            return TokenBuild(None, zero=True, missing_column=predicate.column)
        return _ref_range_or_wildcard(domain, PredicateOp.LESS_EQUAL, max(candidates))
    if op == PredicateOp.LESS_EQUAL:
        candidates = [value for value in domain if value <= literal]
        if not candidates:
            return TokenBuild(None, zero=True, missing_column=predicate.column)
        return _ref_range_or_wildcard(domain, PredicateOp.LESS_EQUAL, max(candidates))
    return TokenBuild(None, unsupported=f"unsupported_op:{predicate.op}")


class _Metadata:
    def __init__(self, columns: list[ColumnMetadata]) -> None:
        self.columns = tuple(columns)

    def column_index(self, name: str) -> int:
        for index, column in enumerate(self.columns):
            if column.name == name:
                return index
        raise KeyError(name)


def _signature(built: TokenBuild) -> tuple:
    token = built.token
    value = None if token is None else (token.op, type(token.value).__name__, repr(token.value), token.upper)
    return (value, built.zero, built.all_values, built.missing_column, built.unsupported)


def _outcome(function: Any, metadata: Any, predicate: RawPredicate) -> tuple:
    """The token signature, or the exception type where the old code raised (None vs None)."""

    try:
        return _signature(function(metadata, predicate))
    except TypeError as error:
        return ("raised", type(error).__name__)


def _domain(rng: random.Random, kind: str) -> list[Any]:
    size = rng.randint(1, 12)
    if kind == "int":
        values = [rng.randint(-5, 5) for _ in range(size)]
    elif kind == "number":  # ints, floats, bools and equal values of different types
        values = [rng.choice([rng.randint(-3, 3), float(rng.randint(-3, 3)), rng.uniform(-3, 3), True, False])
                  for _ in range(size)]
    elif kind == "nan":
        values = [rng.choice([float("nan"), rng.randint(-3, 3), float(rng.randint(-3, 3))]) for _ in range(size)]
    elif kind == "str":
        values = [rng.choice(["a", "b", "ab", "c", "zz", "", "B"]) for _ in range(size)]
    elif kind == "mixed":  # unsortable: the scan fallback
        values = [rng.choice([rng.randint(-3, 3), "a", "b", 2.5]) for _ in range(size)]
    else:  # None next to numbers
        values = [rng.choice([None, rng.randint(-3, 3)]) for _ in range(size)]
    sentinels = ["__null__", "__outer_missing__"]
    for sentinel in rng.sample(sentinels, rng.randint(0, 2)):
        values.insert(rng.randint(0, len(values)), sentinel)
    return values


def _literal(rng: random.Random, domain: list[Any]) -> Any:
    choices = [
        lambda: rng.choice(domain),
        lambda: rng.randint(-6, 6),
        lambda: rng.randint(-6, 6) + rng.choice([0.0, 0.5, -0.5]),
        lambda: float("nan"),
        lambda: rng.choice(["a", "b", "aa", "c", "zzz", "", "__null__"]),
        lambda: rng.choice([True, False, None]),
    ]
    return rng.choice(choices)()


class LiteralLookupEquivalenceTest(unittest.TestCase):
    def test_randomized_against_the_old_scan(self) -> None:
        rng = random.Random(20261201)
        kinds = ("int", "number", "nan", "str", "mixed", "none")
        checked = 0
        for trial in range(3000):
            domain = _domain(rng, kinds[trial % len(kinds)])
            column = ColumnMetadata(name="t:c", kind=ColumnKind.DATA, domain=tuple(domain))
            metadata = _Metadata([column])
            if trial % 2:
                self.assertEqual(ejlq.prepare_domain_lookups(metadata), 1)
            for _ in range(25):
                literal = _literal(rng, domain)
                for op in OP_MAP:
                    predicate = RawPredicate("t:c", op, literal, f"t:c{op}{literal!r}")
                    expected = _outcome(reference_build_token, metadata, predicate)
                    actual = _outcome(ejlq.build_token, metadata, predicate)
                    self.assertEqual(actual, expected, (domain, op, literal))
                    checked += 1
        self.assertGreater(checked, 300_000)

    def test_ties_keep_the_first_value_in_domain_order(self) -> None:
        column = ColumnMetadata(name="t:c", kind=ColumnKind.DATA, domain=(5, 1.0, True, 1, 3.0, 3, 0))
        metadata = _Metadata([column])
        for op, literal in (("=", 1), (">", 0), (">=", 1), ("<", 3), ("<=", 1), ("<", 2)):
            built = ejlq.build_token(metadata, RawPredicate("t:c", op, literal, ""))
            expected = reference_build_token(metadata, RawPredicate("t:c", op, literal, ""))
            self.assertEqual(_signature(built), _signature(expected))
        built = ejlq.build_token(metadata, RawPredicate("t:c", "<=", 1, ""))
        self.assertIs(type(built.token.value), float)  # 1.0 comes before True and 1

    def test_nan_literal_and_nan_domain(self) -> None:
        nan = float("nan")
        column = ColumnMetadata(name="t:c", kind=ColumnKind.DATA, domain=(nan, 1, 2))
        metadata = _Metadata([column])
        for op in OP_MAP:  # the same NaN object: == is False, a plain dict lookup would match
            built = ejlq.build_token(metadata, RawPredicate("t:c", op, nan, ""))
            self.assertEqual(_signature(built), _signature(reference_build_token(
                metadata, RawPredicate("t:c", op, nan, ""))))
        self.assertTrue(math.isnan(column.domain[0]))

    def test_non_data_and_unknown_columns_unchanged(self) -> None:
        fanout = ColumnMetadata(name="t:f", kind=ColumnKind.FANOUT, domain=(1, 2))
        metadata = _Metadata([fanout])
        for name in ("t:f", "t:missing"):
            predicate = RawPredicate(name, "<", 2, "")
            self.assertEqual(_signature(ejlq.build_token(metadata, predicate)),
                             _signature(reference_build_token(metadata, predicate)))
        self.assertEqual(ejlq.prepare_domain_lookups(metadata), 0)


if __name__ == "__main__":
    unittest.main()
