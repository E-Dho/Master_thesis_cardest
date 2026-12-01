"""Equality literals and zero-support maxima of pol_query_adapter, cached per domain.

The reference is the code before the cache: a scan of the whole domain (sentinels
included) for the first value == literal, and max() over the comparable values for
unsorted domains. The cached lookups must return the same token, including the type of
the canonical value (1 versus 1.0 versus True) and NaN.
"""

from __future__ import annotations

import random
import unittest
from typing import Any

from model.src.data.schema import ColumnKind, ColumnMetadata
from model.src.evaluation import pol_query_adapter as adapter
from model.src.predicates.operators import PredicateOp, PredicateToken


def _reference_equal(domain: tuple[Any, ...], value: Any) -> PredicateToken:
    for literal in domain:
        if literal == value:
            return PredicateToken.equal(literal)
    return _reference_zero_support(domain)


def _reference_zero_support(domain: tuple[Any, ...]) -> PredicateToken:
    info = adapter._domain_info(domain)
    if info.sorted_state:
        maximum = info.values[info.end - 1]
    else:
        try:
            maximum = max(info.values[index] for index in range(info.start, info.end))
        except TypeError:
            maximum = info.values[info.end - 1]
    return PredicateToken(PredicateOp.GREATER_THAN, value=maximum)


class _Metadata:
    def __init__(self, column: ColumnMetadata) -> None:
        self.columns = (column,)

    def column_index(self, name: str) -> int:
        if name != self.columns[0].name:
            raise KeyError(name)
        return 0


def _signature(token: PredicateToken) -> tuple:
    return token.op, type(token.value).__name__, repr(token.value)


def _domain(rng: random.Random, kind: str) -> list[Any]:
    size = rng.randint(1, 10)
    if kind == "sorted":
        values = sorted(rng.sample(range(-20, 20), size))
    elif kind == "number":
        values = [rng.choice([rng.randint(-3, 3), float(rng.randint(-3, 3)), rng.uniform(-3, 3), True, False])
                  for _ in range(size)]
    elif kind == "nan":
        values = [rng.choice([float("nan"), rng.randint(-3, 3), 1.5]) for _ in range(size)]
    elif kind == "str":
        values = [rng.choice(["a", "b", "ab", "c", "zz", ""]) for _ in range(size)]
    else:  # unsortable mixture
        values = [rng.choice([rng.randint(-3, 3), "a", "b", 2.5, None]) for _ in range(size)]
    if rng.random() < 0.5:
        values.append("__OUTER_MISSING__")
    if rng.random() < 0.3:
        values.insert(0, "__SQL_NULL__")
    return values


class EqualityLookupTest(unittest.TestCase):
    def test_randomized_against_the_scan(self) -> None:
        rng = random.Random(20261201)
        kinds = ("sorted", "number", "nan", "str", "mixed")
        checked = 0
        for trial in range(4000):
            domain = tuple(_domain(rng, kinds[trial % len(kinds)]))
            if adapter._domain_length(domain) == 0:
                continue
            metadata = _Metadata(ColumnMetadata(name="t:c", kind=ColumnKind.DATA, domain=domain))
            column_domain = metadata.columns[0].domain
            for _ in range(20):
                value = rng.choice([
                    rng.choice(domain), rng.randint(-6, 6), rng.randint(-6, 6) + 0.5, float("nan"),
                    rng.choice(["a", "zz", "__OUTER_MISSING__", "__SQL_NULL__", "q"]), True, None,
                ])
                token = PredicateToken.equal(value)
                actual = adapter._canonical_data_token(metadata, "t:c", token)
                expected = _reference_equal(column_domain, value)
                self.assertEqual(_signature(actual), _signature(expected), (domain, value))
                checked += 1
        self.assertGreater(checked, 50_000)

    def test_first_of_equal_values_and_nan(self) -> None:
        nan = float("nan")
        domain = (nan, 5, 1.0, True, 1, "__OUTER_MISSING__")
        metadata = _Metadata(ColumnMetadata(name="t:c", kind=ColumnKind.DATA, domain=domain))
        column_domain = metadata.columns[0].domain
        token = adapter._canonical_data_token(metadata, "t:c", PredicateToken.equal(1))
        self.assertIs(type(token.value), float)  # 1.0 precedes True and 1
        # the same NaN object: == does not match it (a plain dict would)
        token = adapter._canonical_data_token(metadata, "t:c", PredicateToken.equal(column_domain[0]))
        self.assertEqual(_signature(token), _signature(_reference_equal(column_domain, column_domain[0])))
        self.assertEqual(token.op, PredicateOp.GREATER_THAN)

    def test_unhashable_values_fall_back_to_the_scan(self) -> None:
        domain = ((1, 2), [3], "x")
        metadata = _Metadata(ColumnMetadata(name="t:c", kind=ColumnKind.DATA, domain=domain))
        for value in ([3], (1, 2), "x", "y"):
            actual = adapter._canonical_data_token(metadata, "t:c", PredicateToken.equal(value))
            self.assertEqual(_signature(actual), _signature(_reference_equal(metadata.columns[0].domain, value)))


if __name__ == "__main__":
    unittest.main()
