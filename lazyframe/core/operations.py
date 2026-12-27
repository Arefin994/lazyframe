import operator
from dataclasses import dataclass
from typing import Any

OPERATORS = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    "&": operator.and_,
    "|": operator.or_,
}


class Predicate:
    def __and__(self, other: "Predicate") -> "Predicate":
        return Combined("&", self, other) if isinstance(other, Predicate) else NotImplemented

    def __or__(self, other: "Predicate") -> "Predicate":
        return Combined("|", self, other) if isinstance(other, Predicate) else NotImplemented

    def __invert__(self) -> "Predicate":
        return Not(self)

    def __bool__(self) -> bool:
        # Without this, `a and b` and `1 < col < 5` silently drop their first half.
        raise TypeError(
            "A condition has no truth value. Combine conditions with &, | and ~, with parentheses: "
            "(df.a > 1) & (df.a < 5), not `and`, `or`, `not` or 1 < df.a < 5"
        )


@dataclass(frozen=True)
class Condition(Predicate):
    column: str
    operator: str
    value: Any

    def build(self, compare):
        """Translate to an engine expression; `compare` translates a single Condition."""
        return compare(self)

    def leaves(self):
        return [self]

    def describe(self) -> str:
        value = self.value.name if isinstance(self.value, Column) else self.value
        return f"{self.column} {self.operator} {value}"


@dataclass(frozen=True)
class Combined(Predicate):
    operator: str
    left: Predicate
    right: Predicate

    def build(self, compare):
        return OPERATORS[self.operator](self.left.build(compare), self.right.build(compare))

    def leaves(self):
        return self.left.leaves() + self.right.leaves()

    def describe(self) -> str:
        return f"({self.left.describe()}) {self.operator} ({self.right.describe()})"


@dataclass(frozen=True)
class Not(Predicate):
    inner: Predicate

    def build(self, compare):
        return ~self.inner.build(compare)

    def leaves(self):
        return self.inner.leaves()

    def describe(self) -> str:
        return f"~({self.inner.describe()})"


class Column:
    def __init__(self, name: str):
        self.name = name

    def __gt__(self, other: Any) -> Condition:
        return Condition(self.name, ">", other)

    def __ge__(self, other: Any) -> Condition:
        return Condition(self.name, ">=", other)

    def __lt__(self, other: Any) -> Condition:
        return Condition(self.name, "<", other)

    def __le__(self, other: Any) -> Condition:
        return Condition(self.name, "<=", other)

    def __eq__(self, other: Any) -> Condition:  # type: ignore[override]
        return Condition(self.name, "==", other)

    def __ne__(self, other: Any) -> Condition:  # type: ignore[override]
        return Condition(self.name, "!=", other)
