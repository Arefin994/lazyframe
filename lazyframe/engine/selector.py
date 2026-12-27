from datetime import datetime
from importlib.util import find_spec

import pandas as pd

from lazyframe.backends.base import AGGREGATIONS
from lazyframe.core.operations import Column

# Break-even points measured on pandas input, best engine first.
MIN_ROWS = {"polars": 100_000, "duckdb": 1_000_000}


class BackendSelector:
    def __init__(self, backends):
        self.backends = backends

    def select(self, data, plan, strategy="auto"):
        return self.choose(data, plan, strategy)[0]

    def choose(self, data, plan, strategy="auto"):
        """Return (backend, reason)."""
        if strategy in self.backends:
            backend = self.backends[strategy]
            if not self._installed(backend):
                raise ImportError(
                    f"strategy={strategy!r} needs extra packages: pip install lazyframe[{strategy}]"
                )
            return backend, f"strategy={strategy!r} was requested"
        if strategy != "auto":
            raise ValueError(f"Unknown strategy: {strategy}")

        pandas, rows = self.backends["pandas"], len(data)
        if rows < MIN_ROWS["polars"]:
            return pandas, f"{rows:,} rows is small enough that converting would cost more than it saves"
        candidates = [self.backends[name] for name, least in MIN_ROWS.items() if rows >= least]
        backend = next(filter(self._installed, candidates), None)
        if backend is None:
            return pandas, "no faster engine is installed: pip install lazyframe[polars]"
        blocker = self._difference_from_pandas(data, plan)
        if blocker:
            return pandas, blocker
        return backend, f"{rows:,} rows is enough to benefit from a multi-threaded engine"

    def _installed(self, backend):
        return all(find_spec(module) for module in backend.requires)

    def _difference_from_pandas(self, data, plan):
        """Why another engine might fail or answer differently from pandas, or None.

        Auto must not change results just because the data grew, so anything unproven stays on pandas.
        """
        if len({str(c).lower() for c in data.columns}) != data.shape[1]:
            return "column names are not unique (ignoring case)"
        kinds = {name: _column_kind(data[name]) for name in data.columns}
        for name, kind in kinds.items():
            if kind is None or not isinstance(name, str):
                return f"column {name!r} has a type only pandas is sure to handle"
        for node in plan.to_list() if plan else []:
            if node.operation == "filter":
                for leaf in node.params["condition"].leaves():
                    value = leaf.value
                    other = kinds.get(value.name) if isinstance(value, Column) else _value_kind(value)
                    if other is None or other != kinds.get(leaf.column):
                        return f"the comparison {leaf.describe()} mixes types"
            elif node.operation == "agg":
                mapping = node.params["mapping"]
                if not isinstance(mapping, dict):
                    return "this form of agg() needs pandas"
                for name, func in mapping.items():
                    if not isinstance(func, str) or func not in AGGREGATIONS:
                        return f"the aggregation on {name!r} needs pandas"
                    if kinds.get(name) != "number" and func not in ("count", "nunique", "min", "max"):
                        return f"{func!r} on the non-numeric column {name!r} needs pandas"
        return None


def _column_kind(series):
    dtype = str(series.dtype)
    if dtype in ("int64", "float64"):
        return "number"
    if dtype == "bool":
        return "bool"
    if dtype in ("datetime64[ns]", "datetime64[us]"):
        return "datetime"
    if pd.api.types.infer_dtype(series, skipna=True) == "string":
        return "string"
    return None


def _value_kind(value):
    if pd.api.types.is_bool(value):
        return "bool"
    if pd.api.types.is_number(value) and value == value:
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, datetime) and value == value and value.tzinfo is None:
        return "datetime"
    return None
