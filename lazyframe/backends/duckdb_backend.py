from datetime import datetime

import pandas as pd

from lazyframe.core.operations import OPERATORS, Column

from .base import Backend

SQL_NAMES = {"mean": "avg", "std": "stddev_samp", "var": "var_samp"}


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _names(columns):
    return [columns] if isinstance(columns, str) else list(columns)


class DuckDBBackend(Backend):
    name = "duckdb"
    requires = ("duckdb",)

    def execute(self, plan, data):
        import duckdb

        if len({str(c).lower() for c in data.columns}) != data.shape[1]:
            raise ValueError("DuckDB ignores case in column names, and these are not unique without it")

        def compare(leaf):
            left, value = duckdb.ColumnExpression(leaf.column), leaf.value
            if isinstance(value, Column):
                right = duckdb.ColumnExpression(value.name)
            else:
                if isinstance(value, datetime) and hasattr(value, "to_pydatetime"):
                    value = value.to_pydatetime()
                elif hasattr(value, "item"):
                    value = value.item()
                right = duckdb.ConstantExpression(value)
            result = OPERATORS[leaf.operator](left, right)
            # pandas semantics: comparing with a missing value is False, except != which is True.
            if leaf.operator == "!=":
                return result | left.isnull() | right.isnull()
            return result & left.isnotnull() & right.isnotnull()

        with duckdb.connect() as con:
            # DuckDB guesses object column types from a sample, which can miss rare values. Checking
            # every row is slow, so skip it (0 means "treat as text") when they are all text anyway.
            objects = [data[c] for c in data.columns if data[c].dtype == object]
            all_text = all(pd.api.types.infer_dtype(column) == "string" for column in objects)
            con.execute(f"SET GLOBAL pandas_analyze_sample={0 if all_text else len(data)}")
            frame = con.from_df(data)
            keys = None
            for node in plan.to_list() if plan else []:
                op = node.operation
                params = node.params
                if op == "filter":
                    frame = frame.filter(params["condition"].build(compare))
                elif op == "select":
                    frame = frame.project(", ".join(map(_quote, _names(params["columns"]))))
                elif op == "groupby":
                    keys = [_quote(k) for k in _names(params["by"])]
                elif op == "agg":
                    self.check_aggregations(params["mapping"])
                    types = dict(zip(frame.columns, map(str, frame.types)))
                    aggs = [self._aggregate(c, f, types) for c, f in params["mapping"].items()]
                    if keys is None:
                        frame = frame.aggregate(", ".join(aggs))
                    else:
                        # pandas drops missing group keys and returns groups in key order.
                        frame = frame.filter(" AND ".join(f"{k} IS NOT NULL" for k in keys))
                        frame = frame.aggregate(", ".join(keys + aggs), ", ".join(keys))
                        frame = frame.order(", ".join(keys))
                    keys = None
                elif op == "sort":
                    direction = "DESC" if params.get("descending", False) else "ASC"
                    order = [f"{_quote(c)} {direction} NULLS LAST" for c in _names(params["column"])]
                    # The row number keeps ties in their original order.
                    frame = frame.order(", ".join(order + ["row_number() OVER ()"]))
            return frame.df()

    def _aggregate(self, column, func, types):
        name = _quote(column)
        if func == "nunique":
            sql = f"count(DISTINCT {name})"
        else:
            sql = f"{SQL_NAMES.get(func, func)}({name})"
        if func == "sum":
            sql = f"coalesce({sql}, 0)"
            if "INT" in types.get(column, "") or types.get(column) == "BOOLEAN":
                sql += "::BIGINT"  # otherwise HUGEINT, which pandas receives as float
        return f"{sql} AS {name}"
