import os

import pandas as pd

from lazyframe.core.operations import Column, Predicate
from lazyframe.core.plan import LogicalPlan
from lazyframe.engine.executor import Executor


class LazyFrame:
    def __init__(self, source_data, plan=None, executor=None):
        self._source_data = _to_pandas(source_data)
        self._plan = plan
        self._executor = executor or Executor()

    @classmethod
    def from_data(cls, data):
        return cls(source_data=data)

    def __getattr__(self, item):
        if item.startswith("_"):
            raise AttributeError(item)
        try:
            return self[item]
        except KeyError as error:
            raise AttributeError(error.args[0]) from None

    def __getitem__(self, name):
        if name not in self._source_data.columns:
            raise KeyError(f"No column named {name!r}. Columns: {list(self._source_data.columns)}")
        return Column(name)

    def _append_plan(self, operation, params):
        node = LogicalPlan(operation=operation, params=params, child=self._plan)
        return LazyFrame(self._source_data, node, self._executor)

    def filter(self, condition):
        if not isinstance(condition, Predicate):
            raise TypeError(f"filter() needs a condition such as df.age > 18, got {condition!r}")
        return self._append_plan("filter", {"condition": condition})

    def select(self, columns):
        if isinstance(columns, str):
            columns = [columns]
        return self._append_plan("select", {"columns": columns})

    def groupby(self, col):
        return self._append_plan("groupby", {"by": col})

    def agg(self, mapping):
        return self._append_plan("agg", {"mapping": mapping})

    def sort(self, col, descending=False):
        return self._append_plan("sort", {"column": col, "descending": descending})

    def run(self, strategy="auto"):
        result, _, _ = self._executor.execute(self._source_data, self._plan, strategy=strategy)
        return result

    def explain(self, strategy="auto"):
        optimized_plan, backend, reason = self._executor.plan(
            self._source_data, self._plan, strategy=strategy
        )
        ops = []
        for i, node in enumerate(optimized_plan.to_list() if optimized_plan else [], start=1):
            if node.operation == "filter":
                desc = f"Filter({node.params['condition'].describe()})"
            elif node.operation == "groupby":
                desc = f"GroupBy({node.params['by']})"
            elif node.operation == "agg":
                desc = f"Aggregate({node.params['mapping']})"
            elif node.operation == "select":
                desc = f"Select({node.params['columns']})"
            elif node.operation == "sort":
                desc = f"Sort({node.params['column']})"
            else:
                desc = node.operation
            ops.append(f"{i}. {desc}")
        return (
            "Execution Plan:\n"
            + ("\n".join(ops) if ops else "1. Scan(source)")
            + f"\n\nBackend chosen: {backend.name}\nReason: {reason}"
        )

    def optimize(self):
        _, backend, reason = self._executor.plan(self._source_data, self._plan)
        return [f"auto uses {backend.name}: {reason}"]


def _to_pandas(data):
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, (str, os.PathLike)):
        raise TypeError("load() takes data, not a path. Read the file first: lf.load(pd.read_csv(path))")
    if hasattr(data, "to_pandas"):  # polars, pyarrow
        return data.to_pandas()
    return pd.DataFrame(data)
