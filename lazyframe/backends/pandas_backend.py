import pandas as pd

from lazyframe.core.operations import OPERATORS, Column

from .base import Backend


class PandasBackend(Backend):
    name = "pandas"

    def execute(self, plan, data):
        frame = data
        keys = None
        for node in plan.to_list() if plan else []:
            op = node.operation
            params = node.params
            if op == "filter":
                def compare(leaf, frame=frame):
                    value = frame[leaf.value.name] if isinstance(leaf.value, Column) else leaf.value
                    return OPERATORS[leaf.operator](frame[leaf.column], value)

                frame = frame[params["condition"].build(compare)]
            elif op == "select":
                frame = frame[params["columns"]]
            elif op == "groupby":
                keys = params["by"]
            elif op == "agg":
                if keys is None:
                    frame = self._aggregate_all(frame, params["mapping"])
                else:
                    frame = frame.groupby(keys, as_index=False).agg(params["mapping"])
                keys = None
            elif op == "sort":
                frame = frame.sort_values(
                    by=params["column"],
                    ascending=not params.get("descending", False),
                    kind="stable",
                )
        # Also copies, so callers can edit the result without touching the source.
        return frame.reset_index(drop=True).copy()

    def _aggregate_all(self, frame, mapping):
        if not isinstance(mapping, dict):
            mapping = {column: mapping for column in frame.columns}
        out = {}
        for column, funcs in mapping.items():
            if isinstance(funcs, (list, tuple)):
                for func in funcs:
                    out[column, getattr(func, "__name__", func)] = [frame[column].agg(func)]
            else:
                out[column] = [frame[column].agg(funcs)]
        return pd.DataFrame(out)
