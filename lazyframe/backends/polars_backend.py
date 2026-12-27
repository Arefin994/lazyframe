from lazyframe.core.operations import OPERATORS, Column

from .base import Backend


class PolarsBackend(Backend):
    name = "polars"
    requires = ("polars", "pyarrow")

    def execute(self, plan, data):
        import polars as pl

        def compare(leaf):
            value = leaf.value
            other = pl.col(value.name) if isinstance(value, Column) else pl.lit(value)
            # pandas semantics: comparing with a missing value is False, except != which is True.
            return OPERATORS[leaf.operator](pl.col(leaf.column), other).fill_null(leaf.operator == "!=")

        def aggregate(column, func):
            col = pl.col(column)
            if func == "nunique":
                col = col.drop_nulls().n_unique()
            else:
                col = getattr(col, func)()
            return col.cast(pl.Int64) if func in ("count", "nunique") else col

        frame = pl.from_pandas(data).lazy()
        keys = None
        for node in plan.to_list() if plan else []:
            op = node.operation
            params = node.params
            if op == "filter":
                frame = frame.filter(params["condition"].build(compare))
            elif op == "select":
                frame = frame.select(params["columns"])
            elif op == "groupby":
                keys = [params["by"]] if isinstance(params["by"], str) else list(params["by"])
            elif op == "agg":
                self.check_aggregations(params["mapping"])
                aggs = [aggregate(c, f) for c, f in params["mapping"].items()]
                if keys is None:
                    frame = frame.select(aggs)
                else:
                    # pandas drops missing group keys and returns groups in key order.
                    frame = frame.drop_nulls(keys).group_by(keys).agg(aggs).sort(keys)
                keys = None
            elif op == "sort":
                frame = frame.sort(
                    params["column"],
                    descending=params.get("descending", False),
                    nulls_last=True,
                    maintain_order=True,
                )
        return frame.collect().to_pandas()
