from lazyframe.backends.duckdb_backend import DuckDBBackend
from lazyframe.backends.pandas_backend import PandasBackend
from lazyframe.backends.polars_backend import PolarsBackend
from lazyframe.core.optimizer import Optimizer
from lazyframe.engine.planner import ExecutionPlanner
from lazyframe.engine.selector import BackendSelector


class Executor:
    def __init__(self):
        self.backends = {
            "pandas": PandasBackend(),
            "polars": PolarsBackend(),
            "duckdb": DuckDBBackend(),
        }
        self.selector = BackendSelector(self.backends)
        self.planner = ExecutionPlanner(Optimizer())

    def plan(self, data, plan, strategy="auto"):
        """Return (optimized plan, backend, reason for that backend) without running anything."""
        optimized = self.planner.build(plan)
        return (optimized, *self.selector.choose(data, optimized, strategy))

    def execute(self, data, plan, strategy="auto"):
        optimized, backend, _ = self.plan(data, plan, strategy)
        return backend.execute(optimized, data), backend.name, optimized
