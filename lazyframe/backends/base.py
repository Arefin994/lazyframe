from abc import ABC, abstractmethod

# Aggregations every engine computes the way pandas does.
AGGREGATIONS = frozenset(
    ["sum", "mean", "min", "max", "count", "median", "std", "var", "nunique"]
)


class Backend(ABC):
    name = "base"
    requires = ()

    @abstractmethod
    def execute(self, plan, data):
        raise NotImplementedError

    def check_aggregations(self, mapping):
        if not isinstance(mapping, dict) or not all(
            isinstance(f, str) and f in AGGREGATIONS for f in mapping.values()
        ):
            raise NotImplementedError(
                f"{self.name} supports agg({{column: name}}) with {sorted(AGGREGATIONS)}. "
                "Use strategy='pandas' for anything else."
            )
