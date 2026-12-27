from typing import List, Optional

from .plan import LogicalPlan


class Optimizer:
    def optimize(self, plan: Optional[LogicalPlan]) -> Optional[LogicalPlan]:
        if plan is None:
            return None
        optimized: List[LogicalPlan] = []
        stage: List[LogicalPlan] = []
        # A filter written after an agg refers to aggregated values, so it must not move above it.
        for node in plan.to_list():
            stage.append(node)
            if node.operation == "agg":
                optimized += self._filters_first(stage)
                stage = []
        return self._chain(optimized + self._filters_first(stage))

    def _filters_first(self, nodes: List[LogicalPlan]) -> List[LogicalPlan]:
        return sorted(nodes, key=lambda n: n.operation != "filter")

    def _chain(self, nodes: List[LogicalPlan]) -> Optional[LogicalPlan]:
        parent = None
        for node in nodes:
            parent = LogicalPlan(operation=node.operation, params=node.params, child=parent)
        return parent
