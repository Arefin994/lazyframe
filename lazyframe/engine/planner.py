class ExecutionPlanner:
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def build(self, plan):
        optimized = self.optimizer.optimize(plan)
        self._validate(optimized.to_list() if optimized else [])
        return optimized

    def _validate(self, nodes):
        for node, following in zip(nodes, nodes[1:] + [None]):
            if node.operation != "groupby":
                continue
            if following is None or following.operation != "agg":
                raise ValueError("groupby() must be followed by agg()")
            keys, mapping = node.params["by"], following.params["mapping"]
            overlap = set([keys] if isinstance(keys, str) else keys) & set(mapping)
            if isinstance(mapping, dict) and overlap:
                raise ValueError(f"Cannot aggregate a group key: {sorted(overlap)}")
