from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class LogicalPlan:
    operation: str
    params: Dict[str, Any]
    child: Optional["LogicalPlan"] = None

    def to_list(self) -> List["LogicalPlan"]:
        items: List[LogicalPlan] = []
        node: Optional[LogicalPlan] = self
        while node is not None:
            items.append(node)
            node = node.child
        items.reverse()
        return items
