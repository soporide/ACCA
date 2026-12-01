from dataclasses import dataclass
from typing import AbstractSet, Optional

Link = tuple[int, int]


@dataclass(frozen=True)
class LinkLoss:
    initial_links: int
    lost_links: int

    @property
    def fraction(self) -> Optional[float]:
        if self.initial_links == 0:
            return None
        return self.lost_links / self.initial_links


def endpoint_link_loss(before: AbstractSet[Link], after: AbstractSet[Link]) -> LinkLoss:
    """Count lost links in two sets of (smaller slot, larger slot) pairs."""
    return LinkLoss(initial_links=len(before), lost_links=len(before - after))
