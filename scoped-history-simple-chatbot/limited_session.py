from __future__ import annotations

from typing import Any, Dict, List

from agents import OpenAIConversationsSession

MAX_HISTORY_ITEMS = 10


class LimitedOpenAIConversationsSession(OpenAIConversationsSession):
    """Session wrapper that scopes retrieved history to the latest N items."""

    def __init__(self, *, max_history_items: int = MAX_HISTORY_ITEMS, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if max_history_items <= 0:
            raise ValueError("max_history_items must be a positive integer")
        self._max_history_items = max_history_items

    @property
    def max_history_items(self) -> int:
        return self._max_history_items

    async def get_items(self, limit: int | None = None) -> List[Dict[str, Any]]:
        """Return at most `max_history_items` conversation items in chronological order."""
        effective_limit = self._max_history_items if limit is None else min(limit, self._max_history_items)
        return await super().get_items(limit=effective_limit)