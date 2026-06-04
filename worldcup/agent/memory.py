"""Conversation memory wrapper (kept small and explicit, no LangGraph)."""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass
class ConversationMemory:
    """A trim message buffer for the agent."""
    messages: list[BaseMessage] = field(default_factory=list)
    max_turns: int = 12

    def add_user(self, text: str) -> None:
        self.messages.append(HumanMessage(content=text))
        self._trim()

    def add_assistant(self, text: str) -> None:
        self.messages.append(AIMessage(content=text))
        self._trim()

    def _trim(self) -> None:
        if len(self.messages) > self.max_turns * 2:
            self.messages = self.messages[-self.max_turns * 2:]

    def history(self) -> list[BaseMessage]:
        return list(self.messages)


__all__ = ["ConversationMemory"]
