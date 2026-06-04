"""Tool-calling agent assembly.

Architecture: core LangChain only — we use ``create_tool_calling_agent`` and
``AgentExecutor`` from ``langchain.agents``. No LangGraph.

When no API key is configured the agent module still imports — the caller can
check ``has_any_llm_key()`` and either fall back to direct tool invocation or
display a setup hint in the UI.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from worldcup.agent.llm_factory import has_any_llm_key, make_llm
from worldcup.agent.memory import ConversationMemory
from worldcup.agent.profile import UserProfile, load_profile
from worldcup.agent.prompts import AGENT_SYSTEM
from worldcup.tools import ALL_TOOLS


def _agent_prompt(profile: UserProfile) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", AGENT_SYSTEM),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ]).partial(profile_summary=profile.describe())


@dataclass
class WorldCupAgent:
    executor: AgentExecutor
    memory: ConversationMemory
    profile: UserProfile

    def chat(self, user_input: str) -> dict:
        result = self.executor.invoke({
            "input": user_input,
            "chat_history": self.memory.history(),
        })
        out_text = result.get("output", "")
        self.memory.add_user(user_input)
        self.memory.add_assistant(out_text)
        return result


def build_agent(
    *,
    profile: UserProfile | None = None,
    memory: ConversationMemory | None = None,
    verbose: bool = False,
) -> WorldCupAgent:
    """Build a tool-calling agent. Requires an LLM API key."""
    if not has_any_llm_key():
        raise RuntimeError(
            "No LLM API key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY to use the agent. "
            "Tools are still callable individually without the agent."
        )
    profile = profile or load_profile()
    memory = memory or ConversationMemory()
    llm = make_llm(temperature=0)
    prompt = _agent_prompt(profile)
    agent = create_tool_calling_agent(llm, ALL_TOOLS, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=verbose,
        handle_parsing_errors=True,
        max_iterations=8,
    )
    return WorldCupAgent(executor=executor, memory=memory, profile=profile)


__all__ = ["WorldCupAgent", "build_agent"]
