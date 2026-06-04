"""LangChain tool registry. Import ``ALL_TOOLS`` to bind everything to the agent."""
from __future__ import annotations

from worldcup.tools.data_ingestion_tool import data_ingestion_tool
from worldcup.tools.dataset_discovery_tool import dataset_discovery_tool
from worldcup.tools.elo_tool import elo_tool
from worldcup.tools.evaluation_tool import evaluation_tool
from worldcup.tools.form_tool import form_tool
from worldcup.tools.prediction_tool import prediction_tool
from worldcup.tools.retrieval_tool import retrieval_tool
from worldcup.tools.synthesis_tool import synthesis_tool

ALL_TOOLS = [
    dataset_discovery_tool,
    data_ingestion_tool,
    retrieval_tool,
    form_tool,
    elo_tool,
    prediction_tool,
    synthesis_tool,
    evaluation_tool,
]

__all__ = [
    "ALL_TOOLS",
    "dataset_discovery_tool",
    "data_ingestion_tool",
    "retrieval_tool",
    "form_tool",
    "elo_tool",
    "prediction_tool",
    "synthesis_tool",
    "evaluation_tool",
]
