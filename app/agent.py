"""Команда Planning Poker (ЛР 3) + детермінований вузол контексту з БЗ (ЛР 2)."""

import os
from collections.abc import Callable

from google.adk import Context, Workflow
from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.workflow import JoinNode
from google.genai import types

from .agents import build_agents
from .nodes import fib_check, intake, publish, reject, round_gate

KbSearch = Callable[[str], str]


def build_workflow(model: BaseLlm | str, kb_search: KbSearch | None = None) -> Workflow:
    a = build_agents(model)
    estimates_join = JoinNode(name="estimates_join")
    trio = (a["dev"], a["qa"], a["security"])

    def retrieve_context(ctx: Context, node_input):
        """Детермінований RAG-крок: підтягує нотатки БЗ один раз до раунду 1."""
        request = ctx.state.get("request", "")
        ctx.state["kb_context"] = (
            kb_search(request) if kb_search else "NOT_FOUND: no knowledge base"
        )
        return node_input

    return Workflow(
        name="planning_poker",
        max_concurrency=2,
        edges=[
            ("START", intake),
            (intake, {"ok": retrieve_context, "reject": reject}),
            (retrieve_context, trio),
            (a["dev"], estimates_join),
            (a["qa"], estimates_join),
            (a["security"], estimates_join),
            (estimates_join, fib_check),
            (fib_check, {"ok": a["moderator"], "fix": trio}),
            (a["moderator"], round_gate),
            (round_gate, {"next_round": trio, "publish": publish}),
        ],
    )


def gemini() -> Gemini:
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return Gemini(
        model=model_name,
        retry_options=types.HttpRetryOptions(
            attempts=6,
            initial_delay=2.0,
            max_delay=30.0,
            exp_base=2.0,
            jitter=1.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        ),
    )
