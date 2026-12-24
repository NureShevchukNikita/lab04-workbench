"""Сервісний шар робочого місця Planning Poker (без залежності від UI)."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from app.nodes import _as_dict, fib_spread_steps, median_fib, valid_points, collect_estimates

from .exporters import (
    build_spread_rows,
    resolve_final_points,
    save_to_vault,
    to_estimates_csv,
    to_vault_note,
)
from .runner import OnEvent, RunResult, run_agent
from .storage import HistoryStore

SOURCE_RE = re.compile(r'source="\[\[([^\]]+)\]\]"\s+path="([^"]+)"')
CITATION_RE = re.compile(r"\[\[([^\]]+)\]\]")


@dataclass
class Answer:
    run_id: str
    text: str
    sources: list[dict]
    invalid_citations: list[str]
    result: RunResult

    @property
    def linked_text(self) -> str:
        """Замінює [[Нотатка#Розділ]] на клікабельне obsidian:// посилання."""
        urls = {s["label"]: s["url"] for s in self.sources}
        return CITATION_RE.sub(
            lambda m: f"[{m.group(1)}]({urls[m.group(1)]})" if m.group(1) in urls else m.group(0),
            self.text,
        )


@dataclass
class TeamRun:
    run_id: str
    task: str
    estimates: list[dict]
    verdict: dict
    final_points: int | None
    median_points: int | None
    spread_steps: int | None
    rounds: int
    round_history: list[dict]
    stop_reason: str
    report: str
    estimates_csv: str
    kb_sources: list[dict] = field(default_factory=list)
    result: RunResult | None = None


class WorkbenchService:
    def __init__(
        self,
        team_agent,
        kb_agent,
        history: HistoryStore,
        vault: Path | None = None,
        vault_name: str = "",
    ):
        self.team_agent = team_agent
        self.kb_agent = kb_agent
        self.history = history
        self.vault = vault
        self.vault_name = vault_name

    def obsidian_url(self, path: str) -> str:
        return f"obsidian://open?vault={quote(self.vault_name)}&file={quote(path)}"

    def _extract_sources(self, texts: list[str]) -> tuple[dict[str, str], list[dict]]:
        found: dict[str, str] = {}
        for output in texts:
            for label, path in SOURCE_RE.findall(output):
                found[label] = path
        sources = [
            {"label": label, "path": path, "url": self.obsidian_url(path)}
            for label, path in found.items()
        ]
        return found, sources

    def ask(self, question: str, on_event: OnEvent | None = None) -> Answer:
        result = run_agent(self.kb_agent, question, on_event)
        found, sources = self._extract_sources(result.tool_outputs)
        cited = CITATION_RE.findall(result.final_text)
        known_notes = {label.split("#")[0] for label in found}
        invalid = sorted(
            {c for c in cited if c not in found and c.split("#")[0] not in known_notes}
        )
        run_id = self.history.add(
            "ask",
            question,
            result.final_text,
            sum(result.llm_calls.values()),
            result.tokens,
            result.seconds,
            details={"sources": list(found), "invalid": invalid},
        )
        return Answer(run_id, result.final_text, sources, invalid, result)

    def run_team(self, request: str, on_event: OnEvent | None = None) -> TeamRun:
        result = run_agent(self.team_agent, request, on_event)
        state = result.state
        estimates_map = collect_estimates(state)
        pts = valid_points(estimates_map)
        verdict = _as_dict(state.get("verdict"))
        spread_rows = build_spread_rows(state)
        final_pts = resolve_final_points(state)
        med_pts = median_fib(pts)
        spread_steps = fib_spread_steps(pts)
        stop_reason = state.get("stop_reason", "") or ("rejected" if not spread_rows else "")
        rounds = int(state.get("rounds", 0) or 0)
        round_history = list(state.get("round_history") or [])
        report = state.get("report") or result.final_text
        _, kb_sources = self._extract_sources([state.get("kb_context") or ""])

        run_id = self.history.add(
            "team",
            request,
            report,
            sum(result.llm_calls.values()),
            result.tokens,
            result.seconds,
            stop_reason,
            details={
                "rounds": rounds,
                "final_points": final_pts,
                "spread_steps": spread_steps,
                "llm_calls": result.llm_calls,
                "kb_sources": [s["label"] for s in kb_sources],
            },
        )
        estimates_csv = to_estimates_csv(state, run_id)
        return TeamRun(
            run_id=run_id,
            task=state.get("request") or request,
            estimates=spread_rows,
            verdict=verdict,
            final_points=final_pts,
            median_points=med_pts,
            spread_steps=spread_steps,
            rounds=rounds,
            round_history=round_history,
            stop_reason=stop_reason,
            report=report,
            estimates_csv=estimates_csv,
            kb_sources=kb_sources,
            result=result,
        )

    def save_estimate(self, run: TeamRun, reviewer: str) -> Path:
        """Людина підтвердила оцінку: записуємо нотатку в Inbox сховища."""
        if not self.vault:
            raise RuntimeError("vault is not configured")
        if not reviewer.strip():
            raise ValueError("reviewer name is required")
        if not run.estimates:
            raise ValueError("cannot save rejected or empty run")
        note = to_vault_note(
            run.report,
            run.run_id,
            reviewer.strip(),
            run.final_points,
            run.stop_reason,
            run.rounds,
        )
        title = f"Оцінка {run.final_points} SP - {run.task[:50]}"
        path = save_to_vault(self.vault, note, title)
        self.history.mark_saved(run.run_id, str(path))
        return path

    def rate(self, run_id: str, positive: bool) -> None:
        self.history.rate(run_id, int(positive))


def build_service() -> WorkbenchService:
    """Робоча конфігурація з .env: Gemini, Chroma, сховище Obsidian, SQLite."""
    import os
    from dotenv import load_dotenv

    load_dotenv()

    from app.agent import build_workflow, gemini
    from app.kb_assistant import build_kb_assistant
    from kb.tools import build_tools

    tools = build_tools()
    team = build_workflow(gemini(), kb_search=tools.search_knowledge)
    assistant = build_kb_assistant(gemini(), tools)
    history = HistoryStore(os.getenv("WORKBENCH_DB", "workbench.db"))
    return WorkbenchService(
        team,
        assistant,
        history,
        tools.vault,
        os.getenv("OBSIDIAN_VAULT_NAME", tools.vault.name),
    )
