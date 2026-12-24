"""Детерміновані вузли графа Planning Poker без LLM."""

import json
import re
from statistics import median

from google.adk import Context, Event

from .schemas import FIBONACCI_SCALE

MAX_ROUNDS = 3
MAX_REQUEST_CHARS = 2000
ESTIMATE_KEYS = ("dev_estimate", "qa_estimate", "security_estimate")
FIB_INDEX = {v: i for i, v in enumerate(FIBONACCI_SCALE)}
FRAGMENT_META_RE = re.compile(
    r'source="\[\[([^\]]+)\]\]"\s+path="([^"]+)"(?:\s+distance="([^"]+)")?'
)


def as_text(node_input) -> str:
    if hasattr(node_input, "parts"):
        return "".join(p.text or "" for p in node_input.parts or [])
    return str(node_input or "")


def _as_dict(val) -> dict:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def intake(ctx: Context, node_input) -> Event:
    text = as_text(node_input).strip()
    ctx.state["rounds"] = 0
    ctx.state["feedback"] = ""
    ctx.state["kb_context"] = ""
    ctx.state["fib_issues"] = []
    ctx.state["round_summary"] = ""
    ctx.state["round_history"] = []
    ctx.state["stop_reason"] = ""
    if len(text) < 15:
        return Event(route="reject", output="Опишіть задачу для оцінювання щонайменше одним реченням.")
    if len(text) > MAX_REQUEST_CHARS:
        return Event(route="reject", output=f"Опис задачі довший за {MAX_REQUEST_CHARS} символів.")
    ctx.state["request"] = text
    return Event(route="ok", output=text)


def collect_estimates(state: dict) -> dict[str, dict]:
    return {k: _as_dict(state.get(k)) for k in ESTIMATE_KEYS}


def fibonacci_issues(estimates: dict[str, dict]) -> list[str]:
    issues: list[str] = []
    for key, est in estimates.items():
        pts = est.get("points")
        if not isinstance(pts, int) or isinstance(pts, bool) or pts not in FIB_INDEX:
            issues.append(f"{key}: оцінка {pts!r} не входить до ряду Фібоначчі {FIBONACCI_SCALE}.")
        if not str(est.get("rationale", "")).strip():
            issues.append(f"{key}: порожнє обґрунтування.")
        if not (1 <= len(est.get("risks") or []) <= 4):
            issues.append(f"{key}: потрібно 1-4 ризики.")
    return issues


def fib_spread_steps(points: list[int]) -> int | None:
    if not points or any(p not in FIB_INDEX for p in points):
        return None
    indices = [FIB_INDEX[p] for p in points]
    return max(indices) - min(indices)


def median_fib(points: list[int]) -> int | None:
    valid = sorted(p for p in points if p in FIB_INDEX)
    if not valid:
        return None
    med = median(valid)
    return min(FIBONACCI_SCALE, key=lambda x: abs(x - med))


def valid_points(estimates: dict[str, dict]) -> list[int]:
    return [
        e.get("points")
        for e in estimates.values()
        if isinstance(e.get("points"), int) and not isinstance(e.get("points"), bool)
    ]


def _format_round_summary(round_num: int, estimates: dict[str, dict], issues: list[str]) -> str:
    pts = valid_points(estimates)
    steps = fib_spread_steps(pts)
    lines = [f"Раунд {round_num}/{MAX_ROUNDS}:"]
    for key, est in estimates.items():
        role = est.get("role", key)
        lines.append(
            f"- {role} ({key}): {est.get('points')} SP, "
            f"впевненість {est.get('confidence')}/5. "
            f"Обґрунтування: {est.get('rationale', '')} | "
            f"Ризики: {', '.join(est.get('risks') or [])}"
        )
    if pts:
        lines.append(f"Мінімум: {min(pts)}, максимум: {max(pts)}, кроків Фібоначчі між ними: {steps}.")
    if issues:
        lines.append("Порушення формату: " + " ".join(issues))
    return "\n".join(lines)


def fib_check(ctx: Context, node_input) -> Event:
    round_num = ctx.state.get("rounds", 0) + 1
    ctx.state["rounds"] = round_num
    estimates = collect_estimates(ctx.state.to_dict())
    issues = fibonacci_issues(estimates)

    pts = valid_points(estimates)
    history = list(ctx.state.get("round_history") or [])
    history.append({
        "round": round_num,
        "dev": estimates["dev_estimate"].get("points"),
        "qa": estimates["qa_estimate"].get("points"),
        "security": estimates["security_estimate"].get("points"),
        "spread_steps": fib_spread_steps(pts),
        "median": median_fib(pts),
        "issues": list(issues),
    })
    ctx.state["round_history"] = history

    if issues and round_num < MAX_ROUNDS:
        ctx.state["feedback"] = (
            "Виправ помилки попереднього раунду (використовуй лише 1, 2, 3, 5, 8, 13, 21): "
            + " ".join(issues)
        )
        return Event(route="fix", output=issues)

    ctx.state["fib_issues"] = issues
    summary = _format_round_summary(round_num, estimates, issues)
    ctx.state["round_summary"] = summary
    return Event(route="ok", output=summary)


def round_gate(ctx: Context, node_input) -> Event:
    state = ctx.state.to_dict()
    verdict = _as_dict(node_input) or _as_dict(state.get("verdict"))
    estimates = collect_estimates(state)
    pts = valid_points(estimates)
    steps = fib_spread_steps(pts)
    rounds = state.get("rounds", 0)
    final_pts = verdict.get("final_points")

    valid_consensus = (
        verdict.get("decision") == "CONSENSUS"
        and final_pts in FIB_INDEX
        and steps is not None
        and steps <= 1
    )

    if valid_consensus:
        ctx.state["stop_reason"] = "consensus"
        return Event(route="publish", output=verdict)

    if rounds >= MAX_ROUNDS:
        ctx.state["stop_reason"] = "max_rounds"
        return Event(route="publish", output=verdict)

    comments = "; ".join(verdict.get("comments") or [])
    if verdict.get("decision") == "CONSENSUS" and not valid_consensus:
        comments = (
            f"Розкид оцінок перевищує 1 крок Фібоначчі (steps={steps}) або "
            f"некоректна фінальна оцінка {final_pts!r}. " + comments
        )
    ctx.state["feedback"] = (
        f"Попередні оцінки ({state.get('round_summary', '')})\n"
        f"Коментарі модератора: {comments}"
    )
    return Event(route="next_round", output=verdict)


def _format_kb_context(kb_raw: str) -> str:
    if not kb_raw:
        return "Релевантних нотаток не знайдено."
    matches = FRAGMENT_META_RE.findall(kb_raw)
    if matches:
        lines = []
        for label, path, dist in matches:
            dist_part = f" (distance: {dist})" if dist else ""
            lines.append(f"- [[{label}]] — `{path}`{dist_part}")
        return "\n".join(lines)
    return kb_raw


def render_report(state: dict) -> str:
    estimates = collect_estimates(state)
    verdict = _as_dict(state.get("verdict"))
    pts = valid_points(estimates)
    steps = fib_spread_steps(pts)
    final_pts = verdict.get("final_points")
    if final_pts not in FIB_INDEX:
        final_pts = median_fib(pts)

    lines = [
        "# Оцінка задачі (Planning Poker)",
        "",
        f"**Задача:** {state.get('request', '')}",
        "",
        "## Контекст із бази знань (ЛР 2)",
        _format_kb_context(state.get("kb_context") or ""),
        "",
        "## Оцінки експертів",
        "| Роль | Story Points | Впевненість | Обґрунтування | Посилання з БЗ |",
        "| --- | :---: | :---: | --- | --- |",
    ]
    for key, est in estimates.items():
        refs = ", ".join(est.get("kb_refs") or []) or "—"
        lines.append(
            f"| {est.get('role', key)} | {est.get('points', '?')} | "
            f"{est.get('confidence', '?')}/5 | {est.get('rationale', '')} | {refs} |"
        )

    if pts:
        lines += [
            "",
            f"**Розкид оцінок:** min={min(pts)} SP, max={max(pts)} SP, "
            f"медіана={median_fib(pts)} SP, кроків Фібоначчі={steps}",
        ]

    lines += ["", "## Ключові ризики"]
    for key, est in estimates.items():
        for r in est.get("risks") or []:
            lines.append(f"- **[{est.get('role', key)}]** {r}")

    lines += [
        "",
        "## Підсумкове рішення модератора",
        f"- **Статус:** {verdict.get('decision', '?')} (причина зупинки: `{state.get('stop_reason', '?')}`)",
        f"- **Фінальна оцінка:** **{final_pts} SP** після {state.get('rounds', 0)} раунд(ів)",
        f"- **Резюме:** {verdict.get('summary', '')}",
    ]
    if verdict.get("comments"):
        lines += ["", "Зауваження:"] + [f"- {c}" for c in verdict["comments"]]
    if state.get("fib_issues"):
        lines += ["", "Невиправлені порушення формату:"] + [f"- {i}" for i in state["fib_issues"]]
    return "\n".join(lines)


def publish(ctx: Context, node_input) -> Event:
    report = render_report(ctx.state.to_dict())
    ctx.state["report"] = report
    return Event(message=report, output=report)


def reject(ctx: Context, node_input) -> Event:
    return Event(message=f"Запит відхилено: {node_input}", output=None)
