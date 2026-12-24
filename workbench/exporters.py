"""Експорт артефактів етапу планування (варіант 17: Planning Poker)."""

import csv
import io
import re
from datetime import date
from pathlib import Path

from app.nodes import (
    ESTIMATE_KEYS,
    FIB_INDEX,
    _as_dict,
    collect_estimates,
    fib_spread_steps,
    median_fib,
    valid_points,
)

CSV_FIELDS = [
    "run_id",
    "task",
    "role",
    "points_sp",
    "confidence",
    "final_points_sp",
    "spread_steps",
    "consensus_status",
    "rounds",
    "risks",
    "kb_refs",
    "rationale",
]


def resolve_final_points(state: dict) -> int | None:
    verdict = _as_dict(state.get("verdict"))
    final_pts = verdict.get("final_points")
    if final_pts in FIB_INDEX:
        return final_pts
    return median_fib(valid_points(collect_estimates(state)))


def build_spread_rows(state: dict) -> list[dict]:
    """Табличні рядки оцінок експертів для відображення розкиду та CSV-експорту."""
    estimates = collect_estimates(state)
    rows = []
    for key in ESTIMATE_KEYS:
        est = estimates.get(key) or {}
        if not est:
            continue
        rows.append({
            "key": key,
            "role": est.get("role", key),
            "points": est.get("points"),
            "confidence": est.get("confidence"),
            "rationale": est.get("rationale", ""),
            "risks": list(est.get("risks") or []),
            "kb_refs": list(est.get("kb_refs") or []),
        })
    return rows


def to_estimates_csv(state: dict, run_id: str) -> str:
    """Формує CSV-артефакт оцінок історій для імпорту в планування спринту."""
    spread_rows = build_spread_rows(state)
    if not spread_rows:
        return ""
    estimates = collect_estimates(state)
    pts = valid_points(estimates)
    steps = fib_spread_steps(pts)
    final_pts = resolve_final_points(state)
    verdict = _as_dict(state.get("verdict"))
    stop_reason = state.get("stop_reason", "")
    consensus_status = verdict.get("decision") or (
        "CONSENSUS" if stop_reason == "consensus" else stop_reason
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in spread_rows:
        writer.writerow({
            "run_id": run_id,
            "task": state.get("request", ""),
            "role": row["role"],
            "points_sp": row["points"] if row["points"] is not None else "",
            "confidence": row["confidence"] if row["confidence"] is not None else "",
            "final_points_sp": final_pts if final_pts is not None else "",
            "spread_steps": steps if steps is not None else "",
            "consensus_status": consensus_status,
            "rounds": state.get("rounds", 0),
            "risks": "; ".join(row["risks"]),
            "kb_refs": "; ".join(row["kb_refs"]),
            "rationale": row["rationale"],
        })
    return buf.getvalue()


def slugify(title: str) -> str:
    """Безпечне ім'я файла: кирилиця, латиниця, цифри, пробіли, дефіси."""
    cleaned = re.sub(r"[^\w\s-]", "", title, flags=re.UNICODE).strip()
    return re.sub(r"\s+", " ", cleaned)[:80] or "planning-poker-estimate"


def to_vault_note(
    report: str,
    run_id: str,
    reviewer: str,
    final_points: int | None,
    stop_reason: str,
    rounds: int,
) -> str:
    sp_value = final_points if final_points is not None else "null"
    return (
        "---\n"
        "tags: [planning-poker, estimate, approved]\n"
        f'source: "workbench run {run_id}"\n'
        f'approved_by: "{reviewer}"\n'
        f"final_points_sp: {sp_value}\n"
        f'stop_reason: "{stop_reason}"\n'
        f"rounds: {rounds}\n"
        f"updated: {date.today().isoformat()}\n"
        "---\n"
        f"{report}\n"
    )


def save_to_vault(vault: Path, note_text: str, title: str, folder: str = "Inbox") -> Path:
    """Пише нотатку лише в підпапку сховища (Inbox) і ніколи не перезаписує наявні файли."""
    vault_root = vault.resolve()
    target_dir = (vault_root / folder).resolve()
    if not target_dir.is_relative_to(vault_root) or target_dir == vault_root:
        raise ValueError("folder must be a subfolder inside the vault")
    target_dir.mkdir(parents=True, exist_ok=True)
    base = slugify(title)
    path, n = target_dir / f"{base}.md", 2
    while path.exists():
        path, n = target_dir / f"{base} ({n}).md", n + 1
    path.write_text(note_text, encoding="utf-8")
    return path
