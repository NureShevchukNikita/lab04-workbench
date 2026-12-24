"""Офлайн-тести Planning Poker Workbench (без Gemini API і Chroma на диску)."""

import csv
import io
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.nodes import fib_spread_steps, fibonacci_issues, median_fib
from kb.store import Hit
from workbench.exporters import save_to_vault, to_estimates_csv
from workbench.storage import HistoryStore

from tests.fakes import make_fake_service

APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_intake_rejects_short_task(tmp_path):
    svc, _ = make_fake_service(tmp_path)
    run = svc.run_team("Коротко")
    assert run.stop_reason == "rejected"
    assert run.estimates == []
    assert "відхилено" in run.report.lower()


def test_team_consensus_and_csv_export(tmp_path):
    svc, _ = make_fake_service(tmp_path, scenario="consensus")
    run = svc.run_team("Додати гібридний пошук і реранкінг у RAG-сервіс бази знань.")
    assert run.stop_reason == "consensus"
    assert run.final_points == 5
    assert run.spread_steps == 1
    assert run.rounds == 1
    assert len(run.estimates) == 3
    assert any(s["label"] == "Архітектура RAG#Потік" for s in run.kb_sources)

    rows = list(csv.DictReader(io.StringIO(run.estimates_csv)))
    assert len(rows) == 3
    assert {r["role"] for r in rows} == {"Backend/AI Dev", "QA/Eval", "Security"}
    assert all(r["final_points_sp"] == "5" for r in rows)
    assert all(r["consensus_status"] == "CONSENSUS" for r in rows)


def test_fib_check_triggers_fix_round(tmp_path):
    svc, _ = make_fake_service(tmp_path, scenario="fix_round")
    run = svc.run_team("Побудувати конвеєр оцінювання якості RAG на контрольному наборі.")
    assert run.rounds == 2
    assert run.stop_reason == "consensus"
    assert run.round_history[0]["dev"] == 4
    assert run.round_history[0]["issues"]
    assert run.round_history[1]["dev"] == 5


def test_moderator_two_rounds_to_consensus(tmp_path):
    svc, _ = make_fake_service(tmp_path, scenario="two_rounds")
    run = svc.run_team("Впровадити захист від непрямої ін'єкції промпту в агентському потоці.")
    assert run.rounds == 2
    assert run.stop_reason == "consensus"
    assert run.round_history[0]["spread_steps"] == 3
    assert run.round_history[1]["spread_steps"] == 1


def test_save_estimate_requires_reviewer_and_avoids_overwrite(tmp_path):
    svc, vault = make_fake_service(tmp_path)
    run = svc.run_team("Додати моніторинг затримок і токенів для кожного вузла графа.")

    with pytest.raises(ValueError):
        svc.save_estimate(run, "   ")

    p1 = svc.save_estimate(run, "Team Lead")
    p2 = svc.save_estimate(run, "Team Lead")
    assert p1.parent == (vault / "Inbox").resolve()
    assert p1.exists() and p2.exists()
    assert p1 != p2
    assert "(2)" in p2.name
    assert "approved_by: \"Team Lead\"" in p1.read_text(encoding="utf-8")


def test_save_to_vault_blocks_path_traversal(tmp_path):
    vault = tmp_path / "vault"
    vault.mkdir()
    with pytest.raises(ValueError):
        save_to_vault(vault, "text", "evil", folder="../outside")
    with pytest.raises(ValueError):
        save_to_vault(vault, "text", "root", folder=".")


def test_kb_assistant_links_and_invalid_citation_detection(tmp_path):
    svc, _ = make_fake_service(tmp_path, scenario="consensus")
    ans = svc.ask("Як працює архітектура RAG?")
    assert ans.invalid_citations == []
    assert ans.sources
    assert "obsidian://open?vault=test-vault" in ans.linked_text

    svc_bad, _ = make_fake_service(tmp_path / "bad", scenario="kb_hallucinated_ref")
    ans_bad = svc_bad.ask("Як працює RAG?")
    assert "Неіснуюча нотатка#Розділ" in ans_bad.invalid_citations


def test_kb_assistant_handles_not_found(tmp_path):
    far_hit = Hit(
        path="RAG/Архітектура RAG.md",
        title="Архітектура RAG",
        heading="Потік",
        text="Далекий фрагмент.",
        distance=0.95,
    )
    svc, _ = make_fake_service(tmp_path, hits=[far_hit])
    ans = svc.ask("Рецепт борщу?")
    assert ans.sources == []
    assert "немає" in ans.text.lower()


def test_history_store_metrics_and_rating(tmp_path):
    store = HistoryStore(tmp_path / "h.db")
    rid = store.add("team", "Задача", "Звіт", llm_calls=4, tokens=500, seconds=1.5, stop_reason="consensus")
    store.rate(rid, 1)
    store.mark_saved(rid, "/tmp/note.md")
    s = store.summary()
    assert s["runs"] == 1
    assert s["tokens"] == 500
    assert s["positive_share"] == 1.0
    assert s["saved"] == 1


def test_node_math_and_csv_empty_on_rejected():
    assert fib_spread_steps([3, 5, 5]) == 1
    assert fib_spread_steps([3, 13]) == 3
    assert median_fib([3, 5, 13]) == 5
    assert fibonacci_issues({"dev_estimate": {"points": 4, "rationale": "", "risks": []}})
    assert to_estimates_csv({}, "r1") == ""


def test_apptest_planning_poker_and_save(tmp_path):
    svc, vault = make_fake_service(tmp_path, scenario="two_rounds")
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["service"] = svc
    at.run()
    assert not at.exception

    at.text_area(key="task_input").set_value(
        "Впровадити захист від непрямої ін'єкції промпту в агентському потоці."
    )
    at.button(key="run_team_btn").click().run()
    assert not at.exception
    assert at.session_state["last_team_run"].final_points == 5

    at.text_input(key="reviewer_input").set_value("QA Lead")
    at.button(key="save_estimate_btn").click().run()
    assert not at.exception
    assert list((vault / "Inbox").glob("*.md"))
    assert svc.history.summary()["saved"] == 1


def test_apptest_kb_chat_and_rating(tmp_path):
    svc, _ = make_fake_service(tmp_path, scenario="consensus")
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.session_state["service"] = svc
    at.run()

    at.chat_input[0].set_value("Як працює архітектура RAG?").run()
    assert not at.exception
    msgs = at.session_state["kb_messages"]
    assert len(msgs) == 2
    assert "obsidian://" in msgs[1]["text"]
    assert svc.history.summary()["runs"] == 1
