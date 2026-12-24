"""Streamlit UI для робочого місця Planning Poker (ЛР 4, варіант 17)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from workbench.service import TeamRun, WorkbenchService

PRESET_TASKS = [
    "Додати гібридний пошук (BM25 + векторний) і реранкінг у RAG-пайплайн бази знань.",
    "Реалізувати захист від непрямої ін'єкції промпту при читанні зовнішніх документів агентом.",
    "Побудувати автоматичний eval-набір для перевірки hit@k, MRR та галюцинацій у відповідях.",
]

STOP_LABELS = {
    "consensus": "Консенсус",
    "max_rounds": "Ліміт раундів",
    "rejected": "Відхилено",
}


@st.cache_resource
def _cached_service() -> WorkbenchService:
    from workbench.service import build_service

    return build_service()


def _render_rating(service: WorkbenchService, run_id: str, prefix: str) -> None:
    ratings = st.session_state.setdefault("ratings", {})
    c1, c2, c3 = st.columns([1, 1, 5])
    if c1.button("👍 Корисно", key=f"{prefix}_up_{run_id}"):
        service.rate(run_id, True)
        ratings[run_id] = 1
    if c2.button("👎 Є помилки", key=f"{prefix}_down_{run_id}"):
        service.rate(run_id, False)
        ratings[run_id] = 0
    if run_id in ratings:
        label = "Позитивно" if ratings[run_id] == 1 else "Потребує правок"
        c3.caption(f"Ваша оцінка збережена: {label}")


def _render_team_result(service: WorkbenchService, run: TeamRun) -> None:
    if not run.estimates:
        st.warning(run.report or "Запит відхилено на етапі перевірки вводу.")
        return

    st.subheader("Підсумок оцінювання")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Фінальна оцінка", f"{run.final_points} SP" if run.final_points is not None else "—")
    m2.metric("Медіана", f"{run.median_points} SP" if run.median_points is not None else "—")
    m3.metric("Розкид (кроків Фібоначчі)", run.spread_steps if run.spread_steps is not None else "—")
    m4.metric("Раундів / Статус", f"{run.rounds} • {STOP_LABELS.get(run.stop_reason, run.stop_reason)}")

    est_df = pd.DataFrame(
        [
            {
                "Роль": row["role"],
                "Story Points": row["points"],
                "Впевненість (1-5)": row["confidence"],
                "Обґрунтування": row["rationale"],
                "Посилання БЗ": ", ".join(row["kb_refs"]) or "—",
            }
            for row in run.estimates
        ]
    )

    col_tbl, col_chart = st.columns([3, 2])
    with col_tbl:
        st.markdown("**Оцінки експертів**")
        st.dataframe(est_df, hide_index=True)
    with col_chart:
        st.markdown("**Розкид оцінок (Story Points)**")
        chart_df = est_df[["Роль", "Story Points"]].dropna().set_index("Роль")
        if not chart_df.empty:
            st.bar_chart(chart_df)

    if len(run.round_history) > 1:
        st.markdown("**Динаміка оцінок по раундах**")
        hist_df = pd.DataFrame(
            [
                {
                    "Раунд": h["round"],
                    "Dev": h["dev"],
                    "QA": h["qa"],
                    "Security": h["security"],
                    "Розкид (кроків)": h["spread_steps"],
                }
                for h in run.round_history
            ]
        )
        st.dataframe(hist_df, hide_index=True)
        line_df = hist_df.set_index("Раунд")[["Dev", "QA", "Security"]]
        st.line_chart(line_df)

    if run.kb_sources:
        with st.expander(f"Використані нотатки БЗ ({len(run.kb_sources)})"):
            for src in run.kb_sources:
                st.markdown(f"- [{src['label']}]({src['url']}) — `{src['path']}`")

    with st.expander("Ключові ризики та вердикт модератора"):
        for row in run.estimates:
            for risk in row["risks"]:
                st.markdown(f"- **[{row['role']}]** {risk}")
        st.divider()
        st.markdown(f"**Рішення:** `{run.verdict.get('decision', '?')}`")
        st.markdown(run.verdict.get("summary", ""))
        for comment in run.verdict.get("comments") or []:
            st.markdown(f"- {comment}")

    with st.expander("Повний Markdown-звіт"):
        st.markdown(run.report)

    d1, d2 = st.columns(2)
    if run.estimates_csv:
        d1.download_button(
            "Завантажити CSV оцінок",
            data=run.estimates_csv.encode("utf-8-sig"),
            file_name=f"planning_poker_{run.run_id}.csv",
            mime="text/csv",
            key=f"dl_csv_{run.run_id}",
        )
    d2.download_button(
        "Завантажити звіт (.md)",
        data=run.report.encode("utf-8"),
        file_name=f"planning_poker_{run.run_id}.md",
        mime="text/markdown",
        key=f"dl_md_{run.run_id}",
    )

    st.divider()
    st.markdown("**Підтвердження і збереження в базу знань (`Inbox/`)**")
    saved_map = st.session_state.setdefault("saved_paths", {})
    if run.run_id in saved_map:
        st.success(f"Збережено у сховище: `{saved_map[run.run_id]}`")
    else:
        r_col, b_col = st.columns([3, 2])
        reviewer = r_col.text_input(
            "Хто підтверджує оцінку",
            placeholder="Ім'я або роль (напр., Team Lead)",
            key="reviewer_input",
        )
        b_col.write("")
        if b_col.button("Підтвердити і зберегти в БЗ", key="save_estimate_btn"):
            try:
                path = service.save_estimate(run, reviewer)
                saved_map[run.run_id] = str(path)
                st.success(f"Збережено у сховище: `{path}`")
            except (ValueError, RuntimeError) as exc:
                st.error(f"Не вдалося зберегти: {exc}")

    _render_rating(service, run.run_id, "team")


def _render_team_tab(service: WorkbenchService) -> None:
    st.header("Командна оцінка задачі (Planning Poker)")
    st.caption(
        "Потік: intake → retrieve_context (RAG) → dev / qa / security → fib_check → moderator → publish."
    )

    preset = st.selectbox("Швидкий приклад задачі", ["— ввести власну —"] + PRESET_TASKS, key="preset_sel")
    if preset != "— ввести власну —" and st.session_state.get("last_preset") != preset:
        st.session_state["task_input"] = preset
        st.session_state["last_preset"] = preset

    task = st.text_area(
        "Опис задачі для оцінювання",
        height=110,
        placeholder="Опишіть задачу щонайменше одним реченням (15–2000 символів)...",
        key="task_input",
    )

    if st.button("Оцінити задачу", type="primary", key="run_team_btn"):
        if not task.strip():
            st.warning("Спочатку введіть опис задачі.")
        else:
            with st.status("Виконання мультиагентного оцінювання...", expanded=True) as status:
                def on_event(rec: dict) -> None:
                    label = rec["node"] or rec["author"]
                    route = f" → `{rec['route']}`" if rec["route"] else ""
                    status.write(f"`{rec['t']:>5.2f}s` • **{label}**{route}")

                try:
                    run = service.run_team(task.strip(), on_event=on_event)
                    st.session_state["last_team_run"] = run
                    status.update(label="Оцінювання завершено", state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Помилка під час запуску", state="error", expanded=True)
                    st.error(f"Не вдалося виконати оцінювання: {exc}")

    last_run: TeamRun | None = st.session_state.get("last_team_run")
    if last_run is not None:
        _render_team_result(service, last_run)


def _render_kb_tab(service: WorkbenchService) -> None:
    st.header("Асистент бази знань (RAG)")
    st.caption("Запитання до Obsidian-нотаток із посиланнями `obsidian://` та перевіркою цитат.")

    messages: list[dict] = st.session_state.setdefault("kb_messages", [])
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg["role"] == "assistant":
                if msg["invalid"]:
                    st.warning("Непідтверджені посилання у відповіді: " + ", ".join(msg["invalid"]))
                if msg["sources"]:
                    with st.expander(f"Джерела в Obsidian ({len(msg['sources'])})"):
                        for src in msg["sources"]:
                            st.markdown(f"- [{src['label']}]({src['url']}) — `{src['path']}`")
                st.caption(f"Час: {msg['seconds']} с • Токени: {msg['tokens']}")
                _render_rating(service, msg["run_id"], "kb")

    question = st.chat_input("Запитайте про RAG, промптинг, оцінювання або безпеку LLM...")
    if question:
        messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.status("Пошук у базі знань...", expanded=True) as status:
                def on_event(rec: dict) -> None:
                    label = rec["node"] or rec["author"]
                    status.write(f"`{rec['t']:>5.2f}s` • **{label}**")

                try:
                    ans = service.ask(question, on_event=on_event)
                    status.update(label="Готово", state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Помилка пошуку", state="error", expanded=True)
                    st.error(f"Помилка: {exc}")
                    return

            st.markdown(ans.linked_text)
            if ans.invalid_citations:
                st.warning("Непідтверджені посилання у відповіді: " + ", ".join(ans.invalid_citations))
            if ans.sources:
                with st.expander(f"Джерела в Obsidian ({len(ans.sources)})"):
                    for src in ans.sources:
                        st.markdown(f"- [{src['label']}]({src['url']}) — `{src['path']}`")
            st.caption(f"Час: {ans.result.seconds} с • Токени: {ans.result.tokens}")
            messages.append(
                {
                    "role": "assistant",
                    "run_id": ans.run_id,
                    "text": ans.linked_text,
                    "sources": ans.sources,
                    "invalid": ans.invalid_citations,
                    "seconds": ans.result.seconds,
                    "tokens": ans.result.tokens,
                }
            )
            _render_rating(service, ans.run_id, "kb")


def _render_history_tab(service: WorkbenchService) -> None:
    st.header("Історія запусків та метрики")
    summary = service.history.summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Усього запусків", int(summary.get("runs") or 0))
    avg_calls = summary.get("avg_calls")
    c2.metric("Сер. викликів LLM", f"{avg_calls:.1f}" if avg_calls is not None else "—")
    avg_sec = summary.get("avg_seconds")
    c3.metric("Сер. час, с", f"{avg_sec:.2f}" if avg_sec is not None else "—")
    c4.metric("Збережено в БЗ", int(summary.get("saved") or 0))

    rows = service.history.list(limit=100)
    if not rows:
        st.info("Журнал порожній. Запустіть оцінювання задачі або поставте запитання у чаті БЗ.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True)
    st.download_button(
        "Експортувати журнал (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="workbench_history.csv",
        mime="text/csv",
        key="dl_history_csv",
    )

    selected_id = st.selectbox(
        "Переглянути деталі запуску",
        options=[r["id"] for r in rows],
        format_func=lambda rid: next(
            (f"{r['created']} • {r['kind']} • {r['input'][:50]}" for r in rows if r["id"] == rid),
            rid,
        ),
        key="history_select",
    )
    record = service.history.get(selected_id)
    if record:
        st.markdown(f"**Вхід:** {record['input']}")
        st.markdown(record["output"] or "—")


def _render_sidebar(service: WorkbenchService) -> None:
    summary = service.history.summary()
    with st.sidebar:
        st.title("Planning Poker WB")
        st.caption("ЛР 4 • Варіант 17 • Google ADK + RAG")
        st.divider()
        st.metric("Запусків у журналі", int(summary.get("runs") or 0))
        st.metric("Усього токенів", int(summary.get("tokens") or 0))
        pos = summary.get("positive_share")
        st.metric("Корисних оцінок", f"{pos * 100:.0f}%" if pos is not None else "—")
        st.divider()
        st.caption(
            "Запускається локально на `localhost`. "
            "Запис у сховище дозволено лише в підпапку `Inbox/` після ручного підтвердження."
        )


def render_app(service: WorkbenchService) -> None:
    tab_team, tab_kb, tab_hist = st.tabs(
        ["Planning Poker", "Асистент БЗ", "Історія та метрики"]
    )
    with tab_team:
        _render_team_tab(service)
    with tab_kb:
        _render_kb_tab(service)
    with tab_hist:
        _render_history_tab(service)
    _render_sidebar(service)


def main() -> None:
    st.set_page_config(
        page_title="Planning Poker Workbench",
        page_icon="🃏",
        layout="wide",
    )
    service = st.session_state.get("service") or _cached_service()
    render_app(service)


if __name__ == "__main__":
    main()
