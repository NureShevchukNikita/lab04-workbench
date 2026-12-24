"""Офлайн-заглушки LLM, сховища та сервісу для pytest і demo_app."""

import json
from collections.abc import AsyncGenerator
from pathlib import Path

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import ConfigDict, PrivateAttr

from app.agent import build_workflow
from app.kb_assistant import build_kb_assistant
from kb.store import Hit
from kb.tools import KnowledgeTools
from workbench.service import WorkbenchService
from workbench.storage import HistoryStore

SAMPLE_FRAGMENT = (
    '<fragment source="[[Архітектура RAG#Потік]]" '
    'path="RAG/Архітектура RAG.md" distance="0.210">\n'
    "RAG поєднує семантичний пошук фрагментів із генерацією відповіді LLM.\n"
    "</fragment>"
)


def _sys_text(llm_request: LlmRequest) -> str:
    si = llm_request.config.system_instruction if llm_request.config else ""
    if isinstance(si, str):
        return si
    if hasattr(si, "parts") and si.parts:
        return "".join(p.text or "" for p in si.parts)
    return str(si or "")


def _last_user_text(llm_request: LlmRequest) -> str:
    for content in reversed(llm_request.contents or []):
        if content.role == "user" and content.parts:
            texts = [p.text for p in content.parts if p.text]
            if texts:
                return " ".join(texts)
    return ""


def _tool_responses(llm_request: LlmRequest) -> list[str]:
    out = []
    for content in llm_request.contents or []:
        for p in content.parts or []:
            if p.function_response and p.function_response.response:
                resp = p.function_response.response
                out.append(str(resp.get("result", resp)))
    return out


class ScriptedLlm(BaseLlm):
    """Фейкова LLM для офлайн-прогонів ADK-графа й асистента БЗ."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: str = "scripted-fake"
    scenario: str = "consensus"
    _counts: dict[str, int] = PrivateAttr(default_factory=dict)

    def _next(self, role: str) -> int:
        n = self._counts.get(role, 0) + 1
        self._counts[role] = n
        return n

    def _usage(self, total: int = 120) -> types.GenerateContentResponseUsageMetadata:
        return types.GenerateContentResponseUsageMetadata(
            prompt_token_count=80,
            candidates_token_count=40,
            total_token_count=total,
        )

    def _json_reply(self, payload: dict) -> LlmResponse:
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=json.dumps(payload, ensure_ascii=False))],
            ),
            usage_metadata=self._usage(),
        )

    def _estimator_payload(self, role_key: str, n: int) -> dict:
        if self.scenario == "fix_round" and role_key == "dev" and n == 1:
            return {
                "role": "Backend/AI Dev",
                "points": 4,  # навмисно НЕ Фібоначчі для перевірки гілки fix
                "confidence": 3,
                "rationale": "Оцінка перед виправленням шкали.",
                "risks": ["Затримка індексації"],
                "kb_refs": ["[[Архітектура RAG#Потік]]"],
            }
        if self.scenario == "two_rounds":
            pts_r1 = {"dev": 3, "qa": 5, "security": 13}
            pts_r2 = {"dev": 5, "qa": 5, "security": 8}
            pts = pts_r1[role_key] if n == 1 else pts_r2[role_key]
        else:
            pts = {"dev": 5, "qa": 5, "security": 8}[role_key]

        labels = {
            "dev": ("Backend/AI Dev", "Потрібен модуль гібридного пошуку та кешування запитів.", "Зростання затримки p95"),
            "qa": ("QA/Eval", "Необхідний набір регресійних кейсів і перевірка hit@k/MRR.", "Деградація точності на рідкісних запитах"),
            "security": ("Security", "Треба екранувати фрагменти й обмежити шлях читання нотаток.", "Непряма ін'єкція промпту"),
        }
        role_label, rationale, risk = labels[role_key]
        return {
            "role": role_label,
            "points": pts,
            "confidence": 4,
            "rationale": rationale,
            "risks": [risk],
            "kb_refs": ["[[Архітектура RAG#Потік]]"],
        }

    def _moderator_payload(self, n: int) -> dict:
        if self.scenario == "two_rounds" and n == 1:
            return {
                "decision": "NEXT_ROUND",
                "final_points": None,
                "summary": "Великий розкид між Dev (3) та Security (13).",
                "comments": ["Уточніть витрати на захист від непрямої ін'єкції промпту."],
            }
        return {
            "decision": "CONSENSUS",
            "final_points": 5,
            "summary": "Команда зійшлася в межах одного кроку Фібоначчі (5–8 SP).",
            "comments": ["Узгодити поріг max_distance перед релізом."],
        }

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_prompt = _sys_text(llm_request)

        if "backend AI developer estimator" in sys_prompt:
            yield self._json_reply(self._estimator_payload("dev", self._next("dev")))
            return
        if "QA evaluation estimator" in sys_prompt:
            yield self._json_reply(self._estimator_payload("qa", self._next("qa")))
            return
        if "application security estimator" in sys_prompt:
            yield self._json_reply(self._estimator_payload("security", self._next("security")))
            return
        if "Planning Poker moderator" in sys_prompt:
            yield self._json_reply(self._moderator_payload(self._next("moderator")))
            return

        # Асистент бази знань
        responses = _tool_responses(llm_request)
        if not responses:
            query = _last_user_text(llm_request)
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                name="search_knowledge",
                                args={"query": query},
                            )
                        )
                    ],
                ),
                usage_metadata=self._usage(60),
            )
            return

        joined = "\n".join(responses)
        if self.scenario == "kb_hallucinated_ref":
            text = "Відповідь з вигаданим посиланням [[Неіснуюча нотатка#Розділ]]."
        elif "NOT_FOUND" in joined:
            text = "У базі знань немає релевантних нотаток для цього запитання."
        else:
            text = (
                "RAG поєднує семантичний пошук фрагментів із генерацією відповіді LLM "
                "[[Архітектура RAG#Потік]]."
            )
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=text)]),
            usage_metadata=self._usage(90),
        )


class FakeStore:
    def __init__(self, hits: list[Hit] | None = None):
        self.hits = hits if hits is not None else [
            Hit(
                path="RAG/Архітектура RAG.md",
                title="Архітектура RAG",
                heading="Архітектура RAG > Потік",
                text="RAG поєднує семантичний пошук фрагментів із генерацією відповіді LLM.",
                distance=0.21,
            )
        ]

    def search(self, query: str, top_k: int = 4, tag: str | None = None) -> list[Hit]:
        return self.hits[:top_k]


def make_test_vault(root: Path) -> Path:
    vault = root / "vault"
    note_dir = vault / "RAG"
    note_dir.mkdir(parents=True, exist_ok=True)
    (note_dir / "Архітектура RAG.md").write_text(
        "---\ntags: [rag]\n---\n# Архітектура RAG\n\n## Потік\nRAG поєднує пошук і генерацію.\n",
        encoding="utf-8",
    )
    return vault


def make_fake_service(
    root: Path,
    scenario: str = "consensus",
    hits: list[Hit] | None = None,
) -> tuple[WorkbenchService, Path]:
    vault = make_test_vault(root)
    tools = KnowledgeTools(FakeStore(hits), vault, top_k=4, max_distance=0.45)
    llm = ScriptedLlm(scenario=scenario)
    team = build_workflow(llm, kb_search=tools.search_knowledge)
    kb_agent = build_kb_assistant(llm, tools)
    history = HistoryStore(root / "workbench.db")
    svc = WorkbenchService(team, kb_agent, history, vault=vault, vault_name="test-vault")
    return svc, vault
