"""Калькулятор System Usability Scale (SUS) за 10 твердженнями (шкала 1–5).

Приклад запуску:
  uv run python eval/sus.py eval/sus_answers.json
Формат JSON:
  [{"participant": "P1", "scores": [5, 2, 4, 1, 5, 2, 4, 1, 5, 2]}, ...]
"""

import json
import sys
from pathlib import Path
from statistics import mean


def sus_score(scores: list[int]) -> float:
    if len(scores) != 10 or any(not (1 <= x <= 5) for x in scores):
        raise ValueError("SUS потребує рівно 10 оцінок у діапазоні 1–5.")
    total = 0
    for idx, val in enumerate(scores, start=1):
        total += (val - 1) if idx % 2 == 1 else (5 - val)
    return round(total * 2.5, 2)


def sus_band(score: float) -> str:
    if score >= 80.3:
        return "Відмінно (Grade A)"
    if score >= 68.0:
        return "Добре (вище середнього)"
    if score >= 51.0:
        return "Задовільно"
    return "Потребує доопрацювання"


def main() -> None:
    if len(sys.argv) < 2:
        print("Використання: uv run python eval/sus.py <path_to_json>")
        sys.exit(1)
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    results = []
    for row in rows:
        score = sus_score(row["scores"])
        results.append(score)
        print(f"{row.get('participant', '?')}: {score:.2f} — {sus_band(score)}")
    avg = mean(results)
    print(f"\nСередній SUS (n={len(results)}): {avg:.2f} — {sus_band(avg)}")
    print(f"Мін: {min(results):.2f}, Макс: {max(results):.2f}")


if __name__ == "__main__":
    main()
