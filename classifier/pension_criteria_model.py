import json
import re
from typing import Any, Protocol

from pydantic import ValidationError

from classifier.llm import GigaChatClient
from classifier.schemas import CriteriaResult
from classifier.prompts.pension import (
    build_system_prompt,
    PENSION_CRITERIA,
)

class PensionCriteriaModel(Protocol):
    """Интерфейс модели оценки критериев перевода пенсии в Сбер."""

    def classify(self, input_data: dict[str, Any]) -> CriteriaResult:
        ...


class GigaChatPensionCriteriaModel:
    """Модель оценки критериев перевода пенсии в Сбер с помощью LLM."""

    def __init__(
        self,
        client: GigaChatClient,
    ):
        self.client = client
        self.system_prompt = build_system_prompt()

    def classify(
        self,
        input_data: dict[str, Any],
    ) -> CriteriaResult:
        """Оценивает все критерии перевода пенсии в Сбер."""

        dialogue = self._extract_dialogue(input_data)

        user_prompt = self._build_user_prompt(dialogue)

        response = self.client.invoke(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )

        return self._parse_response(response)

    @staticmethod
    def _extract_dialogue(
        input_data: dict[str, Any],
    ) -> str:
        """Извлекает текст диалога из part_system_prompt."""

        part_system_prompt = input_data.get("part_system_prompt")

        if not isinstance(part_system_prompt, str):
            raise ValueError(
                "Поле part_system_prompt отсутствует "
                "или имеет некорректный формат."
            )

        try:
            parsed_prompt = json.loads(part_system_prompt)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Не удалось разобрать JSON в part_system_prompt."
            ) from exc

        data = parsed_prompt.get("data")

        if not isinstance(data, dict):
            raise ValueError(
                "В part_system_prompt отсутствует объект data."
            )

        dialogue = data.get("dialogue")

        if not isinstance(dialogue, str) or not dialogue.strip():
            raise ValueError(
                "В part_system_prompt отсутствует текст диалога."
            )

        return dialogue.strip()

    @staticmethod
    def _build_user_prompt(dialogue: str) -> str:
        """Формирует пользовательский запрос к модели."""

        return f"""Проанализируй следующий диалог между клиентом и сотрудником банка.

Оцени все критерии из системного промпта.

Диалог:
{dialogue}
"""

    @staticmethod
    def _parse_response(response: str) -> CriteriaResult:
        cleaned_response = response.strip()
        cleaned_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned_response,
            flags=re.IGNORECASE,
        ).strip()

        try:
            parsed_response = json.loads(cleaned_response)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Модель вернула некорректный JSON: {response}"
            ) from exc

        if not isinstance(parsed_response, dict):
            raise ValueError("Ответ модели должен быть JSON-объектом.")

        try:
            result = CriteriaResult.model_validate(parsed_response)
        except ValidationError as exc:
            raise ValueError(
                f"Ответ модели не соответствует схеме CriteriaResult: {exc}"
            ) from exc

        # Получаем все названия критериев из ответа модели.
        actual_names = [
            criterion.name
            for criterion in result.criteria
        ]

        # Нормализуем названия:
        # - убираем лишние пробелы;
        # - заменяем переносы строк пробелами;
        # - игнорируем регистр.
        def normalize_name(name: str) -> str:
            return re.sub(r"\s+", " ", name).strip().casefold()

        expected_names = {
            normalize_name(name)
            for name in PENSION_CRITERIA
        }

        actual_normalized = [
            normalize_name(name)
            for name in actual_names
        ]

        actual_set = set(actual_normalized)

        # Находим отсутствующие и лишние критерии.
        missing = expected_names - actual_set
        unexpected = actual_set - expected_names

        # Находим дубликаты.
        duplicates = {
            name
            for name in actual_normalized
            if actual_normalized.count(name) > 1
        }

        # Выводим подробную диагностику.
        print("\n========== PENSION CRITERIA DEBUG ==========")
        print(f"Ожидалось критериев: {len(PENSION_CRITERIA)}")
        print(f"Получено критериев: {len(actual_names)}")

        print("\n--- ОТСУТСТВУЮЩИЕ КРИТЕРИИ ---")
        if missing:
            for name in sorted(missing):
                print(name)
        else:
            print("Отсутствующих критериев нет.")

        print("\n--- ЛИШНИЕ КРИТЕРИИ ---")
        if unexpected:
            for name in sorted(unexpected):
                print(name)
        else:
            print("Лишних критериев нет.")

        print("\n--- ДУБЛИКАТЫ ---")
        if duplicates:
            for name in sorted(duplicates):
                print(name)
        else:
            print("Дубликатов нет.")

        print("\n--- ВСЕ ВОЗВРАЩЁННЫЕ КРИТЕРИИ ---")
        for index, name in enumerate(actual_names, start=1):
            print(f"{index}. {name}")

        print("============================================\n")

        # Проверяем количество критериев.
        if len(result.criteria) != len(PENSION_CRITERIA):
            raise ValueError(
                f"Модель должна вернуть ровно {len(PENSION_CRITERIA)} "
                f"критериев, получено: {len(result.criteria)}."
            )

        # Проверяем соответствие названий эталонному списку.
        if missing or unexpected or duplicates:
            raise ValueError(
                f"Ошибка состава критериев: "
                f"отсутствуют={len(missing)}, "
                f"лишние={len(unexpected)}, "
                f"дубликаты={len(duplicates)}."
            )

        return result