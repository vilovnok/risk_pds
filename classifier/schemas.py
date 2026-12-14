from typing import Literal

from pydantic import BaseModel, Field


class CriterionResult(BaseModel):
    """Результат оценки одного критерия."""

    name: str = Field(
        description="Точное название критерия."
    )

    answer: Literal[0, 1] = Field(
        description="1 — критерий выполнен, 0 — критерий не выполнен."
    )

    mention: str = Field(
        description=(
            "Цитата из диалога, подтверждающая выполнение критерия. "
            "Если answer = 0, поле должно быть пустой строкой."
        )
    )

    reason: str = Field(
        description=(
            "Объяснение принятого решения по критерию. "
            "Обязательно заполняется независимо от значения answer."
        )
    )


class CriteriaResult(BaseModel):
    """Результат оценки всех критериев диалога."""

    criteria: list[CriterionResult] = Field(
        description="Список оценок всех критериев."
    )