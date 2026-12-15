
import argparse
import json
import logging
import re
import threading

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from classifier.llm import GigaChatClient
from classifier.pension_criteria_model import GigaChatPensionCriteriaModel
from classifier.pension_criteria import PENSION_CRITERIA


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "predicts" / "pool_1_prepared.json"

RESULTS_DIR = PROJECT_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"

DEFAULT_WORKERS = 5
MAX_RETRIES = 3
MAX_ATTEMPTS = MAX_RETRIES + 1

_thread_local = threading.local()


# ============================================================
# LOGGING
# ============================================================

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(path: Path) -> list[dict[str, Any]]:
    """Загружает и проверяет исходный датасет."""

    if not path.exists():
        raise FileNotFoundError(
            f"Файл с данными не найден: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "Ожидался JSON-массив объектов."
        )

    for index, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(
                f"Запись {index} не является JSON-объектом."
            )

        if "part_system_prompt" not in record:
            raise ValueError(
                f"В записи {index} отсутствует part_system_prompt."
            )

        if not isinstance(record.get("result"), list):
            raise ValueError(
                f"В записи {index} отсутствует корректный список result."
            )

    return data


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def get_model() -> GigaChatPensionCriteriaModel:
    """Создаёт один экземпляр модели на каждый поток."""

    model = getattr(
        _thread_local,
        "pension_criteria_model",
        None,
    )

    if model is None:
        model = GigaChatPensionCriteriaModel(
            client=GigaChatClient()
        )

        _thread_local.pension_criteria_model = model

    return model


# ============================================================
# RESULT SERIALIZATION
# ============================================================

def serialize_prediction(prediction: Any) -> dict:
    """Преобразует результат модели в обычный словарь."""

    if hasattr(prediction, "model_dump"):
        return prediction.model_dump()

    if hasattr(prediction, "dict"):
        return prediction.dict()

    if isinstance(prediction, dict):
        return prediction

    raise TypeError(
        "Неизвестный формат результата классификации."
    )


# ============================================================
# NAME NORMALIZATION
# ============================================================

def normalize_category_name(name: str) -> str:
    """Нормализует название критерия для сравнения."""

    return re.sub(
        r"\s+",
        " ",
        name,
    ).strip().casefold()


# ============================================================
# DIALOGUE EXTRACTION
# ============================================================

def extract_dialogue(record: dict[str, Any]) -> str:
    """Извлекает диалог из part_system_prompt."""

    part_system_prompt = record.get("part_system_prompt")

    if not isinstance(part_system_prompt, str):
        raise ValueError(
            "part_system_prompt отсутствует или имеет некорректный формат."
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

    if not isinstance(dialogue, str):
        raise ValueError(
            "В part_system_prompt отсутствует текст dialogue."
        )

    return dialogue.strip()


# ============================================================
# PREDICTION VALIDATION
# ============================================================

def validate_criteria(
    criteria_result: dict[str, Any],
    expected_criteria: list[str],
    node_name: str,
) -> dict[str, dict[str, Any]]:
    """
    Проверяет результат единственной ноды.

    Проверяет:
    - корректность списка criteria;
    - точное количество критериев;
    - отсутствие лишних критериев;
    - отсутствие дубликатов;
    - наличие всех ожидаемых критериев;
    - answer принимает только значения 0 или 1;
    - mention и reason являются строками;
    - при answer=0 поле mention должно быть пустым.
    """

    criteria = criteria_result.get("criteria")

    if not isinstance(criteria, list):
        raise ValueError(
            f"{node_name}: отсутствует корректный список criteria."
        )

    if len(criteria) != len(expected_criteria):

        from collections import Counter

        actual_names = [
            item.get("name", "")
            for item in criteria
        ]

        expected_names = list(expected_criteria)

        actual_counter = Counter(actual_names)
        expected_counter = Counter(expected_names)

        missing = expected_counter - actual_counter
        duplicates = {
            name: count
            for name, count in actual_counter.items()
            if count > 1
        }
        unexpected = actual_counter - expected_counter

        if missing or duplicates or unexpected:
            logging.error("Ожидаемое количество критериев: %s", len(expected_names))
            logging.error("Полученное количество критериев: %s", len(actual_names))
            logging.error("Отсутствующие критерии: %s", list(missing.elements()))
            logging.error("Дублирующиеся критерии: %s", duplicates)
            logging.error("Неожиданные критерии: %s", list(unexpected.elements()))



        raise ValueError(
            f"{node_name}: ожидалось {len(expected_criteria)} критериев, "
            f"получено {len(criteria)}."
        )

    expected_names = {
        normalize_category_name(name)
        for name in expected_criteria
    }

    predictions = {}

    for item in criteria:
        if not isinstance(item, dict):
            raise ValueError(
                f"{node_name}: элемент criteria должен быть JSON-объектом."
            )

        raw_name = item.get("name")

        if not isinstance(raw_name, str):
            raise ValueError(
                f"{node_name}: название критерия должно быть строкой."
            )

        name = normalize_category_name(raw_name)

        if not name:
            raise ValueError(
                f"{node_name}: обнаружен критерий без названия."
            )

        if name not in expected_names:
            raise ValueError(
                f"{node_name}: неизвестный критерий: {raw_name}"
            )

        if name in predictions:
            raise ValueError(
                f"{node_name}: обнаружен повторяющийся критерий: {raw_name}"
            )

        answer = item.get("answer")

        if type(answer) is not int or answer not in {0, 1}:
            raise ValueError(
                f"{node_name}: некорректный answer "
                f"для критерия '{raw_name}': {answer}"
            )

        mention = item.get("mention")

        if not isinstance(mention, str):
            raise ValueError(
                f"{node_name}: поле mention должно быть строкой: {raw_name}"
            )

        if answer == 0 and mention.strip():
            raise ValueError(
                f"{node_name}: mention должен быть пустым "
                f"при answer=0: {raw_name}"
            )

        reason = item.get("reason")

        if not isinstance(reason, str):
            raise ValueError(
                f"{node_name}: поле reason должно быть строкой: {raw_name}"
            )

        predictions[name] = {
            "name": raw_name,
            "answer": answer,
            "mention": mention,
            "reason": reason,
        }

    missing = expected_names - set(predictions)

    if missing:
        raise ValueError(
            f"{node_name}: отсутствуют критерии: {sorted(missing)}"
        )

    return predictions


# ============================================================
# GOLD ANSWER EXTRACTION
# ============================================================

def extract_gold_answer(
    source_result: list[dict[str, Any]],
    criterion_name: str,
) -> int:
    """Извлекает Golden-ответ по названию критерия."""

    if not isinstance(source_result, list):
        raise ValueError(
            "Golden result должен быть списком."
        )

    normalized_name = normalize_category_name(
        criterion_name
    )

    matching_items = [
    item
    for item in source_result
    if isinstance(item, dict)
    and normalize_category_name(
        str(item.get("name", ""))
    ) == normalized_name
]

    # if len(matching_items) != 1:
    #     print("\n--- DEBUG GOLDEN ---")
    #     print("Искомый критерий:", repr(criterion_name))
    #     print("Нормализованное название:", repr(normalized_name))
    #     print("Количество элементов source_result:", len(source_result))

    #     for item in source_result:
    #         if isinstance(item, dict):
    #             golden_name = str(item.get("name", ""))
    #             normalized_golden = normalize_category_name(golden_name)

    #             print("\nGolden:", repr(golden_name))
    #             print("Нормализованное Golden:", repr(normalized_golden))
    #             print("Совпадение:", normalized_golden == normalized_name)

    #     print("--- END DEBUG ---\n")

        # raise ValueError(
        #     f"Для критерия '{criterion_name}' найдено "
        #     f"{len(matching_items)} Golden-записей вместо одной."
        # )

    raw_answer = matching_items[0].get("answer")

    try:
        answer = int(raw_answer)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Некорректный Golden answer для критерия "
            f"'{criterion_name}': {raw_answer}"
        ) from exc

    if answer not in (0, 1):
        raise ValueError(
            f"Golden answer должен быть 0 или 1, "
            f"получено: {answer}"
        )

    return answer


# ============================================================
# CRITERIA EVALUATION
# ============================================================

def evaluate_criteria(
    predicted_criteria: dict[str, dict[str, Any]],
    source_result: list[dict[str, Any]],
    criterion_names: list[str],
) -> dict[str, dict[str, Any]]:
    """
    Сопоставляет предсказания модели с Golden.

    Для каждого критерия сравниваются:
    - predicted_answer;
    - gold_answer.

    Если Golden-разметка отсутствует или некорректна,
    обработка записи завершится ошибкой.
    """

    criteria_evaluation = {}

    for criterion_name in criterion_names:
        normalized_criterion_name = normalize_category_name(
            criterion_name
        )

        prediction = predicted_criteria[
            normalized_criterion_name
        ]

        gold_answer = extract_gold_answer(
            source_result=source_result,
            criterion_name=criterion_name,
        )

        predicted_answer = prediction["answer"]

        is_correct = predicted_answer == gold_answer

        criteria_evaluation[criterion_name] = {
            "status": "correct" if is_correct else "incorrect",
            "predicted_answer": predicted_answer,
            "gold_answer": gold_answer,
            "is_correct": is_correct,
            "mention": prediction["mention"],
            "reason": prediction["reason"],
        }

    return criteria_evaluation


# ============================================================
# OVERALL EVALUATION
# ============================================================

def evaluate_overall(
    criteria_evaluation: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Общая оценка всех 16 критериев.

    overall_score = 1:
        все 16 предсказаний совпали с Golden.

    overall_score = 0:
        хотя бы одно предсказание не совпало с Golden.

    unscored:
        хотя бы один критерий не удалось оценить.
    """

    evaluations = list(criteria_evaluation.values())

    if len(evaluations) != len(PENSION_CRITERIA):
        return {
            "status": "unscored",
            "overall_score": None,
        }

    if any(
        item.get("status") not in {"correct", "incorrect"}
        for item in evaluations
    ):
        return {
            "status": "unscored",
            "overall_score": None,
        }

    all_correct = all(
        item["is_correct"]
        for item in evaluations
    )

    correct_count = sum(
        item["is_correct"]
        for item in evaluations
    )

    return {
        "status": "scored",
        "overall_score": int(all_correct),
        "criteria_correct": correct_count,
        "criteria_total": len(evaluations),
    }


# ============================================================
# RECORD PROCESSING
# ============================================================

def process_record(
    index: int,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Запускает одну ноду с повторными попытками."""

    record_id = record.get("id")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            model = get_model()

            # ------------------------------------------------
            # Единственная нода: оценка 16 критериев.
            # ------------------------------------------------

            prediction = model.classify(record)
            prediction_dict = serialize_prediction(prediction)

            predicted_criteria = validate_criteria(
                criteria_result=prediction_dict,
                expected_criteria=PENSION_CRITERIA,
                node_name="Нода оценки критериев перевода пенсии",
            )

            # ------------------------------------------------
            # Сопоставление с Golden.
            # ------------------------------------------------

            print("\n--- DEBUG RECORD STRUCTURE ---")
            print("Ключи записи:", list(record.keys()))
            print("result:", type(record.get("result")).__name__)
            print("premarkup:", type(record.get("premarkup")).__name__)

            if isinstance(record.get("premarkup"), dict):
                print(
                    "premarkup.classes:",
                    len(record["premarkup"].get("classes", []))
                )

            print("--- END DEBUG RECORD STRUCTURE ---\n")

            source_result = record.get("result")


            logging.info(
                "Проверка записи id=%s: Golden=%s, PENSION_CRITERIA=%s",
                record_id,
                len(source_result),
                len(PENSION_CRITERIA),
            )

            logging.info(
                "Первый критерий Golden: %s",
                source_result[0].get("name") if source_result else None,
            )

            logging.info(
                "Первый ожидаемый критерий: %s",
                PENSION_CRITERIA[0] if PENSION_CRITERIA else None,
            )

            criteria_evaluation = evaluate_criteria(
                predicted_criteria=predicted_criteria,
                source_result=source_result,
                criterion_names=PENSION_CRITERIA,
            )

            overall_evaluation = evaluate_overall(
                criteria_evaluation=criteria_evaluation,
            )

            dialogue = extract_dialogue(record)

            if attempt > 1:
                logging.info(
                    "Запись %s (id=%s) успешно обработана "
                    "с попытки %s/%s",
                    index,
                    record_id,
                    attempt,
                    MAX_ATTEMPTS,
                )

            return {
                "index": index,
                "id": record_id,
                "status": "success",
                "attempts": attempt,

                "prediction": prediction_dict,
                "predicted_criteria": predicted_criteria,

                "criteria_evaluation": criteria_evaluation,
                "overall_evaluation": overall_evaluation,

                "source_result": source_result,
                "dialog": dialogue,
                "error": None,
            }

        except Exception as exc:
            if attempt < MAX_ATTEMPTS:
                logging.warning(
                    "Ошибка обработки записи %s (id=%s), "
                    "попытка %s/%s. Повтор: %s/%s. Ошибка: %s: %s",
                    index,
                    record_id,
                    attempt,
                    MAX_ATTEMPTS,
                    attempt + 1,
                    MAX_ATTEMPTS,
                    type(exc).__name__,
                    exc,
                )

            else:
                logging.exception(
                    "Запись %s (id=%s) не обработана после %s попыток",
                    index,
                    record_id,
                    MAX_ATTEMPTS,
                )

                return {
                    "index": index,
                    "id": record_id,
                    "status": "error",
                    "attempts": attempt,

                    "prediction": None,
                    "predicted_criteria": None,

                    "criteria_evaluation": None,
                    "overall_evaluation": None,

                    "source_result": record.get("result"),
                    "dialog": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }


# ============================================================
# BINARY METRICS
# ============================================================

def calculate_binary_metrics(
    scored_pairs: list[tuple[int, int]],
) -> dict[str, Any]:
    """Рассчитывает бинарные метрики по парам (gold, prediction)."""

    tp = fp = tn = fn = 0

    for gold, predicted in scored_pairs:
        if gold == 1 and predicted == 1:
            tp += 1
        elif gold == 0 and predicted == 1:
            fp += 1
        elif gold == 0 and predicted == 0:
            tn += 1
        elif gold == 1 and predicted == 0:
            fn += 1

    total = tp + fp + tn + fn

    accuracy = (
        (tp + tn) / total
        if total else None
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) else None
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else None
    )

    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) else None
    )

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
    }


# ============================================================
# CRITERIA METRICS
# ============================================================

def calculate_criteria_metrics(
    results: list[dict],
    criterion_names: list[str],
    evaluation_field: str,
) -> dict[str, dict[str, Any]]:
    """Рассчитывает отдельные метрики для каждого критерия."""

    metrics = {}

    for criterion_name in criterion_names:
        scored_pairs = []
        status_counts = Counter()

        for item in results:
            if item.get("status") != "success":
                continue

            evaluation = (
                item.get(evaluation_field) or {}
            ).get(criterion_name)

            if not evaluation:
                status_counts["missing_prediction"] += 1
                continue

            status = evaluation.get("status")
            status_counts[status or "missing"] += 1

            if status in {"correct", "incorrect"}:
                scored_pairs.append((
                    evaluation["gold_answer"],
                    evaluation["predicted_answer"],
                ))

        metrics[criterion_name] = {
            **calculate_binary_metrics(scored_pairs),

            "unscored": sum(
                count
                for status, count in status_counts.items()
                if status not in {"correct", "incorrect"}
            ),

            "evaluation_statuses": dict(status_counts),
        }

    return metrics


# ============================================================
# GROUP METRICS
# ============================================================

def calculate_group_metrics(
    metric_groups: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """
    Рассчитывает групповые метрики на основе метрик отдельных критериев.

    Macro Precision / Recall / F1 / Specificity:
    - рассчитываются как среднее по критериям;
    - неопределённые значения исключаются;
    - F1 = 0 учитывается как полноценное значение.

    CPR:
    - доля правильных предсказаний среди всех оценённых
      предсказаний группы.
    """

    group_metrics = {}

    for group_name, criteria_metrics in metric_groups.items():
        precisions = []
        recalls = []
        f1_scores = []
        specificities = []

        total_tp = 0
        total_fp = 0
        total_tn = 0
        total_fn = 0
        total_unscored = 0

        for metric in criteria_metrics:
            tp = metric["tp"]
            fp = metric["fp"]
            tn = metric["tn"]
            fn = metric["fn"]

            total_tp += tp
            total_fp += fp
            total_tn += tn
            total_fn += fn
            total_unscored += metric.get("unscored", 0)

            if tp + fp > 0:
                precisions.append(
                    tp / (tp + fp)
                )

            if tp + fn > 0:
                recalls.append(
                    tp / (tp + fn)
                )

            f1_denominator = 2 * tp + fp + fn

            if f1_denominator > 0:
                f1_scores.append(
                    2 * tp / f1_denominator
                )

            if tn + fp > 0:
                specificities.append(
                    tn / (tn + fp)
                )

        scored_predictions = (
            total_tp + total_fp + total_tn + total_fn
        )

        correct_predictions = total_tp + total_tn

        group_metrics[group_name] = {
            "criteria_total": len(criteria_metrics),

            "macro_precision": (
                sum(precisions) / len(precisions)
                if precisions else None
            ),
            "macro_precision_criteria": len(precisions),

            "macro_recall": (
                sum(recalls) / len(recalls)
                if recalls else None
            ),
            "macro_recall_criteria": len(recalls),

            "macro_f1": (
                sum(f1_scores) / len(f1_scores)
                if f1_scores else None
            ),
            "macro_f1_criteria": len(f1_scores),

            "mean_specificity": (
                sum(specificities) / len(specificities)
                if specificities else None
            ),
            "specificity_criteria": len(specificities),

            "cpr": (
                correct_predictions / scored_predictions
                if scored_predictions else None
            ),

            "scored_predictions": scored_predictions,
            "unscored_predictions": total_unscored,

            "tp": total_tp,
            "fp": total_fp,
            "tn": total_tn,
            "fn": total_fn,
            "correct_predictions": correct_predictions,
        }

    return group_metrics


# ============================================================
# OVERALL METRICS
# ============================================================

def calculate_overall_metrics(results: list[dict]) -> dict[str, Any]:
    """Агрегирует общие оценки записей."""

    successful = [
        item for item in results
        if item.get("status") == "success"
    ]

    evaluations = [
        item.get("overall_evaluation") or {}
        for item in successful
    ]

    scored = [
        evaluation
        for evaluation in evaluations
        if evaluation.get("status") == "scored"
    ]

    score_counts = Counter(
        evaluation["overall_score"]
        for evaluation in scored
    )

    status_counts = Counter(
        evaluation.get("status", "missing")
        for evaluation in evaluations
    )

    total_scored = len(scored)
    score_1 = score_counts.get(1, 0)
    score_0 = score_counts.get(0, 0)

    return {
        "total": len(successful),
        "scored": total_scored,
        "unscored": len(successful) - total_scored,
        "score_1": score_1,
        "score_0": score_0,

        "overall_accuracy": (
            score_1 / total_scored
            if total_scored else None
        ),

        "evaluation_statuses": dict(status_counts),
    }


# ============================================================
# ERROR COLLECTION
# ============================================================

def collect_errors(results: list[dict]) -> list[dict]:
    """Собирает записи с ошибками классификации или обработки."""

    errors = []

    for item in results:
        if item.get("status") != "success":
            continue

        overall = item.get("overall_evaluation") or {}

        if (
            overall.get("status") == "scored"
            and overall.get("overall_score") == 1
        ):
            continue

        errors.append({
            "id": item.get("id"),
            "dialog": item.get("dialog"),
            "golden": item.get("source_result"),
            "prediction": item.get("prediction"),
            "criteria_evaluation": item.get("criteria_evaluation"),
            "overall_evaluation": overall,
        })

    return errors


# ============================================================
# JSON SAVING / RUN HISTORY
# ============================================================

def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.write("\n")

    temp_path.replace(path)


def update_run_log(run_info: dict[str, Any]) -> None:
    log_path = RESULTS_DIR / "run_log.json"

    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as file:
            run_log = json.load(file)
    else:
        run_log = []

    run_log.append({
        "run_id": run_info["run_id"],
        "started_at": run_info["started_at"],
        "finished_at": run_info["finished_at"],
        "input_file": run_info["input_file"],
        "workers": run_info["workers"],
        "total": run_info["total"],
        "success": run_info["success"],
        "errors": run_info["errors"],

        "criteria_metrics": run_info["criteria_metrics"],
        "overall_metrics": run_info["overall_metrics"],
        "group_metrics": run_info["group_metrics"],

        "run_file": run_info["run_file"],
    })

    save_json(log_path, run_log)


# ============================================================
# EVALUATION
# ============================================================

def run_evaluation(
    input_path: Path,
    workers: int = DEFAULT_WORKERS,
) -> Path:
    if workers < 1:
        raise ValueError(
            "Количество потоков должно быть больше нуля."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUNS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = load_dataset(input_path)

    started_at = datetime.now().astimezone()
    run_id = started_at.strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    logging.info("Начало обработки")
    logging.info("Количество записей: %s", len(dataset))
    logging.info("Количество критериев: %s", len(PENSION_CRITERIA))
    logging.info("Количество потоков: %s", workers)
    logging.info("Run ID: %s", run_id)

    results = []

    # --------------------------------------------------------
    # Параллельная обработка записей.
    # --------------------------------------------------------

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                process_record,
                index,
                record,
            ): index
            for index, record in enumerate(dataset)
        }

        completed = 0

        for future in as_completed(futures):
            result = future.result()
            results.append(result)

            completed += 1

            if completed % 10 == 0 or completed == len(dataset):
                logging.info(
                    "Прогресс: %s/%s",
                    completed,
                    len(dataset),
                )

    results.sort(
        key=lambda item: item["index"]
    )

    # --------------------------------------------------------
    # Общая статистика обработки.
    # --------------------------------------------------------

    success_count = sum(
        item["status"] == "success"
        for item in results
    )

    error_count = sum(
        item["status"] == "error"
        for item in results
    )

    # --------------------------------------------------------
    # Метрики по каждому из 16 критериев.
    # --------------------------------------------------------

    criteria_metrics = calculate_criteria_metrics(
        results=results,
        criterion_names=PENSION_CRITERIA,
        evaluation_field="criteria_evaluation",
    )

    # --------------------------------------------------------
    # Групповые метрики.
    # --------------------------------------------------------

    group_metrics = calculate_group_metrics({
        "Все 16 критериев": list(
            criteria_metrics.values()
        ),
    })

    # --------------------------------------------------------
    # Overall Accuracy.
    # --------------------------------------------------------

    overall_metrics = calculate_overall_metrics(results)

    finished_at = datetime.now().astimezone()

    run_file = RUNS_DIR / f"{run_id}.json"

    # --------------------------------------------------------
    # Информация о запуске.
    # --------------------------------------------------------

    run_info = {
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),

        "input_file": str(input_path),
        "workers": workers,

        "total": len(dataset),
        "success": success_count,
        "errors": error_count,

        "criteria_total": len(PENSION_CRITERIA),

        "criteria_metrics": criteria_metrics,
        "overall_metrics": overall_metrics,
        "group_metrics": group_metrics,

        "metrics_scope_note": (
            "criteria_metrics содержит отдельные бинарные метрики "
            "по каждому из 16 критериев оценки перевода пенсии в Сбер. "
            "group_metrics содержит Macro Precision, Macro Recall, "
            "Macro F1, Mean Specificity и CPR по всем 16 критериям. "
            "overall_metrics показывает долю записей, в которых "
            "все 16 предсказаний совпали с Golden. "
            "Записи без полной оценки всех 16 критериев "
            "не входят в знаменатель overall_accuracy."
        ),

        "results": results,
    }

    # --------------------------------------------------------
    # Сбор ошибок.
    # --------------------------------------------------------

    errors = collect_errors(results)

    errors_file = RUNS_DIR / f"{run_id}_errors.json"

    save_json(
        errors_file,
        errors,
    )

    logging.info(
        "Количество записей с ошибками классификации: %s",
        len(errors),
    )

    logging.info(
        "Файл с ошибками: %s",
        errors_file,
    )

    # --------------------------------------------------------
    # Сохранение результатов.
    # --------------------------------------------------------

    save_json(
        run_file,
        run_info,
    )

    save_json(
        RESULTS_DIR / "latest.json",
        run_info,
    )

    update_run_log({
        **run_info,
        "run_file": str(
            Path("runs") / run_file.name
        ),
    })

    # ========================================================
    # LOGGING METRICS
    # ========================================================

    logging.info("=" * 60)
    logging.info("МЕТРИКИ ПО КАЖДОМУ КРИТЕРИЮ")

    for criterion_name, metric in criteria_metrics.items():
        logging.info("Критерий: %s", criterion_name)

        for metric_name in (
            "total",
            "tp",
            "fp",
            "tn",
            "fn",
            "unscored",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "specificity",
        ):
            logging.info(
                "  %s: %s",
                metric_name,
                metric.get(metric_name),
            )

        logging.info(
            "  evaluation_statuses: %s",
            metric.get("evaluation_statuses"),
        )

    logging.info("-" * 60)
    logging.info("ГРУППОВЫЕ МЕТРИКИ")

    for group_name, metrics in group_metrics.items():
        logging.info("Группа: %s", group_name)

        for metric_name in (
            "criteria_total",

            "macro_precision",
            "macro_precision_criteria",

            "macro_recall",
            "macro_recall_criteria",

            "macro_f1",
            "macro_f1_criteria",

            "mean_specificity",
            "specificity_criteria",

            "cpr",

            "scored_predictions",
            "unscored_predictions",

            "tp",
            "fp",
            "tn",
            "fn",
            "correct_predictions",
        ):
            logging.info(
                "  %s: %s",
                metric_name,
                metrics.get(metric_name),
            )

    logging.info("-" * 60)
    logging.info("ОБЩАЯ ОЦЕНКА ПО ВСЕМ 16 ПРЕДСКАЗАНИЯМ")

    for metric in (
        "total",
        "scored",
        "unscored",
        "score_1",
        "score_0",
        "overall_accuracy",
    ):
        logging.info(
            "%s: %s",
            metric,
            overall_metrics.get(metric),
        )

    logging.info("=" * 60)
    logging.info("Результаты: %s", run_file)

    return run_file


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Оценка 16 критериев перевода пенсии в Сбер "
            "с использованием одной LLM-ноды."
        )
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Количество параллельных потоков.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Путь к исходному JSON.",
    )

    return parser.parse_args()


def main():
    setup_logging()

    args = parse_args()

    run_evaluation(
        input_path=args.input,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
