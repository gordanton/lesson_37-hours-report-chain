"""Цепочка LangChain: отчёт о расхождениях часов.

Четыре звена, каждое получает результат предыдущего:

1. analysis_chain — разбирает текст задачи в JSON (источники, период, цифры).
2. tools_chain — решает, в каких разрезах и с каким порогом собирать отчёт.
3. report_chain — пишет markdown-отчёт. Числа для разницы считает Python.
4. review_chain — правит текст, только если локальная проверка нашла дыры.

Запуск:
    python script.py "Сверь часы за март: в 1С у Иванова по проекту А 120 часов, в табеле заказчика 96"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from openai import OpenAI

# .env уже лежит в проекте и в git не попадает. Здесь только чтение.
load_dotenv()

logger = logging.getLogger("hours_report")

# Заголовки, без которых отчёт считается неполным.
# Проверяем по части слова, чтобы не споткнуться о падеж («Расхождения» / «расхождение»).
REQUIRED_SNIPPETS = (
    "кратко",
    "исходные данные",
    "как сопоставлял",
    "расхожден",
    "выводы",
    "что проверить",
)


def setup_logger() -> None:
    """Логи в терминал. Уровень берётся из LOG_LEVEL, по умолчанию INFO."""
    if logging.getLogger().handlers:
        return
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def _lc_to_openai_messages(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    """LangChain хранит реплики своими классами, API OpenAI ждёт словари role/content.

    Цепочка собирается средствами LangChain, а HTTP-вызов идёт библиотекой openai
    напрямую — так проще подменить адрес API через OPENAI_BASE_URL.
    """
    role_map = {
        SystemMessage: "system",
        HumanMessage: "user",
        AIMessage: "assistant",
    }
    converted: List[Dict[str, str]] = []
    for message in messages:
        role = "user"
        for cls, mapped in role_map.items():
            if isinstance(message, cls):
                role = mapped
                break
        content = message.content if isinstance(message.content, str) else str(message.content)
        converted.append({"role": role, "content": content})
    return converted


def get_llm(json_mode: bool = False) -> RunnableLambda:
    """Шаг «модель» для оператора | в LangChain.

    json_mode=True просит вернуть объект JSON. Так надёжнее звенья анализа и
    подбора инструментов. Если совместимый сервер не умеет этот режим,
    повторяем запрос обычным текстом.
    """
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or "").strip() or None
    model = (os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini").strip()
    try:
        temperature = float(os.getenv("TEMPERATURE", "0.2"))
    except ValueError:
        temperature = 0.2

    if not api_key:
        raise RuntimeError(
            "Не задан OPENAI_API_KEY. Допиши его в .env. "
            "Имена переменных смотри в EnvExample."
        )

    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    logger.debug(
        "Клиент OpenAI: model=%s base_url=%s temperature=%s json_mode=%s",
        model,
        base_url or "<default>",
        temperature,
        json_mode,
    )

    def _invoke(messages_or_value: Any) -> str:
        if hasattr(messages_or_value, "to_messages"):
            lc_messages = messages_or_value.to_messages()
        else:
            lc_messages = messages_or_value
        if not isinstance(lc_messages, list):
            raise TypeError("На вход модели ожидался список сообщений LangChain")

        payload: Dict[str, Any] = {
            "model": model,
            "messages": _lc_to_openai_messages(lc_messages),
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            response = client.chat.completions.create(**payload)
        except Exception as exc:
            text = str(exc).lower()
            unsupported = any(
                marker in text for marker in ("response_format", "json_object", "unknown parameter")
            )
            if not (json_mode and unsupported):
                raise
            logger.warning("Сервер не принял json_mode, повторяю запрос обычным текстом")
            payload.pop("response_format", None)
            response = client.chat.completions.create(**payload)

        if not response.choices or not response.choices[0].message:
            return ""
        return response.choices[0].message.content or ""

    return RunnableLambda(_invoke)


def build_analysis_chain(llm):
    """Звено 1. Текст задачи -> JSON со структурой сверки."""
    system = (
        "Ты аналитик сверок рабочего времени между учётными системами.\n"
        "По описанию задачи выдели структуру сверки.\n"
        "Верни ТОЛЬКО один JSON-объект. Без пояснений и без markdown.\n"
        "Ключи:\n"
        "- sources: список систем-источников\n"
        "- period: период или пустая строка, если его нет во входе\n"
        "- match_key: список полей, по которым сопоставлять строки "
        "(сотрудник, проект, договор — только то, что следует из текста)\n"
        "- metric: что сравниваем, обычно часы\n"
        "- discrepancy_rule: что считать расхождением\n"
        "- known_figures: список объектов с полями who, project, source, hours, note. "
        "Только имена и числа из текста. hours — число или null. Если цифр нет — пустой список\n"
        "- missing_info: чего не хватает, чтобы сверить точно\n"
        "- notes: короткие заметки\n"
        "Не выдумывай часы, фамилии, договоры и даты. Если числа нет, не ставь 0."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Описание сверки:\n{task}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_tools_chain(llm):
    """Звено 2. JSON спецификации -> чем и в каком разрезе делать отчёт.

    Это не установка библиотек. Звено выбирает инструменты оформления:
    считать ли разницу кодом, какие разрезы показать, с какого порога часов
    строка попадает в отчёт. Исходных файлов 1С на входе нет.
    """
    system = (
        "Ты архитектор отчёта по сверке часов.\n"
        "По JSON-спецификации выбери инструменты оформления.\n"
        "Верни ТОЛЬКО один JSON-объект. Без пояснений и без markdown.\n"
        "Ключи:\n"
        "- libraries: список. Допустимые значения: python-arithmetic "
        "(разницу часов считает программа, не модель) и markdown. "
        "python-arithmetic добавляй, только если в known_figures есть хотя бы два числа "
        "по одной и той же паре сотрудник+проект\n"
        "- external_apis: всегда пустой список. К 1С и чужим сервисам не подключаемся\n"
        "- storage: всегда none. На входе только текст, базы нет\n"
        "- breakdowns: список разрезов отчёта (сотрудник, проект, источник)\n"
        "- threshold_hours: число. Строки с модулем разницы меньше порога в отчёт не выносить. "
        "Если во входе порог не задан — 0, то есть показывать любую разницу\n"
        "- sections: список разделов отчёта\n"
        "- notes: коротко, почему такой набор\n"
        "Не предлагай пароли, выгрузки и доступ в учётные системы."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", "Спецификация сверки:\n{spec_json}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_report_chain(llm):
    """Звено 3. Спецификация + инструменты + числа от Python -> текст отчёта."""
    system = (
        "Ты готовишь служебный отчёт о расхождении часов.\n"
        "Пиши по-русски, деловым языком, без вводных фраз вроде «конечно».\n"
        "Жёсткие правила:\n"
        "- Бери факты только из описания задачи, спецификации и блока чисел.\n"
        "- Не выдумывай часы, фамилии, суммы и даты.\n"
        "- Если факта нет, так и напиши: в описании не указано.\n"
        "- Блок «Числа, посчитанные кодом» переноси без изменения чисел. "
        "Это арифметика программы, её нельзя пересчитывать заново и нельзя округлять иначе.\n"
        "- Если в этом блоке есть строка «разница», в разделе «Расхождения» покажи те же числа "
        "и формулу словами: часы первого источника минус часы второго.\n"
        "Обязательные заголовки второго уровня, именно так:\n"
        "## Кратко\n"
        "## Исходные данные\n"
        "## Как сопоставлял\n"
        "## Расхождения\n"
        "## Выводы\n"
        "## Что проверить руками\n"
        "В «Как сопоставлял» явно напиши ключ сопоставления и правило расхождения.\n"
        "В «Что проверить руками» дай конкретные действия по этому кейсу, не общие советы.\n"
        "Верни ТОЛЬКО markdown. Без пояснений и без code fence."
    )
    human = (
        "Описание задачи:\n{task}\n\n"
        "Спецификация:\n{spec_json}\n\n"
        "Инструменты:\n{tools_json}\n\n"
        "Числа, посчитанные кодом:\n{facts}\n\n"
        "Напиши полный отчёт."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", human),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_review_chain(llm):
    """Звено 4. Вызывается только если локальная проверка нашла замечания."""
    system = (
        "Ты проверяешь markdown-отчёт о сверке часов и возвращаешь исправленную версию.\n"
        "Сохрани правила:\n"
        "- русский язык\n"
        "- заголовки: Кратко, Исходные данные, Как сопоставлял, Расхождения, Выводы, "
        "Что проверить руками\n"
        "- не добавляй часы, фамилии, суммы и даты, которых нет в исходном описании "
        "и в блоке чисел\n"
        "- числа из блока «посчитанные кодом» оставь как есть\n"
        "- никаких заглушек TODO и никаких code fence\n"
        "Верни ТОЛЬКО полный markdown-отчёт."
    )
    human = (
        "Замечания проверки:\n{issues}\n\n"
        "Исходное описание:\n{task}\n\n"
        "Числа, посчитанные кодом (не менять):\n{facts}\n\n"
        "Черновик отчёта:\n{report}\n\n"
        "Верни исправленный полный отчёт."
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system),
            ("human", human),
        ]
    )
    return prompt | llm | StrOutputParser()


def strip_code_fences(text: str) -> str:
    """Модель иногда оборачивает ответ в ``` несмотря на запрет. Снимаем ограду."""
    cleaned = text.strip()
    fenced = re.match(r"^```[a-zA-Z0-9]*\s*\n([\s\S]*?)\n```\s*$", cleaned)
    if fenced:
        return fenced.group(1).strip()
    cleaned = re.sub(r"^```[a-zA-Z0-9]*\s*\n", "", cleaned)
    cleaned = re.sub(r"\n```\s*$", "", cleaned)
    return cleaned.strip()


def parse_json_spec(text: str) -> Dict[str, Any]:
    """Сначала читаем ответ целиком. Если вокруг есть лишний текст — вырезаем объект."""
    cleaned = strip_code_fences(text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON должен быть объектом, а не списком или строкой")
    return data


def invoke_json(llm, chain, payload: Dict[str, str], retry_human: str) -> Dict[str, Any]:
    """Запуск звена, которое обязано вернуть JSON. Один повтор, если ответ битый."""
    text = chain.invoke(payload)
    try:
        return parse_json_spec(text)
    except (json.JSONDecodeError, ValueError):
        logger.warning("Ответ не разобрался как JSON, повторяю запрос жёстче")
        enforce = ChatPromptTemplate.from_messages(
            [
                ("system", "Верни ТОЛЬКО один JSON-объект. Без пояснений и без markdown."),
                ("human", retry_human),
            ]
        )
        retried = (enforce | llm | StrOutputParser()).invoke(payload)
        return parse_json_spec(retried)


def slugify(text: str) -> str:
    """Короткое имя файла. Кириллицу оставляем: папка проекта и так на русском."""
    lowered = text.lower()
    slug = re.sub(r"[^\w]+", "_", lowered, flags=re.UNICODE)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or "report"


def _to_float(value: Any) -> Optional[float]:
    """Часы из JSON: число или строка вроде «120 часов». False не считаем числом."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:[.,]\d+)?", value.replace(" ", ""))
        if not match:
            return None
        try:
            return float(match.group(0).replace(",", "."))
        except ValueError:
            return None
    return None


def format_hours(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text


def build_calculated_facts(spec: Dict[str, Any]) -> str:
    """Разницу часов считает код, не модель.

    Группируем known_figures по паре (сотрудник, проект). Если в группе два
    и больше источника с числом, для каждой пары источников пишем разницу:
    часы первого минус часы второго. Эти строки потом обязаны попасть в отчёт.
    """
    figures = spec.get("known_figures") or []
    if not isinstance(figures, list) or not figures:
        return (
            "В описании нет чисел, которые можно вычесть кодом. "
            "Не выдумывай часы и не ставь 0 вместо пропуска."
        )

    grouped: Dict[tuple, List[tuple]] = {}
    labels: Dict[tuple, tuple] = {}
    for item in figures:
        if not isinstance(item, dict):
            continue
        who = str(item.get("who") or "").strip() or "не указано"
        project = str(item.get("project") or "").strip() or "не указано"
        source = str(item.get("source") or "").strip() or "не указано"
        key = (who.casefold(), project.casefold())
        labels.setdefault(key, (who, project))
        grouped.setdefault(key, []).append((source, _to_float(item.get("hours")), item.get("hours")))

    if not grouped:
        return (
            "В спецификации нет пригодных строк known_figures. "
            "Не выдумывай часы и не ставь 0 вместо пропуска."
        )

    lines = [
        "Строки ниже посчитаны программой. В отчёте используй эти числа как есть.",
    ]
    any_pair = False
    for key, rows in grouped.items():
        who, project = labels[key]
        lines.append(f"- {who}, проект {project}:")
        numeric: List[tuple] = []
        for source, hours, raw in rows:
            shown = format_hours(hours) if hours is not None else raw
            lines.append(f"  - {source}: {shown}")
            if hours is not None:
                numeric.append((source, hours))
        for left in range(len(numeric)):
            for right in range(left + 1, len(numeric)):
                source_a, hours_a = numeric[left]
                source_b, hours_b = numeric[right]
                diff = hours_a - hours_b
                any_pair = True
                lines.append(
                    f"  - разница ({source_a} минус {source_b}) = {format_hours(diff)}"
                )
    if not any_pair:
        lines.append("Пар чисел по одной строке нет, разницу кодом не считал.")
    return "\n".join(lines)


def expected_diff_numbers(facts: str) -> List[str]:
    numbers: List[str] = []
    for line in facts.splitlines():
        if "разница" not in line.casefold() or "=" not in line:
            continue
        match = re.search(r"=\s*(-?\d+(?:[.,]\d+)?)", line)
        if match:
            numbers.append(match.group(1).replace(",", "."))
    return numbers


def number_in_text(number: str, text: str) -> bool:
    """Ищем число целиком: 24 не должно совпасть с 240 или с хвостом числа -24."""
    variants = {number, number.replace(".", ",")}
    if "." not in number:
        variants.add(number + ".0")
        variants.add(number + ",0")
    for variant in variants:
        pattern = r"(?<![\d-])" + re.escape(variant) + r"(?!\d)"
        if re.search(pattern, text):
            return True
    return False


def minimal_static_review(report: str, facts: str) -> List[str]:
    """Проверка без модели: пусто, нет разделов, заглушка, пропала разница из кода."""
    issues: List[str] = []
    text = report.strip()
    lowered = text.casefold()

    if len(text) < 200:
        issues.append("Отчёт слишком короткий (меньше 200 символов)")
    if text.startswith("```"):
        issues.append("Отчёт обёрнут в code fence")
    if not re.search(r"(?m)^#{1,3} ", text):
        issues.append("Нет markdown-заголовков")

    for snippet in REQUIRED_SNIPPETS:
        if snippet not in lowered:
            issues.append(f"Нет обязательного раздела (ищем «{snippet}»)")

    for marker in ("todo", "lorem ipsum", "[вставить]", "<placeholder>"):
        if marker in lowered:
            issues.append(f"Похоже на заглушку: {marker}")

    for number in expected_diff_numbers(facts):
        if not number_in_text(number, text):
            issues.append(
                f"В отчёте нет разницы {number}, хотя её уже посчитал код. "
                "Не заменяй это число другим."
            )
    return issues


def ensure_facts_visible(report: str, facts: str) -> str:
    """Если модель потеряла число, дописываем машинный блок в конец файла.

    Текст модели при этом не переписываем молча: в логе останется предупреждение.
    """
    missing = [number for number in expected_diff_numbers(facts) if not number_in_text(number, report)]
    if not missing:
        return report
    logger.warning(
        "Модель не перенесла разницы %s. Дописываю блок, посчитанный кодом.",
        ", ".join(missing),
    )
    appendix = (
        "\n\n## Числа, посчитанные кодом\n\n"
        "Этот блок добавлен программой. Числа здесь не от модели.\n\n"
        f"{facts}\n"
    )
    return report.rstrip() + appendix


def _write(path: Path, content: str) -> None:
    if path.exists():
        logger.info("Перезаписываю %s", path.name)
    path.write_text(content, encoding="utf-8")


def run_chain(task: str, out_dir: Path) -> Path:
    setup_logger()
    task = task.strip()
    if not task:
        raise RuntimeError("Пустое описание задачи")
    if len(task) > 20000:
        logger.warning(
            "Описание длинное (%s символов). Модель может не увидеть конец текста.",
            len(task),
        )

    model_name = os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini"
    logger.info("Модель: %s", model_name)

    # Два режима одного клиента: JSON для первых звеньев, текст для отчёта и ревью.
    llm_json = get_llm(json_mode=True)
    llm_text = get_llm(json_mode=False)

    analysis_chain = build_analysis_chain(llm_json)
    tools_chain = build_tools_chain(llm_json)
    report_chain = build_report_chain(llm_text)
    review_chain = build_review_chain(llm_text)

    # 1. Анализ
    started = time.perf_counter()
    logger.info("Шаг 1/4: анализ задачи")
    spec = invoke_json(
        llm_json,
        analysis_chain,
        {"task": task},
        "Описание сверки:\n{task}\nВерни JSON спецификации.",
    )
    logger.info(
        "Анализ готов за %.1f с: источники=%s, период=%s, ключ=%s, строк с цифрами=%s",
        time.perf_counter() - started,
        spec.get("sources"),
        spec.get("period") or "не указан",
        spec.get("match_key"),
        len(spec.get("known_figures") or []),
    )

    # Числа фиксируем до генерации текста, чтобы модель не «пересчитала» их по-своему.
    facts = build_calculated_facts(spec)
    logger.info("Арифметика кодом:\n%s", facts)

    # 2. Инструменты
    started = time.perf_counter()
    logger.info("Шаг 2/4: подбор инструментов")
    spec_json = json.dumps(spec, ensure_ascii=False)
    tools = invoke_json(
        llm_json,
        tools_chain,
        {"spec_json": spec_json},
        "Спецификация сверки:\n{spec_json}\nВерни JSON инструментов.",
    )
    logger.info(
        "Инструменты готовы за %.1f с: libraries=%s, разрезы=%s, порог=%s",
        time.perf_counter() - started,
        tools.get("libraries"),
        tools.get("breakdowns"),
        tools.get("threshold_hours"),
    )
    tools_json = json.dumps(tools, ensure_ascii=False)

    # 3. Отчёт
    started = time.perf_counter()
    logger.info("Шаг 3/4: генерация отчёта")
    report = report_chain.invoke(
        {
            "task": task,
            "spec_json": spec_json,
            "tools_json": tools_json,
            "facts": facts,
        }
    )
    report = strip_code_fences(report)
    logger.info(
        "Черновик готов за %.1f с, символов: %s",
        time.perf_counter() - started,
        len(report),
    )

    # 4. Проверка. Модель зовём только при замечаниях — так дешевле и предсказуемее.
    started = time.perf_counter()
    logger.info("Шаг 4/4: проверка")
    issues = minimal_static_review(report, facts)
    if issues:
        logger.info("Локальная проверка: %s", "; ".join(issues))
        fixed = review_chain.invoke(
            {
                "issues": "\n".join(issues),
                "task": task,
                "facts": facts,
                "report": report,
            }
        )
        fixed = strip_code_fences(fixed)
        fixed_issues = minimal_static_review(fixed, facts)
        if fixed and len(fixed_issues) < len(issues):
            logger.info(
                "Ревью уменьшило замечания: было %s, стало %s",
                len(issues),
                len(fixed_issues),
            )
            report = fixed
            issues = fixed_issues
        else:
            logger.warning("Ревью не улучшило черновик, оставляю исходный текст модели")
    else:
        logger.info("Локальная проверка замечаний не нашла, ревью-модель не вызываю")

    report = ensure_facts_visible(report, facts)
    final_issues = minimal_static_review(report, facts)
    if final_issues:
        print("Внимание: после проверки остались замечания:")
        for item in final_issues:
            print(f"- {item}")
    logger.info("Проверка заняла %.1f с", time.perf_counter() - started)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"report_{slugify(task)[:40]}"
    analysis_path = out_dir / f"{stem}.analysis.json"
    tools_path = out_dir / f"{stem}.tools.json"
    facts_path = out_dir / f"{stem}.facts.txt"
    report_path = out_dir / f"{stem}.md"

    _write(analysis_path, json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
    _write(tools_path, json.dumps(tools, ensure_ascii=False, indent=2) + "\n")
    _write(facts_path, facts + "\n")
    if not report.endswith("\n"):
        report += "\n"
    _write(report_path, report)

    logger.info("Спецификация: %s", analysis_path.resolve())
    logger.info("Инструменты: %s", tools_path.resolve())
    logger.info("Числа: %s", facts_path.resolve())
    logger.info("Отчёт: %s", report_path.resolve())
    return report_path


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    load_dotenv()
    setup_logger()

    parser = argparse.ArgumentParser(
        description="Цепочка LangChain: отчёт о расхождениях часов по текстовому описанию сверки.",
    )
    parser.add_argument(
        "task",
        type=str,
        help="Текстовое описание сверки (что с чем сравниваем и какие цифры уже есть)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=".",
        help="Куда положить отчёт и промежуточные JSON (по умолчанию текущая папка)",
    )
    args = parser.parse_args(argv)

    try:
        out_file = run_chain(args.task, Path(args.out_dir))
    except Exception as exc:
        logger.exception("Цепочка остановилась")
        print(f"Ошибка: {exc}")
        return 1

    print(str(out_file.resolve()))
    return 0


if __name__ == "__main__":
    # Пример:
    # python script.py "Сверь часы за март: в 1С у Иванова по проекту А 120 часов, в табеле заказчика 96"
    sys.exit(main())
