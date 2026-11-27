"""Daryn.online AI Evaluator — MVP backend (FastAPI + Pydantic v2).

Serves the single-page demo (index.html), the demo configuration
(GET /v1/config: exam formats, subject profiles, rubrics, sample library)
and a mocked ML endpoint POST /v1/evaluate that scores a student's written
answer (KZ / RU) against a 5-criteria rubric adapted to the exam format and
ENT subject. All "model" output is deterministic mock data.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator, model_validator

BASE_DIR = Path(__file__).resolve().parent

ExamType = Literal["ent_extended", "nis_bil_essay", "olympiad_subject"]
Subject = Literal[
    "kz_history", "world_history", "kazakh_lit", "russian_lit", "biology",
    "chemistry", "physics", "geography", "law", "informatics",
]
ErrType = Literal["spelling", "grammar", "punctuation", "style", "terminology"]

app = FastAPI(
    title="Daryn.online AI Evaluator",
    description="Automated grading & feedback for student written answers (KZ/RU). Demo backend with mocked ML.",
    version="0.3.0-demo",
)

# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class EvaluateRequest(BaseModel):
    text: str = Field(..., max_length=10_000, description="Student's written answer")
    exam_type: ExamType = "ent_extended"
    subject: Subject = "kz_history"
    weights: dict[str, int] | None = Field(
        default=None,
        description="Optional custom rubric weights: criterion id -> max points (each 1..30, total 10..100)",
    )

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v

    @model_validator(mode="after")
    def _check_weights(self) -> "EvaluateRequest":
        if self.weights is None:
            return self
        ids = {cid for cid, _, _ in RUBRIC_BASE[SUBJECTS[self.subject]["family"]]}
        if set(self.weights) != ids:
            raise ValueError(f"weights must contain exactly these criteria: {sorted(ids)}")
        if any(not 1 <= w <= 30 for w in self.weights.values()):
            raise ValueError("each weight must be between 1 and 30")
        if not 10 <= sum(self.weights.values()) <= 100:
            raise ValueError("total of weights must be between 10 and 100")
        return self


class LanguageDetection(BaseModel):
    confidence: float
    script: str
    kz_specific_chars: list[str]
    kz_char_count: int


class CriterionScore(BaseModel):
    id: str
    name: str
    description: str
    weight_percent: int
    key: bool
    score: int
    max_score: int
    comment: str


class Rubric(BaseModel):
    max_score: int
    total_score: int
    percent: int
    custom_weights: bool
    criteria: list[CriterionScore]


class Originality(BaseModel):
    originality_percent: int
    ai_generated_probability: int
    risk_level: Literal["low", "medium", "high"]
    risk_label: str
    matched_sources: list[dict]


class ErrorSpan(BaseModel):
    id: str
    start: int
    end: int
    text: str
    type: ErrType
    type_label: str
    severity: Literal["error", "suggestion"]
    criterion: str
    suggestion: str
    message: str
    explanation: str


class Feedback(BaseModel):
    summary: str
    strengths: list[str]
    recommendations: list[str]


class StageTiming(BaseModel):
    stage: str
    ms: int


class Metrics(BaseModel):
    endpoint: str
    method: str
    http_status: int
    latency_ms: int
    sla_ms: int
    sla_met: bool
    data_residency: str
    region: str
    model: str
    input_chars: int
    input_tokens: int
    output_tokens: int
    simulated: bool
    stages: list[StageTiming]


class EvaluateResponse(BaseModel):
    request_id: str
    status: Literal["completed"]
    created_at: str
    lang: Literal["kz", "ru"]
    language_detection: LanguageDetection
    exam_type: ExamType
    exam_type_label: str
    subject: Subject
    subject_label: str
    sample_id: str | None
    rubric: Rubric
    originality: Originality
    errors: list[ErrorSpan]
    feedback: Feedback
    metrics: Metrics


# --------------------------------------------------------------------------- #
# Formats, profiles and rubrics
# --------------------------------------------------------------------------- #

FORMATS: dict[str, dict] = {
    "ent_extended": {
        "label": "ЕНТ — Развёрнутый ответ",
        "title": "ЕНТ — Развёрнутый ответ",
        "focus": "Аргументация и фактология",
        "icon": "landmark",
    },
    "nis_bil_essay": {
        "label": "НИШ / БИЛ — Творческое эссе",
        "title": "НИШ / БИЛ — Творческое эссе",
        "focus": "Структура, стиль и оригинальность",
        "icon": "feather",
    },
    "olympiad_subject": {
        "label": "Олимпиада / Дарын — Предметный разбор",
        "title": "Олимпиада / Дарын — Предметный разбор",
        "focus": "Глубина анализа и терминология",
        "icon": "trophy",
    },
}

# Rubric families: base criteria sets shared by several ENT subjects.
FAMILIES: dict[str, dict] = {
    "humanities": {"emphasis": "Тезис и аргументация, богатство лексики"},
    "history": {"emphasis": "Фактология и причинно-следственные связи"},
    "science": {"emphasis": "Терминологическая точность и логика вывода"},
}

# All individual ENT subjects. Subjects of one family share base criteria but keep their own
# names/descriptions (overrides), so methodologists can pick any specific subject.
SUBJECTS: dict[str, dict] = {
    "kz_history": {
        "label": "История Казахстана", "family": "history", "icon": "scroll-text",
        "hint": "Ханства, реформы, ключевые личности и даты истории РК",
        "overrides": {
            "facts": {"description": "Даты, правители, события и памятники истории Казахстана"},
            "lexicon": {"description": "Историческая терминология (хандық, жарғы, би, жүз) и стиль"},
        },
    },
    "world_history": {
        "label": "Всемирная история", "family": "history", "icon": "globe",
        "hint": "Цивилизации, эпохи, события и личности всемирной истории",
        "overrides": {
            "facts": {"description": "Даты, цивилизации, личности и события всемирной истории"},
            "argumentation": {"description": "Причины, ход и последствия; сопоставление эпох и регионов"},
        },
    },
    "kazakh_lit": {
        "label": "Казахский язык и литература", "family": "humanities", "icon": "book-open",
        "hint": "Эссе и разборы по казахскому языку и литературе",
        "overrides": {
            "thesis": {"description": "Тезис и доводы с опорой на произведения казахской литературы и личный опыт"},
            "literacy": {"description": "Орфография, пунктуация и грамматика казахского языка"},
            "lexicon": {"description": "Богатство казахской лексики, фразеологизмы, стилистическая уместность"},
        },
    },
    "russian_lit": {
        "label": "Русский язык и литература", "family": "humanities", "icon": "pen-line",
        "hint": "Сочинение-рассуждение и анализ художественного текста",
        "overrides": {
            "thesis": {"description": "Тезис и доводы с опорой на художественный текст: цитаты, образы, сюжет"},
            "literacy": {"description": "Орфография, пунктуация и грамматика русского языка"},
            "lexicon": {"description": "Богатство русской лексики, литературоведческие термины, стиль"},
        },
    },
    "biology": {
        "label": "Биология", "family": "science", "icon": "dna",
        "hint": "Процессы жизнедеятельности, клетка, организм, экосистемы",
        "overrides": {
            "terminology": {"description": "Биологические термины: органоиды, процессы, молекулы, таксоны"},
            "completeness": {"description": "Учтены уровни организации, механизмы и примеры из живой природы"},
        },
    },
    "chemistry": {
        "label": "Химия", "family": "science", "icon": "flask-conical",
        "hint": "Вещества, реакции, строение и свойства",
        "overrides": {
            "terminology": {"description": "Химические термины, формулы и названия веществ по номенклатуре"},
            "logic": {"description": "Связь «строение → свойства → реакции», верные уравнения реакций"},
            "completeness": {"description": "Условия протекания реакций, расчёты и примеры"},
        },
    },
    "physics": {
        "label": "Физика", "family": "science", "icon": "atom",
        "hint": "Качественные задачи и объяснение явлений",
        "overrides": {
            "terminology": {"description": "Физические величины, единицы СИ и законы без бытовых подмен («вес» вместо «плотность»)"},
            "logic": {"description": "Цепочка «явление → закон → вывод»"},
            "completeness": {"description": "Числовые значения, формулы и условия применимости"},
        },
    },
    "geography": {
        "label": "География", "family": "science", "icon": "map",
        "hint": "Природные и социально-экономические процессы",
        "overrides": {
            "terminology": {"description": "Географические понятия, названия объектов и показатели"},
            "logic": {"description": "Причинно-следственные связи природных и социально-экономических процессов"},
            "completeness": {"description": "Примеры регионов, статистические данные, привязка к карте"},
        },
    },
    "law": {
        "label": "Основы права", "family": "history", "icon": "scale",
        "hint": "Нормы права, права и обязанности, правоотношения",
        "overrides": {
            "facts": {"name": "Нормы права и фактология", "description": "Верные ссылки на нормы, законы и правовые понятия"},
            "argumentation": {"name": "Правовая аргументация", "description": "Применение нормы к ситуации, выводы о правах и обязанностях"},
            "lexicon": {"name": "Правовая терминология и стиль", "description": "Точные юридические термины и официально-деловой стиль"},
        },
    },
    "informatics": {
        "label": "Информатика", "family": "science", "icon": "cpu",
        "hint": "Алгоритмы, данные, сети и информационная безопасность",
        "overrides": {
            "terminology": {"description": "Термины информатики: алгоритм, структура данных, протокол, шифрование"},
            "logic": {"name": "Логика алгоритма и вывода", "description": "Корректная последовательность шагов и обоснование результата"},
            "completeness": {"description": "Граничные случаи, оценка сложности, примеры входных данных"},
        },
    },
}

# (id, name, description) in display order
RUBRIC_BASE: dict[str, list[tuple[str, str, str]]] = {
    "humanities": [
        ("relevance", "Соответствие теме", "Тема раскрыта, ответ прямо отвечает на поставленный вопрос"),
        ("thesis", "Тезис и аргументация", "Чёткий тезис, подкреплённый доводами и примерами из текста или опыта"),
        ("structure", "Композиция и логика", "Вступление, основная часть и вывод; связность абзацев"),
        ("literacy", "Грамотность", "Орфография, пунктуация и грамматика"),
        ("lexicon", "Богатство лексики", "Разнообразие, точность и стилистическая уместность слов"),
    ],
    "history": [
        ("relevance", "Соответствие вопросу", "Ответ раскрывает именно заданный исторический вопрос"),
        ("facts", "Фактология и хронология", "Точность дат, имён, событий и исторических понятий"),
        ("argumentation", "Причинно-следственные связи", "Объяснение причин, хода и последствий событий"),
        ("literacy", "Грамотность", "Орфография, пунктуация и грамматика"),
        ("lexicon", "Историческая терминология и стиль", "Уместные термины, научно-публицистический стиль"),
    ],
    "science": [
        ("relevance", "Соответствие вопросу", "Ответ объясняет именно заданное явление или процесс"),
        ("terminology", "Терминологическая точность", "Корректные научные термины и величины, отсутствие бытовых подмен"),
        ("logic", "Логика вывода", "Последовательная цепочка «причина → механизм → следствие»"),
        ("completeness", "Полнота объяснения", "Учтены ключевые факторы, количественные данные и примеры"),
        ("literacy", "Грамотность изложения", "Орфография, пунктуация и грамматика"),
    ],
}

# Max points per criterion (weights). Always sums to 50.
RUBRIC_WEIGHTS: dict[str, dict[str, list[int]]] = {
    "humanities": {
        "ent_extended": [8, 14, 10, 10, 8],
        "nis_bil_essay": [8, 10, 10, 8, 14],
        "olympiad_subject": [8, 12, 12, 8, 10],
    },
    "history": {
        "ent_extended": [8, 14, 12, 8, 8],
        "nis_bil_essay": [8, 10, 12, 8, 12],
        "olympiad_subject": [6, 14, 14, 6, 10],
    },
    "science": {
        "ent_extended": [8, 12, 12, 10, 8],
        "nis_bil_essay": [8, 10, 10, 12, 10],
        "olympiad_subject": [6, 14, 14, 10, 6],
    },
}


def rubric_definition(subject: str, exam_type: str, weights: dict[str, int] | None = None) -> list[dict]:
    """5 criteria for a subject + exam format; optional custom weights (criterion id -> max points)."""
    meta = SUBJECTS[subject]
    base = RUBRIC_BASE[meta["family"]]
    pts = [weights[cid] for cid, _, _ in base] if weights else RUBRIC_WEIGHTS[meta["family"]][exam_type]
    total = sum(pts)
    key_threshold = sorted(pts, reverse=True)[1]  # the two heaviest criteria are "key"
    varied = len(set(pts)) > 1
    out = []
    for (cid, name, desc), w in zip(base, pts):
        ov = meta["overrides"].get(cid, {})
        out.append(
            {
                "id": cid,
                "name": ov.get("name", name),
                "description": ov.get("description", desc),
                "max_score": w,
                "weight_percent": round(w / total * 100),
                "key": varied and w >= key_threshold,
            }
        )
    return out


# --------------------------------------------------------------------------- #
# Language detection
# --------------------------------------------------------------------------- #

# ә ғ қ ң ө ұ ү һ і  — letters that exist in Kazakh Cyrillic but not in Russian
KZ_LETTERS = "әғқңөұүһі"
KZ_SET = set(KZ_LETTERS) | set(KZ_LETTERS.upper())


def detect_language(text: str) -> tuple[Literal["kz", "ru"], LanguageDetection]:
    found = [c for c in text if c in KZ_SET]
    letters = sum(1 for c in text if c.isalpha()) or 1
    if found:
        lang: Literal["kz", "ru"] = "kz"
        confidence = min(0.99, 0.91 + (len(found) / letters) * 1.5)
    else:
        lang = "ru"
        confidence = 0.98
    info = LanguageDetection(
        confidence=round(confidence, 2),
        script="Cyrillic",
        kz_specific_chars=sorted({c.lower() for c in found}),
        kz_char_count=len(found),
    )
    return lang, info


# --------------------------------------------------------------------------- #
# Mock error detector (dictionary of typical mistakes, matched with regexes)
# --------------------------------------------------------------------------- #

TYPE_LABELS = {
    "spelling": "Орфография",
    "grammar": "Грамматика",
    "punctuation": "Пунктуация",
    "style": "Стиль",
    "terminology": "Терминология",
}

# Which rubric criterion an error type lowers, per profile.
TYPE_CRITERION: dict[str, dict[str, str]] = {
    "humanities": {"spelling": "literacy", "grammar": "literacy", "punctuation": "literacy", "style": "lexicon", "terminology": "lexicon"},
    "history": {"spelling": "literacy", "grammar": "literacy", "punctuation": "literacy", "style": "lexicon", "terminology": "lexicon"},
    "science": {"spelling": "literacy", "grammar": "literacy", "punctuation": "literacy", "style": "literacy", "terminology": "terminology"},
}


def _case(src: str, repl: str) -> str:
    return repl[:1].upper() + repl[1:] if src[:1].isupper() else repl


Rule = tuple[str, str, Callable[[re.Match], str], str]  # pattern, type, suggest(m), explanation

RULES: dict[str, list[Rule]] = {
    "ru": [
        # --- spelling -------------------------------------------------------
        (
            r"\bвыбарасыва\w*",
            "spelling",
            lambda m: m.group(0).replace("выбарасыва", "выбрасыва"),
            "Лишняя гласная «а» в корне. Проверочное слово — «бросать».",
        ),
        (
            r"\bбереч\b",
            "spelling",
            lambda m: _case(m.group(0), "беречь"),
            "Мягкий знак пишется после шипящих в неопределённой форме глагола.",
        ),
        (
            r"\bне смотря на\b",
            "spelling",
            lambda m: "несмотря на",
            "Производный предлог «несмотря на» пишется слитно. Раздельно пишется деепричастие с «не»: «не смотря в окно».",
        ),
        (
            r"\bв течении\b",
            "spelling",
            lambda m: "в течение",
            "Производный предлог «в течение» (чего? — веков, года) пишется с «е» на конце. «В течении» — предложный падеж существительного («в течении реки»).",
        ),
        (
            r"\bв следствии\b",
            "spelling",
            lambda m: "вследствие",
            "Производный предлог «вследствие» (= из-за) пишется слитно и оканчивается на «-е».",
        ),
        (r"\bвообщем\b", "spelling", lambda m: "в общем", "Вводное сочетание пишется раздельно."),
        (r"\bсдесь\b", "spelling", lambda m: "здесь", "Приставка с- не пишется перед наречием «здесь»."),
        (r"\bтоесть\b", "spelling", lambda m: "то есть", "Союз «то есть» пишется раздельно."),
        (r"\bбудующ(\w*)", "spelling", lambda m: "будущ" + m.group(1), "В корне «будущ-» нет буквы «у» после «д»."),
        # --- punctuation ----------------------------------------------------
        (
            r"\b(считаю|думаю|полагаю|уверен|знаю|верю) что\b",
            "punctuation",
            lambda m: f"{m.group(1)}, что",
            "Придаточная часть присоединяется союзом «что» — перед ним нужна запятая.",
        ),
        (
            r"\bв том что\b",
            "punctuation",
            lambda m: "в том, что",
            "Перед союзом «что» в сложноподчинённом предложении ставится запятая: «состоит в том, что…».",
        ),
        (
            r"\bБухара(?= стали)",
            "punctuation",
            lambda m: "Бухара,",
            "Оборот с «такие как» («такие как Самарканд и Бухара») выделяется запятыми с двух сторон — нужна закрывающая запятая.",
        ),
        (
            r"\bближнему, показывает\b",
            "punctuation",
            lambda m: "ближнему показывает",
            "Запятая между подлежащим («готовность помочь ближнему») и сказуемым («показывает») не ставится.",
        ),
        (
            r"\bобитатели, могут\b",
            "punctuation",
            lambda m: "обитатели могут",
            "Подлежащее («рыбы и другие обитатели») и сказуемое («могут пережить») не разделяются запятой.",
        ),
        # --- terminology / style -------------------------------------------
        (
            r"\bл[её]д был тяжелее воды\b",
            "terminology",
            lambda m: "плотность льда была больше плотности воды",
            "В физике плавание тел объясняют сравнением плотностей, а не «тяжестью» или «весом»: у льда плотность меньше, поэтому он плавает.",
        ),
        (
            r"\bочень (важн\w*|актуальн\w*|нужн\w*)",
            "style",
            lambda m: f"крайне {m.group(1)}",
            "Усилитель «очень» характерен для разговорной речи; в эссе уместнее «крайне», «чрезвычайно».",
        ),
        (r"\bщас\b", "style", lambda m: "сейчас", "Просторечие, недопустимо в письменной работе."),
    ],
    "kz": [
        # --- spelling -------------------------------------------------------
        (
            r"\bоймша\b",
            "spelling",
            lambda m: "ойымша",
            "Показатель принадлежности: «ой» + «-ым» + «-ша» → «ойымша» («по моему мнению»).",
        ),
        (
            r"\bбір тұтас\b",
            "spelling",
            lambda m: "біртұтас",
            "Сложное прилагательное «біртұтас» (цельный, единый) пишется слитно: біртұтас мемлекет, біртұтас жүйе.",
        ),
        (
            r"\bроль\b",
            "spelling",
            lambda m: "рөл",
            "В казахском языке слово «роль» пишется по закону сингармонизма как «рөл»: рөл атқару (играть роль).",
        ),
        (r"\bбірақта\b", "spelling", lambda m: "бірақ та", "Шылау «та» жазылады бөлек: бірақ та."),
        (r"\bжәнеде\b", "spelling", lambda m: "және де", "Шылау «де» жазылады бөлек: және де."),
        (
            r"\bсондықтанда\b",
            "spelling",
            lambda m: _case(m.group(0), "сондықтан да"),
            "Шылау «да» с предыдущим словом пишется раздельно: сондықтан да (поэтому).",
        ),
        # --- grammar --------------------------------------------------------
        (
            r"\bшығарадды\b",
            "grammar",
            lambda m: "шығарады",
            "Окончание сказуемого 3-го лица — «-ады» без лишнего «д»: шығарады.",
        ),
        (
            r"\bоқушыларды көмектес(\w*)",
            "grammar",
            lambda m: "оқушыларға көмектес" + m.group(1),
            "Глагол «көмектесу» управляет дательным падежом (барыс септік, кімге?): оқушыларға көмектеседі, а не винительным «оқушыларды».",
        ),
        # --- terminology ----------------------------------------------------
        (
            r"\bхлорафилл\w*",
            "terminology",
            lambda m: m.group(0).replace("хлорафилл", "хлорофилл"),
            "Термин «хлорофилл» (греч. chloros — зелёный + phyllon — лист) пишется с «о» в первом корне.",
        ),
        (
            r"\bоттек\b",
            "terminology",
            lambda m: "оттегі",
            "В действующей терминологии РК элемент O называется «оттегі» (кислород); используйте единый термин по всему тексту.",
        ),
        (
            r"\bинтелект\w*",
            "terminology",
            lambda m: m.group(0).replace("интелект", "интеллект"),
            "В слове «интеллект» (лат. intellectus) пишется двойное «лл»: жасанды интеллект.",
        ),
        # --- style ----------------------------------------------------------
        (
            r"\bөте маңызды\b",
            "style",
            lambda m: "аса маңызды",
            "В публицистическом стиле предпочтительнее «аса маңызды» (особо важно).",
        ),
        (
            r"\b(\w+) болып табылады\b",
            "style",
            lambda m: m.group(1),
            "Конструкция «болып табылады» — калька с русского «является». В казахском естественнее обычное именное сказуемое: «…мемлекеттілігінің бастауы».",
        ),
    ],
}


def find_errors(text: str, lang: str, family: str) -> list[ErrorSpan]:
    hits: list[tuple[int, int, str, str, str]] = []
    for pattern, etype, suggest, explanation in RULES[lang]:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            hits.append((m.start(), m.end(), etype, suggest(m), explanation))
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))

    crit_map = TYPE_CRITERION[family]
    errors: list[ErrorSpan] = []
    last_end = -1
    for start, end, etype, suggestion, explanation in hits:
        if start < last_end:  # skip overlaps
            continue
        last_end = end
        label = TYPE_LABELS[etype]
        errors.append(
            ErrorSpan(
                id=f"err_{len(errors) + 1}",
                start=start,
                end=end,
                text=text[start:end],
                type=etype,  # type: ignore[arg-type]
                type_label=label,
                severity="suggestion" if etype == "style" else "error",
                criterion=crit_map[etype],
                suggestion=suggestion,
                message=f"{label}: {suggestion}",
                explanation=explanation,
            )
        )
    return errors


# --------------------------------------------------------------------------- #
# Sample library — 6 realistic student answers (KZ / RU) across subjects
# --------------------------------------------------------------------------- #

SAMPLES: list[dict] = [
    {
        "id": "kz_history",
        "lang": "kz",
        "short": "Тарих",
        "topic": "Қазақ хандығының маңызы",
        "exam_type": "ent_extended",
        "subject": "kz_history",
        "text": (
            "Қазақ хандығы 1465 жылы Керей мен Жәнібек сұлтандардың бастамасымен құрылды. "
            "Бұл оқиға қазақ халқының бір тұтас мемлекетке бірігуіндегі басты қадам болды. "
            "Хандықтың құрылуы көшпелі тайпаларға өз жерін қорғауға және сауда жолдарын бақылауға мүмкіндік берді. "
            "Бұл жағдай өзара қақтығыстарды азайтып, халықтың бірлігін күшейтті.\n\n"
            "Қасым хан тұсында хандықтың аумағы кеңейіп, «Қасым ханның қасқа жолы» атты заңдар жинағы қабылданды. "
            "Тәуке хан билік құрған кезде «Жеті жарғы» құқықтық жүйенің негізіне айналды. "
            "Бұл құжат мемлекеттің ішкі тұрақтылығын сақтауда үлкен роль атқарды. "
            "Сонымен қатар хандық көрші елдермен дипломатиялық байланыс орнатты. "
            "Бұл тарихи тәжірибе бүгінгі ұрпаққа ұлттық құндылықтарды қастерлеуді үйретеді.\n\n"
            "Қорытындылай келе, Қазақ хандығы – қазақ мемлекеттілігінің бастауы болып табылады. "
            "Ол бүгінгі тәуелсіз Қазақстанның тарихи негізін қалады."
        ),
        "scores": {"relevance": 7, "facts": 11, "argumentation": 9, "literacy": 5, "lexicon": 6},
        "originality": 96,
        "ai": 4,
        "summary": "Развёрнутый ответ по истории РК: чётко выстроены хронология и правовая часть; оценку снижают отсутствие дат правления и языковые замечания.",
        "comments": {
            "relevance": "Ответ прямо раскрывает значение Казахского ханства и роль его основателей.",
            "facts": "Названы дата 1465 г., Керей и Жәнібек, Қасым хан, «Жеті жарғы»; не хватает дат правления Қасым хана и Тәуке хана.",
            "argumentation": "Значение ханства обосновано через территорию, законы и стабильность, но связи «причина → следствие» обозначены кратко.",
            "literacy": "Три замечания: слитное «біртұтас», адаптация слова «рөл» и калька «болып табылады».",
            "lexicon": "Исторические термины («хандық», «жарғы», «мемлекеттілік») использованы уместно; встречается русская калька.",
        },
        "strengths": [
            "Чёткая хронологическая структура: создание → расцвет → итог.",
            "Верно названы ключевые правители и памятники права.",
            "Вывод связывает ханство с современным независимым Казахстаном.",
        ],
        "recommendations": [
            "Добавьте даты правления Қасым хана и Тәуке хана и назовите территории ханства.",
            "Раскройте влияние «Жеті жарғы» на жизнь обычных людей — приведите пример.",
            "Избегайте калек с русского: вместо «болып табылады» используйте именное сказуемое.",
            "Повторите слитное написание сложных прилагательных с «бір-» (біртұтас, бірыңғай).",
        ],
    },
    {
        "id": "ru_history",
        "lang": "ru",
        "short": "История",
        "topic": "Великий Шёлковый путь",
        "exam_type": "ent_extended",
        "subject": "world_history",
        "text": (
            "Великий шёлковый путь — это сеть торговых маршрутов, которая связывала Китай со Средиземноморьем более полутора тысяч лет. "
            "По ней перевозили не только шёлк, но и специи, бумагу, фарфор и драгоценные камни.\n\n"
            "Главное значение пути заключалось в обмене идеями. Вместе с купцами по дорогам путешествовали учёные, миссионеры и ремесленники. "
            "Благодаря им в Европу пришли китайское изобретение бумаги и порох, а на Восток — достижения арабской математики и астрономии. "
            "Буддизм, ислам и христианство также распространялись по этим маршрутам, поэтому города на пути, такие как Самарканд и Бухара стали центрами многокультурного общения.\n\n"
            "Я считаю что Шёлковый путь был первым примером глобализации. "
            "Он показал, что торговля сближает народы и в течении веков способствовала развитию цивилизаций."
        ),
        "scores": {"relevance": 8, "facts": 12, "argumentation": 11, "literacy": 5, "lexicon": 6},
        "originality": 92,
        "ai": 8,
        "summary": "Хорошо раскрыта тема культурного обмена; сильная аргументация, оценку снижают пунктуационные ошибки и отсутствие датировки.",
        "comments": {
            "relevance": "Тема раскрыта полностью: назначение пути, товары и обмен идеями.",
            "facts": "Названы товары, религии и города (Самарканд, Бухара); нет конкретных дат и названий ветвей пути.",
            "argumentation": "Вывод о «первой глобализации» подкреплён примерами обмена изобретениями и религиями.",
            "literacy": "Три ошибки: запятая перед «что», закрывающая запятая в обороте «такие как…», написание «в течение».",
            "lexicon": "Лексика нейтральна и точна; можно добавить термины («караван-сарай», «транзитная торговля»).",
        },
        "strengths": [
            "Логичная композиция: определение → значение → вывод.",
            "Хороший баланс экономических и культурных фактов.",
            "Собственная позиция сформулирована чётко.",
        ],
        "recommendations": [
            "Добавьте хронологию (например, II в. до н. э. — формирование пути) и ключевые ветви маршрута.",
            "Укажите роль городов Казахстана на пути: Отрар, Тараз, Туркестан.",
            "Повторите обособление оборотов с «такие как» и запятую перед союзом «что».",
        ],
    },
    {
        "id": "kz_bio",
        "lang": "kz",
        "short": "Биология",
        "topic": "Фотосинтез және жасушалық тыныс алу",
        "exam_type": "olympiad_subject",
        "subject": "biology",
        "text": (
            "Фотосинтез – жасыл өсімдіктердің жарық энергиясын пайдаланып, бейорганикалық заттардан органикалық зат түзетін процесі. "
            "Ол хлоропластарда жүреді, ал жарықты сіңіретін негізгі пигмент – хлорафилл. "
            "Жарық фазасында су ыдырап, оттек бөлінеді және АТФ синтезделеді. Қараңғы фазада көмірқышқыл газы глюкозаға айналады. "
            "Нәтижесінде өсімдік өзіне қажетті қоректік заттарды өзі синтездейді.\n\n"
            "Жасушалық тыныс алу керісінше митохондрияларда өтеді. "
            "Бұл процесте глюкоза оттегінің қатысуымен тотығып, су мен көмірқышқыл газына ыдырайды, ал бөлінген энергия АТФ молекулаларында жинақталады. "
            "Екі процесс те жасушадағы энергия алмасуының негізін құрайды, сондықтан оларды бөлек қарастыруға болмайды. "
            "Сондықтанда фотосинтез бен тыныс алу бір-бірін толықтырып тұратын процестер болып саналады. "
            "Фотосинтез арқылы атмосфера оттегімен байыса, тыныс алу арқылы тірі ағза қажетті энергияны алады."
        ),
        "scores": {"relevance": 5, "terminology": 10, "logic": 8, "completeness": 7, "literacy": 4},
        "originality": 97,
        "ai": 3,
        "summary": "Содержательный ответ по биологии: верна общая схема процессов; снижают оценку ошибки в терминах и неполнота объяснения тёмновой фазы.",
        "comments": {
            "relevance": "Ответ охватывает оба процесса и показывает их взаимосвязь.",
            "terminology": "Верно использованы «хлоропласт», «АТФ», «жарық фазасы», но неверно написаны «хлорофилл» и «оттегі».",
            "logic": "Цепочка «свет → АТФ → глюкоза → дыхание» выстроена верно; не объяснены фотолиз воды и роль НАДФ·Н.",
            "completeness": "Нет суммарных уравнений процессов и упоминания гликолиза в цитоплазме.",
            "literacy": "Три замечания: «хлорафилл», «оттек» и раздельное «сондықтан да»; в целом текст читается связно.",
        },
        "strengths": [
            "Верно описаны оба процесса и их противоположность по газообмену.",
            "Грамотно использованы термины: хлоропласт, митохондрия, АТФ, глюкоза.",
            "Показана взаимосвязь фотосинтеза и дыхания на уровне атмосферы.",
        ],
        "recommendations": [
            "Запишите суммарные уравнения фотосинтеза и дыхания и сопоставьте их.",
            "Объясните фотолиз воды и роль НАДФ·Н в тёмновой фазе (цикл Кальвина).",
            "Проверьте написание терминов: хлорофилл, оттегі.",
            "Добавьте, что растения тоже дышат — в митохондриях, в том числе ночью.",
        ],
    },
    {
        "id": "ru_physics",
        "lang": "ru",
        "short": "Физика",
        "topic": "Почему лёд плавает на воде",
        "exam_type": "olympiad_subject",
        "subject": "physics",
        "text": (
            "Лёд плавает на поверхности воды, потому что его плотность меньше плотности жидкой воды. "
            "При замерзании молекулы воды выстраиваются в кристаллическую решётку с большим количеством пустот, "
            "поэтому объём льда увеличивается примерно на девять процентов, а плотность падает с 1000 до 917 кг/м³.\n\n"
            "Особенность воды состоит в том что её максимальная плотность наблюдается при температуре +4 °C, а не при 0 °C. "
            "Зимой охлаждённые верхние слои водоёма опускаются вниз, но когда температура поверхности становится ниже четырёх градусов, "
            "вода перестаёт тонуть и остаётся наверху. Образовавшийся лёд служит теплоизолятором и не даёт водоёму промёрзнуть до дна. "
            "Благодаря этому рыбы и другие обитатели, могут пережить зиму у дна, где температура держится около +4 °C.\n\n"
            "Если бы лёд был тяжелее воды, водоёмы промерзали бы полностью, и жизнь в них была бы невозможна."
        ),
        "scores": {"relevance": 6, "terminology": 11, "logic": 12, "completeness": 8, "literacy": 3},
        "originality": 95,
        "ai": 5,
        "summary": "Сильное качественное объяснение с числовыми данными; замечания — по терминологии («тяжелее» вместо сравнения плотностей) и пунктуации.",
        "comments": {
            "relevance": "Ответ напрямую объясняет, почему лёд плавает и как это связано с жизнью водоёмов.",
            "terminology": "Корректны «плотность», «кристаллическая решётка», «теплоизолятор»; сравнение «тяжелее» нужно заменить сравнением плотностей.",
            "logic": "Цепочка «структура льда → плотность → расслоение воды → защита водоёма» выстроена последовательно и без разрывов.",
            "completeness": "Приведены 917 и 1000 кг/м³ и температура +4 °C; не упомянуты водородные связи.",
            "literacy": "Два пунктуационных замечания: запятая в «в том, что» и лишняя запятая между подлежащим и сказуемым.",
        },
        "strengths": [
            "Количественные данные (917 и 1000 кг/м³, +4 °C) подкрепляют вывод.",
            "Объяснение идёт от микроуровня к экологическому следствию.",
            "Есть контрфактический вывод «если бы лёд был тяжелее воды».",
        ],
        "recommendations": [
            "Объясняйте через плотность, а не «вес» или «тяжесть» — это строже с точки зрения физики.",
            "Добавьте роль водородных связей в строении льда.",
            "Не ставьте запятую между подлежащим и сказуемым; перед «что» запятая обязательна.",
        ],
    },
    {
        "id": "kz_essay",
        "lang": "kz",
        "short": "Эссе",
        "topic": "Жасанды интеллект және білім",
        "exam_type": "nis_bil_essay",
        "subject": "kazakh_lit",
        "text": (
            "Бүгінде жасанды интелект біздің өмірімізге терең еніп келеді. "
            "Мен оның оқуға қаншалықты әсер ететінін жиі байқаймын. "
            "Түнгі сағат екіде қиын есепті шеше алмай отырғанда, көмекші бағдарлама маған жол көрсетті, бірақта дайын жауапты бермеді. "
            "Сол сәтте мен технологияның мұғалімнің орнын баспайтынын, керісінше, оқушыларды көмектесетінін түсіндім.\n\n"
            "Қазақстанда цифрлық білім беру жылдам дамып келеді. Алыс ауылдағы оқушы да енді әлемдік білім көздеріне қол жеткізе алады. "
            "Дегенмен мұғалім мен оқушының тірі диалогын ешбір бағдарлама алмастыра алмайды. "
            "Алайда осы мүмкіндіктің қасында қауіп те бар: егер біз ойлауды машинаға тапсырып, өз ойымыздан бас тартсақ, шығармашылықтан айырыламыз.\n\n"
            "Менің ойымша, болашақтың мектебі технология мен адамдық қарым-қатынастың үйлесімінде құрылуы керек. "
            "Осы тепе-теңдікті сақтау – біздің ұрпақтың басты міндеті."
        ),
        "scores": {"relevance": 7, "thesis": 8, "structure": 9, "literacy": 5, "lexicon": 12},
        "originality": 91,
        "ai": 9,
        "summary": "Живое рефлексивное эссе с личным эпизодом и национальным контекстом; оценку снижают три языковых замечания и нехватка фактов.",
        "comments": {
            "relevance": "Тема «ИИ и образование в Казахстане» раскрыта через личный опыт и национальный контекст.",
            "thesis": "Позиция (ИИ помогает, но не заменяет учителя) ясна; аргументы опираются на личный пример, нет статистики.",
            "structure": "Есть завязка (личный эпизод), развитие и вывод; переходы между абзацами естественны.",
            "literacy": "Три замечания: термин «интеллект», раздельное «бірақ та» и управление глагола «көмектесу».",
            "lexicon": "Образный, живой язык, уместные метафоры и рефлексивные конструкции; лексика богаче среднего уровня.",
        },
        "strengths": [
            "Сильная личная завязка — эпизод с ночной задачей делает текст живым.",
            "Сбалансированная позиция: возможности и риски технологий.",
            "Уместный национальный контекст — доступ ученика из отдалённого села к цифровым ресурсам.",
        ],
        "recommendations": [
            "Добавьте 1–2 факта о цифровизации образования в РК, чтобы усилить аргументацию.",
            "Следите за управлением глаголов: көмектесу — барыс септік (кімге?).",
            "Проверьте написание терминов с двойными согласными: интеллект.",
        ],
    },
    {
        "id": "ru_literature",
        "lang": "ru",
        "short": "Литература",
        "topic": "Нравственный выбор и ответственность",
        "exam_type": "ent_extended",
        "subject": "russian_lit",
        "text": (
            "Нравственный выбор — это всегда испытание человека на прочность. "
            "Герой романа Ф. М. Достоевского «Преступление и наказание» Родион Раскольников убеждён, что имеет право переступить через закон ради «высокой» цели. "
            "Однако не смотря на логичность его теории, он оказывается не способен жить с совершённым убийством.\n\n"
            "Ответственность за поступок проявляется прежде всего в муках совести. "
            "Раскольников заболевает в следствии пережитого потрясения, пытается оправдаться, но внутренний голос не даёт ему покоя. "
            "Только встреча с Соней Мармеладовой помогает ему понять, что человек отвечает не только перед законом, но и перед собственной душой. "
            "Её готовность помочь ближнему, показывает истинную силу нравственного выбора.\n\n"
            "Таким образом, литература учит нас, что свобода без ответственности разрушительна. "
            "Выбирая между выгодой и совестью, мы определяем, каким человеком станем."
        ),
        "scores": {"relevance": 7, "thesis": 12, "structure": 8, "literacy": 6, "lexicon": 6},
        "originality": 88,
        "ai": 12,
        "summary": "Аргументативное эссе с чётким тезисом; оценку снижают отсутствие цитат и три орфографо-пунктуационные ошибки.",
        "comments": {
            "relevance": "Тема нравственного выбора раскрыта на материале романа «Преступление и наказание».",
            "thesis": "Тезис «свобода без ответственности разрушительна» чёток и подкреплён поступками героя; не хватает цитаты.",
            "structure": "Есть вступление, два аргументативных блока и вывод; второй абзац перегружен.",
            "literacy": "Три ошибки: «несмотря на» (слитно), «вследствие» и запятая между подлежащим и сказуемым.",
            "lexicon": "Литературоведческих терминов мало: используйте «внутренний конфликт», «теория Раскольникова», «духовное возрождение».",
        },
        "strengths": [
            "Чёткий тезис и вывод, совпадающие по смыслу.",
            "Уместно привлечён образ Сони Мармеладовой как нравственного противовеса герою.",
            "Выбор и ответственность связаны причинно-следственно.",
        ],
        "recommendations": [
            "Подкрепите аргумент точной цитатой из романа.",
            "Введите литературоведческие термины: «внутренний конфликт», «антитеза», «духовное возрождение».",
            "Повторите написание производных предлогов: несмотря на, вследствие.",
        ],
    },
]

for _s in SAMPLES:
    _s["words"] = len(re.findall(r"\w+", _s["text"]))
    _s["label"] = f"{_s['lang'].upper()} • {_s['short']}"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


SAMPLE_BY_TEXT = {_norm(s["text"]): s for s in SAMPLES}

# --------------------------------------------------------------------------- #
# Dynamic (custom text) scoring and feedback
# --------------------------------------------------------------------------- #

TIER_COMMENTS: dict[str, tuple[str, str, str]] = {
    "relevance": ("Ответ прямо раскрывает тему и заданный вопрос.", "Тема раскрыта частично, есть отклонения от вопроса.", "Ответ слабо связан с поставленным вопросом."),
    "thesis": ("Тезис сформулирован чётко и подкреплён доводами.", "Тезис есть, но доводов и примеров недостаточно.", "Позиция автора не сформулирована или не подкреплена."),
    "structure": ("Чёткая композиция: вступление, основная часть, вывод.", "Структура угадывается, но не хватает связок между частями.", "Композиция не прослеживается."),
    "facts": ("Факты, даты и имена приведены точно.", "Фактов достаточно, но не хватает дат и конкретики.", "Фактология скудна или содержит неточности."),
    "argumentation": ("Причинно-следственные связи выстроены убедительно.", "Аргументы приведены, но связи между ними выражены слабо.", "Выводы не подкреплены аргументами."),
    "terminology": ("Термины использованы точно и уместно.", "Основные термины есть, но встречаются неточности.", "Терминология отсутствует или применена неверно."),
    "logic": ("Вывод следует из предпосылок без пропусков.", "Логическая цепочка есть, но отдельные шаги не обоснованы.", "Логика рассуждения нарушена."),
    "completeness": ("Объяснение полное: учтены ключевые факторы.", "Объяснение неполное: не хватает ключевых звеньев.", "Объяснение поверхностное."),
    "lexicon": ("Богатая и точная лексика.", "Лексика достаточна, но есть повторы и разговорные обороты.", "Бедный словарный запас, много повторов."),
}

STRENGTH_BY_CRITERION = {
    "relevance": "Работа точно соответствует теме и вопросу.",
    "thesis": "Тезис подкреплён доводами.",
    "structure": "Логичная композиция: вступление, основная часть, вывод.",
    "facts": "Фактический материал приведён точно.",
    "argumentation": "Убедительные причинно-следственные связи.",
    "terminology": "Точное использование терминов.",
    "logic": "Последовательная логика вывода.",
    "completeness": "Объяснение достаточно полное.",
    "lexicon": "Богатая, уместная лексика.",
    "literacy": "Высокая грамотность изложения.",
}
RECOMMEND_BY_CRITERION = {
    "relevance": "Чётче свяжите каждый абзац с темой вопроса.",
    "thesis": "Сформулируйте тезис в начале и подкрепите его двумя-тремя аргументами.",
    "structure": "Разделите текст на вступление, основную часть и вывод, добавьте связки между абзацами.",
    "facts": "Добавьте точные даты, имена и события.",
    "argumentation": "Объясните причины и последствия, а не только перечисляйте факты.",
    "terminology": "Используйте точные научные термины вместо бытовых слов.",
    "logic": "Выстройте цепочку «причина → механизм → следствие» без пропусков.",
    "completeness": "Добавьте числовые данные, примеры и учтите дополнительные факторы.",
    "lexicon": "Замените повторы и разговорные слова синонимами книжного стиля.",
    "literacy": "Проверьте орфографию и пунктуацию — ошибки подсвечены в тексте.",
}

ID_FRAC: dict[str, Callable[[float, float], float]] = {
    "relevance": lambda d, u: 0.6 + 0.3 * d,
    "thesis": lambda d, u: 0.45 + 0.4 * d,
    "structure": lambda d, u: 0.45 + 0.4 * d,
    "facts": lambda d, u: 0.45 + 0.4 * d,
    "argumentation": lambda d, u: 0.45 + 0.4 * d,
    "terminology": lambda d, u: 0.5 + 0.35 * d,
    "logic": lambda d, u: 0.45 + 0.4 * d,
    "completeness": lambda d, u: 0.4 + 0.45 * d,
    "lexicon": lambda d, u: 0.5 + 0.3 * u,
    "literacy": lambda d, u: 1.0,
}


def dynamic_scores(text: str, errors: list[ErrorSpan], rubric: list[dict]) -> list[int]:
    tokens = re.findall(r"\w+", text.lower())
    words = len(tokens)
    depth = min(1.0, words / 120)
    uniq = min(1.0, len(set(tokens)) / max(words, 1))
    by_crit = Counter(e.criterion for e in errors)
    out: list[int] = []
    for c in rubric:
        frac = ID_FRAC[c["id"]](depth, uniq)
        if c["id"] == "literacy":
            frac = 1.0 - 0.15 * by_crit["literacy"]
        else:
            frac -= 0.1 * by_crit[c["id"]]
        frac = max(0.2, min(1.0, frac))
        out.append(max(1, min(c["max_score"], round(frac * c["max_score"]))))
    return out


def _literacy_comment(n: int) -> str:
    if n == 0:
        return "Орфографических, грамматических и пунктуационных ошибок не обнаружено."
    return f"Обнаружено замечаний: {n}. Они подсвечены в тексте — повторите соответствующие правила."


def tier_comment(cid: str, score: int, max_score: int, n_literacy: int) -> str:
    if cid == "literacy":
        return _literacy_comment(n_literacy)
    frac = score / max_score
    hi, mid, lo = TIER_COMMENTS[cid]
    return hi if frac >= 0.8 else mid if frac >= 0.55 else lo


def originality_scores(text: str) -> tuple[int, int]:
    h = int(hashlib.sha256(text.strip().encode()).hexdigest()[:8], 16)
    return 88 + h % 10, 3 + (h >> 8) % 9


def dynamic_feedback(lang: str, criteria: list[CriterionScore], errors: list[ErrorSpan]) -> Feedback:
    lang_name = "казахском" if lang == "kz" else "русском"
    total = sum(c.score for c in criteria)
    max_total = sum(c.max_score for c in criteria)
    summary = f"Работа написана на {lang_name} языке. Итог: {total} из {max_total} баллов."
    ranked = sorted(criteria, key=lambda c: c.score / c.max_score)
    weakest = ranked[0]
    if weakest.score / weakest.max_score < 0.8:
        summary += f" Слабее всего — критерий «{weakest.name}»."
    strengths = [STRENGTH_BY_CRITERION[c.id] for c in reversed(ranked) if c.score / c.max_score >= 0.75][:3]
    if not strengths:
        strengths = ["Видна попытка выразить собственную позицию."]
    recs = [RECOMMEND_BY_CRITERION[c.id] for c in ranked if c.score / c.max_score < 0.75][:4]
    if not recs:
        recs = ["Работа выполнена на высоком уровне — добавьте цитату или пример для максимального балла."]
    return Feedback(summary=summary, strengths=strengths, recommendations=recs)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def _index_html() -> str:
    return (BASE_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    return HTMLResponse(_index_html())


@app.get("/health", include_in_schema=False)
async def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/config")
async def config() -> dict:
    """Demo configuration: formats, ENT subjects, rubric matrix and sample library."""
    return {
        "formats": [{"id": k, **v} for k, v in FORMATS.items()],
        "subjects": [
            {
                "id": k,
                "label": v["label"],
                "family": v["family"],
                "icon": v["icon"],
                "hint": v["hint"],
                "emphasis": FAMILIES[v["family"]]["emphasis"],
            }
            for k, v in SUBJECTS.items()
        ],
        "rubrics": {subj: {f: rubric_definition(subj, f) for f in FORMATS} for subj in SUBJECTS},
        "samples": [
            {k: s[k] for k in ("id", "lang", "label", "short", "topic", "exam_type", "subject", "text", "words")}
            for s in SAMPLES
        ],
    }


@app.post("/v1/evaluate", response_model=EvaluateResponse)
async def evaluate(req: EvaluateRequest) -> EvaluateResponse:
    await asyncio.sleep(2.5)  # simulate ML processing

    text = req.text
    lang, lang_info = detect_language(text)
    family = SUBJECTS[req.subject]["family"]
    errors = find_errors(text, lang, family)
    rubric = rubric_definition(req.subject, req.exam_type, req.weights)
    default_pts = RUBRIC_WEIGHTS[family][req.exam_type]
    custom = bool(req.weights) and [c["max_score"] for c in rubric] != default_pts

    sample = SAMPLE_BY_TEXT.get(_norm(text))
    # A curated sample result applies to every subject of the same rubric family.
    preset = sample if sample and SUBJECTS[sample["subject"]]["family"] == family else None
    n_literacy = sum(1 for e in errors if e.criterion == "literacy")

    if preset:
        # Curated showcase result; if the user switched the exam format, points are rescaled to the new weights.
        base_max = {c["id"]: c["max_score"] for c in rubric_definition(preset["subject"], preset["exam_type"])}
        scores = [round(preset["scores"][c["id"]] / base_max[c["id"]] * c["max_score"]) for c in rubric]
        comments = [preset["comments"][c["id"]] for c in rubric]
        originality, ai_prob = preset["originality"], preset["ai"]
    else:
        scores = dynamic_scores(text, errors, rubric)
        comments = [tier_comment(c["id"], s, c["max_score"], n_literacy) for c, s in zip(rubric, scores)]
        originality, ai_prob = originality_scores(text)

    criteria = [CriterionScore(score=s, comment=cm, **c) for c, s, cm in zip(rubric, scores, comments)]
    total = sum(c.score for c in criteria)
    max_total = sum(c.max_score for c in criteria)

    if preset:
        feedback = Feedback(summary=preset["summary"], strengths=preset["strengths"], recommendations=preset["recommendations"])
    else:
        feedback = dynamic_feedback(lang, criteria, errors)

    risk = "low" if ai_prob < 10 else "medium" if ai_prob < 30 else "high"
    risk_label = {"low": "Низкий риск", "medium": "Умеренный риск", "high": "Высокий риск"}[risk]

    stages = [
        StageTiming(stage="language_detection", ms=120),
        StageTiming(stage="plagiarism_ai_detection", ms=480),
        StageTiming(stage="rubric_scoring", ms=920),
        StageTiming(stage="annotation", ms=330),
    ]
    latency_ms = sum(s.ms for s in stages)  # 1850 ms — simulated model latency

    return EvaluateResponse(
        request_id=f"eval_{uuid.uuid4().hex[:12]}",
        status="completed",
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        lang=lang,
        language_detection=lang_info,
        exam_type=req.exam_type,
        exam_type_label=FORMATS[req.exam_type]["label"],
        subject=req.subject,
        subject_label=SUBJECTS[req.subject]["label"],
        sample_id=sample["id"] if sample else None,
        rubric=Rubric(
            max_score=max_total,
            total_score=total,
            percent=round(total / max_total * 100),
            custom_weights=custom,
            criteria=criteria,
        ),
        originality=Originality(
            originality_percent=originality,
            ai_generated_probability=ai_prob,
            risk_level=risk,  # type: ignore[arg-type]
            risk_label=risk_label,
            matched_sources=[],
        ),
        errors=errors,
        feedback=feedback,
        metrics=Metrics(
            endpoint="/v1/evaluate",
            method="POST",
            http_status=200,
            latency_ms=latency_ms,
            sla_ms=30_000,
            sla_met=latency_ms < 30_000,
            data_residency="Kazakhstan GPU Cloud",
            region="kz-almaty-1",
            model="daryn-eval-kz-ru (demo mock)",
            input_chars=len(text),
            input_tokens=max(1, len(text) // 3),
            output_tokens=412,
            simulated=True,
            stages=stages,
        ),
    )
