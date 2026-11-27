"""Daryn.online AI Evaluator — MVP backend (FastAPI + Pydantic v2).

Serves the single-page demo (index.html) and a mocked ML endpoint
POST /v1/evaluate that scores a student's written answer (KZ / RU)
against a 5-criteria rubric. All "model" output is deterministic mock data.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Callable, Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent

ExamType = Literal["ent_essay", "nis_bil_creative", "open_question"]

app = FastAPI(
    title="Daryn.online AI Evaluator",
    description="Automated grading & feedback for student written answers (KZ/RU). Demo backend with mocked ML.",
    version="0.1.0-demo",
)

# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class EvaluateRequest(BaseModel):
    text: str = Field(..., max_length=10_000, description="Student's written answer")
    exam_type: ExamType = "ent_essay"

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class LanguageDetection(BaseModel):
    confidence: float
    script: str
    kz_specific_chars: list[str]
    kz_char_count: int


class CriterionScore(BaseModel):
    id: str
    name: str
    score: int
    max_score: int = 10
    comment: str


class Rubric(BaseModel):
    max_score: int
    total_score: int
    percent: int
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
    type: Literal["spelling", "grammar", "punctuation", "style"]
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
    rubric: Rubric
    originality: Originality
    errors: list[ErrorSpan]
    feedback: Feedback
    metrics: Metrics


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
}
TYPE_CRITERION = {
    "spelling": "literacy",
    "grammar": "literacy",
    "punctuation": "literacy",
    "style": "lexicon",
}


def _case(src: str, repl: str) -> str:
    return repl[:1].upper() + repl[1:] if src[:1].isupper() else repl


Rule = tuple[str, str, Callable[[re.Match], str], str]  # pattern, type, suggest(m), explanation

RULES: dict[str, list[Rule]] = {
    "ru": [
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
            r"\b(считаю|думаю|полагаю|уверен|знаю|верю) что\b",
            "punctuation",
            lambda m: f"{m.group(1)}, что",
            "Придаточная часть присоединяется союзом «что» — перед ним нужна запятая.",
        ),
        (
            r"\bочень (важн\w*|актуальн\w*|нужн\w*)",
            "style",
            lambda m: f"крайне {m.group(1)}",
            "Усилитель «очень» характерен для разговорной речи; в эссе уместнее «крайне», «чрезвычайно».",
        ),
        (r"\bвообщем\b", "spelling", lambda m: "в общем", "Вводное сочетание пишется раздельно."),
        (r"\bсдесь\b", "spelling", lambda m: "здесь", "Приставка с- не пишется перед наречием «здесь»."),
        (r"\bв течении\b", "grammar", lambda m: "в течение", "Производный предлог «в течение» пишется с буквой «е» на конце."),
        (r"\bтоесть\b", "spelling", lambda m: "то есть", "Союз «то есть» пишется раздельно."),
        (r"\bбудующ(\w*)", "spelling", lambda m: "будущ" + m.group(1), "В корне «будущ-» нет буквы «у» после «д»."),
        (r"\bщас\b", "style", lambda m: "сейчас", "Просторечие, недопустимо в письменной работе."),
    ],
    "kz": [
        (
            r"\bшығарадды\b",
            "grammar",
            lambda m: "шығарады",
            "Қиыспау: окончание сказуемого 3-го лица — «-ады» без лишнего «д».",
        ),
        (
            r"\bоймша\b",
            "spelling",
            lambda m: "ойымша",
            "Показатель принадлежности: «ой» + «-ым» + «-ша» → «ойымша» («по моему мнению»).",
        ),
        (
            r"\bөте маңызды\b",
            "style",
            lambda m: "аса маңызды",
            "В публицистическом стиле предпочтительнее «аса маңызды» (особо важно).",
        ),
        (r"\bбірақта\b", "spelling", lambda m: "бірақ та", "Шылау «та» жазылады бөлек."),
        (r"\bжәнеде\b", "spelling", lambda m: "және де", "Шылау «де» жазылады бөлек."),
        (r"\bсондықтанда\b", "spelling", lambda m: "сондықтан да", "Шылау «да» жазылады бөлек."),
    ],
}


def find_errors(text: str, lang: str) -> list[ErrorSpan]:
    hits: list[tuple[int, int, str, str, str]] = []
    for pattern, etype, suggest, explanation in RULES[lang]:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            hits.append((m.start(), m.end(), etype, suggest(m), explanation))
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))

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
                criterion=TYPE_CRITERION[etype],
                suggestion=suggestion,
                message=f"{label}: {suggestion}",
                explanation=explanation,
            )
        )
    return errors


# --------------------------------------------------------------------------- #
# Mock rubric scoring
# --------------------------------------------------------------------------- #

SAMPLE_RU = (
    "Проблема экологии в наше время очень важна. Заводы выбарасывают много вредных "
    "веществ в атмосферу. Я считаю что мы должны береч нашу природу."
)
SAMPLE_KZ = (
    "Қазіргі таңда экология мәселесі өте маңызды. Зауыттар ауаға көптеген зиянды "
    "заттарды шығарадды. Менің оймша біз табиғатты қорғауымыз керек."
)

# Showcase presets: the two built-in samples always produce the same "headline" numbers.
PRESETS: dict[str, dict] = {
    re.sub(r"\s+", " ", SAMPLE_RU): {
        "scores": [8, 7, 9, 5, 7],
        "originality": 94,
        "ai": 6,
    },
    re.sub(r"\s+", " ", SAMPLE_KZ): {
        "scores": [8, 7, 9, 5, 7],
        "originality": 94,
        "ai": 6,
    },
}

CRITERIA = [
    ("relevance", "Соответствие теме"),
    ("structure", "Структура и логика"),
    ("argumentation", "Аргументация"),
    ("literacy", "Грамотность"),
    ("lexicon", "Лексика"),
]

COMMENTS = {
    "relevance": {
        "high": "Тема раскрыта по существу, позиция автора понятна с первых предложений.",
        "mid": "Тема раскрыта частично: часть текста уходит в общие рассуждения.",
        "low": "Ответ слабо связан с поставленным вопросом.",
    },
    "structure": {
        "high": "Чёткая композиция: тезис, аргументы и вывод связаны логическими переходами.",
        "mid": "Есть тезис и вывод, но не хватает связок между абзацами и развёрнутого основного блока.",
        "low": "Композиция не прослеживается, мысли изложены разрозненно.",
    },
    "argumentation": {
        "high": "Позиция подкреплена конкретным фактом и приведена аргументация «причина → следствие».",
        "mid": "Аргументы приведены, но им не хватает примеров и конкретных данных.",
        "low": "Тезисы не подкреплены аргументами или примерами.",
    },
    "lexicon": {
        "high": "Богатая и точная лексика, уместные термины.",
        "mid": "Лексика достаточна, но встречаются разговорные усилители и повторы.",
        "low": "Ограниченный словарный запас, много повторов и разговорных оборотов.",
    },
}


def _tier(score: int) -> str:
    return "high" if score >= 8 else "mid" if score >= 5 else "low"


def _literacy_comment(score: int, n_errors: int) -> str:
    if n_errors == 0:
        return "Орфографических и пунктуационных ошибок не обнаружено."
    return (
        f"Обнаружено ошибок: {n_errors}. Требуется повторить правила орфографии и пунктуации; "
        "ошибки подсвечены в тексте."
    )


def score_text(text: str, errors: list[ErrorSpan], preset: dict | None) -> list[int]:
    if preset:
        return list(preset["scores"])
    words = len(re.findall(r"\w+", text))
    unique_ratio = len({w.lower() for w in re.findall(r"\w+", text)}) / max(words, 1)
    hard = sum(1 for e in errors if e.severity == "error")
    return [
        min(10, 6 + words // 40),
        min(10, 5 + words // 30),
        min(10, 5 + words // 35),
        max(1, min(10, 9 - 2 * hard)),
        min(10, 5 + (2 if unique_ratio > 0.8 else 1) + words // 80),
    ]


def originality_scores(text: str, preset: dict | None) -> tuple[int, int]:
    if preset:
        return preset["originality"], preset["ai"]
    h = int(hashlib.sha256(text.strip().encode()).hexdigest()[:8], 16)
    return 88 + h % 10, 3 + (h >> 8) % 9


EXAM_LABELS = {
    "ent_essay": "ЕНТ — Эссе / Аргументация",
    "nis_bil_creative": "НИШ / БИЛ — Творческое письмо",
    "open_question": "Открытый вопрос",
}


def build_feedback(lang: str, exam_type: str, criteria: list[CriterionScore], errors: list[ErrorSpan]) -> Feedback:
    by_id = {c.id: c for c in criteria}
    lang_name = "казахском" if lang == "kz" else "русском"
    strengths: list[str] = []
    recs: list[str] = []
    if by_id["argumentation"].score >= 8:
        strengths.append("Убедительная аргументация с причинно-следственной связью.")
    if by_id["relevance"].score >= 8:
        strengths.append("Работа точно соответствует теме.")
    if by_id["structure"].score >= 7:
        strengths.append("Логичная композиция: тезис — аргументы — вывод.")
    if not strengths:
        strengths.append("Видна попытка выразить собственную позицию.")
    n_hard = sum(1 for e in errors if e.severity == "error")
    if n_hard:
        recs.append(f"Исправьте {n_hard} орфографических/грамматических/пунктуационных ошибок(-ки), подсвеченных в тексте.")
    if any(e.type == "style" for e in errors):
        recs.append("Замените разговорные усилители на нейтрально-книжные эквиваленты.")
    if by_id["structure"].score < 8:
        recs.append("Добавьте связки между абзацами и развёрнутый основной блок с примером.")
    if by_id["argumentation"].score < 9:
        recs.append("Подкрепите тезис конкретным фактом или статистикой.")
    if exam_type == "nis_bil_creative":
        recs.append("Для творческого письма добавьте образность: метафору, сравнение, деталь.")
    total = sum(c.score for c in criteria)
    summary = f"Работа написана на {lang_name} языке. Итог: {total} из {len(criteria) * 10} баллов."
    weakest = min(criteria, key=lambda c: c.score)
    if weakest.score < 8:
        summary += f" Слабее всего — критерий «{weakest.name}»."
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


@app.post("/v1/evaluate", response_model=EvaluateResponse)
async def evaluate(req: EvaluateRequest) -> EvaluateResponse:
    await asyncio.sleep(2.5)  # simulate ML processing

    text = req.text
    lang, lang_info = detect_language(text)
    errors = find_errors(text, lang)
    preset = PRESETS.get(re.sub(r"\s+", " ", text.strip()))

    scores = score_text(text, errors, preset)
    n_literacy = sum(1 for e in errors if e.criterion == "literacy")
    criteria: list[CriterionScore] = []
    for (cid, name), score in zip(CRITERIA, scores):
        comment = _literacy_comment(score, n_literacy) if cid == "literacy" else COMMENTS[cid][_tier(score)]
        criteria.append(CriterionScore(id=cid, name=name, score=score, comment=comment))

    total = sum(c.score for c in criteria)
    max_total = len(criteria) * 10

    originality, ai_prob = originality_scores(text, preset)
    risk = "low" if ai_prob < 15 else "medium" if ai_prob < 40 else "high"
    risk_label = {"low": "Низкий риск", "medium": "Средний риск", "high": "Высокий риск"}[risk]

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
        exam_type_label=EXAM_LABELS[req.exam_type],
        rubric=Rubric(
            max_score=max_total,
            total_score=total,
            percent=round(total / max_total * 100),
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
        feedback=build_feedback(lang, req.exam_type, criteria, errors),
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
