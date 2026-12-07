"""Tiny bilingual helper: the app speaks English and Russian.

The language lives in st.session_state (per browser session), so concurrent
visitors can use different languages. Data and analysis code use English labels;
`lbl()` translates those labels for display.
"""
from __future__ import annotations

import re

import streamlit as st

LANGS = {"en": "English", "ru": "Русский"}

# English data labels -> Russian display labels
_RU = {
    "Segment × platform": "Сегмент × платформа",
    "Pre-test engagement": "Вовлечённость до теста",
    "Sessions in 7 days": "Сессии за 7 дней",
    "Subscription conversion": "Конверсия в подписку",
    "Uninstalls in 7 days": "Удаления за 7 дней",
    "Support tickets": "Обращения в поддержку",
    "Crash rate": "Доля крашей",
    "Took onboarding": "Прошли онбординг",
    "Did not take": "Не проходили",
    "Before matching": "До матчинга",
    "After matching": "После матчинга",
    "New user": "Новый пользователь",
    "Returning": "Старые",
    "New": "Новые",
    "Primary": "Ключевая",
    "Secondary": "Вспомогательная",
    "Naive": "Наивная",
    "Test": "Тест",
    "Control": "Контроль",
    "Region": "Регион",
    "North": "Север",
    "South": "Юг",
    "Center": "Центр",
    "West": "Запад",
    "Age": "Возраст",
    "All": "Все",
}
_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(_RU, key=len, reverse=True)) + r")\b")


def lang() -> str:
    return st.session_state.get("lang", "en")


def tr(ru: str, en: str) -> str:
    """Pick the string for the current language."""
    return ru if lang() == "ru" else en


def lbl(text) -> str:
    """Translate an English data label (or a composite like 'New · Android')."""
    text = str(text)
    if lang() != "ru":
        return text
    return _PATTERN.sub(lambda m: _RU[m.group(0)], text)


def num(x: float, fmt: str = ",.0f") -> str:
    """Thousands separator: comma in English, thin space in Russian."""
    s = f"{x:{fmt}}"
    return s.replace(",", " ") if lang() == "ru" else s
