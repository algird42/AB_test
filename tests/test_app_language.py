"""Switching the language must not reset any parameter, so the numbers on screen stay the same."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _cuped_text(at: AppTest) -> str:
    return at.metric[1].value  # "Effect (CUPED)"


def _state(at: AppTest) -> dict:
    return {k: at.session_state[k] for k in ("seed", "base", "mde", "alpha", "power", "use_cuped", "log_bug")}


def test_language_switch_keeps_seed_and_data():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception
    at.number_input(key="seed").set_value(7).run()
    at.slider(key="base").set_value(30.0).run()
    at.slider(key="mde").set_value(3.0).run()
    at.select_slider(key="alpha").set_value(0.01).run()
    at.select_slider(key="power").set_value(0.9).run()
    at.toggle(key="use_cuped").set_value(True).run()
    at.toggle(key="log_bug").set_value(True).run()
    before_state = _state(at)
    before_effect = _cuped_text(at).replace("pp", "").strip()
    before_values = [m.value for m in at.metric]

    at.radio(key="lang").set_value("ru").run()
    assert not at.exception
    assert _state(at) == before_state
    assert at.number_input(key="seed").value == 7
    # Same data: the CUPED effect is the same number, only the unit is translated
    assert _cuped_text(at).replace("п.п.", "").strip() == before_effect
    assert [m.value for m in at.metric][0] == before_values[0]

    at.radio(key="lang").set_value("en").run()
    assert _state(at) == before_state
    assert [m.value for m in at.metric] == before_values


def test_seed_changes_data():
    # Guard against a vacuous test: seed 7 really gives different numbers than seed 42
    at = AppTest.from_file(APP, default_timeout=300).run()
    effect_42 = _cuped_text(at)
    at.number_input(key="seed").set_value(7).run()
    assert _cuped_text(at) != effect_42
