"""Exercise the actual Streamlit widget flow without downloading model weights."""
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "scripts" / "studio.py"


def test_manual_effect_switching_and_download():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    for effect, count in [("reverb", 4), ("peaking", 3), ("low_shelf", 2)]:
        app.selectbox[0].set_value(effect).run()
        assert not app.exception
        assert not app.error
        assert len(app.slider) == count
        assert len(app.get("audio")) == 2
        assert len(app.get("download_button")) == 1


def test_ai_prediction_populates_controls_and_invalid_output_is_reported():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    params = {"effect": "peaking", "freq_hz": 500., "gain_db": -6., "q": 1.}
    with patch("llm_music.proposed_model.predict_effect_params_with_audio", return_value=params):
        app.button[0].click().run()
    assert not app.exception
    assert app.selectbox[0].value == "peaking"
    assert next(s for s in app.slider if s.label == "gain_db").value == -6.
    with patch("llm_music.proposed_model.predict_effect_params_with_audio", return_value={"effect": "invalid"}):
        app.button[0].click().run()
    assert not app.exception
    assert len(app.error) == 1


@pytest.mark.integration
def test_real_model_prediction_in_studio():
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    app.radio[0].set_value("지시만")
    app.text_input[0].set_value("Apply lowpass with freq_hz=3000, q=0.7.")
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.session_state.prediction["effect"] in {
        "lowpass", "highpass", "peaking", "low_shelf", "high_shelf", "reverb"}


@pytest.mark.integration
@pytest.mark.skipif(not (APP.parents[1] / "data/benchmark/adapter/adapter_config.json").exists(),
                    reason="Run benchmark.py first to train the adapter")
def test_trained_adapter_prediction_in_studio():
    app = AppTest.from_file(str(APP), default_timeout=180).run()
    app.radio[0].set_value("LoRA 학습 모델")
    app.text_input[0].set_value("Please use a lowpass effect. Set freq_hz=3000, q=0.7.")
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.selectbox[0].value == "lowpass"
    assert next(s for s in app.slider if s.label == "freq_hz").value == 3000.
