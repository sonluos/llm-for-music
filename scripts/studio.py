"""Local audio effect workbench. Run with streamlit run scripts/studio.py."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import soundfile as sf
import streamlit as st
import torch
from llm_music.baseline_model import predict_effect_params, validate_effect_params, generate_with_model
from llm_music.proposed_model import predict_effect_params_with_audio
from llm_music.apply_effect import apply_predicted_effect
from llm_music.evaluate import acoustic_feature_change
from llm_music.signals import generate_multitone
from llm_music.train_lora import load_lora_adapter

torch.set_num_threads(4)
ADAPTER = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "adapter"


@st.cache_resource
def trained_model():
    model, tokenizer = load_lora_adapter(ADAPTER)
    model.eval()
    return model, tokenizer

st.set_page_config(page_title="Music Effect Lab", page_icon="🎛️", layout="wide")
st.title("Music Effect Lab")
st.caption("말로 요청하고, 값을 조절하고, 직접 들어보세요.")
upload = st.file_uploader("오디오 파일", type=["wav", "flac"])
try:
    if upload:
        info = sf.info(upload)
        upload.seek(0)
        if info.samplerate < 1000 or info.frames > info.samplerate * 60:
            st.error("1 kHz 이상, 60초 이하의 오디오를 선택하세요.")
            st.stop()
        audio, sr = sf.read(upload, dtype="float32", always_2d=True)
        if len(audio) == 0 or len(audio) > sr * 60 or not np.isfinite(audio).all():
            st.error("60초 이하의 유효한 오디오를 선택하세요.")
            st.stop()
        waveform = torch.from_numpy(audio.mean(axis=1).copy())
        source_id = upload.getvalue()
    else:
        sr = 44100
        waveform = generate_multitone((110, 440, 1000, 6000), 3, sr, amplitude=0.6)
        source_id = b"demo"
        st.info("파일을 올리기 전에는 3초 합성 신호로 체험합니다. 처리는 모노입니다.")
except (RuntimeError, ValueError) as exc:
    st.error(f"오디오를 읽을 수 없습니다: {exc}")
    st.stop()
if st.session_state.get("source_id") != source_id:
    for key in list(st.session_state):
        if key == "prediction" or key.startswith("knob_"):
            del st.session_state[key]
    st.session_state.source_id = source_id

instruction = st.text_input("어떻게 바꿀까요?", "저음을 줄여줘")
modes = ["오디오 특징 + 지시", "지시만"]
if (ADAPTER / "adapter_config.json").exists():
    modes.append("LoRA 학습 모델")
mode = st.radio("예측 방식", modes, horizontal=True)
if mode == "LoRA 학습 모델":
    st.caption("합성 신호와 명시적인 파라미터 지시로 학습한 실험 모델입니다.")
if st.button("AI로 노브 값 제안", type="primary", disabled=not instruction.strip()):
    with st.spinner("모델이 분석 중입니다. 첫 실행은 모델 다운로드가 필요합니다."):
        try:
            if mode == "LoRA 학습 모델":
                model, tokenizer = trained_model()
                params = predict_effect_params_with_audio(
                    instruction, waveform, sr,
                    generate_fn=lambda content: generate_with_model(content, model, tokenizer))
            elif mode == "오디오 특징 + 지시":
                params = predict_effect_params_with_audio(instruction, waveform, sr)
            else:
                params = predict_effect_params(instruction)
            if not validate_effect_params(params):
                st.error("모델이 유효하지 않은 값을 출력했습니다. 아래에서 직접 조절할 수 있습니다.")
                st.json(params)
            else:
                st.session_state.prediction = params
                for key in list(st.session_state):
                    if key.startswith("knob_"):
                        del st.session_state[key]
                st.session_state.knob_effect = params["effect"]
        except Exception as exc:
            st.error(f"예측 실패: {exc}")

defaults = {
    "lowpass": {"freq_hz": 8000., "q": .707},
    "highpass": {"freq_hz": 100., "q": .707},
    "peaking": {"freq_hz": 1000., "gain_db": 3., "q": 1.},
    "low_shelf": {"freq_hz": 150., "gain_db": -5.},
    "high_shelf": {"freq_hz": 6000., "gain_db": 3.},
    "reverb": {"room_size": .5, "damping": .5, "decay": .5, "wet_dry": .25},
}
left, right = st.columns([1, 1])
with left:
    st.subheader("노브 조정")
    effect = st.selectbox("효과", list(defaults), key="knob_effect")
    prediction = st.session_state.get("prediction", {})
    values = prediction if prediction.get("effect") == effect else defaults[effect]
    params = {"effect": effect}
    for name, default in defaults[effect].items():
        low, high, step = ((20., min(20000., sr / 2 - 1), 1.) if name == "freq_hz"
                          else ((-24., 24., .1) if name == "gain_db"
                          else ((.05, 20., .01) if name == "q" else (0., 1., .01))))
        params[name] = st.slider(name, low, high, float(min(high, max(low, values.get(name, default)))),
                                 step, key=f"knob_{effect}_{name}")
    st.json(params)
with right:
    st.subheader("A/B 청취")
    def wav_bytes(w):
        buf = io.BytesIO()
        sf.write(buf, w.detach().numpy(), sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()
    try:
        processed = apply_predicted_effect(waveform, sr, params)
        if not torch.isfinite(processed).all():
            raise ValueError("처리 결과에 유효하지 않은 수치가 있습니다.")
        peak = max(waveform.abs().max().item(), processed.abs().max().item())
        gain = min(1., .99 / max(peak, 1e-9))
        if gain < 1:
            st.caption("클리핑을 방지하기 위해 A/B와 다운로드에 동일한 감쇠를 적용합니다.")
        st.write("A · 원본")
        st.audio(wav_bytes(waveform * gain), format="audio/wav")
        data = wav_bytes(processed * gain)
        st.write("B · 처리 후")
        st.audio(data, format="audio/wav")
        st.download_button("처리된 WAV 다운로드", data, "processed.wav", "audio/wav")
        with st.expander("처리 전후 음향 특징"):
            st.json(acoustic_feature_change(waveform, processed, sr))
    except (ValueError, RuntimeError) as exc:
        st.error(f"효과 적용 실패: {exc}")
