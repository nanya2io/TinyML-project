import base64, io, json
import librosa, numpy as np, pandas as pd, soundfile as sf
import streamlit as st
import streamlit.components.v1 as components
from core import HERE, SR, CLIP_N, Model, add_noise

st.set_page_config(page_title="BeeBuzz smart hive", page_icon="🐝", layout="wide")
st.title("🐝 BeeBuzz: is the queen missing?")
st.caption("Software simulation of an ESP32 hive monitor. The int8 .tflite model is real and runs on this server, "
           "not on an ESP32. The LED and phone alert are virtual.")

if not (HERE / "model" / "beebuzz_int8.tflite").exists():
    st.error("No model yet. Run the notebook's last cell and copy beebuzz_model.zip's files into the model/ folder.")
    st.stop()
model = Model()
samples = sorted((HERE / "model" / "samples").glob("*.wav"))

def load(src):
    y, _ = librosa.load(src, sr=SR, mono=True, duration=30)
    return y.astype(np.float32)

source = st.radio("Sound source", ["Demo: queen present, then missing", "Record with mic", "Upload a file"], horizontal=True)
audio = None
if source.startswith("Demo"):
    groups = [[load(p) for p in samples if p.name.startswith(k)] for k in ("present", "missing")]
    if all(groups):
        audio = np.concatenate(groups[0] + groups[1])
    else:
        st.warning("No demo clips found in model/samples/.")
elif source == "Record with mic":
    f = st.audio_input("Record a few seconds (play a hive clip near your laptop)")
    if f: audio = load(f)
else:
    f = st.file_uploader("Hive recording", type=["wav", "mp3", "ogg", "flac"])
    auto_start = st.checkbox("Auto-start simulation on upload", value=False)
    if f:
        file_key = f"{f.name}:{f.size}"
        if st.session_state.get("upload_key") != file_key:
            st.session_state["upload_key"] = file_key
            st.session_state["upload_started"] = auto_start
        if auto_start:
            st.session_state["upload_started"] = True
        if not st.session_state.get("upload_started"):
            if st.button("▶ Start simulation", type="primary"):
                st.session_state["upload_started"] = True
        if st.session_state.get("upload_started"):
            audio = load(f)

c1, c2 = st.columns(2)
with c1:
    noise = st.select_slider("Add background noise (signal-to-noise ratio, dB; lower is noisier)",
                             ["off", 20, 10, 5, 0], value="off")
with c2:
    threshold = st.slider("Alert threshold P(queen missing)", 0.10, 0.95, float(model.meta["threshold"]), 0.01)

if audio is not None:
    if len(audio) < CLIP_N:
        st.warning("Need at least 1 second of audio.")
        st.stop()
    if noise != "off":
        audio = add_noise(audio, noise)
    log = model.stream(audio, threshold=threshold)
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1, 1), SR, format="WAV", subtype="PCM_16")
    env = np.array([np.abs(c).max() for c in np.array_split(audio, max(1, len(audio) * 20 // SR))])
    data = {"wav": base64.b64encode(buf.getvalue()).decode(), "log": log, "th": threshold,
            "wave": np.round(env / (env.max() + 1e-9), 3).tolist(), "fps": len(env) * SR / len(audio),
            "autoplay": source == "Upload a file"}
    components.html((HERE / "player.html").read_text().replace("__DATA__", json.dumps(data)), height=720, scrolling=True)

st.subheader("Model benchmark (from the notebook, test set)")
st.dataframe(pd.DataFrame(model.meta["benchmark"]), hide_index=True)
st.caption("host_latency_ms was measured on the training computer, not on an ESP32.")
