import joblib
import pandas as pd
import streamlit as st
import os
import copy

st.set_page_config(page_title="Voice Classifier", page_icon="🎙️", layout="wide")
st.markdown("# 🎙️ Voice Classification App")
st.markdown("**Predict whether a voice is Male or Female using voice acoustic features**")

# Load model
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "voice_model.joblib")

bundle = joblib.load(model_path)
model = bundle["model"]
label_encoder = bundle["label_encoder"]
feature_columns = bundle["feature_columns"]
feature_defaults = bundle["feature_defaults"]

# -------------------- Helpers --------------------

def _safe_float(v, fallback=0.0):
    try:
        return float(v)
    except:
        return float(fallback)

def _is_valid_number(text):
    try:
        float(text)
        return True
    except:
        return False

def _to_numeric_defaults(defaults):
    return {k: float(v) for k, v in defaults.items() if isinstance(v, (int, float))}

def _target_label(preferred):
    classes = [str(c) for c in label_encoder.classes_]
    lowered = [c.lower() for c in classes]
    if preferred in lowered:
        return classes[lowered.index(preferred)]
    return None

def _predict_label(values):
    row = {c: values.get(c, feature_defaults.get(c, 0)) for c in feature_columns}
    df = pd.DataFrame([row])[feature_columns]
    pred = model.predict(df)[0]
    return str(label_encoder.inverse_transform([int(pred)])[0]).lower()

def build_preset_for(target):
    base = copy.deepcopy(feature_defaults)
    numeric_base = _to_numeric_defaults(base)

    scale = 1.8 if target == "female" else 0.6

    for c in numeric_base:
        base[c] = max(0.0, numeric_base[c] * scale)

    return base

# -------------------- Feature Info --------------------

feature_info = {
    "meanfun": "Mean fundamental frequency (Hz)",
    "minfun": "Minimum fundamental frequency",
    "maxfun": "Maximum fundamental frequency",
    "sd": "Standard deviation",
    "median": "Median",
    "kurt": "Kurtosis"
}

input_features = list(feature_info.keys())

# -------------------- UI --------------------

st.markdown("---")

st.markdown("### ⚡ Quick Test Options")
col1, col2, col3 = st.columns(3)

if "test_type" not in st.session_state:
    st.session_state.test_type = "custom"
if "input_values" not in st.session_state:
    st.session_state.input_values = {c: "" for c in feature_columns}

with col1:
    if st.button("🚺 Test Female Voice", use_container_width=True):
        st.session_state.test_type = "female"
        st.session_state.input_values = build_preset_for("female")
        st.rerun()

with col2:
    if st.button("🚹 Test Male Voice", use_container_width=True):
        st.session_state.test_type = "male"
        st.session_state.input_values = build_preset_for("male")
        st.rerun()

with col3:
    if st.button("✏️ Custom Input", use_container_width=True):
        st.session_state.test_type = "custom"
        st.session_state.input_values = {c: "" for c in feature_columns}
        st.rerun()

st.markdown("---")

sample_values = st.session_state.input_values

if st.session_state.test_type == "female":
    st.info("🚺 Female preset loaded")
elif st.session_state.test_type == "male":
    st.info("🚹 Male preset loaded")
else:
    st.info("✏️ Custom mode")

# -------------------- INPUT UI (FILTERED) --------------------

st.markdown("### 📊 Voice Features Input")

user_input = {}
cols = st.columns(3)

for i, col in enumerate(input_features):
    default = sample_values.get(col, feature_defaults.get(col, 0))
    info = feature_info[col]

    with cols[i % 3]:
        if st.session_state.test_type == "custom":
            user_input[col] = st.text_input(
                col,
                value=str(default),
                help=info,
                key=f"input_{col}"
            )
        else:
            user_input[col] = st.number_input(
                col,
                value=_safe_float(default, feature_defaults.get(col, 0)),
                format="%.4f",
                help=info,
                key=f"input_{col}"
            )

st.markdown("---")

# -------------------- BUTTONS --------------------

col1, col2 = st.columns([3, 1])

with col1:
    predict_clicked = st.button("🔍 Predict Voice Class", use_container_width=True)

with col2:
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.test_type = "custom"
        st.session_state.input_values = {c: "" for c in feature_columns}
        st.rerun()

# -------------------- PREDICTION --------------------

if predict_clicked:
    try:
        prepared_input = {}
        invalid_fields = []

        # Validate only visible inputs
        for c in input_features:
            v = user_input.get(c, "")

            if st.session_state.test_type == "custom":
                if not _is_valid_number(v):
                    invalid_fields.append(c)
                    continue
                prepared_input[c] = float(v)
            else:
                prepared_input[c] = _safe_float(v, feature_defaults.get(c, 0))

        if invalid_fields:
            st.error("Invalid fields: " + ", ".join(invalid_fields))
            st.stop()

        # Fill hidden features
        for c in feature_columns:
            if c not in prepared_input:
                prepared_input[c] = feature_defaults.get(c, 0)

        # Maintain order
        input_df = pd.DataFrame([prepared_input])[feature_columns]

        # Predict
        pred = model.predict(input_df)[0]
        label = label_encoder.inverse_transform([int(pred)])[0]

        proba = model.predict_proba(input_df)[0]
        confidence = max(proba) * 100

        # Output
        st.markdown("### ✅ Result")
        st.metric("Prediction", label.upper(), f"{confidence:.2f}% confidence")

        st.markdown("### 📈 Confidence")
        st.bar_chart({
            label_encoder.classes_[i]: proba[i]
            for i in range(len(proba))
        })

    except Exception as e:
        st.error(str(e))

# -------------------- FOOTER --------------------

st.markdown("---")
st.markdown("Use presets or enter values manually and click Predict.")