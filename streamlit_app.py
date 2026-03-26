import joblib
import pandas as pd
import streamlit as st
import os
import copy

st.set_page_config(page_title="Voice Classifier", page_icon="🎙️", layout="wide")
st.markdown("# 🎙️ Voice Classification App")
st.markdown("**Predict whether a voice is Male or Female using voice acoustic features**")

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, "voice_model.joblib")

bundle = joblib.load(model_path)
model = bundle["model"]
label_encoder = bundle["label_encoder"]
feature_columns = bundle["feature_columns"]
feature_defaults = bundle["feature_defaults"]


def _safe_float(v, fallback=0.0):
    try:
        return float(v)
    except Exception:
        return float(fallback)


def _is_valid_number(text):
    t = str(text).strip()
    if t == "":
        return False
    try:
        float(t)
        return True
    except Exception:
        return False


def _to_numeric_defaults(defaults):
    out = {}
    for k, v in defaults.items():
        if isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def _target_label(preferred):
    classes = [str(c) for c in label_encoder.classes_]
    lowered = [c.lower() for c in classes]
    if preferred in lowered:
        return classes[lowered.index(preferred)]
    return None


def _predict_label(values):
    row = {c: values.get(c, feature_defaults.get(c, "")) for c in feature_columns}
    pred = model.predict(pd.DataFrame([row]))[0]
    return str(label_encoder.inverse_transform([int(pred)])[0]).lower()


def build_preset_for(target):
    target_label = _target_label(target)
    if target_label is None:
        return copy.deepcopy(feature_defaults)

    base = copy.deepcopy(feature_defaults)
    numeric_base = _to_numeric_defaults(base)

    tweak_cols = [
        "meanfun",
        "median",
        "mode",
        "centroid",
        "Q25",
        "Q75",
        "minfun",
        "maxfun",
    ]

    if target == "female":
        scales = [1.8, 1.6, 1.45, 1.3, 1.15]
    else:
        scales = [0.55, 0.7, 0.85]

    for s in scales:
        candidate = copy.deepcopy(base)
        for c in tweak_cols:
            if c in numeric_base:
                candidate[c] = max(0.0, numeric_base[c] * s)
        if _predict_label(candidate) == target_label.lower():
            return candidate

    # Fallback search across plausible pitch ranges.
    if target == "female":
        pitch_values = [180.0, 200.0, 220.0, 240.0, 260.0]
    else:
        pitch_values = [85.0, 95.0, 110.0, 125.0, 140.0]

    for p in pitch_values:
        candidate = copy.deepcopy(base)
        for c in ["meanfun", "median", "mode", "centroid"]:
            if c in numeric_base:
                candidate[c] = p
        if "minfun" in numeric_base:
            candidate["minfun"] = max(0.0, p * 0.6)
        if "Q25" in numeric_base:
            candidate["Q25"] = max(0.0, p * 0.75)
        if "Q75" in numeric_base:
            candidate["Q75"] = max(0.0, p * 1.25)
        if "maxfun" in numeric_base:
            candidate["maxfun"] = max(0.0, p * 1.5)

        if _predict_label(candidate) == target_label.lower():
            return candidate

    return base

# Feature descriptions
feature_info = {
    "meanfun": "Mean fundamental frequency (Hz) - Lower for males, higher for females",
    "minfun": "Minimum fundamental frequency (Hz)",
    "maxfun": "Maximum fundamental frequency (Hz)",
    "meanacc": "Mean acceleration of fundamental frequency",
    "sd": "Standard deviation of fundamental frequency",
    "median": "Median of the voice signal",
    "Q25": "25th percentile frequency",
    "Q75": "75th percentile frequency",
    "IQR": "Interquartile range",
    "skew": "Skewness of the voice signal",
    "kurt": "Kurtosis of the voice signal",
    "sp.ent": "Spectral entropy",
    "sfm": "Spectral flatness measure",
    "mode": "Mode frequency",
    "centroid": "Frequency centroid",
}

st.markdown("---")

# Quick test buttons
st.markdown("### ⚡ Quick Test Options")
col1, col2, col3 = st.columns(3)

# Initialize session state
if "test_type" not in st.session_state:
    st.session_state.test_type = "custom"
if "input_values" not in st.session_state:
    st.session_state.input_values = {c: "" for c in feature_columns}
if "preset_check" not in st.session_state:
    st.session_state.preset_check = ""

with col1:
    if st.button("🚺 Test Female Voice", use_container_width=True):
        st.session_state.test_type = "female"
        st.session_state.input_values = build_preset_for("female")
        st.session_state.preset_check = _predict_label(st.session_state.input_values)
        st.rerun()
        
with col2:
    if st.button("🚹 Test Male Voice", use_container_width=True):
        st.session_state.test_type = "male"
        st.session_state.input_values = build_preset_for("male")
        st.session_state.preset_check = _predict_label(st.session_state.input_values)
        st.rerun()
        
with col3:
    if st.button("✏️ Custom Input", use_container_width=True):
        st.session_state.test_type = "custom"
        st.session_state.input_values = {c: "" for c in feature_columns}
        st.session_state.preset_check = ""
        st.rerun()

st.markdown("---")

# Get sample values based on test type
if st.session_state.test_type == "female":
    sample_values = st.session_state.input_values
    st.info(f"🚺 Female preset loaded. Current model prediction for this preset: {st.session_state.preset_check}")
elif st.session_state.test_type == "male":
    sample_values = st.session_state.input_values
    st.info(f"🚹 Male preset loaded. Current model prediction for this preset: {st.session_state.preset_check}")
else:
    sample_values = st.session_state.input_values
    st.info("✏️ Custom mode: all fields are blank. Enter your own values.")

# Input section
st.markdown("### 📊 Voice Features Input")

user_input = {}
cols = st.columns(3)

for col_num, col in enumerate(feature_columns):
    default = sample_values.get(col, feature_defaults.get(col, 0))
    info_text = feature_info.get(col, "")
    
    with cols[col_num % 3]:
        if st.session_state.test_type == "custom":
            user_input[col] = st.text_input(
                col,
                value=str(default),
                help=f"{info_text} | Numbers only",
                key=f"custom_input_{col}",
                placeholder="Enter value",
            )
        else:
            if isinstance(feature_defaults.get(col, 0), (int, float)):
                user_input[col] = st.number_input(
                    col,
                    value=_safe_float(default, feature_defaults.get(col, 0)),
                    format="%.4f",
                    help=info_text,
                    key=f"preset_input_{col}",
                )
            else:
                user_input[col] = st.text_input(
                    col,
                    value=str(default),
                    help=info_text,
                    key=f"preset_input_{col}",
                )

st.markdown("---")

# Prediction form controls
col1, col2 = st.columns([3, 1])
with col1:
    predict_clicked = st.button("🔍 Predict Voice Class", use_container_width=True, type="primary")

with col2:
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.test_type = "custom"
        st.session_state.input_values = {c: "" for c in feature_columns}
        st.session_state.preset_check = ""
        st.rerun()

# Make prediction
if predict_clicked:
    try:
        if st.session_state.test_type == "custom":
            prepared_input = {}
            invalid_fields = []
            for c in feature_columns:
                v = str(user_input.get(c, "")).strip()
                if not _is_valid_number(v):
                    invalid_fields.append(c)
                    continue

                if isinstance(feature_defaults.get(c, 0), (int, float)):
                    prepared_input[c] = float(v)
                else:
                    prepared_input[c] = v

            if invalid_fields:
                st.error("Please enter numbers only in all fields. Invalid fields: " + ", ".join(invalid_fields))
                st.stop()

            input_df = pd.DataFrame([prepared_input])
        else:
            input_df = pd.DataFrame([user_input])
        pred_encoded = model.predict(input_df)[0]
        pred_label = label_encoder.inverse_transform([int(pred_encoded)])[0]
        
        # Get prediction probability
        pred_proba = model.predict_proba(input_df)[0]
        confidence = max(pred_proba) * 100
        
        # Display result
        st.markdown("---")
        st.markdown("### ✅ Prediction Result")
        
        result_cols = st.columns(3)
        with result_cols[0]:
            st.metric("Predicted Class", pred_label.upper(), delta=f"{confidence:.1f}% confidence")
        
        # Show class probabilities
        st.markdown("### 📈 Prediction Confidence")
        prob_data = {label_encoder.classes_[i]: f"{pred_proba[i]*100:.2f}%" for i in range(len(label_encoder.classes_))}
        prob_col_left, prob_col_right = st.columns(2)
        
        with prob_col_left:
            for class_name, prob_val in prob_data.items():
                st.write(f"**{class_name}**: {prob_val}")
        
        with prob_col_right:
            st.bar_chart(data={label_encoder.classes_[i]: pred_proba[i] for i in range(len(label_encoder.classes_))})
            
    except Exception as e:
        st.error(f"❌ Error during prediction: {str(e)}")

st.markdown("---")
st.markdown("**How to use:**")
st.markdown("""
1. Click **Quick Test** buttons to use pre-loaded Female or Male voice samples
2. Or use **Custom Input** to manually enter voice feature values
3. Adjust any values if needed
4. Click **Predict Voice Class** to get the prediction
""")

