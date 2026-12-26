from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="KNN Regression Predictor",
    page_icon="📈",
    layout="wide",
)

MODEL_PATH = Path(__file__).with_name("model.pkl")


@st.cache_resource
def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Could not find '{model_path.name}' in {model_path.parent}.")
    with model_path.open("rb") as f:
        return pickle.load(f)


st.title("📈 KNN Regression Predictor")
st.caption("Predict outcomes from **Number of Courses** and **Study Time** using your trained `KNeighborsRegressor` model.")

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load `model.pkl`: {exc}")
    st.stop()

st.divider()

left_col, right_col = st.columns([1.15, 1], gap="large")

with left_col:
    st.subheader("Input Features")
    with st.form("prediction_form"):
        number_courses = st.number_input(
            "Number of Courses (`number_courses`)",
            min_value=0,
            max_value=50,
            value=4,
            step=1,
            help="Enter the number of courses.",
        )
        time_study = st.number_input(
            "Study Time (`time_study`)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=0.1,
            format="%.2f",
            help="Enter study time in the same units used during training.",
        )
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

with right_col:
    st.subheader("Prediction")
    input_df = pd.DataFrame(
        [{"number_courses": number_courses, "time_study": time_study}]
    )

    if submitted:
        prediction = float(model.predict(input_df)[0])
        st.metric(label="Predicted Output", value=f"{prediction:.4f}")
        st.caption("Input summary used for inference:")
        st.dataframe(input_df, hide_index=True, use_container_width=True)
    else:
        st.info("Adjust the values on the left and click **Predict** to generate a forecast.")

with st.expander("Model Details"):
    st.write(
        {
            "model_type": type(model).__name__,
            "n_neighbors": getattr(model, "n_neighbors", None),
            "weights": getattr(model, "weights", None),
            "metric": getattr(model, "effective_metric_", getattr(model, "metric", None)),
            "features": list(getattr(model, "feature_names_in_", input_df.columns)),
            "sklearn_version_at_fit": getattr(model, "_sklearn_version", None),
        }
    )
