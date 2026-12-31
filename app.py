import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Files are loaded from the same folder as this script
BASE_DIR = Path(__file__).resolve().parent
TARGET = "Life expectancy "  # the CSV column name ends with a space

# 1. Dashboard title
st.title("WHO Life Expectancy Dashboard")

# 2. Load dataset
df = pd.read_csv(BASE_DIR / "Life Expectancy Data.csv")

# 3. Load trained model
model = joblib.load(BASE_DIR / "life_expectancy_model.pkl")

# 4. Dataset information
st.header("Dataset Information")

st.write("Total Rows:", df.shape[0])
st.write("Total Columns:", df.shape[1])

# 5. Show dataset
st.header("Dataset Preview")

st.dataframe(df.head(20))


# 7. Country selection
st.header("Prediction")

country = st.selectbox(
    "Choose Country",
    sorted(df["Country"].unique())
)

year = st.selectbox(
    "Choose Year",
    sorted(df["Year"].unique())
)

# 8. Get country and year data
data = df[
    (df["Country"] == country) &
    (df["Year"] == year)
]

# 9. Predict life expectancy
if st.button("Predict"):

    if data.empty:
        st.warning("Data not found")

    else:

        features = list(model.feature_names_in_)
        numeric = [c for c in features if c in df.columns]
        missing = [c.strip() for c in numeric if data[c].isna().any()]

        # Build the same columns the model was trained on
        X = pd.get_dummies(data, columns=["Country", "Status"], dtype=float)
        X = X.reindex(columns=features, fill_value=0)

        # Fill missing values with the dataset median
        X = X.fillna(df[numeric].median())

        prediction = float(model.predict(X)[0])

        if 30 <= prediction <= 100:
            st.success(f"Predicted Life Expectancy: {prediction:.2f}")
        else:
            st.error(
                f"The model gave an unrealistic result ({prediction:.2f} years), "
                "so it can't predict this country and year."
            )

        actual = data[TARGET].iloc[0]
        if pd.notna(actual):
            st.write("Actual Life Expectancy:", float(actual))

        if f"Country_{country}" not in features:
            st.warning(
                f"The model was not trained on {country}, "
                "so this prediction may be unreliable."
            )

        if missing:
            st.info("Missing values filled with the median: " + ", ".join(missing))
