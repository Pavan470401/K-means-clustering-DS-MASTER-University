from __future__ import annotations

import base64
import io
from pathlib import Path
from urllib.parse import quote

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from flask import Flask, render_template, request
from sqlalchemy import create_engine


matplotlib.use("Agg")


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

PREPROCESSING_ARTIFACT_PATH = ARTIFACTS_DIR / "kmeans_preprocessing_artifacts.joblib"
MODEL_CANDIDATES = [
    ARTIFACTS_DIR / "kmeans_final_model.joblib",
    ARTIFACTS_DIR / "final_kmeans_model.joblib",
    ARTIFACTS_DIR / "kmeans_model.joblib",
]

PLOT_COLUMNS = ["SAT", "Top10", "Accept", "SFRatio", "Expenses", "GradRate"]
ALLOWED_EXTENSIONS = {".csv", ".xlsx"}


app = Flask(__name__, template_folder=str(APP_DIR / "templates"))


def load_file(file_storage) -> pd.DataFrame:
    file_name = file_storage.filename or ""
    extension = Path(file_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Please upload a CSV or Excel file.")

    if extension == ".csv":
        return pd.read_csv(file_storage)

    return pd.read_excel(file_storage)


def load_artifacts() -> tuple[dict, object]:
    if not PREPROCESSING_ARTIFACT_PATH.exists():
        raise FileNotFoundError("Preprocessing artifact not found in the artifacts folder.")

    preprocessing_artifact = joblib.load(PREPROCESSING_ARTIFACT_PATH)

    model_path = next((path for path in MODEL_CANDIDATES if path.exists()), None)
    if model_path is None:
        raise FileNotFoundError("Final K-Means model artifact not found in the artifacts folder.")

    model = joblib.load(model_path)
    return preprocessing_artifact, model


def connect_mysql(mysql_user: str, mysql_password: str, mysql_db: str):
    mysql_user = mysql_user.strip()
    mysql_password = mysql_password.strip()
    mysql_db = mysql_db.strip()

    if not any([mysql_user, mysql_password, mysql_db]):
        return None

    if not all([mysql_user, mysql_password, mysql_db]):
        raise ValueError("Please enter mysql_user, mysql_password, and mysql_db together, or leave all of them blank.")

    encoded_password = quote(mysql_password)
    connection_url = f"mysql+pymysql://{mysql_user}:{encoded_password}@localhost/{mysql_db}"
    return create_engine(connection_url)


def save_to_db(dataframe: pd.DataFrame, engine, table_name: str) -> None:
    dataframe.to_sql(table_name, con=engine, if_exists="replace", index=False)


def _cap_outliers(dataframe: pd.DataFrame, outlier_bounds: dict) -> pd.DataFrame:
    capped_df = dataframe.copy()

    for column, bounds in outlier_bounds.items():
        if column in capped_df.columns:
            capped_df[column] = capped_df[column].clip(lower=bounds["lower"], upper=bounds["upper"])

    return capped_df


def predict_clusters(dataframe: pd.DataFrame, preprocessing_artifact: dict, model):
    selected_features = preprocessing_artifact["selected_features"]
    missing_features = [column for column in selected_features if column not in dataframe.columns]

    if missing_features:
        missing = ", ".join(missing_features)
        raise ValueError(f"Uploaded file is missing required columns: {missing}")

    feature_df = dataframe[selected_features].copy()
    imputed_array = preprocessing_artifact["imputer"].transform(feature_df)
    imputed_df = pd.DataFrame(imputed_array, columns=selected_features, index=dataframe.index)

    capped_df = _cap_outliers(imputed_df, preprocessing_artifact["outlier_bounds"])
    scaled_array = preprocessing_artifact["scaler"].transform(capped_df)
    processed_df = pd.DataFrame(scaled_array, columns=selected_features, index=dataframe.index)

    labels = model.predict(processed_df)

    clustered_df = dataframe.copy()
    clustered_df["Cluster"] = labels
    return clustered_df, processed_df


def plot_clusters(dataframe: pd.DataFrame, x_axis: str, y_axis: str) -> str | None:
    if x_axis not in dataframe.columns or y_axis not in dataframe.columns:
        return None

    plot_df = dataframe[[x_axis, y_axis, "Cluster"]].dropna().copy()
    if plot_df.empty:
        return None

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = sns.color_palette("Set2", n_colors=max(plot_df["Cluster"].nunique(), 1))

    sns.scatterplot(
        data=plot_df,
        x=x_axis,
        y=y_axis,
        hue="Cluster",
        palette=palette,
        s=90,
        edgecolor="white",
        linewidth=0.7,
        ax=ax,
    )

    ax.set_title("Cluster Visualization", fontsize=15, weight="bold")
    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_axis)
    ax.legend(title="Cluster", frameon=True)

    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route("/", methods=["GET", "POST"])
def index():
    table_html = None
    plot_image = None
    error_message = None
    success_message = None

    x_axis = request.form.get("x_axis", "SAT")
    y_axis = request.form.get("y_axis", "Top10")

    mysql_user = request.form.get("mysql_user", "")
    mysql_password = request.form.get("mysql_password", "")
    mysql_db = request.form.get("mysql_db", "")

    if request.method == "POST":
        uploaded_file = request.files.get("file")

        try:
            if uploaded_file is None or not uploaded_file.filename:
                raise ValueError("Please upload a CSV or Excel file before predicting clusters.")

            raw_df = load_file(uploaded_file)
            preprocessing_artifact, model = load_artifacts()
            clustered_df, _ = predict_clusters(raw_df, preprocessing_artifact, model)

            engine = connect_mysql(mysql_user, mysql_password, mysql_db)
            if engine is not None:
                save_to_db(raw_df, engine, "univ_uploaded")
                save_to_db(clustered_df, engine, "univ_clustered_results")
                success_message = "Clusters predicted successfully and saved to MySQL."
            else:
                success_message = "Clusters predicted successfully."

            available_plot_columns = [column for column in PLOT_COLUMNS if column in clustered_df.columns]
            if x_axis not in available_plot_columns:
                x_axis = available_plot_columns[0]
            if y_axis not in available_plot_columns:
                y_axis = available_plot_columns[1] if len(available_plot_columns) > 1 else available_plot_columns[0]

            table_html = clustered_df.to_html(
                index=False,
                classes="results-table",
                border=0,
                na_rep="",
            )
            plot_image = plot_clusters(clustered_df, x_axis, y_axis)

        except Exception as exc:
            error_message = str(exc)

    return render_template(
        "index.html",
        table_html=table_html,
        plot_image=plot_image,
        plot_columns=PLOT_COLUMNS,
        x_axis=x_axis,
        y_axis=y_axis,
        mysql_user=mysql_user,
        mysql_password=mysql_password,
        mysql_db=mysql_db,
        error_message=error_message,
        success_message=success_message,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
