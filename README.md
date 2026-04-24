# K-Means University Clustering Dashboard

This project applies **K-Means clustering** to university data to group institutions with similar academic and institutional characteristics. It includes:

- a **Jupyter notebook** for CRISP-ML(Q)-style analysis and model building
- saved **preprocessing and clustering artifacts**
- a **Flask dashboard** for uploading university data, predicting clusters, and visualizing results

## Project Structure

```text
hands_on/
└── 01_KMeans/
    ├── app/
    │   ├── app.py
    │   └── templates/
    │       └── index.html
    ├── artifacts/
    ├── data/
    └── notebooks/
```

## Features

- Upload `.csv` or `.xlsx` university datasets
- Apply the saved preprocessing pipeline
- Predict clusters using the saved K-Means model
- View clustered output in a scrollable dashboard table
- Explore cluster patterns using a scatter plot
- Optionally save uploaded and clustered data to MySQL

## Tech Stack

- Python 3.11
- Pandas
- Scikit-learn
- Flask
- Jinja2
- SQLAlchemy
- Matplotlib / Seaborn

## Run the Flask App

From the project root:

```powershell
& .\ds_master_env1\Scripts\python.exe hands_on\01_KMeans\app\app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Notebook

The main notebook is located at:

- [01_kmeans_university_clustering.ipynb](C:/Users/pavan/OneDrive/Desktop/DS-master/hands_on/01_KMeans/notebooks/01_kmeans_university_clustering.ipynb)

It covers:

- business understanding
- data understanding
- exploratory data analysis
- preprocessing
- K-Means model selection
- final clustering evaluation

## Artifacts

Saved artifacts are stored in:

- `hands_on/01_KMeans/artifacts/`

These include:

- preprocessing artifact
- final K-Means model
- EDA plots
- elbow and silhouette plots

## Notes

- MySQL storage is optional in the Flask app.
- The virtual environment is excluded from version control through `.gitignore`.
