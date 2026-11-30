import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns


@app.cell
def _():
    df = pd.read_csv("data/bangladesh_student_performance.csv")
    return (df,)


@app.cell
def _(df):
    df


@app.cell
def _(df):
    categorical_features = df.select_dtypes(
        include=["object", "string"]
    ).columns.to_list()
    return (categorical_features,)


@app.cell
def _(df):
    numerical_features = df.select_dtypes(
        include=["int64", "float64", "bool"]
    ).columns.to_list()
    return (numerical_features,)


@app.cell
def _(categorical_features, numerical_features):
    mo.hstack([numerical_features, categorical_features])


@app.cell
def _():
    fig, axes = plt.subplots(nrows=5, ncols=2, figsize=(14, 8))


if __name__ == "__main__":
    app.run()
