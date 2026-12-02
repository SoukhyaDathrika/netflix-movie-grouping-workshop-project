from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "netflix_titles.csv"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")


def split_tokens(value):
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def prepare(df):
    df = df.copy()
    df["date_added"] = pd.to_datetime(df["date_added"], format="mixed", errors="coerce")
    df["year_added"] = df["date_added"].dt.year
    df["month_added"] = df["date_added"].dt.month

    df["duration_value"] = df["duration"].str.extract(r"(\d+)", expand=False).astype(float)
    df["duration_unit"] = df["duration"].str.extract(r"([A-Za-z]+)", expand=False)

    df["genre_tokens"] = df["listed_in"].apply(split_tokens)
    df["country_tokens"] = df["country"].apply(split_tokens)
    df["primary_country"] = df["country_tokens"].apply(lambda x: x[0] if x else "Unknown")
    df["primary_genre"] = df["genre_tokens"].apply(lambda x: x[0] if x else "Unknown")
    df["description"] = df["description"].fillna("")
    df["text_for_clustering"] = (
        df["primary_genre"] + " " + df["primary_country"] + " " + df["description"]
    )
    return df


def plot_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df["type"].value_counts().plot(kind="bar", ax=axes[0], color=["#E50914", "#221f1f"])
    axes[0].set_title("Netflix Titles by Type")
    axes[0].set_xlabel("Type")
    axes[0].set_ylabel("Count")

    top_countries = df.loc[df["primary_country"] != "Unknown", "primary_country"].value_counts().head(12)
    top_countries.plot(kind="barh", ax=axes[1], color="#E50914")
    axes[1].invert_yaxis()
    axes[1].set_title("Top 12 Primary Countries")
    axes[1].set_xlabel("Titles")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "01_content_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_years_and_genres(df):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    content_by_year = df.groupby(["release_year", "type"]).size().unstack(fill_value=0)
    content_by_year.loc[1980:].plot(ax=axes[0], linewidth=2)
    axes[0].set_title("Releases by Year (1980 onward)")
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Titles")

    top_genres = df.explode("genre_tokens")["genre_tokens"].value_counts().head(15)
    top_genres.plot(kind="barh", ax=axes[1], color="#E50914")
    axes[1].invert_yaxis()
    axes[1].set_title("Top 15 Genres")
    axes[1].set_xlabel("Titles")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "02_years_and_genres.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_duration(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    movies = df[(df["type"] == "Movie") & df["duration_value"].notna()]["duration_value"]
    shows = df[(df["type"] == "TV Show") & df["duration_value"].notna()]["duration_value"]
    axes[0].hist(movies, bins=30, color="#E50914", edgecolor="white")
    axes[0].set_title("Movie Duration Distribution")
    axes[0].set_xlabel("Minutes")
    axes[1].hist(shows.clip(upper=20), bins=20, color="#221f1f", edgecolor="white")
    axes[1].set_title("TV Show Season Count (20 seasons or fewer)")
    axes[1].set_xlabel("Seasons")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "03_duration_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def choose_k(features, k_range=range(3, 9)):
    scores = []
    sample = features if features.shape[0] <= 5000 else features[:5000]
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(sample)
        scores.append((k, silhouette_score(sample, labels)))
    return scores


def cluster_content(df):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(df["text_for_clustering"])

    # Keep clustering practical by mixing TF-IDF text with a few numeric indicators.
    numeric = df[["release_year", "duration_value"]].copy().fillna(df[["release_year", "duration_value"]].median())
    numeric_scaled = StandardScaler().fit_transform(numeric)
    from scipy import sparse
    combined = sparse.hstack([tfidf, sparse.csr_matrix(numeric_scaled * 0.15)])

    silhouette = choose_k(combined)
    best_k = max(silhouette, key=lambda item: item[1])[0]
    model = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    labels = model.fit_predict(combined)
    df = df.copy()
    df["cluster"] = labels

    scores_df = pd.DataFrame(silhouette, columns=["k", "silhouette_score"])
    scores_df.to_csv(OUTPUTS / "cluster_silhouette_scores.csv", index=False)

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(combined)
    plot_df = pd.DataFrame({"PC1": coordinates[:, 0], "PC2": coordinates[:, 1], "cluster": labels, "type": df["type"]})
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(data=plot_df.sample(min(3000, len(plot_df)), random_state=42), x="PC1", y="PC2", hue="cluster", style="type", palette="Set1", s=18, alpha=0.65, ax=ax)
    ax.set_title(f"Netflix Content Clusters (PCA projection, k={best_k})")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "04_content_clusters.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    cluster_summary = df.groupby("cluster").agg(
        title_count=("show_id", "count"),
        movie_count=("type", lambda s: (s == "Movie").sum()),
        tv_show_count=("type", lambda s: (s == "TV Show").sum()),
        median_release_year=("release_year", "median"),
        median_duration=("duration_value", "median"),
    ).reset_index()
    cluster_summary.to_csv(OUTPUTS / "cluster_summary.csv", index=False)

    genre_by_cluster = df.explode("genre_tokens").groupby(["cluster", "genre_tokens"]).size().rename("count").reset_index()
    genre_by_cluster.sort_values(["cluster", "count"], ascending=[True, False]).groupby("cluster").head(8).to_csv(OUTPUTS / "cluster_top_genres.csv", index=False)

    country_by_cluster = df.explode("country_tokens").groupby(["cluster", "country_tokens"]).size().rename("count").reset_index()
    country_by_cluster.sort_values(["cluster", "count"], ascending=[True, False]).groupby("cluster").head(8).to_csv(OUTPUTS / "cluster_top_countries.csv", index=False)

    df[["show_id", "type", "title", "release_year", "rating", "duration", "primary_country", "primary_genre", "cluster"]].to_csv(OUTPUTS / "titles_with_clusters.csv", index=False)
    return df, best_k, silhouette


def main():
    df = pd.read_csv(DATA)
    df = prepare(df)

    df.to_csv(OUTPUTS / "netflix_titles_cleaned.csv", index=False)
    plot_distribution(df)
    plot_years_and_genres(df)
    plot_duration(df)
    df, best_k, silhouette = cluster_content(df)

    summary = {
        "rows": len(df),
        "movies": int((df["type"] == "Movie").sum()),
        "tv_shows": int((df["type"] == "TV Show").sum()),
        "unique_titles": int(df["title"].nunique()),
        "countries_represented": int(df.explode("country_tokens")["country_tokens"].nunique()),
        "genres_represented": int(df.explode("genre_tokens")["genre_tokens"].nunique()),
        "selected_cluster_count": best_k,
        "silhouette_scores": silhouette,
    }
    pd.Series(summary).drop("silhouette_scores").to_csv(OUTPUTS / "project_summary.csv", header=["value"])

    print(pd.Series(summary).drop("silhouette_scores").to_string())
    print("Silhouette scores:", silhouette)
    print("Outputs written to:", OUTPUTS)


if __name__ == "__main__":
    main()
