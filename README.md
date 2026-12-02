# Netflix Movie and TV Show Grouping Workshop

A complete Python workshop that cleans the Netflix titles dataset, explores content trends, and groups titles using TF-IDF text features, release year, and duration.

## Dataset

The project uses `netflix_titles.csv` from the Kaggle-style Netflix Movies and TV Shows dataset.

- 7,787 titles
- 5,377 movies
- 2,410 TV shows
- 12 source columns

## Project Structure

```text
data/                    Source and project datasets
src/analyze_netflix.py   Cleaning, EDA, clustering, and visualization pipeline
outputs/                 Cleaned data, charts, summaries, and cluster assignments
netflix_titles.csv       Project-level dataset copy
requirements.txt         Python dependencies
```

## Setup

```bash
cd netflix-movie-grouping-workshop-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/analyze_netflix.py
```

## Analysis Method

1. Parse the source CSV and normalize missing values.
2. Convert `date_added` to a datetime and extract duration values and units.
3. Split multi-valued genre and country fields.
4. Explore title types, countries, genres, release years, and durations.
5. Represent descriptions, primary genres, and countries with TF-IDF vectors.
6. Add scaled release-year and duration features.
7. Compare K-means solutions for $k=3$ through $k=8$ using silhouette scores.
8. Export cluster memberships, summaries, dominant genres/countries, and PCA visualizations.

## Key Results

- The dataset contains 7,787 unique titles.
- Movies make up 69.1% of the catalog and TV shows make up 30.9%.
- The clustering comparison selected $k=3$ as the strongest candidate under the tested range.
- Results are exploratory rather than definitive: genre overlap and natural-language similarity can make clusters broad.

## Outputs

- `outputs/netflix_titles_cleaned.csv`: cleaned and feature-engineered dataset
- `outputs/titles_with_clusters.csv`: every title with its cluster assignment
- `outputs/cluster_summary.csv`: cluster size and media statistics
- `outputs/cluster_top_genres.csv`: dominant genres per cluster
- `outputs/cluster_top_countries.csv`: dominant countries per cluster
- `outputs/cluster_silhouette_scores.csv`: model comparison
- `outputs/*.png`: project visualizations

## Reproducibility

Run the script from any directory; it resolves the project paths relative to `src/analyze_netflix.py`.
