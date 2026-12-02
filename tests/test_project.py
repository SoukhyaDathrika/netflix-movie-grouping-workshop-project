from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_source_dataset_exists_and_has_expected_columns():
    path = ROOT / "data" / "netflix_titles.csv"
    assert path.exists()
    df = pd.read_csv(path)
    assert df.shape[0] == 7787
    assert "show_id" in df.columns
    assert "title" in df.columns
    assert df["show_id"].is_unique


def test_analysis_outputs_exist():
    output = ROOT / "outputs"
    expected = [
        "01_content_distribution.png",
        "02_years_and_genres.png",
        "03_duration_distributions.png",
        "04_content_clusters.png",
        "titles_with_clusters.csv",
        "cluster_summary.csv",
    ]
    assert all((output / name).exists() for name in expected)


def test_cluster_assignments_match_dataset():
    df = pd.read_csv(ROOT / "outputs" / "titles_with_clusters.csv")
    assert len(df) == 7787
    assert df["cluster"].notna().all()
