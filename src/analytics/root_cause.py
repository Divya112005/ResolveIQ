
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer


def find_root_cause_themes(dataframe, top_n=10):

    if dataframe.empty:
        return pd.DataFrame()

    if "complaint_text" not in dataframe.columns:
        return pd.DataFrame()

    texts = (
        dataframe["complaint_text"]
        .dropna()
        .astype(str)
    )

    texts = texts[texts.str.strip() != ""]

    if len(texts) < 2:
        return pd.DataFrame()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=100
    )

    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return pd.DataFrame()

    terms = vectorizer.get_feature_names_out()
    scores = matrix.mean(axis=0).A1

    results = pd.DataFrame({
        "Theme": terms,
        "Importance": scores
    })

    results = results.sort_values(
        "Importance",
        ascending=False
    ).head(top_n)

    results["Importance"] = results["Importance"].round(4)

    return results.reset_index(drop=True)


def category_insights(dataframe):

    if dataframe.empty:
        return pd.DataFrame()

    if "category" not in dataframe.columns:
        return pd.DataFrame()

    insights = (
        dataframe.groupby("category")
        .agg(
            Total_Complaints=("complaint_id", "count"),
            Average_Satisfaction=("satisfaction_score", "mean"),
            Average_Resolution_Days=("resolution_days", "mean")
        )
        .reset_index()
    )

    insights["Average_Satisfaction"] = (
        insights["Average_Satisfaction"].round(2)
    )

    insights["Average_Resolution_Days"] = (
        insights["Average_Resolution_Days"].round(2)
    )

    return insights.sort_values(
        "Total_Complaints",
        ascending=False
    )
