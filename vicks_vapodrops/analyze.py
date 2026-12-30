"""Clean, score and group every mention in data/*.csv; writes to output/."""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment import vaderSentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

HERE = Path(__file__).parent
OUT = HERE / "output"
MIN_FOR_CLUSTERS = 60   # below this, automatic topics are noise
THEMES = {
    "candy framing": r"\bcand(?:y|ies)\b|\bloll(?:y|ies)\b|\bsweets\b|\bsnack|\btreat\b|for fun|\bk[ei]nd[iy]s?\b|pasalubong|\bbaon\b",
    "medicine framing": r"\bcough|\bsore\b|\bthroat|\bcold\b|\bflu\b|\bnos(?:e|al)\b|congest|medic|\bsick\b|symptom|lalamunan|\bubo\b|sipon|\bgamot|may sakit|barado|\bplema",
    "taste liked": r"taste[sd]? (?:so |really |very )?(?:good|nice|great|amazing)|do(?:es)? not taste gross|yum|delicious|great flavou?r|like the taste|(?:love|like|enjoy) the (?:taste|flavou?r)|great taste|flavou?r is delicious|(?<!di )(?<!di ma)(?:ma)?sarap|lasang candy",
    "taste disliked": r"(?<!not )(?<!n't )taste[sd]? (?:so |really |very )?(?:bad|awful|horrible|gross|disgusting|like (?:medicine|chemicals?))|(?:awful|horrible|bad) taste|(?:taste|flavou?r)[^.]{0,30} (?:is|was) (?:terrible|awful|horrible|bad)|yuck|not that great|(?:di|hindi|not) (?:ma)?sarap|\b(?:ma)?pait|lasang gamot|kadiri",
    "menthol / cooling": r"menthol|\bmint|cooling|\bcool\b|refresh|sooth|(?:ma)?lamig|(?:ma)?anghang|presko|ginhawa",
    "eats many / habit": r"addict|packets? a week|a few packets|every ?day|can'?t stop|whole (?:bag|pack)|so many|chewing them|eat (?:these|them|this) like candy|entire box|adik|araw-?araw|lagi(?:ng)? (?:kumakain|bumibili)|nakaka-?ubos",
    "side effects": r"stomach|diarrh|toilet|side effects|nause",
    "packaging": r"packag|wrapper|scissors|open them|hard to open|cellophane",
    "price": r"price|cheap|expensive|\$|worth the money|afford|\bmura\b|\bmahal\b|\bpiso|₱|sulit",
    "competitor named": r"strepsils?|\bhalls\b|ricola|fisherman|difflam|\bluden|\bmentos\b|\bmaxx\b|snow ?bear|\bstork\b|bactidol|\bjudge\b",
}
# The text model only knows English; these are common Tagalog opinion words (-4 to 4).
TAGALOG = {"masarap": 2.8, "sarap": 2.8, "ansarap": 3, "maganda": 2.3, "ganda": 2.3, "sulit": 2.4, "mura": 1.2,
           "ginhawa": 2.2, "maginhawa": 2.2, "epektibo": 2.2, "mabisa": 2.3, "bisa": 1.8, "gusto": 1.8, "paborito": 2.6,
           "fave": 2.3, "lodi": 2, "solid": 2, "pangit": -2.6, "panget": -2.6, "mapait": -2, "pait": -2, "kadiri": -3,
           "nakakasuka": -3.2, "ayoko": -2.2, "ayaw": -2, "masakit": -1.8, "mahal": 0, "sayang": -1.6}
TAGALOG_MARKERS = re.compile(r"\b(?:ang|ng|mga|ako|ko|yung|naman|kasi|lang|talaga|hindi|di|pag|nung|sa|ba|po|sarap|masarap)\b", re.I)


def load():
    files = sorted((HERE / "data").glob("*.csv"))
    df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    df["text"] = df["text"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    df["rating"] = pd.to_numeric(df["rating"])
    key = df["text"].str.lower()
    return df[(key != "") & ~key.duplicated()].reset_index(drop=True)


def sentiment(df):
    # A star rating is the person's own verdict, so it beats the text model.
    vader = SentimentIntensityAnalyzer()
    vader.lexicon.update(TAGALOG)
    vaderSentiment.NEGATE = [*vaderSentiment.NEGATE, "hindi", "di", "wala", "walang"]
    df["tagalog"] = df["text"].str.count(TAGALOG_MARKERS) >= 2
    df["text_score"] = df["text"].map(lambda t: vader.polarity_scores(t)["compound"])
    by_text = pd.cut(df["text_score"], [-1.01, -.05, .05, 1.01], labels=["negative", "neutral", "positive"], right=False).astype(str)
    by_star = df["rating"].map(lambda x: None if pd.isna(x) else "negative" if x <= 2 else "neutral" if x < 3.5 else "positive")
    df["text_sentiment"] = by_text
    df["sentiment"] = by_star.fillna(by_text)
    df["sentiment_source"] = by_star.notna().map({True: "stars", False: "text model"})


def clusters(df):
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
    stop = list(ENGLISH_STOP_WORDS | {"vicks", "vapodrops", "drops", "just", "like", "ve", "don"})
    vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=3, max_df=.6)
    X = vec.fit_transform(df["text"])
    model = NMF(n_components=min(6, X.shape[1]), random_state=0, init="nndsvda", max_iter=500)
    W, words = model.fit_transform(X), vec.get_feature_names_out()
    names = [", ".join(words[i] for i in row.argsort()[::-1][:5]) for row in model.components_]
    df["topic"] = [names[row.argmax()] if row.max() > 0 else "none" for row in W]


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    sentiment(df)
    for name, pattern in THEMES.items():
        df[name] = df["text"].str.contains(re.compile(pattern, re.I))
    n = len(df)
    print(f"{n} unique mentions\n", df["platform"].value_counts().to_string())
    print("\n", df["country"].value_counts().to_string())
    print("\nSentiment:\n", df["sentiment"].value_counts().to_string())
    summary = pd.DataFrame([{"theme": t, "mentions": int(df[t].sum()), "percent": round(100 * df[t].mean()),
                             **{s: int((df[t] & (df["sentiment"] == s)).sum()) for s in ["positive", "neutral", "negative"]}}
                            for t in THEMES]).sort_values("mentions", ascending=False)
    print("\n", summary.to_string(index=False))
    rated = df[df["rating"].notna()]
    if len(rated):
        print(f"\nText model agrees with star rating on {(rated.text_sentiment == rated.sentiment).sum()} of {len(rated)}")
    if n >= MIN_FOR_CLUSTERS:
        clusters(df)
        print("\nTopics:\n", df["topic"].value_counts().to_string())
    else:
        print(f"\nTopic clustering skipped: needs {MIN_FOR_CLUSTERS}+ mentions, have {n}")
    df.to_csv(OUT / "mentions_labelled.csv", index=False)
    summary.to_csv(OUT / "themes.csv", index=False)

    s = summary[summary.mentions > 0].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    left = pd.Series(0, index=s.index)
    for label, color in [("positive", "#2a78d6"), ("neutral", "#b8b7b0"), ("negative", "#d9622b")]:
        ax.barh(s.theme, s[label], left=left, color=color, label=label, edgecolor="white", linewidth=1.5)
        left = left + s[label]
    ax.set_xlabel("Mentions"); ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_title(f"What people bring up about Vicks VapoDrops (n = {n})", loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "themes.png", dpi=180)


if __name__ == "__main__":
    main()
