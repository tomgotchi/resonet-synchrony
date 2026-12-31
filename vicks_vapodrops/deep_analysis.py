"""Corpus-level analysis of the collected YouTube comments.
Usage: python deep_analysis.py raw1.json raw2.json ...   (video id -> {title, comments:[{id,text,date,likes}]})
"""
import html, itertools, json, math, re, sys
from collections import Counter
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

OUT = Path(__file__).parent / "output"
FIL = re.compile(r"\b(ang|ng|mga|yung|yong|namin|noon|dati|po|pinoy|lang|ko|yan|kasi|naman|ako|nung|sa|philippines|filipino)\b", re.I)
BRANDS = {
    "Vicks candy": r"vicks?'? ?(?:menthol )?(?:candy|candies|kendi|drops?|throat|vapo ?(?:drops?|cool))|vapo ?(?:drops?|cool)|(?:candy|kendi)(?:ng| na)? vicks",
    "Maxx": r"\bmaxx\b|\bmax+ (?:na )?(?:candy|kendi|menthol|red|yellow|orange|honey)|(?:candy|kendi) (?:na )?max\b",
    "Snow Bear": r"snow ?be+a?r", "Storck": r"\bstorc?k\b", "Halls": r"\bhalls\b",
    "Kendi Mint": r"(?:kendi|candy) ?mint\b", "Mentos": r"\bmentos\b", "White Rabbit": r"white ?rab+it",
    "Haw Haw": r"haw ?haw", "Choc Nut": r"choc? ?nut", "Hany": r"\bhany\b", "Lala": r"\blala\b",
    "Potchi": r"\bpotchi\b", "Frutos": r"\bfrutos\b", "Viva": r"\bviva\b", "Lipps": r"\blipps?\b(?= |,|\.|$)",
    "Butter Ball": r"butter ?ball", "Bazooka": r"bazooka", "Tootsie Roll": r"tootsie", "Kopiko": r"kopiko",
    "Yakee": r"\byakee\b", "Tarzan": r"\btarzan\b", "Texas": r"\btexas\b", "Curly Tops": r"curly ?tops?", "Nips": r"\bnips\b",
}
BRANDS = {k: re.compile(v, re.I) for k, v in BRANDS.items()}

def load(paths):
    rows, seen = [], set()
    for p in paths:
        for v, d in json.load(open(p)).items():
            c = d["comments"]
            ph = len(c) >= 3 and np.mean([bool(FIL.search(x["text"])) for x in c]) >= .2
            for x in c:
                if x["id"] in seen: continue
                seen.add(x["id"])
                rows.append((x["id"], v, html.unescape(d["title"]), re.sub(r"\s+", " ", x["text"]), x["date"][:4], x["likes"], ph))
    df = pd.DataFrame(rows, columns="id video title text year likes ph_video".split())
    return df[~df.text.str.lower().duplicated()].reset_index(drop=True)

def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h

def log_odds(a, b, alpha=.5, minimum=3):
    na, nb, V = sum(a.values()), sum(b.values()), len(set(a) | set(b)); r = []
    for w in set(a) | set(b):
        if a[w] + b[w] < minimum: continue
        x, y = a[w] + alpha, b[w] + alpha
        d = math.log(x / (na + alpha * V - x)) - math.log(y / (nb + alpha * V - y))
        r.append((w, a[w], b[w], d / math.sqrt(1 / x + 1 / y)))
    return sorted(r, key=lambda t: -t[3])

if __name__ == "__main__":
    df = load(sys.argv[1:])
    ph = df[df.ph_video].copy()
    # An unrelated adult trend uses "Snow Bear"; drop those videos and comments.
    trend = ph.title.str.contains(r"EPE'KTO NG SNOW|Safe ba ang Snow", case=False) | (
        ph.text.str.contains(BRANDS["Snow Bear"]) & ph.text.str.contains(r"pineapple|juice", case=False))
    ph = ph[~trend].copy()
    print("unique", len(df), "PH-video comments", len(ph))
    for b, p in BRANDS.items(): ph[b] = ph.text.str.contains(p)
    M = ph[list(BRANDS)]; print(M.sum().sort_values(ascending=False).to_string())
    print("videos per brand", {b: ph[ph[b]].video.nunique() for b in ["Vicks candy", "Maxx", "Snow Bear", "Storck", "Halls"]})
    multi = M[M.sum(axis=1) >= 2]; print("comments naming 2+", len(multi))
    G = nx.Graph(); G.add_nodes_from(BRANDS)
    n = len(M[M.sum(axis=1) >= 1])
    for a, b in itertools.combinations(BRANDS, 2):
        k = int((M[a] & M[b]).sum())
        if k >= 2: G.add_edge(a, b, weight=k, lift=k * n / (M[a].sum() * M[b].sum()))
    G.remove_nodes_from(list(nx.isolates(G)))
    print("communities", [sorted(c) for c in nx.community.louvain_communities(G, weight="weight", seed=1)])
    print("pagerank", sorted(((round(v, 3), k) for k, v in nx.pagerank(G, weight="weight").items()), reverse=True))
    for b in ["Vicks candy", "Maxx", "Snow Bear"]:
        if b in G: print(b, sorted(((d["weight"], round(d["lift"], 1), o) for o, d in G[b].items()), reverse=True))
    lab = pd.read_csv(OUT / "youtube_hand_labelled.csv")
    t = pd.crosstab(lab.group, lab.sentiment); print(t)
    for g, r in t.iterrows():
        lo, hi = wilson(r.positive, r.sum()); print(g, f"{r.positive / r.sum():.0%} positive, 95% {lo:.0%}-{hi:.0%}")
    a, b = t.loc["Vicks drops - Philippines"], t.loc["Rival menthol candy - Philippines"]
    print("fisher", fisher_exact([[a.positive, a.sum() - a.positive], [b.positive, b.sum() - b.positive]]))
    # Comments under one video are not independent, so resample whole videos.
    lab["v"] = lab.url.str.extract(r"v=([^&]+)"); rng = np.random.default_rng(0)
    def boot(g):
        k = [x.sentiment.eq("positive").values for _, x in lab[lab.group == g].groupby("v")]
        return np.array([np.concatenate([k[i] for i in rng.integers(0, len(k), len(k))]).mean() for _ in range(5000)])
    gap = boot("Rival menthol candy - Philippines") - boot("Vicks drops - Philippines")
    print("rival minus Vicks, by-video bootstrap 95%", np.percentile(gap, [2.5, 97.5]).round(2))
    tok = lambda s: set(re.findall(r"[a-zñ]{3,}", s.lower()))
    A = Counter(w for x in ph[ph["Vicks candy"]].text for w in tok(x)); R = ph[(ph.Maxx | ph["Snow Bear"] | ph.Storck | ph.Halls) & ~ph["Vicks candy"]]
    B = Counter(w for x in R.text for w in tok(x)); L = log_odds(A, B)
    print("Vicks words", [(w, x, y, round(z, 1)) for w, x, y, z in L[:25]]); print("Rival words", [(w, x, y, round(z, 1)) for w, x, y, z in L[-25:]])
