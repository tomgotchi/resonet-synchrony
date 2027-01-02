"""Analyse the student survey.
Usage: python analyze_survey.py form_a.csv form_b.csv      (Google Forms > Responses > Download CSV)
       python analyze_survey.py --demo                     (made-up answers, only to test the script)
Form A = big Vicks pack, Form B = new name with small "by Vicks".
Columns are found by these words in the question text; edit if your wording changes.
"""
import re, sys
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.proportion import proportion_confint

COL = {"what": "tingin mo ang product", "use": "para saan", "buy": "gaano ka ka", "price": "pinakamataas",
       "choice": "alin ang pipiliin", "allow": "allowance",
       "when": "kailan mo mas gustong", "flavor": "anong flavor"}
MED = r"gamot|medicine|ubo|cough|sore ?throat|lozenge|sipon|vapo ?rub"
rng = np.random.default_rng(0)

def find(df, key):
    norm = lambda s: re.sub(r"[^a-z]+", " ", str(s).lower())
    hit = [c for c in df if norm(COL[key]).strip() in norm(c)]
    if len(hit) != 1: sys.exit(f"Could not match one column for '{key}' ({COL[key]!r}). Columns: {list(df)}")
    return df[hit[0]]

def number(s):
    """First number in the answer; blanks and words become missing, never zero."""
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")

def boot(f, *arrays, n=4000):
    v = [f(*[rng.choice(a, len(a)) for a in arrays]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])

def top_answers(title, A, B, key):
    """Counts for both forms together; the pack shown should not change these answers much."""
    v = pd.concat([find(A, key), find(B, key)]).dropna()
    c = v.value_counts()
    print(f"\n{title} (both forms, {len(v)} answers)")
    for name, k in c.items():
        lo, hi = proportion_confint(k, len(v), method="wilson")
        print(f"  {name}: {k / len(v):.0%} (95% {lo:.0%} to {hi:.0%})")

def yes_no(name, a, b):
    p = fisher_exact([[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]])[1]
    lo, hi = boot(lambda x, y: x.mean() - y.mean(), a.values, b.values)
    print(f"{name}: A {a.mean():.0%} ({a.sum()}/{len(a)}), B {b.mean():.0%} ({b.sum()}/{len(b)}); "
          f"gap {a.mean() - b.mean():+.0%} (95% {lo:+.0%} to {hi:+.0%}), p = {p:.3f} -> "
          + ("real difference" if p < .05 else "not proven"))

def analyse(A, B):
    print(f"Answers: A {len(A)}, B {len(B)}" + ("  (under 100 per form: only big gaps will show)" if min(len(A), len(B)) < 100 else ""))
    med = lambda d: find(d, "what").fillna("").str.contains(MED, case=False)
    print("\n1. BRAND TEST"); yes_no("Calls it medicine", med(A), med(B))
    throat = lambda d: find(d, "use").fillna("").str.contains(r"ubo|throat", case=False)
    yes_no("Would use it for cough or throat", throat(A), throat(B))
    a, b = number(find(A, "buy")), number(find(B, "buy"))
    yes_no("Likely to buy at P35 (4 or 5)", a.dropna() >= 4, b.dropna() >= 4)
    print("\n2. PRICE"); pa, pb = number(find(A, "price")).dropna(), number(find(B, "price")).dropna()
    print(f"Middle highest price: A P{pa.median():.0f}, B P{pb.median():.0f}; Mann-Whitney p = {mannwhitneyu(pa, pb)[1]:.3f}")
    w = pb.values; grid = np.arange(5, 61, 5)
    demand = lambda x: np.array([(x >= g).mean() for g in grid])
    best = lambda x: grid[(demand(x) * grid).argmax()]
    print("Form B, price -> would pay -> income per 100 students")
    for g, s in zip(grid, demand(w)): print(f"  P{g:<3} {s:>4.0%}  P{s * g * 100:,.0f}" + ("  <- highest income" if g == best(w) else ""))
    lo, hi = boot(best, w); print(f"Best price is likely between P{lo:.0f} and P{hi:.0f}. People overstate what they would pay.")
    print("\n3. CHOICE AGAINST RIVALS (form B)"); print(find(B, "choice").value_counts(normalize=True).map("{:.0%}".format).to_string())
    print("\n4. WHO WOULD BUY (both forms, 4 or 5)")
    d = pd.DataFrame({"allowance": pd.concat([find(A, "allow"), find(B, "allow")]), "buy": pd.concat([a, b])}).dropna()
    print(d.groupby("allowance").buy.agg(answers="size", likely=lambda x: f"{(x >= 4).mean():.0%}").to_string())
    top_answers("5. WHEN THEY WANT CANDY", A, B, "when")
    top_answers("6. FLAVOR", A, B, "flavor")

def demo(n, med, price):
    return pd.DataFrame({"Magkano ang allowance mo sa isang araw?": rng.choice(["Below ₱100", "₱100-199", "₱200-299"], n),
        "Ano sa tingin mo ang product na ito?": np.where(rng.random(n) < med, "gamot sa ubo", "candy"),
        "Para saan mo ito gagamitin?": rng.choice(["Pang-snack", "pang-ubo o sore throat"], n),
        "Kung ₱35 ang 10 pieces, gaano ka ka-likely bumili?": rng.integers(1, 6, n),
        "Magkano ang pinakamataas na babayaran mo para sa pack na ito?": [f"₱{int(x)}" for x in rng.normal(price, 8, n).clip(5)],
        "Alin ang pipiliin mo kung magkakatabi sila sa tindahan?": rng.choice(["This pack", "Maxx", "Mentos", "Snow Bear", "wala"], n),
        "Kailan mo mas gustong kumain ng candy?": rng.choice(["Habang nagre-review", "Pagkatapos mag-review", "Sa biyahe"], n),
        "Anong flavor ang pipiliin mo?": rng.choice(["Cherry", "Orange", "Plain menthol"], n)})

if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        print("*** MADE-UP ANSWERS, TEST ONLY. NEVER PRESENT THESE. ***"); analyse(demo(100, .6, 25), demo(100, .3, 30))
    elif len(sys.argv) == 3: analyse(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]))
    else: sys.exit(__doc__)
