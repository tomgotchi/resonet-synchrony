"""Count menthol and candy mentions on recent Filipino student-life videos.
Usage: python analyze_students.py raw.json [raw2.json ...]
Prints every match, because brand words give false hits ("academic halls").
"""
import re, sys
from deep_analysis import load

F=r"\b(ang|ng|mga|yung|yong|namin|noon|po|lang|ko|kasi|naman|nung|sa|pinoy|pinay|philippines|filipin[oa]|pilipinas|pinas)\b"
PT=r"philippin|filipin|pinoy|pinas|manila|\bph\b|\bUP\b|diliman|\bPUP\b|\bUST\b|\bDLSU\b|la salle|ateneo|\bFEU\b|UPLB|\bTUP\b|cebu|tagalog|estudyante"
SL=r"college|student|estudyante|study|studying|finals|allowance|baon|campus|dorm|board exam|review|school essentials|back to school|what.?s in my bag|\bUP\b|\bPUP\b|\bUST\b|university|commut"
MENTHOL=r"menthol|\bmaxx\b|snow ?bear|\bhalls\b|vicks|inhaler|katinko|white flower|mentos|efficascent|\bmints?\b"
CANDY=r"\bcand(?:y|ies)\b|\bkendi|\bgum\b|gummy|chocolate"
SKIP=r"80's|90's|nostalg|baon ideas|brits|american|korean|react|rating|jollibee|ranked"

d = load(sys.argv[1:])
d = d[d.year.isin(["2024", "2025", "2026"])].copy()
d["fc"] = d.text.str.contains(F, case=False)
g = d.groupby("video").fc
share, n = g.transform("mean"), g.transform("size")
ph = (share >= .2) & (n >= 3) | (share >= .08) & d.title.str.contains(PT, case=False)
ph |= d.text.str.contains(r"\b(?:kasi|yung|namin|naman|ako|lang)\b", case=False)
v = d[ph & d.title.str.contains(SL, case=False) & ~d.title.str.contains(SKIP, case=False)]
print("student-life comments", len(v), "videos", v.video.nunique())
for name, p in [("menthol", MENTHOL), ("candy", CANDY)]:
    m = v[v.text.str.contains(p, case=False)]
    print("\n" + name, len(m))
    for t in m.text:
        i = re.search(p, t, re.I); print(" -", t[max(0, i.start() - 60):i.end() + 40])
