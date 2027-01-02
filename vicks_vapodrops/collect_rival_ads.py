"""Save public stats for Philippine ads by rival snacks, with the moment each one sells.

Moments were read by hand from the ad title and description. Re-running updates the counts.
The request needs a YouTube Data API key, added by the network proxy in our setup.
"""
import csv
from pathlib import Path

import requests

ADS = {  # video id: (brand, moment sold, wording in the title or description)
    "o5Yxu2MKEh4": ("Mentos", "School", "Lunod na sa requirements?"),
    "j8HxrDhnibY": ("Mentos", "Commute", "Sasabak ka na naman sa traffic?"),
    "mOpjRaz2w8E": ("Mentos", "Office", "nagme-meditate lang sa spreadsheet mo?"),
    "tRto_-uIxlQ": ("Maxx", "Dating", "#MaxxNgDating"),
    "dcPoydbLST0": ("Maxx Chews", "Commute", "#ChewsLamig sa commute"),
    "nm55wWvrBd8": ("Kopiko Blanca", "School", "Good vibes muna bago school errands"),
    "_ZTXawTV2SQ": ("Kopiko Brown", "Rest after work", "Sulit magpahinga"),
    "e-70T8UTMN0": ("Lemon Square Lava Cake", "Rest", "Pahinga na? Mag-Lava Cake na."),
}

r = requests.get("https://www.googleapis.com/youtube/v3/videos",
                 params={"part": "snippet,statistics", "id": ",".join(ADS)}, timeout=30)
r.raise_for_status()
out = Path(__file__).parent / "output" / "rival_ads_philippines.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["brand", "moment", "wording", "views", "likes", "published", "channel", "url"])
    found = {v["id"]: v for v in r.json()["items"]}
    for vid, (brand, moment, words) in ADS.items():
        v = found[vid]
        text = v["snippet"]["title"] + " " + v["snippet"]["description"]
        assert words.lower() in text.lower(), f"{vid}: wording not found"
        s = v["statistics"]
        w.writerow([brand, moment, words, s["viewCount"], s.get("likeCount", ""),
                    v["snippet"]["publishedAt"][:10], v["snippet"]["channelTitle"],
                    f"https://www.youtube.com/watch?v={vid}"])
print(out.read_text(encoding="utf-8"))
