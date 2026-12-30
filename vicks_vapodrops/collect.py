"""Collect public comments about Vicks VapoDrops. Usernames are never saved.

  python collect.py youtube   needs YOUTUBE_API_KEY
  python collect.py reddit    needs REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET
Each run writes data/<source>.csv; analyze.py reads every CSV in data/.
"""
import csv, os, re, sys
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).parent / "data"
FIELDS = ["platform", "date", "text", "url", "rating", "engagement", "context"]
QUERIES = ["vicks vapodrops", "vicks cough drops", "vicks candy", "vicks lozenges"]
# Vicks also sells VapoRub, inhalers and NyQuil: keep drops/candy talk only.
DROPS = re.compile(r"vapo\s?-?drops?|cough drops?|lozenges?|cand(?:y|ies)|loll(?:y|ies)|\bdrops\b|sweets\b", re.I)
VICKS = re.compile(r"\bvicks?\b|vapo\s?-?drops?", re.I)


def relevant(text, context=""):
    """The post+its title must mention Vicks and drops; the title alone may supply Vicks."""
    return bool(VICKS.search(f"{context} {text}") and DROPS.search(text))


def save(rows, name):
    DATA.mkdir(exist_ok=True)
    rows = list({r["url"]: r for r in rows}.values())
    with open(DATA / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: saved {len(rows)} relevant mentions")


def youtube(videos_per_query=15, pages=3):
    import requests
    s = requests.Session()
    if os.getenv("YOUTUBE_API_KEY"):
        s.headers["X-Goog-Api-Key"] = os.environ["YOUTUBE_API_KEY"]

    def get(path, **params):
        return s.get(f"https://www.googleapis.com/youtube/v3/{path}", params=params, timeout=30)

    videos = {}
    for q in QUERIES:
        r = get("search", part="snippet", q=q, type="video", maxResults=videos_per_query)
        r.raise_for_status()
        for v in r.json()["items"]:
            videos[v["id"]["videoId"]] = v["snippet"]["title"]
    rows = []
    for vid, title in videos.items():
        token = None
        for _ in range(pages):
            r = get("commentThreads", part="snippet", videoId=vid, maxResults=100,
                    textFormat="plainText", **({"pageToken": token} if token else {}))
            if r.status_code in (403, 404):
                reason = r.json()["error"]["errors"][0]["reason"]
                if reason in ("commentsDisabled", "videoNotFound"):
                    break
            r.raise_for_status()
            body = r.json()
            for item in body["items"]:
                c = item["snippet"]["topLevelComment"]
                text = c["snippet"]["textDisplay"]
                if relevant(text, title):
                    rows.append(dict(platform="youtube", date=c["snippet"]["publishedAt"][:10], text=text,
                                     url=f"https://www.youtube.com/watch?v={vid}&lc={c['id']}", rating="",
                                     engagement=c["snippet"]["likeCount"], context=title))
            token = body.get("nextPageToken")
            if not token:
                break
    save(rows, "youtube")


def reddit(posts_per_query=50):
    import praw
    r = praw.Reddit(client_id=os.environ["REDDIT_CLIENT_ID"], client_secret=os.environ["REDDIT_CLIENT_SECRET"],
                    user_agent="python:candy-coursework:1.0")
    day = lambda t: datetime.fromtimestamp(t, timezone.utc).date().isoformat()
    rows, seen = [], set()
    for q in QUERIES:
        for post in r.subreddit("all").search(q, limit=posts_per_query):
            if post.id in seen:
                continue
            seen.add(post.id)
            text = f"{post.title}\n{post.selftext}".strip()
            if relevant(text):
                rows.append(dict(platform="reddit", date=day(post.created_utc), text=text,
                                 url=f"https://www.reddit.com{post.permalink}", rating="",
                                 engagement=post.score, context=f"r/{post.subreddit}"))
            post.comments.replace_more(limit=0)
            for c in post.comments.list():
                if c.body not in ("[deleted]", "[removed]") and relevant(c.body, post.title):
                    rows.append(dict(platform="reddit", date=day(c.created_utc), text=c.body,
                                     url=f"https://www.reddit.com{c.permalink}", rating="",
                                     engagement=c.score, context=f"r/{post.subreddit}: {post.title}"))
    save(rows, "reddit")


if __name__ == "__main__":
    sources = {"youtube": youtube, "reddit": reddit}
    if len(sys.argv) != 2 or sys.argv[1] not in sources:
        sys.exit(__doc__)
    sources[sys.argv[1]]()
