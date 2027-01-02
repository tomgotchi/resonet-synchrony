"""Collect YouTube videos and comments about Filipino students' study snacks (about 2,000 API units)."""
import json,re,requests,concurrent.futures as cf
B='https://www.googleapis.com/youtube/v3/'
def g(p,**k):
    r=requests.get(B+p,params=k,timeout=30); return r.json() if r.ok else {}
Q="study snacks philippines student|ano kinakain habang nagrereview|study with me philippines snacks|snacks habang nag-aaral pinoy|exam week vlog philippines college|finals week vlog philippines|hell week vlog filipino student|deserve ko to after exam vlog philippines|after exam treat philippines student|review snacks board exam philippines|study vlog philippines coffee snacks|all nighter study vlog filipino|what i eat in a day college student philippines|convenience store snacks student philippines 7-eleven|nursing student exam week philippines vlog|engineering student finals philippines vlog|pampagising sa pag-aaral tips|paano hindi antukin habang nagrereview|candy habang nag-aaral|baon ideas college student philippines".split('|')
V={}
with cf.ThreadPoolExecutor(8) as ex:
    for q,r in zip(Q,ex.map(lambda q:g('search',part='snippet',q=q,type='video',maxResults=50,regionCode='PH',relevanceLanguage='tl',publishedAfter='2021-01-01T00:00:00Z'),Q)):
        for i in r.get('items',[]): V.setdefault(i['id']['videoId'],dict(title=i['snippet']['title'],ch=i['snippet']['channelTitle'],pub=i['snippet']['publishedAt'][:10],q=q,comments=[]))
ids=list(V)
def det(i): return g('videos',id=','.join(i),part='snippet,statistics').get('items',[])
def com(v):
    o=[];t=None
    for _ in range(3):
        k=dict(part='snippet',videoId=v,maxResults=100,order='relevance',textFormat='plainText')
        if t:k['pageToken']=t
        r=g('commentThreads',**k)
        for i in r.get('items',[]):
            c=i['snippet']['topLevelComment'];n=c['snippet'];o.append(dict(id=c['id'],text=n['textDisplay'],date=n['publishedAt'],likes=n['likeCount']))
        t=r.get('nextPageToken')
        if not t:break
    return v,o
with cf.ThreadPoolExecutor(16) as ex:
    for its in ex.map(det,[ids[i:i+50] for i in range(0,len(ids),50)]):
        for m in its: V[m['id']].update(desc=m['snippet']['description'][:1500],views=int(m['statistics'].get('viewCount',0)))
    for v,o in ex.map(com,V): V[v]['comments']=o
json.dump(V,open('data/yt_study_snacks.json','w'))
print(len(V),sum(len(d['comments']) for d in V.values()))
