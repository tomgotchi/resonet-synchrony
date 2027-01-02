"""Collect YouTube comments on what Vicks means to Filipinos (about 1,900 API units)."""
import json,re,requests,concurrent.futures as cf
B='https://www.googleapis.com/youtube/v3/'
def g(p,**k):
    r=requests.get(B+p,params=k,timeout=20); return r.json() if r.ok else {}
Q="vicks vaporub philippines|vicks vaporub pinoy|vicks sa ilong|vicks sa paa bago matulog|vicks inhaler philippines|vicks haplos|haplos ni nanay vicks|vicks vaporub gamit tagalog|vicks sa sipon at ubo ng bata|amoy vicks pinoy|vicks pimples tagalog|vicks sa tiyan tagalog|filipino mom vicks|pinoy vicks memes|efficascent oil vs vicks|vicks vapodrops pinoy review|vicks philippines tvc|vicks bata philippines".split('|')
V={}
with cf.ThreadPoolExecutor(9) as ex:
    for q,r in zip(Q,ex.map(lambda q:g('search',part='snippet',q=q,type='video',maxResults=50,regionCode='PH',relevanceLanguage='tl'),Q)):
        for i in r.get('items',[]): V.setdefault(i['id']['videoId'],dict(title=i['snippet']['title'],ch=i['snippet']['channelTitle'],q=q,comments=[]))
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
    for v,o in ex.map(com,V): V[v]['comments']=o
json.dump(V,open('data/yt_vicks_meaning.json','w')); print(len(V),sum(len(d['comments']) for d in V.values()))
