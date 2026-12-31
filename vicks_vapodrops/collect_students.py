"""Collect recent comments on Filipino student-life videos (YouTube Data API).
Usage: python collect_students.py out.json   (needs an API key added to requests, as in collect.py)
"""
import json,os,requests,concurrent.futures as cf
from collections import Counter
B='https://www.googleapis.com/youtube/v3/'
Q='''college student philippines study snacks
snacks habang nagrereview
paano hindi antukin habang nagrereview
pampagising habang nagaaral estudyante
study with me philippines college
estudyante baon allowance philippines
magkano baon mo college student philippines
what i eat in a day college student philippines
7-eleven snacks philippines student
whats in my bag college student philippines
whats in my bag filipino student
menthol candy estudyante
maxx candy review student
maxx chews
snow bear candy student
vicks inhaler estudyante
inhaler habang nagaaral philippines
katinko students philippines
board exam review tips antok
nursing student philippines study routine
senior high school baon philippines
finals week philippines college student
gen z philippines snacks favorite
gen z pinoy candy
favorite candy filipino students interview
street interview students philippines favorite snack
viral candy philippines 2026
viral snacks philippines students
candy sa klase bawal kumain classroom pinoy
bad breath candy school philippines
commute essentials student philippines
hilo sa byahe candy
coffee energy drink students philippines
sari sari store snacks high school philippines
tindahan sa labas ng school kendi
90s aesthetic gen z philippines nostalgia
batang 2000s candy philippines
batang 2010s snacks philippines
vicks vapodrops philippines
vicks candy tiktok philippines
UP Diliman student vlog day in my life
PUP student vlog gastos
UST student vlog week in my life
DLSU student what i eat
Ateneo student day in the life
FEU student vlog
UPLB student vlog
TUP student daily gastos commute
nursing student ph vlog duty
college student ph allowance per week
daily gastos ng college student
isang araw na gastos estudyante manila
tipid tips college student ph
500 pesos weekly allowance student philippines
finals week vlog ph student puyat
all nighter study vlog philippines
law student philippines study vlog
medtech student philippines study routine
engineering student philippines vlog puyat
study essentials ph student
study tips filipino student antok
school essentials haul philippines 2025
back to school philippines 2026 college
dorm grocery haul student philippines
convenience store mukbang philippines student
campus food trip UP Diliman
university belt food trip estudyante
commuter student philippines vlog'''.split('\n')
s=requests.Session()
def get(p,**k):
    try:
        r=s.get(B+p,params=k,timeout=30); return r.json() if r.ok else {'err':r.status_code,'m':r.text[:200]}
    except Exception as e: return {'err':str(e)[:100]}
def srch(q): return q,get('search',part='snippet',q=q,type='video',maxResults=50,regionCode='PH',relevanceLanguage='tl',publishedAfter='2024-01-01T00:00:00Z')
vids={};errs=[]
with cf.ThreadPoolExecutor(8) as ex:
    for q,r in ex.map(srch,Q):
        if 'err' in r: errs.append((q,r)); continue
        for i in r['items']: vids.setdefault(i['id']['videoId'],{'title':i['snippet']['title'],'q':q,'pub':i['snippet']['publishedAt'][:10],'comments':[]})
print('videos',len(vids),'errors',len(errs),errs[:2])
def com(v):
    o=[];t=None
    for _ in range(3):
        k=dict(part='snippet',videoId=v,maxResults=100,order='relevance',textFormat='plainText')
        if t:k['pageToken']=t
        r=get('commentThreads',**k)
        if 'err' in r: return v,o,r['err']
        for i in r['items']:
            c=i['snippet']['topLevelComment'];n=c['snippet']; o.append(dict(id=c['id'],text=n['textDisplay'],date=n['publishedAt'],likes=n['likeCount']))
        t=r.get('nextPageToken')
        if not t:break
    return v,o,None
E2=Counter()
with cf.ThreadPoolExecutor(16) as ex:
    for v,o,e in ex.map(com,vids): vids[v]['comments']=o; E2[e]+=1
import sys; json.dump(vids,open(sys.argv[1],'w'))
print('comments',sum(len(d['comments']) for d in vids.values()),E2)
c=Counter()
for d in vids.values(): c[d['q']]+=len(d['comments'])
print(c.most_common())
