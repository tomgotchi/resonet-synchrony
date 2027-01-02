"""Topic model (NMF) of Filipino candy comments. Input: JSON rows from deep_analysis.load()"""
import json,re,numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.metrics import normalized_mutual_info_score as nmi
c=pd.DataFrame(json.load(open(__import__('sys').argv[1])))
c=c[c.text.str.split().str.len()>=4]
st=set("""ang ng mga yung yong sa na ko po ako at si ni ay pa din rin lang nung noon the and is it of to in that this for my was you are with but not so be have like just kasi naman yan yun ito nyo mo nya niya siya kami namin kayo nila sila may meron wala kung pag kapag ba ka kc un yn ung nang dati tapos tas talaga pala hindi di kaya sana pero dahil mas para nga eh ha haha hahaha lng ung ngayon isa iba dyan jan dito kay video sir kuya ate idol sangkay kasangkay vince tv vid kang mag nag we they can all one would if on me from as or what its very when were had there your do im dont has than because love candy candies kendi kendy""".split())
V=TfidfVectorizer(lowercase=True,token_pattern=r'[a-zñ]{3,}',stop_words=list(st),min_df=6,max_df=.25,sublinear_tf=True)
X=V.fit_transform(c.text); W=np.array(V.get_feature_names_out()); ok=np.asarray(X.sum(1)).ravel()>0; X=X[ok]; c=c[ok].reset_index(drop=True)
for k in (6,8,10,12):
    L=[NMF(k,init='nndsvdar',random_state=s,max_iter=400).fit_transform(X).argmax(1) for s in range(5)]
    print(k,'stability',round(np.mean([nmi(L[i],L[j]) for i in range(5) for j in range(i)]),2))
m=NMF(10,init='nndsvd',random_state=0,max_iter=500); D=m.fit_transform(X); c['t']=D.argmax(1)
for t in range(10):
    g=c[c.t==t]; print('\nT',t,len(g),f'{len(g)/len(c):.0%}','videos',g.video.nunique(),'top video share',f'{g.video.value_counts(normalize=True).iloc[0]:.0%}','|',' '.join(W[m.components_[t].argsort()[::-1][:13]]))
print('NMI topic vs video',round(nmi(c.t,c.video),2))
