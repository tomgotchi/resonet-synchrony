"""Views by video format, controlling for channel size and age. Input: JSON rows of video statistics"""
import pandas as pd,json,numpy as np,re,warnings,statsmodels.formula.api as smf; warnings.filterwarnings('ignore')
d=pd.DataFrame(json.load(open(__import__('sys').argv[1]))); mx=d[d.title.str.contains('MaxxNgDating')].ch.iloc[0]
p=d[(d.co=='PH')|d.title.str.contains(r'philippin|filipin|pinoy|pinas|tagalog|\bng\b|\bang\b|\bsa\b',case=False)]; p=p[(p['sub']>=1000)&(p.views>=100)&(p.ch!=mx)].copy()
p['nost']=p.title.str.contains(r"nostalg|90.?s|80.?s|2000.?s|childhood|noon|throwback|batang|dati",case=False).astype(int)
p['muk']=p.title.str.contains(r"mukbang|asmr|eating|satisfying",case=False).astype(int); p['short']=(p.dur<=60).astype(int)
p['lv']=np.log(p.views);p['ls']=np.log(p['sub']);p['age']=np.log((pd.Timestamp('2027-01-02')-pd.to_datetime(p['pub'])).dt.days.clip(lower=1))
def fit(q,l):
    m=smf.ols('lv~ls+age+nost+muk+short',q).fit(cov_type='cluster',cov_kwds={'groups':q.ch.astype('category').cat.codes}); lo,hi=np.exp(m.conf_int().loc['nost']); print(l,len(q),'nost x',np.exp(m.params.nost).round(2),round(lo,2),round(hi,2),'| muk x',np.exp(m.params.muk).round(2))
    return np.exp(m.params.nost)
fit(p,'all no Maxx'); print(p[p.nost==1].ch.value_counts().head(6).to_string())
print('leave one channel out range',*(lambda z:(min(z),max(z)))([np.exp(smf.ols('lv~ls+age+nost+muk+short',p[p.ch!=c]).fit().params.nost) for c in p[p.nost==1].ch.unique()]))
fit(p[p.ch!=p[p.nost==1].ch.value_counts().index[0]],'drop top channel')
o=p.groupby(['ch','nost','muk']).agg(lv=('lv','median'),ls=('ls','first'),age=('age','median'),short=('short','mean')).reset_index(); fit(o,'one row per channel')
print(p[p.nost==1].sort_values('views',ascending=False)[['title','views','sub','ch']].head(14).to_string())
