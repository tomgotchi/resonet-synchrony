"""Do comment themes earn more likes? Logit with video effects plus permutation test. Result: no."""
import json,re,numpy as np,pandas as pd,statsmodels.formula.api as smf,warnings
warnings.filterwarnings('ignore')
c=pd.DataFrame(json.load(open(__import__('sys').argv[1])))
T={'nostalgia':r"bata pa|nung bata|noong bata|nostalg|childhood|miss|naalala|naaalala|alala|memor|elementary|grade \w+|90'?s|80'?s",
'taste':r"lasa|sarap|flavou?r|matamis|tamis|asim|taste|delicious|yummy|anghang",'price':r"piso|pesos?\b|sentimo|centavo|cents?\b|\bmahal (?:na|ng|pa)|\bmura|presyo|singko",
'want_back':r"ibalik|maibalik|bring back|sana (?:may|meron|bumalik|gumawa)|saan (?:may|nakaka|pwede)|where (?:can|to)|hanap",'funny':r"haha|😂|🤣|lol|hehe",'sharing':r"kaklase|classmate|kapatid|kaibigan|barkada|friends?|mama|papa|nanay|tatay|lola|lolo|tita"}
for k,p in T.items(): c[k]=c.text.str.contains(p,case=False).astype(int)
c['ll']=np.log(c.text.str.split().str.len()); c['liked']=(c.likes>0).astype(int); c['yr']=c.year.astype(int)
g=c.groupby('video').liked; c=c[(g.transform('size')>=8)&g.transform('mean').between(.01,.99)]
print(len(c),c.video.nunique(),'liked',c.liked.mean().round(2))
f='liked~'+'+'.join(T)+'+ll+C(yr)+C(video)'
r=smf.logit(f,c).fit(disp=0,method='bfgs',maxiter=800,cov_type='cluster',cov_kwds={'groups':c.video.astype('category').cat.codes})
ps=[]
for k in T:
    lo,hi=np.exp(r.conf_int().loc[k]); print(k,'n',c[k].sum(),'raw',c[c[k]==1].liked.mean().round(2),'OR',np.exp(r.params[k]).round(2),f'{lo:.2f}-{hi:.2f}','p',r.pvalues[k].round(4)); ps.append(r.pvalues[k])
from statsmodels.stats.multitest import multipletests
print('FDR',dict(zip(T,multipletests(ps,method='fdr_bh')[1].round(3))))
# permutation within video on residual log-length strata
rng=np.random.default_rng(0); c['s']=c.video+'_'+(c.ll>c.groupby('video').ll.transform('median')).astype(str)
for k in T:
    a=c[k].values;y=c.liked.values;idx=[v for v in c.reset_index(drop=True).groupby('s').indices.values()]
    ob=y[a==1].mean()-y[a==0].mean();z=[]
    for _ in range(500):
        q=y.copy()
        for i in idx:q[i]=rng.permutation(q[i])
        z.append(q[a==1].mean()-q[a==0].mean())
    print(k,'excess',round(ob-np.mean(z),3),'perm p',np.mean(np.abs(np.array(z)-np.mean(z))>=abs(ob-np.mean(z))))
