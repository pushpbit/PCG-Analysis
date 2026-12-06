"""PCG manuscript reproduction and independent synthetic benchmark.
No waveform training or clinical validation is performed. See README.
"""
import argparse, csv, json, platform, re, sys, hashlib
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit, xlogy
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FAMILIES=['Gaussian','Low frequency','Clipping','Dropout','Respiratory','Speech','Environmental','Contact']
SELS=['C','U','Q','cSQI','Q+U','C+U','C+Q','C+cSQI','C+Q+U','All','Stacker']
SCEN=['PN16','CC22']; SEEDS=[42,123,2026]
# Explicit NEW assumptions, not recovered original parameters.
SHIFTS=dict(zip(FAMILIES,[.95,.22,.65,1.25,.75,.82,.71,.9]))
COMP=['LF','HF','clipping','dropout','impulsive']

def archive(docpath,out):
    d=Document(docpath); out.mkdir(parents=True,exist_ok=True)
    tables=out/'tables'; figs=out/'figures'; tables.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    for i,t in enumerate(d.tables,1):
        with (tables/f'Table_{i:02}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows([[c.text for c in r.cells] for r in t.rows])
    manifest=[]
    for i,shape in enumerate(d.inline_shapes,1):
        blip=shape._inline.xpath('.//a:blip')[0]; part=d.part.related_parts[blip.get(qn('r:embed'))]
        ext=Path(str(part.partname)).suffix; path=figs/f'Figure_{i:02}{ext}'; path.write_bytes(part.blob)
        manifest.append({'figure':i,'file':path.name,'sha256':hashlib.sha256(part.blob).hexdigest()})
    captions=[p.text for p in d.paragraphs if re.match(r'^(Figure|Table) \d+\.',p.text)]
    (out/'captions.txt').write_text('\n'.join(captions),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({'tables':len(d.tables),'figures':manifest,'provenance':'Extracted, not recalculated'},indent=2))
    assert len(d.tables)==17 and len(manifest)==17, 'Unexpected manuscript structure'
    print('Archived 17 tables and 17 figures:',out)
    return d

def curve(e,s,w=None):
    # Ascending unreliability; retain tied scores as a complete group.
    idx=np.argsort(s,kind='stable'); s=s[idx]; e=e[idx]; w=np.ones(len(e)) if w is None else w[idx]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    n=np.cumsum(w)[ends]; k=np.cumsum(w*e)[ends]; keep=np.r_[n[0]>0,np.diff(n)>0]; n=n[keep]; k=k[keep]
    c=n/w.sum(); r=k/n; g=k/w.sum(); dc=np.diff(np.r_[0,c])
    return c,r,float(dc@r),float(dc@g)

def metrics(y,p):
    pred=p>=.5; e=pred!=y; conf=np.maximum(p,1-p); bins=np.minimum((conf*15).astype(int),14)
    ece=sum(np.mean(bins==b)*abs(np.mean(conf[bins==b])-np.mean(~e[bins==b])) for b in np.unique(bins))
    sen=np.mean(pred[y==1]); spe=np.mean(~pred[y==0]); return dict(AUROC=roc_auc_score(y,p),F1=f1_score(y,pred),Sensitivity=sen,Specificity=spe,Error=e.mean(),Accuracy=1-e.mean(),Balanced_acc=(sen+spe)/2,ECE=ece,Brier=np.mean((p-y)**2))

def midrank(ref,x):
    ref=np.sort(ref); return (np.searchsorted(ref,x,'left')+np.searchsorted(ref,x,'right'))/(2*len(ref))

def entropy(p):
    return -xlogy(p,p)-xlogy(1-p,1-p)

def base(rng,n,pos):
    y=np.zeros(n,dtype=int); y[:pos]=1; rng.shuffle(y)
    return dict(y=y,z=rng.normal(0,1,n),noise=rng.normal(0,1,n),u=rng.normal(0,.35,n),q=rng.normal(0,1,(n,5)),cycle=rng.normal(0,1,n),mc=rng.normal(0,1,(n,30)),variants=np.column_stack([np.random.default_rng(seed+n+pos).normal(0,.55,n) for seed in SEEDS[1:]]))

def generate(b,scenario,family,level):
    y=b['y']; sign=2*y-1; shift=SHIFTS.get(family,0)*level/3; gap=1.48 if scenario=='PN16' else 1.40
    # Shared latent difficulty/noise across conditions, no fitting to table targets.
    logits=2.0*(sign*(gap-.65*shift)+b['z']+shift*b['noise'])
    p=expit(logits); spread=np.exp(-.5*np.abs(logits)+b['u']+.40*shift)
    mc=expit(logits[:,None]+spread[:,None]*b['mc']); u=np.maximum(entropy(mc.mean(1))-entropy(mc).mean(1),0)
    quality=expit(b['q']*.9+shift*.95); cycle=expit(.85-.35*np.abs(b['z'])-.9*shift+b['cycle']*.65)
    return p,u,quality,cycle,logits

def score_raw(p,u,q,cy,refq):
    bad=np.column_stack([midrank(refq[:,j],q[:,j]) for j in range(5)])
    return np.column_stack([1-np.maximum(p,1-p),u,bad.mean(1),1-cy]),bad

def scores(raw,ref,scaler,model):
    a,b,c,d=np.column_stack([midrank(ref[:,j],raw[:,j]) for j in range(4)]).T
    return dict(zip(SELS,[raw[:,0],raw[:,1],raw[:,2],raw[:,3],(c+b)/2,(a+b)/2,(a+c)/2,(a+d)/2,(a+c+b)/3,(a+c+b+d)/4,model.predict_proba(scaler.transform(raw))[:,1]]))

def holm(p):
    order=np.argsort(p); v=np.maximum.accumulate(np.array(p)[order]*(len(p)-np.arange(len(p)))); out=np.empty(len(p)); out[order]=np.minimum(v,1); return out

def bootstrap(e,ss,nboot,rng):
    # Same resampled unit multiplicities for every selector; vectorized batches.
    n=len(e); keys=list(ss); vals=np.empty((nboot,len(keys)))
    orders=[np.argsort(ss[k],kind='stable') for k in keys]
    ends=[np.r_[np.flatnonzero(np.diff(ss[k][o])!=0),n-1] for k,o in zip(keys,orders)]
    for start in range(0,nboot,200):
        m=min(200,nboot-start); w=rng.multinomial(n,np.full(n,1/n),size=m)
        for j,(o,en) in enumerate(zip(orders,ends)):
            wo=w[:,o]; cnt=np.cumsum(wo,axis=1)[:,en]; err=np.cumsum(wo*e[o],axis=1)[:,en]; dc=np.diff(cnt,axis=1,prepend=0)/n
            vals[start:start+m,j]=np.sum(dc*np.divide(err,cnt,out=np.zeros_like(err,dtype=float),where=cnt>0),axis=1)
    delta=vals[:,1:]-vals[:,[0]]; lo,hi=np.quantile(delta,[.025,.975],axis=0)
    p=np.minimum(1,2*np.minimum((1+(delta<=0).sum(0))/(nboot+1),(1+(delta>=0).sum(0))/(nboot+1)))
    return lo,hi,holm(p),p

def run_sim(out,nboot,device):
    out.mkdir(parents=True,exist_ok=True); (out/'tables').mkdir(exist_ok=True); (out/'figures').mkdir(exist_ok=True); (out/'predictions').mkdir(exist_ok=True)
    if device=='cuda':
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu')
        # Numerical cross-check only; simulation and bootstrap run on CPU.
        x=torch.tensor([-.7,0.,.7],device='cuda',dtype=torch.float64); np.testing.assert_allclose(torch.sigmoid(x).cpu().numpy(),expit(x.cpu().numpy())); gpu=torch.cuda.get_device_name(0)
    else: gpu=None
    import sklearn, scipy
    (out/'run_config.json').write_text(json.dumps(dict(provenance='Independent synthetic simulation; not original manuscript data',python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,gpu_crosscheck=gpu,compute='CPU',seeds=SEEDS,bootstrap=nboot,shifts=SHIFTS),indent=2))
    cls=[]; rel=[]; stats=[]; means=[]; ensemble=[]; ablation=[]; curves={}
    conditions=[('Original',0)]+[(f,l) for f in FAMILIES for l in (1,2,3)]
    for ix,sc in enumerate(SCEN):
        rng=np.random.default_rng(42+ix); val=base(rng,400,133 if ix==0 else 105); test=base(rng,350,116 if ix==0 else 92)
        pv,uv,qv,cv,zv=generate(val,sc,'Original',0); ref,_=score_raw(pv,uv,qv,cv,qv); scaler=StandardScaler().fit(ref); model=LogisticRegression(max_iter=1000).fit(scaler.transform(ref),(pv>=.5)!=val['y'])
        for f,l in conditions:
            p,u,q,cy,z=generate(test,sc,f,l); y=test['y']; e=((p>=.5)!=y).astype(int); raw,bad=score_raw(p,u,q,cy,qv); ss=scores(raw,ref,scaler,model); meta=dict(Scenario=sc,Condition=f,Severity=l)
            cls.append(dict(meta,**metrics(y,p))); means.append(dict(meta,U=u.mean(),Q=1-bad.mean(),cSQI=cy.mean()))
            pd.DataFrame(dict(y=y,p=p,**ss,**{f'component_{c}':bad[:,j] for j,c in enumerate(COMP)})).to_csv(out/'predictions'/f'{sc}_{f.replace(" ","_")}_{l}.csv',index=False)
            areas=[]
            for k,s in ss.items():
                c,r,a,g=curve(e,s); areas.append(a); fixed={f'Risk{int(t*100)}':r[min(np.searchsorted(c,t-1e-12),len(r)-1)] for t in (.7,.8,.9)}
                rel.append(dict(meta,Selector=k,AURC=a,AUGRC=g,Failure_AUROC=roc_auc_score(e,s),Failure_AUPRC=average_precision_score(e,s),**fixed))
                if l==0: curves[sc,k]=(c,r)
            lo,hi,h,pv0=bootstrap(e,ss,nboot,rng)
            for j,k in enumerate(SELS[1:]): stats.append(dict(meta,Selector=k,Delta=areas[j+1]-areas[0],CI_low=lo[j],CI_high=hi[j],Holm_p=h[j],Raw_p=pv0[j]))
            if l==0:
                probs=[p,expit(z+test['variants'][:,0]),expit(z+test['variants'][:,1])]; probs.append(np.mean(probs,axis=0))
                for name,pr in zip(['Seed42','Seed123','Seed2026','Ensemble'],probs): ensemble.append(dict(Scenario=sc,Variant=name,**metrics(y,pr),AURC=curve((pr>=.5)!=y,1-np.maximum(pr,1-pr))[2]))
                variants={'All features':bad.mean(1),**{f'No {k}':np.delete(bad,j,axis=1).mean(1) for j,k in enumerate(COMP)},'Cycle only':1-cy}
                for name,s in variants.items(): ablation.append(dict(Scenario=sc,Variant=name,AURC=curve(e,s)[2],Failure_AUROC=roc_auc_score(e,s)))
        print('Completed',sc,flush=True)
    cl,rr,st,mm,en,ab=map(pd.DataFrame,[cls,rel,stats,means,ensemble,ablation]); orig=cl.Severity==0; severe=cl.Severity.isin([0,3]);
    for name,df in [('classification_all',cl),('selectors_all',rr),('bootstrap_all',st),('proxy_means_all',mm),('ensemble',en),('ablation',ab)]: df.to_csv(out/f'{name}.csv',index=False)
    def save(n,df): df.to_csv(out/'tables'/f'Table_{n:02}.csv',index=False,float_format='%.4f')
    save(6,cl.loc[severe,['Scenario','Condition','AUROC','F1','Sensitivity','Specificity','Error']]); save(7,cl.loc[orig,['Scenario','Accuracy','Balanced_acc','ECE','Brier']])
    for i,sc in enumerate(SCEN):
        sub=rr[(rr.Scenario==sc)&rr.Severity.isin([0,3])].pivot(index='Condition',columns='Selector',values='AURC')
        save(8+i,sub[SELS[:5]].reset_index()); save(10+i,sub[['C']+SELS[5:]].reset_index()); save(12+i,st[(st.Scenario==sc)&(st.Severity==0)][['Selector','Delta','CI_low','CI_high','Holm_p']]); save(14+i,rr[(rr.Scenario==sc)&(rr.Severity==0)][['Selector','Risk70','Risk80','Risk90','AURC','AUGRC']])
    save(16,en[['Scenario','Variant','AUROC','F1','ECE','Brier','AURC']]); save(17,ab)
    def finish(fig,n):
        fig.suptitle('Independent synthetic simulation — not original manuscript values',fontsize=10); fig.tight_layout(rect=[0,0,1,.95]); fig.savefig(out/'figures'/f'Figure_{n:02}.png',dpi=300); plt.close(fig)
    def trajectory(ax,df,col,sc):
        sub=df[df.Scenario==sc]; v=sub[sub.Severity==0][col].iloc[0]
        for f in FAMILIES: ax.plot(range(4),[v]+sub[sub.Condition==f].sort_values('Severity')[col].tolist(),marker='o',label=f)
        ax.set(xticks=range(4),xticklabels=['Original','Mild','Moderate','Severe'],ylabel=col,title=sc); ax.legend(fontsize=6)
    for n,col in [(7,'AUROC'),(8,'Error')]:
        fig,axs=plt.subplots(1,2,figsize=(10,4));
        for ax,sc in zip(axs,SCEN): trajectory(ax,cl,col,sc)
        finish(fig,n)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,sc in zip(axs,SCEN):
        for k in ['C','U','Q','cSQI','All','Stacker']: ax.plot(*curves[sc,k],label=k)
        ax.set(title=sc,xlabel='Coverage',ylabel='Selective risk'); ax.legend(fontsize=7)
    finish(fig,9)
    fig,axs=plt.subplots(1,2,figsize=(12,8))
    for ax,sc in zip(axs,SCEN):
        mat=rr[rr.Scenario==sc].pivot(index=['Condition','Severity'],columns='Selector',values='AURC')[SELS]; im=ax.imshow(mat,aspect='auto'); ax.set_xticks(range(len(SELS)),SELS,rotation=60); ax.set_yticks(range(len(mat)),[f'{a} {b}' for a,b in mat.index],fontsize=7); ax.set_title(sc); fig.colorbar(im,ax=ax)
    finish(fig,10)
    for n,sc in zip([11,12],SCEN):
        fig,axs=plt.subplots(1,3,figsize=(13,4))
        for ax,col in zip(axs,['U','Q','cSQI']): trajectory(ax,mm,col,sc)
        finish(fig,n)
    fig,axs=plt.subplots(1,2,figsize=(12,8))
    for ax,sc in zip(axs,SCEN):
        t=st[(st.Scenario==sc)&(st.Selector=='U')]; yy=np.arange(len(t)); ax.hlines(yy,t.CI_low,t.CI_high); ax.plot(t.Delta,yy,'o'); ax.axvline(0,ls='--'); ax.set_yticks(yy,[f'{a} {b}' for a,b in zip(t.Condition,t.Severity)],fontsize=7); ax.set(title=sc,xlabel='AURC(U) − AURC(C)')
    finish(fig,13)
    for n,df,col,label in [(14,rr[rr.Severity==0],'Risk80','Selector'),(15,en,'AURC','Variant'),(16,ab,'AURC','Variant')]:
        fig,axs=plt.subplots(1,2,figsize=(11,4))
        for ax,sc in zip(axs,SCEN):
            t=df[df.Scenario==sc]; ax.bar(t[label],t[col]); ax.tick_params(axis='x',rotation=60,labelsize=8); ax.set(title=sc,ylabel=col)
        finish(fig,n)
    print('Independent results:',out)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--manuscript',type=Path,default=Path('PCG_Manuscript_Refined(2).docx')); ap.add_argument('--out',type=Path,default=Path('PCG_Results')); ap.add_argument('--mode',choices=['archive','simulate','all'],default='all'); ap.add_argument('--bootstrap',type=int,default=5000); ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); args=ap.parse_args(); assert args.bootstrap>0
    if args.mode in ('archive','all'): archive(args.manuscript,args.out/'manuscript_original')
    if args.mode in ('simulate','all'):
        run_sim(args.out/'independent_simulation',args.bootstrap,args.device)
        # Static design tables and schematic figures are not outputs of numerical simulation.
        if args.mode=='all':
            import shutil
            src=args.out/'manuscript_original'; dst=args.out/'independent_simulation'
            for n in range(1,6): shutil.copy2(src/'tables'/f'Table_{n:02}.csv',dst/'tables')
            for n in [1,2,3,4,5,6,17]:
                for p in (src/'figures').glob(f'Figure_{n:02}.*'): shutil.copy2(p,dst/'figures')
            (dst/'STATIC_ITEMS.txt').write_text('Tables 1–5 and Figures 1–6, 17 are copied manuscript design/schematic items, not calculated simulation outputs.',encoding='utf-8')
if __name__=='__main__': main()
