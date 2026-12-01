"""Aggregation, statistics, tables and figures for Results R1-R10 (aligned with Methods R4: M15 calibration and
thresholds, M16 subgroups labelled exploratory, M18 four sensitivity conditions).
Usage: python analyse.py --data data/academic_integrity_records.csv --main results_main.pkl --outdir outputs
       (sensitivity conditions are read from results_noinfra.pkl, results_nopeer.pkl, results_noprevflags.pkl, results_noscorestd.pkl)"""
import pickle,numpy as np,pandas as pd,json,argparse,os
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve,f1_score,confusion_matrix,brier_score_loss
from sklearn.linear_model import LogisticRegression
ap=argparse.ArgumentParser(); ap.add_argument("--data",required=True); ap.add_argument("--main",default="results_main.pkl"); ap.add_argument("--outdir",default="outputs"); ap.add_argument("--config",default="config.json")
a=ap.parse_args(); os.makedirs(a.outdir,exist_ok=True)
CFG=json.load(open(a.config)); MARGIN=CFG["margin_f1"]
res=pickle.load(open(a.main,"rb")); R=sorted(res); J=len(R)
d=pd.read_csv(a.data); y=d.violation.values; prev=float(y.mean())
M=["xgb_pruned","xgb_full","rf","gb","svm","lr"]
LAB={"xgb_pruned":"Proposed (SHAP-pruned XGBoost)","xgb_full":"Ablated (XGBoost, no pruning)","rf":"Random forest","gb":"Gradient boosting","svm":"SVM (RBF)","lr":"Logistic regression"}
COL={"xgb_pruned":"#d95f02","xgb_full":"#55a868","rf":"#8172b3","gb":"#937860","svm":"#c44e52","lr":"#4c72b0"}
FEATS=res[R[0]]["feats"]; D=len(FEATS)
FAM={}
for f in ["avg_time_per_question_sec","session_duration_min","page_navigation_events","login_frequency_per_week","copy_paste_events","ip_address_changes","device_switch_count","forum_posts_count","submission_hour","time_to_deadline_hours"]: FAM[f]="Behavioural session logs"
for f in ["score_percent","total_attempt_count"]: FAM[f]="Assessment outcome"
for f in ["score_std_across_attempts","quiz_completion_speed_ratio","peer_similarity_score","idle_time_ratio","keystroke_variability_index","previous_flags_count"]: FAM[f]="Source-supplied derived indicators"
for f in ["course_level","late_submission","device_type_mobile","enrollment_part_time","device_os_version_Android","device_os_version_iOS","device_os_version_Windows"]: FAM[f]="Context"
INFRA=["device_type_mobile","device_os_version_Android","device_os_version_iOS","device_os_version_Windows","ip_address_changes","device_switch_count"]
A=lambda m,k:np.array([res[r]["models"][m][k] for r in R])
n_tr,n_va,n_te=res[R[0]]["n"]
ntr_l=[res[r]["n"][0] for r in R]; nva_l=[res[r]["n"][1] for r in R]; nte_l=[res[r]["n"][2] for r in R]; pte=[res[r]["pos"][2] for r in R]
ratio=float(np.mean(nte_l)/np.mean(ntr_l)); fac=1/J+ratio
def nb(dd):
    md=dd.mean(); sd=dd.std(ddof=1); se=np.sqrt(fac*sd**2); t=md/se if se>0 else np.nan; p=2*stats.t.sf(abs(t),J-1); tc=stats.t.ppf(.975,J-1)
    return dict(md=float(md),sd=float(sd),se=float(se),t=float(t),p=float(p),ci=[float(md-tc*se),float(md+tc*se)],dz=float(md/sd) if sd>0 else None)
ms=lambda v:[float(np.mean(v)),float(np.std(v,ddof=1))]
S={"J":J,"ratio":ratio,"fac":fac,"prev":prev,"n":[n_tr,n_va,n_te],"ntr_range":[min(ntr_l),max(ntr_l)],"nva_range":[min(nva_l),max(nva_l)],"nte_range":[min(nte_l),max(nte_l)],"pte_range":[min(pte),max(pte)]}
S["mean"]={m:{k:ms(A(m,k)) for k in ["acc","prec","rec","f1","roc","ap","fpr","spec","train_s","infer_us"]} for m in M}
S["cnt"]={m:{k:ms(A(m,k)) for k in ["tn","fp","fn","tp"]} for m in M}
pc={}
for m in M:
    tn,fp,fn,tp=A(m,"tn"),A(m,"fp"),A(m,"fn"),A(m,"tp"); p0=tn/(tn+fn); r0=tn/(tn+fp); f0=2*p0*r0/(p0+r0); pc[m]={k:ms(v) for k,v in dict(p0=p0,r0=r0,f0=f0).items()}
S["perclass0"]=pc
# secondary 2: comparisons on F1; also report FPR and precision differences (descriptive)
comp={}
for o in M[1:]:
    dd=A("xgb_pruned","f1")-A(o,"f1"); c=nb(dd); c["pb"]=min(1.0,5*c["p"]); sw=stats.shapiro(dd); c["sw"]=[float(sw[0]),float(sw[1])]; c["wins"]=int((dd>0).sum())
    c["fpr_diff"]=float((A("xgb_pruned","fpr")-A(o,"fpr")).mean()); c["prec_diff"]=float((A("xgb_pruned","prec")-A(o,"prec")).mean()); comp[o]=c
S["comp"]=comp
# secondary 1: non-inferiority
dd=A("xgb_pruned","f1")-A("xgb_full","f1"); c=nb(dd); tni=(dd.mean()+MARGIN)/c["se"]
S["noninf"]=dict(margin=MARGIN,lower=c["ci"][0],upper=c["ci"][1],t=float(tni),p_one_sided=float(stats.t.sf(tni,J-1)),sd_models=[float(A(m,"f1").std(ddof=1)) for m in M],md=c["md"],sd=c["sd"])
f1p=A("xgb_pruned","f1"); q1,q2,q3=np.percentile(f1p,[25,50,75]); ff=A("xgb_full","f1")
S["runlevel"]=dict(max=[float(f1p.max()),int(f1p.argmax())+1],min=[float(f1p.min()),int(f1p.argmin())+1],median=float(q2),iqr=[float(q1),float(q3)],full_max=[float(ff.max()),int(ff.argmax())+1],full_min=[float(ff.min()),int(ff.argmin())+1],paired_sd=float((f1p-ff).std(ddof=1)))
S["runs"]=[dict(run=r+1,seed=res[r]["seed"],k=res[r]["k"],**{m:float(res[r]["models"][m]["f1"]) for m in M}) for r in R]
ks=np.array([res[r]["k"] for r in R]); S["k"]=[float(ks.mean()),float(ks.std(ddof=1)),int(ks.min()),int(ks.max())]
ret=np.zeros(D)
for r in R:
    for f in res[r]["keep"]: ret[FEATS.index(f)]+=1
S["retention"]={FEATS[i]:int(ret[i]) for i in np.argsort(-ret,kind="stable")}
S["n_ever_retained"]=int((ret>0).sum()); S["all10"]=[FEATS[i] for i in range(D) if ret[i]==J]; S["never"]=[FEATS[i] for i in range(D) if ret[i]==0]
sm=np.array([res[r]["models"]["xgb_pruned"]["shap"] for r in R]); mu=sm.mean(0); sd=sm.std(0,ddof=1)
sg=np.array([res[r]["models"]["xgb_pruned"]["shap_signed"] for r in R]).mean(0)
dr=np.nanmean(np.array([res[r]["models"]["xgb_pruned"]["shap_dir"] for r in R]),axis=0)
order=np.argsort(-mu,kind="stable")
S["shap_all"]=[[FEATS[i],float(mu[i]),float(sd[i]),float(sg[i]),(float(dr[i]) if not np.isnan(dr[i]) else None),int(ret[i])] for i in order]
tot=mu.sum(); S["top2_share"]=float(mu[order[:2]].sum()/tot)
fam=pd.DataFrame({"f":FEATS,"fam":[FAM[f] for f in FEATS],"mu":mu,"ret":ret}).groupby("fam").agg(n=("f","count"),share=("mu","sum"),ret_total=("ret","sum")); fam["share"]/=tot; S["family"]=fam.reset_index().values.tolist()
S["infra_share"]=float(sum(mu[FEATS.index(f)] for f in INFRA)/tot); S["infra_ret"]={f:int(ret[FEATS.index(f)]) for f in INFRA}
rk_ret,rk_rem,pi_ret,pi_rem=[],[],[],[]
for r in R:
    sh=res[r]["models"]["xgb_full"]["shap"]; rank=(-sh).argsort().argsort()+1; pi=res[r]["models"]["xgb_full"]["perm"]
    keep=[FEATS.index(f) for f in res[r]["keep"]]; rem=[i for i in range(D) if i not in keep]
    rk_ret.append(rank[keep].mean()); rk_rem.append(rank[rem].mean()); pi_ret.append(pi[keep].mean()); pi_rem.append(pi[rem].mean())
S["ver"]={k:ms(v) for k,v in dict(rk_ret=rk_ret,rk_rem=rk_rem,pi_ret=pi_ret,pi_rem=pi_rem,pdiff=[res[r]["pdiff"] for r in R]).items()}
# ---- thresholds on the test partitions (proposed model), tau 0.2-0.8
grid=[0.2,0.3,0.4,0.5,0.6,0.7,0.8]; thr={t:[] for t in grid}; opt=[]; optt=[]
for r in R:
    mm=res[r]["models"]["xgb_pruned"]; s=mm["score"]; sv=mm["val_score"]; yt=res[r]["yte"]; yva=res[r]["yva"]
    for t in grid:
        pr=(s>=t).astype(int); tn,fp,fn,tp=confusion_matrix(yt,pr,labels=[0,1]).ravel()
        thr[t].append((fp/(fp+tn),tp/(tp+fn),tp/max(tp+fp,1),f1_score(yt,pr),tp,fp,fn,tn,fp/max(tp+fp,1)))
    ts=np.linspace(0.05,0.95,91); bt=ts[np.argmax([f1_score(yva,(sv>=t).astype(int)) for t in ts])]; optt.append(bt)
    pr=(s>=bt).astype(int); tn,fp,fn,tp=confusion_matrix(yt,pr,labels=[0,1]).ravel(); opt.append((fp/(fp+tn),tp/(tp+fn),tp/max(tp+fp,1),f1_score(yt,pr),fp/max(tp+fp,1)))
thr={t:np.array(v) for t,v in thr.items()}; opt=np.array(opt)
S["thr"]={str(t):dict(fpr=ms(v[:,0]),rec=ms(v[:,1]),prec=ms(v[:,2]),f1=ms(v[:,3]),wrong=ms(v[:,8]),runs_meeting_20=int((v[:,8]<=0.20).sum()),flags=float((v[:,4]+v[:,5]).mean())) for t,v in thr.items()}
S["opt"]=dict(thr=ms(optt),fpr=ms(opt[:,0]),rec=ms(opt[:,1]),prec=ms(opt[:,2]),f1=ms(opt[:,3]),wrong=ms(opt[:,4]))
per1000={}
for t in grid:
    v=thr[t]; rec=v[:,1].mean(); fpr=v[:,0].mean(); caught=1000*prev*rec; missed=1000*prev*(1-rec); fl=1000*(1-prev)*fpr
    per1000[str(t)]=dict(violations=1000*prev,caught=caught,missed=missed,honest_flagged=fl,flag_wrong_share=fl/(fl+caught) if fl+caught>0 else None)
S["per1000"]=per1000
TOL=0.20
meet=[t for t in grid if S["thr"][str(t)]["wrong"][0]<=TOL]; S["tolerance"]=dict(X=TOL,thresholds_meeting=meet,lowest=min(meet) if meet else None)
# ---- calibration (M15): Brier score and reliability, raw and Platt-recalibrated on the validation partition
def logit(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
cal={}; rel={}
for m in ["xgb_pruned","lr"]:
    br_raw,br_cal,mp_raw,mp_cal,ece_raw,ece_cal=[],[],[],[],[],[]; pooled=[]
    for r in R:
        mm=res[r]["models"][m]; st=mm["score"]; sv=mm["val_score"]; yt=res[r]["yte"]; yva=res[r]["yva"]
        pl=LogisticRegression(C=1e6,max_iter=1000).fit(logit(sv).reshape(-1,1),yva); sc=pl.predict_proba(logit(st).reshape(-1,1))[:,1]
        br_raw.append(brier_score_loss(yt,st)); br_cal.append(brier_score_loss(yt,sc)); mp_raw.append(st.mean()); mp_cal.append(sc.mean())
        pooled.append(np.c_[st,sc,yt])
    P=np.vstack(pooled); bins=np.linspace(0,1,11)
    def curve(p,yy):
        out=[]; ece=0
        for i in range(10):
            mk=(p>=bins[i])&((p<bins[i+1])|((i==9)&(p<=1)))
            if mk.sum()>0: out.append((float(p[mk].mean()),float(yy[mk].mean()),int(mk.sum()))); ece+=mk.sum()/len(p)*abs(p[mk].mean()-yy[mk].mean())
        return out,float(ece)
    cr,er=curve(P[:,0],P[:,2]); cc,ec=curve(P[:,1],P[:,2]); rel[m]=dict(raw=cr,cal=cc)
    ref_br=prev*(1-prev)
    cal[m]=dict(brier_raw=ms(br_raw),brier_cal=ms(br_cal),mean_pred_raw=ms(mp_raw),mean_pred_cal=ms(mp_cal),ece_raw=er,ece_cal=ec,brier_ref=ref_br,
                brier_change=nb(np.array(br_raw)-np.array(br_cal)))
S["cal"]=cal; S["rel"]=rel
# ---- subgroups (exploratory, M16)
sub={}
for name,col in [("device_type","device_type"),("enrollment_type","enrollment_type")]:
    sub[name]={}
    for v in sorted(d[col].unique()):
        L=[]
        for r in R:
            te=res[r]["te"]; yt=res[r]["yte"]; pr=res[r]["models"]["xgb_pruned"]["pred"]; mk=(d[col].values[te]==v)
            tn,fp,fn,tp=confusion_matrix(yt[mk],pr[mk],labels=[0,1]).ravel(); L.append((mk.sum(),f1_score(yt[mk],pr[mk]),fp/(fp+tn),tp/(tp+fn),tp/max(tp+fp,1)))
        sub[name][v]=np.array(L)
S["sub"]={n:{v:dict(n=float(x[:,0].mean()),f1=ms(x[:,1]),fpr=ms(x[:,2]),rec=ms(x[:,3]),prec=ms(x[:,4])) for v,x in dct.items()} for n,dct in sub.items()}
gap={}
for name,(hi,lo) in {"device_type":("mobile","desktop"),"enrollment_type":("part-time","full-time")}.items():
    gap[name]={lab:nb(sub[name][hi][:,i]-sub[name][lo][:,i]) for lab,i in [("f1",1),("fpr",2),("rec",3),("prec",4)]}
S["gap"]=gap
# ---- failure cases (pooled test predictions of the proposed model)
rows=[]
for r in R:
    te=res[r]["te"]; s=res[r]["models"]["xgb_pruned"]["score"]; p=res[r]["models"]["xgb_pruned"]["pred"]
    for i,sc,pr in zip(te,s,p): rows.append((r,i,sc,pr))
df=pd.DataFrame(rows,columns=["run","idx","score","pred"]); df["y"]=y[df.idx]; df["err"]=(df.pred!=df.y).astype(int)
F=["copy_paste_events","score_std_across_attempts","peer_similarity_score","avg_time_per_question_sec"]
for c in F: df[c]=d[c].values[df.idx]
tn_=df[(df.y==0)&(df.pred==0)]; fp_=df[(df.y==0)&(df.pred==1)]; tp_=df[(df.y==1)&(df.pred==1)]; fn_=df[(df.y==1)&(df.pred==0)]
O={"n_test_predictions":len(df),"fp_total":len(fp_),"fn_total":len(fn_)}
O["fp_ge07"]=int(((df.y==0)&(df.score>=.7)).sum()); O["fn_lt03"]=int(((df.y==1)&(df.score<.3)).sum()); O["fp_05_06"]=int(((df.y==0)&(df.score>=.5)&(df.score<.6)).sum())
O["medians"]={g:{f:float(x[f].median()) for f in F} for g,x in [("tn",tn_),("fp",fp_),("tp",tp_),("fn",fn_)]}
g=df.groupby("idx").agg(n=("err","size"),e=("err","sum")); mt=g[g.n>=2]; pe=df.err.mean()
O["consistency"]=dict(records_tested_ge2=int(len(mt)),overall_error_rate=float(pe),wrong_every=float((mt.e==mt.n).mean()),exp_wrong=float(np.mean(pe**mt.n.values)),right_every=float((mt.e==0).mean()),exp_right=float(np.mean((1-pe)**mt.n.values)),mean_times_tested=float(df.groupby("idx").size().mean()))
df["band"]=pd.cut(df.copy_paste_events,[-1,0,2,5,1e9],labels=["0","1-2","3-5",">5"])
O["bands"]={str(k):dict(n=int(len(x)),err=float(x.err.mean()),viol=float(x.y.mean()),fpr=float(((x.y==0)&(x.pred==1)).sum()/max((x.y==0).sum(),1)),rec=float(((x.y==1)&(x.pred==1)).sum()/max((x.y==1).sum(),1)),prec=float(((x.y==1)&(x.pred==1)).sum()/max((x.pred==1).sum(),1))) for k,x in df.groupby("band",observed=True)}
S["fail"]=O
# ---- PR curves and figures
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
gx=np.linspace(0,1,201); fig,ax=plt.subplots(figsize=(4.8,3.9)); curves={}
for m in ["xgb_pruned","xgb_full","lr"]:
    cs=[]
    for r in R:
        s=res[r]["models"][m]["score"]; pr,rc,_=precision_recall_curve(res[r]["yte"],s); o=np.argsort(rc); cs.append(np.interp(gx,rc[o],pr[o]))
    cs=np.array(cs); curves[m]=cs.mean(0)
    ax.plot(gx,cs.mean(0),color=COL[m],lw=1.8,ls={"xgb_pruned":"-","xgb_full":"--","lr":":"}[m],label=LAB[m]); ax.fill_between(gx,cs.mean(0)-cs.std(0,ddof=1),cs.mean(0)+cs.std(0,ddof=1),color=COL[m],alpha=.15,lw=0)
ax.axhline(prev,color="grey",lw=.8,ls=":"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0,1); ax.set_ylim(0,1.02); ax.legend(loc="upper right",fontsize=7.5,frameon=False)
fig.tight_layout(); fig.savefig(f"{a.outdir}/fig4_pr_curves.png",dpi=300); plt.close()
dd=curves["xgb_pruned"]-curves["xgb_full"]
S["pr"]=dict(crossings=int((np.diff((dd>0).astype(int))!=0).sum()),max_gap=float(np.abs(dd).max()),mean_abs_gap=float(np.abs(dd).mean()),share_above=float((dd>0).mean()),grid_points=len(gx))
fig,ax=plt.subplots(figsize=(6.0,3.8)); rs=np.random.RandomState(0)
for i,m in enumerate(M):
    v=A(m,"f1"); ax.boxplot(v,positions=[i],widths=.5,showfliers=False,medianprops=dict(color="black"),boxprops=dict(color=COL[m]),whiskerprops=dict(color=COL[m]),capprops=dict(color=COL[m])); ax.scatter(i+rs.uniform(-.15,.15,len(v)),v,s=14,color=COL[m],alpha=.8,zorder=3)
ax.set_xticks(range(len(M))); ax.set_xticklabels(["Proposed","Ablated","RF","GB","SVM","LR"]); ax.set_ylabel("F1 (violation class, τ = 0.5; SVM at its decision boundary)")
lo=min(A(m,"f1").min() for m in M); ax.set_ylim(lo-0.06,max(A(m,"f1").max() for m in M)+0.02)
for i,m in enumerate(M): ax.text(i,lo-0.055,f"{A(m,'f1').mean():.3f}\n± {A(m,'f1').std(ddof=1):.3f}",ha="center",fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{a.outdir}/fig5_f1_distribution.png",dpi=300); plt.close()
top=order[:10]; fig,ax=plt.subplots(figsize=(5.2,3.8)); ax.barh(range(len(top))[::-1],mu[top],xerr=sd[top],color=COL["xgb_pruned"],ecolor="black",error_kw=dict(lw=.8,capsize=2))
ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels([FEATS[i] for i in top],fontsize=8); ax.set_xlabel("Mean |SHAP value| (log-odds), held-out test partitions"); fig.tight_layout(); fig.savefig(f"{a.outdir}/fig6_shap_importance.png",dpi=300); plt.close()
fig,axs=plt.subplots(1,2,figsize=(6.2,3.0))
for ax,m in zip(axs,["xgb_full","xgb_pruned"]):
    c=np.array([[S["cnt"][m]["tn"][0],S["cnt"][m]["fp"][0]],[S["cnt"][m]["fn"][0],S["cnt"][m]["tp"][0]]]); n=c/c.sum(1,keepdims=True); ax.imshow(n,cmap="Blues",vmin=0,vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j,i,f"{n[i,j]:.3f}\n({c[i,j]:.1f})",ha="center",va="center",color="white" if n[i,j]>.5 else "black",fontsize=8)
    ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_xticklabels(["No violation","Violation"]); ax.set_yticklabels(["No violation","Violation"]); ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(["Ablated","Proposed"][m=="xgb_pruned"],fontsize=9)
    for s_ in ax.spines.values(): s_.set_visible(True)
fig.tight_layout(); fig.savefig(f"{a.outdir}/fig7_confusion.png",dpi=300); plt.close()
fig,ax=plt.subplots(figsize=(4.8,3.6)); T=np.array(grid)
for lab,c,col in [("False-positive rate","#c44e52",0),("Recall","#4c72b0",1),("Flag precision","#55a868",2),("F1","#d95f02",3)]:
    mu_=np.array([thr[t][:,col].mean() for t in grid]); sd_=np.array([thr[t][:,col].std(ddof=1) for t in grid]); ax.plot(T,mu_,color=c,marker="o",ms=3.5,label=lab); ax.fill_between(T,mu_-sd_,mu_+sd_,color=c,alpha=.15,lw=0)
ax.axvline(0.5,color="grey",lw=.8,ls=":"); ax.axhline(0.8,color="black",lw=.6,ls="--"); ax.text(0.205,0.815,"precision 0.80 (20% tolerance)",fontsize=7); ax.set_xlabel("Decision threshold"); ax.set_ylabel("Rate or score (test partitions)"); ax.set_ylim(0,1.02); ax.legend(frameon=False,fontsize=7.5,loc="center left")
fig.tight_layout(); fig.savefig(f"{a.outdir}/fig8_threshold.png",dpi=300); plt.close()
fig,axs=plt.subplots(1,2,figsize=(6.2,3.1),sharey=True)
for ax,m in zip(axs,["xgb_pruned","lr"]):
    for key,ls,lab in [("raw","-","Raw scores"),("cal","--","Recalibrated")]:
        pts=np.array([(p,o) for p,o,n in rel[m][key]]); ax.plot(pts[:,0],pts[:,1],marker="o",ms=3,ls=ls,label=lab)
    ax.plot([0,1],[0,1],color="grey",lw=.8,ls=":"); ax.set_title(["Proposed","Logistic regression"][m=="lr"],fontsize=9); ax.set_xlabel("Mean predicted score"); ax.set_xlim(0,1); ax.set_ylim(0,1)
axs[0].set_ylabel("Observed violation rate"); axs[0].legend(frameon=False,fontsize=7.5); fig.tight_layout(); fig.savefig(f"{a.outdir}/fig9_reliability.png",dpi=300); plt.close()
# ---- sensitivity conditions (M18)
base=res
cond={"noinfra":"results_noinfra.pkl","nopeer":"results_nopeer.pkl","noprevflags":"results_noprevflags.pkl","noscorestd":"results_noscorestd.pkl"}
SENS={}
for c,path in cond.items():
    if not os.path.exists(path): continue
    X=pickle.load(open(path,"rb")); Rn=sorted(X)
    if len(Rn)<J: SENS[c]={"incomplete":len(Rn)}; continue
    o={"n_features":len(X[Rn[0]]["feats"])}
    for m in ["xgb_pruned","xgb_full","lr"]:
        o[m]={k:ms([X[r]["models"][m][k] for r in R]) for k in ["f1","fpr","rec","prec","roc","ap"]}
        o[m]["f1_change"]=nb(np.array([res[r]["models"][m]["f1"]-X[r]["models"][m]["f1"] for r in R])); o[m]["fpr_change"]=nb(np.array([res[r]["models"][m]["fpr"]-X[r]["models"][m]["fpr"] for r in R])); o[m]["prec_change"]=nb(np.array([res[r]["models"][m]["prec"]-X[r]["models"][m]["prec"] for r in R]))
    kk=np.array([X[r]["k"] for r in R]); o["k"]=ms(kk); rt={}
    for r in R:
        for f in X[r]["keep"]: rt[f]=rt.get(f,0)+1
    o["retention"]=dict(sorted(rt.items(),key=lambda kv:-kv[1]))
    sh=np.array([X[r]["models"]["xgb_pruned"]["shap"] for r in R]).mean(0); fe=X[R[0]]["feats"]; o["top_shap"]=[[fe[i],float(sh[i])] for i in np.argsort(-sh)[:5]]
    # mobile-desktop gap
    gl=[];gf=[]
    for r in R:
        te=X[r]["te"]; yt=X[r]["yte"]; pr=X[r]["models"]["xgb_pruned"]["pred"]; v=d.device_type.values[te]; row=[]
        for lv in ["mobile","desktop"]:
            mk=(v==lv); tn,fp,fn,tp=confusion_matrix(yt[mk],pr[mk],labels=[0,1]).ravel(); row.append((f1_score(yt[mk],pr[mk]),fp/(fp+tn)))
        gl.append(row[0][0]-row[1][0]); gf.append(row[0][1]-row[1][1])
    o["gap_f1"]=ms(gl); o["gap_fpr"]=ms(gf); SENS[c]=o
S["sens"]=SENS
rows=[]
for r in R:
    for m in M:
        x=res[r]["models"][m]; rows.append(dict(run=r+1,seed=res[r]["seed"],model=m,k=res[r]["k"] if m=="xgb_pruned" else D,**{k:x[k] for k in ["acc","prec","rec","f1","roc","ap","fpr","tn","fp","fn","tp","train_s","infer_us","val_f1"]},retained=";".join(res[r]["keep"]) if m=="xgb_pruned" else ""))
pd.DataFrame(rows).to_csv(f"{a.outdir}/per_run_manifest.csv",index=False)
pd.DataFrame(S["shap_all"],columns=["feature","mean_abs_shap","sd","mean_signed_shap","direction_spearman","runs_retained"]).to_csv(f"{a.outdir}/shap_all_features.csv",index=False)
json.dump(S,open(f"{a.outdir}/summary.json","w"),indent=1,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o))
print("OK J=",J)
