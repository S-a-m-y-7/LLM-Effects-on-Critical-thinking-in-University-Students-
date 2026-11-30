"""Analysis of the LLM / critical-thinking crossover pilot.
Input: participant-level scores transcribed from Table 1 and Table A1 of the manuscript.
Run: python analysis.py   (prints all statistics reported in Section 3.5 and writes scores.csv)"""
import numpy as np, pandas as pd, json
from scipy import stats

# code, sequence, criterion scores [A,E,C,Cn] for Session1, Session2, Follow-up
raw = {
 "P1":("AI-first",[3,3,2,4],[4,1,3,1],[1,1,1,1]),
 "P2":("AI-first",[2,1,2,4],[1,1,2,1],[1,1,2,1]),
 "P3":("AI-first",[2,1,2,2],[2,2,2,1],[1,1,2,1]),
 "P4":("AI-first",[3,3,3,4],[1,1,2,1],[1,1,2,1]),
 "P5":("AI-first",[3,2,2,4],[2,2,2,2],[1,1,2,1]),
 "P6":("AI-first",[4,4,4,4],[1,1,2,1],[2,1,2,1]),
 "P7":("No-AI-first",[1,1,1,1],[3,3,3,3],[2,1,1,2]),
 "P8":("No-AI-first",[2,1,1,2],[3,3,2,1],[1,1,1,1]),
 "P9":("No-AI-first",[2,1,1,2],[3,3,3,3],[2,2,2,2]),
 "P10":("No-AI-first",[3,3,2,4],[3,4,3,4],[2,2,2,2]),
 "P11":("No-AI-first",[2,1,1,1],[3,3,4,3],[2,1,1,1]),
 "P12":("No-AI-first",[1,1,1,1],[3,3,3,3],[2,1,2,1]),
}
rows=[]
for p,(seq,s1,s2,fu) in raw.items():
    ai_first = seq=="AI-first"
    rows.append(dict(code=p,sequence=seq,S1=sum(s1),S2=sum(s2),FU=sum(fu),
        AI=sum(s1) if ai_first else sum(s2), NOAI=sum(s2) if ai_first else sum(s1)))
d=pd.DataFrame(rows); d["diff_AI_minus_noAI"]=d.AI-d.NOAI; d["FU_minus_noAI"]=d.FU-d.NOAI
d["sum_S1_S2"]=d.S1+d.S2; d["diff_S1_minus_S2"]=d.S1-d.S2
d.to_csv("scores.csv",index=False)
out={}
def tci(x):
    x=np.asarray(x,float); n=len(x); m=x.mean(); se=x.std(ddof=1)/np.sqrt(n)
    t=stats.t.ppf(.975,n-1); return m,m-t*se,m+t*se
rng=np.random.default_rng(2026)
def boot(x,B=20000):
    x=np.asarray(x,float); b=rng.choice(x,(B,len(x))).mean(1); return np.percentile(b,[2.5,97.5])
# 1. treatment effect
x=d.diff_AI_minus_noAI.values
m,lo,hi=tci(x); out["effect"]=dict(mean=m,ci=[lo,hi],boot_ci=list(boot(x)),sd=x.std(ddof=1),dz=m/x.std(ddof=1),
   t=stats.ttest_1samp(x,0).statistic,p_t=stats.ttest_1samp(x,0).pvalue,
   wilcoxon_p=stats.wilcoxon(x,zero_method="wilcox").pvalue, wilcoxon_p_exact=stats.wilcoxon(x,zero_method="wilcox",method="exact").pvalue,
   sign_p=stats.binomtest(11,11,0.5).pvalue, n_pos=int((x>0).sum()),n_zero=int((x==0).sum()),n_neg=int((x<0).sum()),
   median=float(np.median(x)), pct_of_max_range=m/12)
# per sequence
for s in ["AI-first","No-AI-first"]:
    xs=d[d.sequence==s].diff_AI_minus_noAI.values; out[f"effect_{s}"]=dict(zip(["mean","lo","hi"],tci(xs)))
# 2. period effect: (S1-S2) by sequence; effect of period = mean of the two sequence means /… in AB/BA, 
# period effect = (mean(S1-S2 | AI-first) + mean(S1-S2 | noAI-first))/2
a=d[d.sequence=="AI-first"].diff_S1_minus_S2.values; b=d[d.sequence=="No-AI-first"].diff_S1_minus_S2.values
pe=(a.mean()+b.mean())/2
# via two-sample on the (AI-first d) vs (noAI-first d): contrast a-b = 2*treatment... do period test with the AI-minus-noAI diffs
da=d[d.sequence=="AI-first"].diff_AI_minus_noAI.values; db=d[d.sequence=="No-AI-first"].diff_AI_minus_noAI.values
tt=stats.ttest_ind(da,db,equal_var=False)
sed=np.sqrt(da.var(ddof=1)/6+db.var(ddof=1)/6); dfw=(da.var(ddof=1)/6+db.var(ddof=1)/6)**2/((da.var(ddof=1)/6)**2/5+(db.var(ddof=1)/6)**2/5)
per=(da.mean()-db.mean())/2   # period 1 minus period 2, in points
per_se=sed/2; tcrit=stats.t.ppf(.975,dfw)
out["period"]=dict(est=per,ci=[per-tcrit*per_se,per+tcrit*per_se],p=tt.pvalue,mw_p=stats.mannwhitneyu(da,db).pvalue,
   mean_AIfirst=da.mean(),mean_noAIfirst=db.mean())
# 3. carryover: sums by sequence
sa=d[d.sequence=="AI-first"].sum_S1_S2.values; sb=d[d.sequence=="No-AI-first"].sum_S1_S2.values
t2=stats.ttest_ind(sa,sb,equal_var=False); diff=sa.mean()-sb.mean()
se2=np.sqrt(sa.var(ddof=1)/6+sb.var(ddof=1)/6); df2=(sa.var(ddof=1)/6+sb.var(ddof=1)/6)**2/((sa.var(ddof=1)/6)**2/5+(sb.var(ddof=1)/6)**2/5)
tc2=stats.t.ppf(.975,df2)
out["carryover"]=dict(mean_AIfirst=sa.mean(),mean_noAIfirst=sb.mean(),diff=diff,ci=[diff-tc2*se2,diff+tc2*se2],p=t2.pvalue,mw_p=stats.mannwhitneyu(sa,sb).pvalue,
   mean_total_AIfirst=sa.mean()/2, mean_total_noAIfirst=sb.mean()/2)
# 4. unaided comparison between groups (main-session no-AI score)
na=d[d.sequence=="AI-first"].NOAI.values; nb=d[d.sequence=="No-AI-first"].NOAI.values
t3=stats.ttest_ind(na,nb,equal_var=False); dd=na.mean()-nb.mean()
se3=np.sqrt(na.var(ddof=1)/6+nb.var(ddof=1)/6); df3=(na.var(ddof=1)/6+nb.var(ddof=1)/6)**2/((na.var(ddof=1)/6)**2/5+(nb.var(ddof=1)/6)**2/5)
tc3=stats.t.ppf(.975,df3)
out["unaided_groups"]=dict(AIfirst=na.mean(),noAIfirst=nb.mean(),diff=dd,ci=[dd-tc3*se3,dd+tc3*se3],p=t3.pvalue,mw_p=stats.mannwhitneyu(na,nb).pvalue)
# 5. follow-up vs own no-AI score
f=d.FU_minus_noAI.values; m,lo,hi=tci(f)
out["followup"]=dict(mean=m,ci=[lo,hi],boot_ci=list(boot(f)),dz=m/f.std(ddof=1),p_t=stats.ttest_1samp(f,0).pvalue,
   wilcoxon_p=stats.wilcoxon(f,zero_method="wilcox").pvalue,up=int((f>0).sum()),eq=int((f==0).sum()),down=int((f<0).sum()))
for s in ["AI-first","No-AI-first"]:
    fs=d[d.sequence==s].FU_minus_noAI.values; out[f"followup_{s}"]=dict(zip(["mean","lo","hi"],tci(fs)))
# AI-first vs no-AI-first follow-up change
fa=d[d.sequence=="AI-first"].FU_minus_noAI.values; fb=d[d.sequence=="No-AI-first"].FU_minus_noAI.values
t4=stats.ttest_ind(fa,fb,equal_var=False); out["followup_between"]=dict(diff=fa.mean()-fb.mean(),p=t4.pvalue,mw_p=stats.mannwhitneyu(fa,fb).pvalue)
# 6. descriptives
for c in ["AI","NOAI","FU"]: out[f"desc_{c}"]=dict(mean=d[c].mean(),sd=d[c].std(ddof=1),min=int(d[c].min()),max=int(d[c].max()))
# 7. per-criterion mean difference with CI (AI - noAI), criterion level
crit=["Assumptions","Evidence","Counterarguments","Conclusion"]
cd={}
for k,c in enumerate(crit):
    v=[]
    for p,(seq,s1,s2,fu) in raw.items():
        ai,no=(s1,s2) if seq=="AI-first" else (s2,s1); v.append(ai[k]-no[k])
    m,lo,hi=tci(v); cd[c]=dict(mean=m,lo=lo,hi=hi,wilcoxon_p=stats.wilcoxon(v,zero_method="wilcox").pvalue)
out["criteria"]=cd
json.dump(out,open("stats.json","w"),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))
