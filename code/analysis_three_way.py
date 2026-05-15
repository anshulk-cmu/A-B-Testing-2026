"""
Run identical analysis pipeline on three datasets:
  (1) HUMAN only      — Qualtrics responses, Finished + valid Condition + attention pass
  (2) LLM only        — synthetic_v2.csv  (n=1200)
  (3) COMBINED        — human + synthetic stacked

Mirrors the comparison analysis from the prior turn:
  descriptives, reliability, ANOVA, Tukey HSD, Cohen's d,
  manip/attn rates, OLS (treatment dummies), OLS with covariates,
  Gender x Condition heterogeneity, item-level means, observed power.
"""
import warnings, pickle, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import f_oneway, tukey_hsd, chi2_contingency
import statsmodels.formula.api as smf
from statsmodels.stats.power import FTestAnovaPower
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
HUMAN_CSV = ROOT / "data" / "AI in Recruitment_April 19, 2026_23.04.csv"
SYNTH_CSV = ROOT / "code" / "synthetic_gen" / "outputs" / "synthetic_v2.csv"

# ------------------------------------------------------------------
# Likert mappings
# ------------------------------------------------------------------
LIKERT7 = {
    'Strongly Disagree': 1, 'Disagree': 2, 'Somewhat Disagree': 3,
    'Neutral': 4, 'Somewhat Agree': 5, 'Agree': 6, 'Strongly Agree': 7,
    # case variants
    'Strongly disagree': 1, 'somewhat disagree': 3, 'Somewhat disagree': 3,
    'Somewhat agree': 5, 'Strongly agree': 7,
}
AI_FREQ = {
    'Never': 1, 'Rarely (a few times a month)': 2, 'Sometimes (a few times a week)': 3,
    'Often (daily)': 4, 'Very often (multiple times a day)': 5,
}

ITEM_MAP = {  # Qualtrics -> synthetic schema
    'Q43_1':'Reapply', 'Q43_2':'Recommend',
    'Q43_3':'Trust_Fair', 'Q43_4':'Trust_Intentions', 'Q43_5':'Trust_Integrity',
    'Q43_6':'Fair_Communication', 'Q43_7':'Fair_Respectful', 'Q43_8':'Fair_Consideration',
    'Q43_9':'Care_Effort', 'Q43_10':'Care_Values',
}
DEMO_MAP = {'Q30':'Gender','Q33':'Field_of_Study','Q34':'Job_Search_Status'}

ITEMS = {
    'Behavioral_Intentions': ['Reapply','Recommend'],
    'Trust': ['Trust_Fair','Trust_Intentions','Trust_Integrity'],
    'Perceived_Fairness': ['Fair_Communication','Fair_Respectful','Fair_Consideration'],
    'Perceived_Care': ['Care_Effort','Care_Values'],
}
DVs = list(ITEMS.keys())
CONDS = ['Control','TreatmentA','TreatmentB']

# ------------------------------------------------------------------
# Load + clean HUMAN
# ------------------------------------------------------------------
def load_human():
    raw = pd.read_csv(HUMAN_CSV, skiprows=[1,2])
    df = raw[(raw['Finished']==True) & (raw['Condition'].isin(CONDS))].copy()
    df['attn_pass'] = (df['Q29']=='Somewhat Disagree').astype(int)
    df = df[df['attn_pass']==1].copy()           # standard quality filter
    # numeric Likert items
    for q,new in ITEM_MAP.items():
        df[new] = df[q].map(LIKERT7)
    # composites
    for comp,its in ITEMS.items():
        df[comp] = df[its].mean(axis=1)
    # demographics
    df['Gender'] = df['Q30']
    df['Field_of_Study'] = df['Q33']
    df['Job_Search_Status'] = df['Q34']
    df['AI_Usage_Freq'] = df['Q35'].map(AI_FREQ)
    df['Tech_Early_Adopter'] = df['Q36'].map(LIKERT7)
    df['Tech_AI_Comfort']    = df['Q37'].map(LIKERT7)
    df['Tech_AI_Quality']    = df['Q38'].map(LIKERT7)
    df['Tech_Attitude'] = df[['Tech_Early_Adopter','Tech_AI_Comfort','Tech_AI_Quality']].mean(axis=1)
    df['Manip_Pass'] = df['manip_pass'].astype(int)
    df['Source'] = 'human'
    return df

def load_synth():
    df = pd.read_csv(SYNTH_CSV)
    df = df.rename(columns={'group':'Condition'})
    df['attn_pass']  = df['Attn_Pass'].astype(int)
    df['Manip_Pass'] = df['Manip_Pass'].astype(int)
    df['Source'] = 'synth'
    return df

human = load_human()
synth = load_synth()

# Add helper indicators on both
for df in (human, synth):
    df['treatA'] = (df['Condition']=='TreatmentA').astype(int)
    df['treatB'] = (df['Condition']=='TreatmentB').astype(int)
    df['female'] = (df['Gender']=='Female').astype(int)

combined = pd.concat([human, synth], ignore_index=True)
combined['synth'] = (combined['Source']=='synth').astype(int)

print(f"HUMAN n = {len(human)}    | by condition: {human['Condition'].value_counts().to_dict()}")
print(f"LLM   n = {len(synth)}  | by condition: {synth['Condition'].value_counts().to_dict()}")
print(f"COMB  n = {len(combined)} | by source:    {combined['Source'].value_counts().to_dict()}")

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def cronbach_alpha(X):
    X = X.dropna()
    k = X.shape[1]
    iv = X.var(ddof=1); tv = X.sum(axis=1).var(ddof=1)
    return (k/(k-1))*(1 - iv.sum()/tv) if tv > 0 else np.nan

def cohens_d(x, y):
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx-1)*x.var(ddof=1)+(ny-1)*y.var(ddof=1))/(nx+ny-2))
    return (x.mean()-y.mean())/sp if sp > 0 else np.nan

# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------
def run_pipeline(df, label, include_source=False):
    out = {}
    bar = "="*92
    print("\n\n" + "#"*92)
    print(f"###   ANALYSIS — {label}   (n={len(df)})")
    print("#"*92)

    # 1. Descriptives ----------------------------------------------
    print("\n" + bar); print("1. DESCRIPTIVES BY CONDITION"); print(bar)
    rows=[]
    for dv in DVs:
        for c in CONDS:
            sub = df[df['Condition']==c][dv]
            rows.append({'DV':dv,'Condition':c,'N':len(sub),
                         'Mean':round(sub.mean(),3),'SD':round(sub.std(),3),
                         'SE':round(stats.sem(sub),3)})
    desc = pd.DataFrame(rows); out['descriptives']=desc
    for dv in DVs:
        print(f"\n  {dv}")
        print(f"  {'Condition':<14}{'N':<6}{'Mean':<10}{'SD':<10}{'SE':<8}")
        for c in CONDS:
            r = desc[(desc.DV==dv)&(desc.Condition==c)].iloc[0]
            print(f"  {c:<14}{r.N:<6}{r.Mean:<10.3f}{r.SD:<10.3f}{r.SE:<8.3f}")

    # 2. Reliability ----------------------------------------------
    print("\n" + bar); print("2. RELIABILITY (Cronbach's α)"); print(bar)
    rows=[]
    for comp,its in ITEMS.items():
        a = cronbach_alpha(df[its])
        corr = df[its].corr().values; n = len(its)
        avg_r = (corr.sum()-n)/(n*(n-1)) if n>1 else np.nan
        rows.append({'Scale':comp,'k_items':n,'alpha':round(a,3),'avg_inter_item_r':round(avg_r,3)})
    rel = pd.DataFrame(rows); out['reliability']=rel
    print(rel.to_string(index=False))

    # 3. ANOVA ----------------------------------------------------
    print("\n" + bar); print("3. ONE-WAY ANOVA (Condition → DV)"); print(bar)
    rows=[]
    pc = FTestAnovaPower()
    for dv in DVs:
        g = [df[df['Condition']==c][dv].values for c in CONDS]
        F,p = f_oneway(*g)
        grand = df[dv].mean()
        ssb = sum(len(gi)*(gi.mean()-grand)**2 for gi in g)
        sst = ((df[dv]-grand)**2).sum()
        eta2 = ssb/sst if sst>0 else np.nan
        f_eff = np.sqrt(eta2/(1-eta2)) if 1-eta2>0 else np.nan
        try:
            pwr = pc.solve_power(effect_size=f_eff, k_groups=3, nobs=len(df), alpha=0.05)
        except Exception:
            pwr = np.nan
        rows.append({'DV':dv,'F':round(F,3),'p':round(p,4),
                     'eta_sq':round(eta2,4),'Cohen_f':round(f_eff,3),
                     'power@n':round(pwr,3)})
    an = pd.DataFrame(rows); out['anova']=an
    print(an.to_string(index=False))

    # 4. Tukey HSD ------------------------------------------------
    print("\n" + bar); print("4. TUKEY HSD (pairwise)"); print(bar)
    rows=[]
    for dv in DVs:
        g = [df[df['Condition']==c][dv].values for c in CONDS]
        try:
            t = tukey_hsd(*g)
            for i,j in [(0,1),(0,2),(1,2)]:
                rows.append({'DV':dv,'Pair':f'{CONDS[i]} - {CONDS[j]}',
                             'Mean_diff':round(t.statistic[i,j],3),
                             'p_tukey':round(t.pvalue[i,j],6)})
        except Exception as e:
            rows.append({'DV':dv,'Pair':'ERR','Mean_diff':np.nan,'p_tukey':np.nan})
    tk = pd.DataFrame(rows); out['tukey']=tk
    print(tk.to_string(index=False))

    # 5. Cohen's d for key contrasts ------------------------------
    print("\n" + bar); print("5. COHEN'S d FOR KEY CONTRASTS"); print(bar)
    rows=[]
    for dv in DVs:
        for a,b,lab in [('Control','TreatmentA','C−A'),('TreatmentB','TreatmentA','B−A'),
                        ('Control','TreatmentB','C−B')]:
            x = df[df['Condition']==a][dv].values
            y = df[df['Condition']==b][dv].values
            rows.append({'DV':dv,'Contrast':lab,'d':round(cohens_d(x,y),3)})
    d = pd.DataFrame(rows); out['cohens_d']=d
    print(d.to_string(index=False))

    # 6. Manip + Attn rates --------------------------------------
    print("\n" + bar); print("6. MANIPULATION + ATTENTION CHECK PASS RATES"); print(bar)
    rows=[]
    for c in CONDS:
        sub = df[df['Condition']==c]
        rows.append({'Condition':c,'N':len(sub),
                     'Manip_pass_pct':f"{100*sub['Manip_Pass'].mean():.1f}%",
                     'Attn_pass_pct':f"{100*sub['attn_pass'].mean():.1f}%"})
    ck = pd.DataFrame(rows); out['checks']=ck
    print(ck.to_string(index=False))
    try:
        ct = pd.crosstab(df['Condition'], df['Manip_Pass'])
        chi2,p,_,_ = chi2_contingency(ct)
        print(f"\n  Manipulation check χ²(2) = {chi2:.2f}, p = {p:.4f}")
    except Exception:
        pass

    # 7. OLS w/ treatment dummies (Control reference) ------------
    print("\n" + bar); print("7. OLS — Y ~ treatA + treatB  (Control = reference)"); print(bar)
    rows=[]
    for dv in DVs:
        m = smf.ols(f'{dv} ~ treatA + treatB', data=df).fit()
        rows.append({'DV':dv,
                     'β_A':round(m.params['treatA'],3),'SE_A':round(m.bse['treatA'],3),'p_A':round(m.pvalues['treatA'],4),
                     'β_B':round(m.params['treatB'],3),'SE_B':round(m.bse['treatB'],3),'p_B':round(m.pvalues['treatB'],4),
                     'R²':round(m.rsquared,4),'N':int(m.nobs)})
    reg = pd.DataFrame(rows); out['reg_treat']=reg
    print(reg.to_string(index=False))

    # 8. OLS with covariates --------------------------------------
    print("\n" + bar); print("8. OLS WITH COVARIATES (female, AI_Usage_Freq, Tech_Attitude)"); print(bar)
    rows=[]
    formula_extra = "treatA + treatB + female + AI_Usage_Freq + Tech_Attitude"
    if include_source:
        formula_extra += " + synth"
    for dv in DVs:
        try:
            m = smf.ols(f'{dv} ~ {formula_extra}', data=df).fit()
            r = {'DV':dv,
                 'β_A':round(m.params.get('treatA',np.nan),3),'p_A':round(m.pvalues.get('treatA',np.nan),4),
                 'β_B':round(m.params.get('treatB',np.nan),3),'p_B':round(m.pvalues.get('treatB',np.nan),4),
                 'β_female':round(m.params.get('female',np.nan),3),'p_fem':round(m.pvalues.get('female',np.nan),4),
                 'β_AI':round(m.params.get('AI_Usage_Freq',np.nan),3),'p_AI':round(m.pvalues.get('AI_Usage_Freq',np.nan),4),
                 'β_tech':round(m.params.get('Tech_Attitude',np.nan),3),'p_tech':round(m.pvalues.get('Tech_Attitude',np.nan),4),
                 'R²':round(m.rsquared,4)}
            if include_source:
                r['β_synth']=round(m.params.get('synth',np.nan),3)
                r['p_synth']=round(m.pvalues.get('synth',np.nan),4)
            rows.append(r)
        except Exception as e:
            rows.append({'DV':dv,'error':str(e)[:60]})
    cov = pd.DataFrame(rows); out['reg_cov']=cov
    print(cov.to_string(index=False))

    # 9. Heterogeneity: Gender × Condition ------------------------
    print("\n" + bar); print("9. HETEROGENEITY — Gender × Condition"); print(bar)
    rows=[]
    for dv in DVs:
        try:
            m = smf.ols(f'{dv} ~ treatA + treatB + female + treatA:female + treatB:female', data=df).fit()
            rows.append({'DV':dv,
                         'β_A:fem':round(m.params['treatA:female'],3),'p_A:fem':round(m.pvalues['treatA:female'],4),
                         'β_B:fem':round(m.params['treatB:female'],3),'p_B:fem':round(m.pvalues['treatB:female'],4)})
        except Exception as e:
            rows.append({'DV':dv,'error':str(e)[:60]})
    het = pd.DataFrame(rows); out['het']=het
    print(het.to_string(index=False))

    # 10. Item-level means ---------------------------------------
    print("\n" + bar); print("10. ITEM-LEVEL MEANS BY CONDITION"); print(bar)
    rows=[]
    for comp,its in ITEMS.items():
        for it in its:
            r = {'Scale':comp,'Item':it}
            for c in CONDS:
                r[c] = round(df[df['Condition']==c][it].mean(),2)
            rows.append(r)
    item = pd.DataFrame(rows); out['items']=item
    print(item.to_string(index=False))

    return out

# ------------------------------------------------------------------
# Run all three
# ------------------------------------------------------------------
res_human = run_pipeline(human,    "HUMAN ONLY")
res_llm   = run_pipeline(synth,    "LLM (SYNTHETIC v2) ONLY")
res_comb  = run_pipeline(combined, "COMBINED (Human + LLM)", include_source=True)

# Bonus on combined: Source main effect
print("\n" + "="*92)
print("BONUS — pooled OLS with Source FE only (gut check on human vs llm gap)")
print("="*92)
for dv in DVs:
    m = smf.ols(f'{dv} ~ treatA + treatB + synth', data=combined).fit()
    print(f"  {dv:<24} synth={m.params['synth']:+.3f} (p={m.pvalues['synth']:.4f})  "
          f"treatA={m.params['treatA']:+.3f} (p={m.pvalues['treatA']:.4f})  "
          f"treatB={m.params['treatB']:+.3f} (p={m.pvalues['treatB']:.4f})  R²={m.rsquared:.4f}")

# Save artefacts
out_dir = ROOT / "results"
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / 'three_way_results.pkl', 'wb') as f:
    pickle.dump({'human':res_human,'llm':res_llm,'combined':res_comb}, f)
human.to_csv(out_dir / 'human_clean.csv', index=False)
combined.to_csv(out_dir / 'combined.csv', index=False)
print(f"\nWrote results pickle + cleaned CSVs to {out_dir}")
