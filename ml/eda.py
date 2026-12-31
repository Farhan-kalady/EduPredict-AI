"""Exploratory analysis of OULAD. Writes tables, figures and EDA_Findings.md.  Run: python -m ml.eda"""
import gc, numpy as np, pandas as pd, psutil
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ml.config import *
from ml import data
start_run("eda")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
COL = {"Distinction": "#1b7f5c", "Pass": "#3b77b5", "Fail": "#d1602b", "Withdrawn": "#8a8f98"}; ORD = list(COL)
def save(df, n, index=False): df.to_csv(EDA_T / f"{n}.csv", index=index); print(n, df.shape); return df
def fig(n): plt.savefig(EDA_F / f"{n}.png"); plt.close()
print("RAM free GB", round(psutil.virtual_memory().available / 2**30, 1))

# ---- 1. profile of the seven files
CK = {"courses": KEYS[:2], "assessments": ["id_assessment"], "studentInfo": KEYS, "studentRegistration": KEYS,
      "studentAssessment": ["id_assessment", "id_student"], "vle": ["id_site"]}
prof, cols = [], []
def profile(n, d, key):
    prof.append({"file": n + ".csv", "rows": len(d), "columns": d.shape[1], "candidate_key": "+".join(key),
                 "key_duplicates": int(d.duplicated(key).sum()), "exact_duplicate_rows": int(d.duplicated().sum())})
for n, key in CK.items():
    raw = pd.read_csv(DATA / f"{n}.csv", dtype=str, keep_default_na=False); profile(n, raw, key)
    typed = data.read(n)
    for c in raw: cols.append({"file": n + ".csv", "column": c, "dtype": str(typed[c].dtype), "empty": int((raw[c] == "").sum()),
                               "question_mark": int((raw[c] == "?").sum()), "missing_pct": round(100 * typed[c].isna().mean(), 2), "unique": int(typed[c].nunique())})
v = pd.read_csv(DATA / "studentVle.csv", dtype={"code_module": "category", "code_presentation": "category", "id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"})
profile("studentVle", v, KEYS + ["id_site", "date"])
for c in v: cols.append({"file": "studentVle.csv", "column": c, "dtype": str(v[c].dtype), "empty": int(v[c].isna().sum()), "question_mark": 0, "missing_pct": 0.0, "unique": int(v[c].nunique())})
vle_keys = v[KEYS].drop_duplicates().astype({"code_module": str, "code_presentation": str}); vle_sites = v.id_site.drop_duplicates()
vday = (int(v.date.min()), int(v.date.max())); del v; gc.collect()
prof = save(pd.DataFrame(prof), "T01_file_profile"); cols = save(pd.DataFrame(cols), "T02_column_profile")

# ---- 2. counts
e = data.enrolments(); s = data.scores(e); w = data.weekly(e, rebuild=True)
rep = e.id_student.value_counts(); oc = e.final_result.value_counts()
cnt = {"unique students": e.id_student.nunique(), "student-module records": len(e), "modules": e.code_module.nunique(),
       "module presentations": len(e[KEYS[:2]].drop_duplicates()), "students with more than one registration": int((rep > 1).sum()),
       "records with previous attempts": int((e.num_of_prev_attempts > 0).sum()), **{f"outcome {k}": int(oc[k]) for k in ORD},
       "primary cohort (Pass, Distinction, Fail)": int(oc.drop("Withdrawn").sum()), "lower risk": int(oc.Pass + oc.Distinction), "at risk": int(oc.Fail),
       "VLE activity types": data.read("vle").activity_type.nunique(), "first VLE day": vday[0], "last VLE day": vday[1]}
REPORT = {"unique students": 28785, "student-module records": 32593, "modules": 7, "module presentations": 22, "students with more than one registration": 3538,
          "outcome Pass": 12361, "outcome Distinction": 3024, "outcome Fail": 7052, "outcome Withdrawn": 10156, "primary cohort (Pass, Distinction, Fail)": 22437, "VLE activity types": 20, "first VLE day": -25, "last VLE day": 269}
c = pd.DataFrame({"item": cnt.keys(), "local_value": cnt.values()}); c["initial_report"] = c["item"].map(REPORT).astype("Int64")
c["match"] = np.where(c.initial_report.isna(), "not stated", np.where((c.local_value == c.initial_report).fillna(False).astype(bool), "yes", "NO")); save(c, "T03_counts_vs_initial_report")
pr = e[e.final_result != "Withdrawn"]
save(pd.DataFrame([["All records, Withdrawn separate", *[int(oc[k]) for k in ORD], len(e), round(100 * oc.Fail / len(e), 2)],
                   ["Primary cohort (Withdrawn removed)", int(oc.Distinction), int(oc.Pass), int(oc.Fail), 0, len(pr), round(100 * oc.Fail / len(pr), 2)],
                   ["If Withdrawn counted as at risk", *[int(oc[k]) for k in ORD], len(e), round(100 * (oc.Fail + oc.Withdrawn) / len(e), 2)]],
                  columns=["cohort", *ORD, "records", "at_risk_pct"]), "T04_cohort_class_balance")
bym = pd.crosstab(e.code_module, e.final_result)[ORD]; bym["records"] = bym.sum(axis=1); bym["fail_pct_primary"] = (100 * bym.Fail / (bym.records - bym.Withdrawn)).round(1); bym["withdrawn_pct"] = (100 * bym.Withdrawn / bym.records).round(1)
save(bym.reset_index(), "T05_outcome_by_module")

# ---- 3. joins
a, sa, reg, info, co, vl = (data.read(n) for n in ("assessments", "studentAssessment", "studentRegistration", "studentInfo", "courses", "vle"))
def un(l, r, k): m = l[k].drop_duplicates().merge(r[k].drop_duplicates(), how="left", on=k, indicator=True); return int((m._merge == "left_only").sum()), len(m)
J = []
def j(name, l, r, k, kind, note): n, t = un(l, r, k); J.append({"join": name, "keys": "+".join(k), "left_keys": t, "unmatched": n, "expected_cardinality": kind, "reading": note})
j("studentInfo to studentRegistration", info, reg, KEYS, "1:1", "Complete if 0")
j("studentInfo to courses", info, co, KEYS[:2], "m:1", "Complete if 0")
j("assessments to courses", a, co, KEYS[:2], "m:1", "Complete if 0")
j("studentAssessment to assessments", sa, a, ["id_assessment"], "m:1", "Complete if 0")
j("score rows to studentInfo", s, info, KEYS, "m:1", "Complete if 0")
j("studentVle to studentInfo", vle_keys, info, KEYS, "m:1", "Complete if 0")
j("studentVle to vle", vle_sites.to_frame(), vl, ["id_site"], "m:1", "Complete if 0")
j("studentInfo with no VLE activity", info, vle_keys, KEYS, "1:0..m", "Expected: enrolled but never clicked. Treated as zero activity")
j("studentInfo with no score", info, s, KEYS, "1:0..m", "Expected: submitted no assessment")
j("assessments with no submission", a, sa, ["id_assessment"], "1:0..m", "Expected: exams without published scores")
j("vle sites never used", vl, vle_sites.to_frame(), ["id_site"], "1:0..m", "Expected: unused resources")
J = save(pd.DataFrame(J), "T06_join_checks")
nov = e[~e.eid.isin(w.eid)]; nos = e[~e.eid.isin(s.eid)]
save(pd.DataFrame({"outcome": ORD, "records": [int(oc[k]) for k in ORD], "no_vle_activity": [int((nov.final_result == k).sum()) for k in ORD], "no_score": [int((nos.final_result == k).sum()) for k in ORD]}), "T07_no_activity_by_outcome")
un_ = e.assign(unreg=e.date_unregistration.notna()).groupby("final_result").agg(records=("eid", "size"), with_unregistration_date=("unreg", "sum")).reindex(ORD).reset_index(); save(un_, "T08_unregistration_by_outcome")

# ---- 4. weekly engagement by outcome (denominator: enrolments registered by the end of that week, course still running)
wk = np.arange(0, 36); rows = []
P = w.pivot(index="eid", columns="week", values="clicks").reindex(e.eid).reindex(columns=wk).fillna(0).to_numpy()
dreg = e.date_registration.fillna(-999).to_numpy(); L = e.module_presentation_length.to_numpy()
for t in wk:
    elig = (dreg < 7 * max(t, 0) if t else dreg < 0) & (L >= 7 * t)
    for k in ORD:
        m = elig & (e.final_result == k).to_numpy(); x = P[m, t]
        rows.append({"week": t, "outcome": k, "students": int(m.sum()), "mean_clicks": round(x.mean(), 2), "median_clicks": float(np.median(x)), "active_pct": round(100 * (x > 0).mean(), 2)})
W = save(pd.DataFrame(rows), "T09_weekly_engagement_by_outcome")

# ---- 5. assessment availability at each cutoff
s["late"] = s.date_submitted > s.due
ta = s[(s.is_banked == 0)]
AV = []
for cut in CUTOFFS:
    D = 7 * cut; reg_ok = e.date_registration.fillna(-999) < D
    due = a[(a.assessment_type != "Exam") & (a.date < D)].groupby(KEYS[:2]).size()
    ndue = pd.Series(due.reindex(pd.MultiIndex.from_frame(e[KEYS[:2]])).fillna(0).to_numpy(), index=e.eid)
    sub = ta[ta.date_submitted < D].groupby("eid"); avs = sub.score.mean().reindex(e.eid); nsub = sub.size().reindex(e.eid).fillna(0)
    rel = ta[(np.maximum(ta.date_submitted, ta.due.fillna(ta.date_submitted)) + np.where(ta.assessment_type == "TMA", 14, 0)) < D].groupby("eid").size().reindex(e.eid).fillna(0)
    for k in ORD:
        m = (reg_ok & (e.final_result == k)).to_numpy()
        AV.append({"cutoff_week": cut, "outcome": k, "students": int(m.sum()), "mean_assessments_due": round(ndue[m].mean(), 2), "mean_submitted": round(nsub[m].mean(), 2),
                   "submitted_any_pct": round(100 * (nsub[m] > 0).mean(), 1), "score_released_pct": round(100 * (rel[m] > 0).mean(), 1), "mean_score_submitted": round(avs[m].mean(), 1), "students_with_score": int(avs[m].notna().sum())})
AV = save(pd.DataFrame(AV), "T10_assessment_availability_by_cutoff")
att = pr.assign(at=pr.num_of_prev_attempts.clip(upper=3)).groupby("at").agg(records=("eid", "size"), fail_pct=("final_result", lambda x: round(100 * (x == "Fail").mean(), 1))).reset_index(); save(att, "T11_fail_rate_by_previous_attempts")
sg = [pr.fillna({g: "Missing"}).groupby(g).agg(records=("eid", "size"), fail_pct=("final_result", lambda x: round(100 * (x == "Fail").mean(), 1))).reset_index(names="group").assign(attribute=g) for g in ("gender", "age_band", "imd_band", "disability", "highest_education")]
save(pd.concat(sg)[["attribute", "group", "records", "fail_pct"]], "T12_fail_rate_by_group")

# ---- 6. figures
f, ax = plt.subplots(figsize=(6.5, 3.4)); b = ax.bar(ORD, [oc[k] for k in ORD], color=[COL[k] for k in ORD])
ax.bar_label(b, [f"{oc[k]:,}\n({100*oc[k]/len(e):.1f}%)" for k in ORD]); ax.set_ylim(0, 15000); ax.set_ylabel("Student-module records"); ax.set_title("Figure 1. Final outcomes (n = 32,593)"); fig("F01_outcome_distribution")
q = cols[cols.missing_pct > 0].sort_values("missing_pct"); f, ax = plt.subplots(figsize=(6.5, 3.2))
b = ax.barh(q.file.str[:-4] + "." + q.column, q.missing_pct, color="#3b77b5"); ax.bar_label(b, [f" {p}% ({n:,})" for p, n in zip(q.missing_pct, q.question_mark + q.empty)]); ax.set_xlim(0, 105); ax.set_xlabel("Missing values (%)"); ax.set_title("Figure 2. Columns with missing values"); fig("F02_missingness")
def lines(col, yl, t, n):
    f, ax = plt.subplots(figsize=(6.8, 3.6))
    for k in ORD: d = W[(W.outcome == k) & (W.week >= 1) & (W.week <= 33)]; ax.plot(d.week, d[col], color=COL[k], lw=2, label=f"{k} (n = {int(d.students.max()):,})", ls="--" if k == "Withdrawn" else "-")
    for cu in CUTOFFS: ax.axvline(cu + .5, color="#555", ls=":", lw=1); ax.text(cu + .4, ax.get_ylim()[1], f"wk {cu}", ha="right", va="top", fontsize=9)
    ax.set(xlabel="Course week", ylabel=yl, title=t); ax.set_ylim(0); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4, columnspacing=1); fig(n)
lines("mean_clicks", "Mean clicks per student", "Figure 3. Weekly VLE clicks by outcome", "F03_weekly_vle_by_outcome")
def bars(col, yl, t, n, lab="{:.0f}"):
    f, ax = plt.subplots(figsize=(6.8, 3.4))
    for i, k in enumerate(ORD): d = AV[AV.outcome == k]; b = ax.bar(np.arange(3) + (i - 1.5) * .2, d[col], .19, color=COL[k], label=k); ax.bar_label(b, [lab.format(x) for x in d[col]], fontsize=9)
    ax.set_xticks(range(3), [f"Week {c}" for c in CUTOFFS]); ax.set(ylabel=yl, title=t); ax.set_ylim(0, 118); ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center"); fig(n)
bars("submitted_any_pct", "Students (%)", "Figure 4. Students with at least one submission by each cutoff", "F04_assessment_availability_by_cutoff")
lines("active_pct", "Students active in the week (%)", "Figure 5. Share of students with any VLE activity", "F05_weekly_active_share")
bars("mean_score_submitted", "Mean score (0 to 100)", "Figure 6. Mean score of work submitted by each cutoff", "F06_early_scores_by_outcome")
f, ax = plt.subplots(figsize=(6.8, 3.2)); left = np.zeros(7)
for k in ORD: x = 100 * bym[k] / bym.records; ax.barh([f"{m} ({n:,})" for m, n in zip(bym.index, bym.records)], x, left=left, color=COL[k], label=k); [ax.text(l + y / 2, i, f"{y:.0f}", ha="center", va="center", color="white", fontsize=9) for i, (l, y) in enumerate(zip(left, x)) if y > 4]; left += x.to_numpy()
ax.set(xlabel="Records (%)"); ax.set_title("Figure 7. Outcomes by module", pad=24); ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=9); fig("F07_outcome_by_module")
for d in (prof, c, J, un_, bym, att): print(d.to_string(index=False), "\n")
print(W[W.week.isin([0, 1, 5, 10, 15, 25])].to_string(index=False)); print(AV.to_string(index=False)); print(pd.read_csv(EDA_T / "T07_no_activity_by_outcome.csv")); print(pd.concat(sg).to_string())
print(cols[cols.missing_pct > 0].to_string(index=False))
