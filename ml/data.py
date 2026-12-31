"""Load the OULAD CSV files. studentVle.csv (10.6M rows) is read in chunks and reduced to weekly totals."""
import numpy as np, pandas as pd
from ml.config import DATA, CACHE, KEYS, GROUPS, GROUP_NAMES

WEEKLY = CACHE / "weekly_engagement.parquet"


def read(name):
    return pd.read_csv(DATA / f"{name}.csv", na_values="?")


def enrolments():
    """One row per student-module-presentation. eid is a stable row id."""
    i, r, c = read("studentInfo"), read("studentRegistration"), read("courses")
    e = i.merge(r, on=KEYS, how="left", validate="one_to_one").merge(c, on=KEYS[:2], how="left", validate="many_to_one")
    assert len(e) == len(i), "join changed the number of enrolments"
    e.insert(0, "eid", np.arange(len(e)))
    return e


def scores(e):
    """studentAssessment joined to assessments and to the enrolment id."""
    a, s = read("assessments"), read("studentAssessment")
    m = s.merge(a.rename(columns={"date": "due"}), on="id_assessment", how="left", validate="many_to_one")
    m = m.merge(e[["eid"] + KEYS], on=KEYS, how="left", validate="many_to_one")
    assert len(m) == len(s), "join changed the number of score rows"
    return m


def week_of(day):
    """Course week of a day. Days before the course start are week 0."""
    d = np.asarray(day)
    return np.where(d < 0, 0, d // 7 + 1)


def weekly(e, rebuild=False):
    """Weekly clicks per activity group, total clicks and active days for each enrolment with any activity."""
    if WEEKLY.exists() and not rebuild:
        return pd.read_parquet(WEEKLY)
    v = read("vle"); site = v.set_index("id_site").activity_type.map(lambda t: GROUPS.get(t, "other"))
    code = site.map({g: k for k, g in enumerate(GROUP_NAMES)})
    lut = {k: n for n, k in enumerate(map(tuple, e[KEYS[:2]].drop_duplicates().to_numpy()))}
    ek = e.set_index(pd.Index([lut[(a, b)] * 10**8 + s for a, b, s in e[KEYS].to_numpy()])).eid
    parts, days, raw_rows, raw_clicks, lost = [], [], 0, 0, 0
    for ch in pd.read_csv(DATA / "studentVle.csv", chunksize=2_000_000,
                          dtype={"code_module": "category", "code_presentation": "category", "id_student": "int64",
                                 "id_site": "int32", "date": "int16", "sum_click": "int32"}):
        raw_rows += len(ch); raw_clicks += int(ch.sum_click.sum())
        pres = np.array([lut.get(t, -1) for t in ((m, p) for m in ch.code_module.cat.categories
                                                  for p in ch.code_presentation.cat.categories)])
        k = pres[ch.code_module.cat.codes.to_numpy() * len(ch.code_presentation.cat.categories)
                 + ch.code_presentation.cat.codes.to_numpy()].astype("int64") * 10**8 + ch.id_student.to_numpy()
        eid = ek.reindex(k).to_numpy(); lost += int(np.isnan(eid).sum())
        d = pd.DataFrame({"eid": np.nan_to_num(eid, nan=-1).astype("int32"), "day": ch.date.to_numpy(),
                          "g": code.reindex(ch.id_site).fillna(7).astype("int8").to_numpy(), "clicks": ch.sum_click.to_numpy()})
        d["week"] = week_of(d.day).astype("int8")
        parts.append(d.groupby(["eid", "week", "g"], as_index=False).clicks.sum())
        days.append(d[["eid", "week", "day"]].drop_duplicates())
    w = pd.concat(parts).groupby(["eid", "week", "g"]).clicks.sum().unstack("g", fill_value=0)
    w = w.reindex(columns=range(8), fill_value=0); w.columns = GROUP_NAMES
    w["clicks"] = w.sum(axis=1)
    w["active_days"] = pd.concat(days).drop_duplicates().groupby(["eid", "week"]).day.nunique()
    w = w.reset_index()
    assert int(w.clicks.sum()) == raw_clicks and lost == 0, "weekly totals do not match the raw file"
    w.attrs = {}
    w.to_parquet(WEEKLY)
    pd.Series({"raw_rows": raw_rows, "raw_clicks": raw_clicks, "weekly_clicks": int(w.clicks.sum()),
               "unmatched_rows": lost}).to_csv(CACHE / "weekly_engagement_check.csv", header=["value"])
    return w
