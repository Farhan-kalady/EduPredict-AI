"""Write outputs/eda/EDA_Findings.md and the executed notebook outputs/eda/EDA.ipynb.   python -m ml.eda_report"""
import pandas as pd
from ml.config import *
G = "outputs/eda/"
# figure file, caption, observed finding, implication
FIG = [
 ("F01_outcome_distribution.png", "Final outcomes of all 32,593 student-module records", "12,361 records end in Pass (37.9%), 10,156 in Withdrawn (31.2%), 7,052 in Fail (21.6%) and 3,024 in Distinction (9.3%).", "Withdrawal is a large, separate outcome. The main task compares Fail with Pass and Distinction, and any result applies only to students who stay to the end."),
 ("F02_missingness.png", "Columns with missing values, percentage and count", "Only seven columns have gaps. The largest are week_from and week_to in vle.csv (82.39%). date_unregistration is empty in 22,521 rows (69.10%), 1,111 rows have no deprivation band and 173 scores are empty.", "An empty unregistration date normally means the student did not leave, so it is not an error. The date itself reveals the outcome and must not be a model input."),
 ("F03_weekly_vle_by_outcome.png", "Mean weekly VLE clicks per enrolled student by final outcome", "In week 5 the mean is 87.4 clicks for Distinction, 65.0 for Pass, 32.1 for Fail and 20.8 for Withdrawn. In week 15 it is 63.0, 43.6, 13.0 and 4.9.", "Weekly online activity separates the groups early and the ratio grows, which supports weekly sequence inputs and more than one prediction point. It does not show that more clicking causes a pass."),
 ("F04_assessment_availability_by_cutoff.png", "Students with at least one submitted assessment by weeks 5, 10 and 15", "By week 5, 88.7% of Pass and 68.6% of Fail records (4,831 of 7,045) have a submission. By week 10 the figures are 98.5% and 77.7%.", "A missing submission is useful information, but the model must also work for students with no score at week 5."),
 ("F05_weekly_active_share.png", "Share of enrolled students with any VLE activity in each week", "In week 5, 86.2% of Pass and 62.2% of Fail students were active. By week 15 this is 78.7% and 36.4%.", "Zero weeks are common among students who later fail. In OULAD a registered student without rows had no recorded activity, so zero is correct there. In the application a missing upload must be treated as missing."),
 ("F06_early_scores_by_outcome.png", "Mean score of assessments submitted by each cutoff", "Among students with a score at week 5, the mean is 86.4 for Distinction, 77.1 for Pass and 67.7 for Fail. The Fail mean stays near 67 at weeks 10 and 15.", "Scores alone separate Pass and Fail by about 10 marks, so scores, submission behaviour and activity should be used together."),
 ("F07_outcome_by_module.png", "Outcomes by module", "The Fail share of the primary cohort ranges from 14.6% in module AAA to 35.1% in DDD. Withdrawal ranges from 11.5% in GGG to 44.5% in CCC.", "Module must be an input and results must be checked per module. A model from these seven modules cannot be assumed to fit an MCA course."),
]
MD = """# EDA findings: OULAD

Source: local copy in `Dataset/OULAD` (Open University Learning Analytics Dataset, CC BY 4.0). Run with `python -m ml.eda`. All numbers below come from that run. The unit is one student-module record unless stated.

## a. Executive summary

The dataset is complete enough for the project. It has 32,593 student-module records of 28,785 students. All 13 counts checked against the initial report match. Tables join without lost keys.

About three in ten students in the main group (Pass, Distinction, Fail) fail. These students are already less active online in week 5: 32 clicks a week on average, against 65 for students who pass. They also submit less work. The gap widens by weeks 10 and 15. This supports early risk prediction, but it shows a relationship, not a cause.

## b. Dataset and class counts

| File | Rows | Columns |
|---|---:|---:|
{files}

| Item | Count |
|---|---:|
| Unique students | 28,785 |
| Student-module records | 32,593 |
| Modules / presentations | 7 / 22 |
| Students with more than one registration | 3,538 |
| Records with previous attempts | 4,172 |
| Pass | 12,361 (37.9%) |
| Distinction | 3,024 (9.3%) |
| Fail | 7,052 (21.6%) |
| Withdrawn | 10,156 (31.2%) |

Class mapping for the main task: Pass and Distinction are lower risk (15,385 records, 68.57%), Fail is at risk (7,052 records, 31.43%). Total 22,437. Withdrawn records stay separate. If they were counted as at risk, the at-risk share would rise to 52.80%.

Comparison with the initial report: no differences in the 13 counts checked (`tables/T03_counts_vs_initial_report.csv`).

## c. Five most relevant findings

1. **Activity differs early.** Mean clicks in week 5: Distinction 87.4, Pass 65.0, Fail 32.1, Withdrawn 20.8 (n = 3,024; 12,356; 7,045; 10,153 registered by then).
2. **The gap widens.** Pass students click 2.0 times as much as Fail students in week 5, 2.4 times in week 10 and 3.3 times in week 15.
3. **Not submitting is a strong signal.** By week 5, 88.7% of Pass and 68.6% of Fail records have at least one submission. By week 10 it is 98.5% and 77.7%.
4. **Previous attempts go with higher failure.** The Fail share is 29.0% with no previous attempt (19,736 records), 47.0% with one (2,149), 55.1% with two (428) and 61.3% with three or more (124).
5. **Modules differ strongly.** The Fail share ranges from 14.6% (AAA) to 35.1% (DDD) and withdrawal from 11.5% (GGG) to 44.5% (CCC).

## d. Limitations and what they mean for the design

- **Withdrawn students are outside the main task.** At week 5 a real class still contains students who will withdraw. The model has not been trained to recognise them.
- **3,538 students appear more than once.** Splits must be grouped by student.
- **No marking dates exist.** Scores are assumed to be released 14 days after the later of submission and due date (tutor-marked) or on that day (computer-marked). By week 5 only 56.7% of Pass and 43.7% of Fail records then have a released score.
- **studentVle.csv has no unique key.** 787,170 rows are exact copies. The dataset does not say whether they are errors, so all rows are kept and summed.
- **Zero and missing are different.** 3,365 records have no VLE rows; 2,988 of them withdrew. For a registered student this is read as zero recorded activity. In the application, a week that was never uploaded is missing and blocks the prediction.
- **date_unregistration reveals the outcome.** It is present for 10,063 of 10,156 Withdrawn records and only 9 Fail records. It is never used as an input.
- **Failure differs between social groups.** For example 44.0% in the most deprived band (0-10%) and 22.4% in the least deprived. Sensitive attributes need a separate check and are not collected by the application.
- **Clicks are online engagement, not attendance.** The data is from a UK distance university in 2013 and 2014 and says nothing about accuracy for MCA students.

## e. Figures and tables

{figs}

| Table | File |
|---|---|
{tabs}
"""
if __name__ == "__main__":
    import nbformat as nf; from nbclient import NotebookClient
    start_run("eda_report"); t = pd.read_csv(EDA_T / "T01_file_profile.csv"); names = sorted(EDA_T.glob("*.csv"))
    (OUT / "eda/EDA_Findings.md").write_text(MD.format(files="\n".join(f"| {r.file} | {r.rows:,} | {r.columns} |" for r in t.itertuples()), figs="\n\n".join(f"### Figure {i}. {c}\n\n![{c}](figures/{f})\n\n**Finding:** {o}\n\n**Meaning:** {m}" for i, (f, c, o, m) in enumerate(FIG, 1)), tabs="\n".join(f"| {n.stem[4:].replace('_', ' ')} | [tables/{n.name}](tables/{n.name}) |" for n in names)), encoding="utf8")
    n = nf.v4.new_notebook(); M, C = nf.v4.new_markdown_cell, nf.v4.new_code_cell
    n.cells = [M("# Exploratory analysis of OULAD\nThe analysis code is in `ml/eda.py`. This notebook runs it and shows the tables and figures it writes."), C("import os; os.chdir('../..')\nimport pandas as pd; from IPython.display import Image, display\npd.set_option('display.width', 200)\n%run -m ml.eda")]
    n.cells += [x for k in names for x in (M(f"### {k.stem[4:].replace('_', ' ').capitalize()}"), C(f"pd.read_csv('{G}tables/{k.name}').head(40)"))]
    n.cells += [x for i, (f, c, o, m) in enumerate(FIG, 1) for x in (C(f"display(Image('{G}figures/{f}', width=700))"), M(f"**Figure {i}. {c}.**\n\nFinding: {o}\n\nMeaning: {m}"))]
    n.metadata.kernelspec = dict(name="python3", display_name="Python 3", language="python"); NotebookClient(n, timeout=400, resources=dict(metadata=dict(path=str(OUT / "eda")))).execute(); nf.write(n, OUT / "eda/EDA.ipynb")
    print("cells", len(n.cells), "errors", sum(o.output_type == "error" for c in n.cells if c.cell_type == "code" for o in c.outputs))
