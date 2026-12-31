"""Paths, constants and run logging for the OULAD exploratory analysis."""
import atexit, json, os, platform, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("OULAD_DIR", ROOT / "Dataset" / "OULAD"))
OUT = Path(os.environ.get("EDUPREDICT_OUT", ROOT / "outputs"))
EDA_T, EDA_F = OUT / "eda" / "tables", OUT / "eda" / "figures"
CACHE, LOGS = OUT / "eda" / "cache", OUT / "eda" / "cache"      # local only, not in Git
for d in (EDA_T, EDA_F, CACHE):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
CUTOFFS = (5, 10, 15)              # course weeks. Week w covers days 7*(w-1) .. 7*w-1
KEYS = ["code_module", "code_presentation", "id_student"]
CMAP = {"Pass": 0, "Distinction": 0, "Fail": 1}   # 1 = at risk; Withdrawn is not in the primary cohort
# Activity types are grouped so that rare types do not create near-empty columns.
GROUPS = {"homepage": "homepage", "oucontent": "content", "subpage": "subpage", "resource": "resource",
          "forumng": "forum", "quiz": "quiz", "externalquiz": "quiz", "url": "url"}
GROUP_NAMES = ["homepage", "content", "subpage", "resource", "forum", "quiz", "url", "other"]


def start_run(name):
    """Append the command, versions and duration to outputs/eda/cache/run_log.jsonl."""
    random.seed(SEED)
    t0 = time.time()
    rec = {"script": name, "command": "python " + " ".join(sys.argv), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "python": platform.python_version(), "seed": SEED}

    def done():
        rec["seconds"] = round(time.time() - t0, 1)
        rec["status"] = "failed" if getattr(sys, "last_value", None) else "finished"
        with open(LOGS / "run_log.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps(rec) + "\n")
    atexit.register(done)
