"""Load GitBugs into one schema, build duplicate gold sets, and make leakage-free splits.

Key ideas
- A "query" is the later-filed report of a duplicate pair (the new bug).
- Its "gold" set is every earlier-filed report linked to it as a duplicate.
- Only pairs where BOTH reports have text are usable ("usable pairs").
"""

from __future__ import annotations

import ast
import re
import subprocess
from collections import Counter
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GITBUGS_URL = "https://github.com/av9ash/gitbugs.git"

# Mozilla Core is left out: its bug text lives on Google Drive, not in the repo.
PROJECTS = {
    "cassandra":   dict(tracker="jira",     bugs="cassandra/cassandra_bugs.csv",       pairs="cassandra/cassandra_bugs-combined.csv"),
    "hadoop":      dict(tracker="jira",     bugs="hadoop/hadoop_bugs.csv",             pairs="hadoop/hadoop_bugs-combined.csv"),
    "hbase":       dict(tracker="jira",     bugs="hbase/hbase_bugs.csv",               pairs="hbase/hbase_bugs-combined.csv"),
    "spark":       dict(tracker="jira",     bugs="spark/spark_bugs.csv",               pairs="spark/spark_bugs-combined.csv"),
    "firefox":     dict(tracker="bugzilla", bugs="firefox/Firefox_bugs.csv.zip",       pairs="firefox/Firefox_bugs-combined.csv"),
    "thunderbird": dict(tracker="bugzilla", bugs="thunderbird/Thunderbird_bugs.csv",   pairs="thunderbird/Thunderbird_bugs-combined.csv"),
    "seamonkey":   dict(tracker="bugzilla", bugs="seamonkey/SeaMonkey_bugs.csv",       pairs="seamonkey/SeaMonkey_bugs-combined.csv"),
    "vscode":      dict(tracker="github",   bugs="ms_vscode_bugs/vscode_bugs.csv.zip", pairs="ms_vscode_bugs/vscode_bugs-combined.csv"),
}


@dataclass
class Project:
    name: str
    tracker: str
    bugs: pd.DataFrame        # one row per report: issue_id, summary, description, priority, resolution, created
    pairs: pd.DataFrame       # undirected duplicate pairs (a < b) with a "usable" flag
    gold: pd.Series           # query issue_id -> set of gold issue_ids
    n_links: int              # raw duplicate links before dedup

    def texts(self, mode: str = "summary+desc", desc_chars: int = 600) -> list[str]:
        return make_texts(self.bugs, mode, desc_chars)

    def created_ns(self) -> np.ndarray:
        return created_ns(self.bugs)


# ---------------------------------------------------------------- download / read

def ensure_gitbugs(root: str | Path = "data/gitbugs") -> Path:
    """Clone the GitBugs repo into `root` if it is not there yet."""
    root = Path(root)
    if not (root / "firefox").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", GITBUGS_URL, str(root)], check=True)
    return root


def read_csv_any(path: str | Path) -> pd.DataFrame:
    """Read a .csv or a .csv.zip, ignoring macOS metadata entries inside zips."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")][0]
            with z.open(name) as f:
                return pd.read_csv(f, low_memory=False)
    return pd.read_csv(path, low_memory=False)


def parse_id_list(x) -> list[int]:
    """Accept '123', '123.0', '123, 456', or "['123', '456']" and return a list of ints."""
    if pd.isna(x):
        return []
    s = str(x).strip()
    if s.startswith("["):
        try:
            items = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            items = re.findall(r"\d+", s)
    else:
        items = re.split(r"[,\s;]+", s)
    out = []
    for it in items:
        try:
            out.append(int(float(it)))
        except (TypeError, ValueError):
            pass
    return out


def parse_created(s: pd.Series) -> pd.Series:
    """Jira dates look like '21/May/20 22:58'; Bugzilla/GitHub dates are ISO 8601 with a timezone."""
    s = s.astype(str)
    iso = pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601")
    jira = pd.to_datetime(s, errors="coerce", format="%d/%b/%y %H:%M").dt.tz_localize("UTC")
    return iso.fillna(jira)


# ---------------------------------------------------------------- build projects

def build_gold(bugs: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    """For each usable pair, the later report is the query and the earlier one is its gold."""
    created = bugs.set_index("issue_id")["created"]
    up = pairs[pairs["usable"]]
    ta, tb = created.loc[up["a"]].values, created.loc[up["b"]].values
    ok = ~(pd.isna(ta) | pd.isna(tb))
    a, b, ta, tb = up["a"].values[ok], up["b"].values[ok], ta[ok], tb[ok]
    b_later = tb >= ta
    q = np.where(b_later, b, a)
    g = np.where(b_later, a, b)
    return pd.DataFrame({"q": q, "g": g}).groupby("q")["g"].apply(set)


def load_project(name: str, root: str | Path = "data/gitbugs") -> Project:
    cfg = PROJECTS[name]
    root = Path(root)
    raw = read_csv_any(root / cfg["bugs"])
    n = len(raw)

    def col(c):
        return raw[c] if c in raw.columns else pd.Series([pd.NA] * n)

    bugs = pd.DataFrame({
        "issue_id": pd.to_numeric(raw["Issue id"], errors="coerce"),
        "summary": raw["Summary"].fillna("").astype(str),
        "description": col("Description").fillna("").astype(str),
        "priority": col("Priority"),
        "resolution": col("Resolution"),
        "created": parse_created(raw["Created"]),
    }).dropna(subset=["issue_id"])
    bugs["issue_id"] = bugs["issue_id"].astype("int64")
    bugs = bugs.drop_duplicates("issue_id").reset_index(drop=True)

    praw = read_csv_any(root / cfg["pairs"])
    dup_col = [c for c in praw.columns if c != "Issue id"][0]
    links = [(a, b)
             for xa, xb in zip(praw["Issue id"], praw[dup_col])
             for a in parse_id_list(xa)
             for b in parse_id_list(xb) if a != b]
    pairs = pd.DataFrame(links, columns=["a", "b"])
    n_links = len(pairs)
    pairs[["a", "b"]] = np.sort(pairs[["a", "b"]].values, axis=1)   # duplicates are undirected
    pairs = pairs.drop_duplicates().reset_index(drop=True)
    has_text = set(bugs["issue_id"])
    pairs["usable"] = pairs["a"].isin(has_text) & pairs["b"].isin(has_text)

    return Project(name, cfg["tracker"], bugs, pairs, build_gold(bugs, pairs), n_links)


def load_all(root: str | Path = "data/gitbugs", names: list[str] | None = None) -> dict[str, Project]:
    root = ensure_gitbugs(root)
    return {n: load_project(n, root) for n in (names or PROJECTS)}


def stats_table(projects: dict[str, Project]) -> pd.DataFrame:
    rows = []
    for p in projects.values():
        pr = p.bugs["priority"]
        unset = np.nan if pr.isna().all() else float(pr.astype(str).str.strip().isin(["--", "nan", "", "<NA>"]).mean())
        rows.append(dict(
            project=p.name, tracker=p.tracker, reports=len(p.bugs),
            first=p.bugs["created"].min().date(), last=p.bugs["created"].max().date(),
            pair_links=p.n_links, unique_pairs=len(p.pairs), usable_pairs=int(p.pairs["usable"].sum()),
            usable_queries=len(p.gold),
            priority_unset_pct=None if np.isnan(unset) else round(100 * unset, 1),
        ))
    return pd.DataFrame(rows).sort_values("usable_queries", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- text, time, splits

def make_texts(bugs: pd.DataFrame, mode: str = "summary+desc", desc_chars: int = 600) -> list[str]:
    if mode == "summary":
        return bugs["summary"].tolist()
    return (bugs["summary"] + ". " + bugs["description"].str.slice(0, desc_chars)).tolist()


def created_ns(bugs: pd.DataFrame) -> np.ndarray:
    return bugs["created"].dt.tz_convert("UTC").dt.tz_localize(None).values.astype("datetime64[ns]").astype(np.int64)


def temporal_split(project: Project, frac_train: float = 0.8, frac_dev: float = 0.1):
    """Sort queries by filing time: oldest -> train, next -> dev, newest -> locked test."""
    created = project.bugs.set_index("issue_id")["created"]
    qs = sorted(project.gold.index, key=lambda q: created.loc[q])
    n = len(qs)
    a, b = int(frac_train * n), int((frac_train + frac_dev) * n)
    return qs[:a], qs[a:b], qs[b:]


def sample_queries(project: Project, max_queries: int | None = 1000, subset=None, seed: int = 42) -> np.ndarray:
    qs = np.array(sorted(project.gold.index if subset is None else subset))
    if max_queries and len(qs) > max_queries:
        qs = np.random.default_rng(seed).choice(qs, size=max_queries, replace=False)
    return qs


def train_pairs(project: Project, queries, mode: str = "summary+desc",
                texts: list[str] | None = None) -> list[tuple[str, str]]:
    """(query text, gold text) pairs for contrastive training; `texts` overrides project.texts(mode)."""
    text = dict(zip(project.bugs["issue_id"], texts if texts is not None else project.texts(mode)))
    return [(text[q], text[g]) for q in queries for g in project.gold[q]]


def _norm_line(line: str) -> str:
    """Lowercase, numbers masked (versions, dates), so template lines match across reports."""
    return re.sub(r"\d+", "0", line.strip().lower())


def template_lines(bugs: pd.DataFrame, min_frac: float = 0.01, desc_chars: int = 600) -> set[str]:
    """Description lines (as the model reads them) repeated in at least min_frac of a project's reports."""
    df = Counter()
    for d in bugs["description"]:
        df.update({_norm_line(ln) for ln in d[:desc_chars].splitlines() if len(ln.strip()) >= 10})
    min_count = max(2, int(min_frac * len(bugs)))
    return {ln for ln, c in df.items() if c >= min_count}


def texts_without_templates(bugs: pd.DataFrame, templates: set[str], desc_chars: int = 600) -> list[str]:
    """Model input text with template lines removed from the description before truncation,
    so the freed characters are filled with the report's own text."""
    out = []
    for summary, d in zip(bugs["summary"], bugs["description"]):
        kept = "\n".join(ln for ln in d.splitlines() if _norm_line(ln) not in templates)
        out.append(summary + ". " + kept[:desc_chars])
    return out


# ---------------------------------------------------------------- cluster leakage

def cluster_ids(project: Project) -> dict[int, int]:
    """Map each report in a usable duplicate pair to a cluster id (connected components, union-find).

    Duplicates chain (A-B, B-C), so two pairs can share a cluster without sharing a report.
    """
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in project.pairs.loc[project.pairs["usable"], ["a", "b"]].values:
        parent[find(int(a))] = find(int(b))
    return {x: find(x) for x in parent}


def leakage_table(project: Project, train_queries, eval_queries) -> pd.DataFrame:
    """Flag evaluation queries that are indirectly exposed during training.

    gold_in_train: at least one gold report of the query appears in a training pair.
    cluster_in_train: the query's duplicate cluster contains any report from a training pair.
    The query itself can never appear in training under the temporal split; this is asserted.
    """
    seen = set(train_queries)
    for q in train_queries:
        seen |= project.gold[q]
    cid = cluster_ids(project)
    train_clusters = {cid[x] for x in seen if x in cid}
    rows = []
    for q in eval_queries:
        assert q not in seen, f"query {q} appears in a training pair"
        rows.append(dict(query=int(q),
                         gold_in_train=bool(project.gold[q] & seen),
                         cluster_in_train=cid.get(int(q)) in train_clusters))
    return pd.DataFrame(rows)


def train_triples_bm25(project: Project, queries, mode: str = "summary+desc",
                       mine_mode: str = "summary") -> list[tuple[str, str, str]]:
    """(query, gold, hard negative) triples with the hard negative mined by BM25.

    For each training query, the hard negative is the highest-ranked BM25 result that was filed
    before the query and is not in the query's duplicate cluster (so it is not a hidden duplicate).
    Mining uses summaries only by default: with descriptions, BM25 often matches shared template
    text (e.g. Firefox's "User Agent: Mozilla/5.0 ..." line) instead of the bug itself.
    """
    from .eval import BM25   # local import avoids a circular import

    texts = project.texts(mode)
    bm25 = BM25(project.texts(mine_mode))
    ids = project.bugs["issue_id"].values
    pos = pd.Series(np.arange(len(ids)), index=ids)
    ts = project.created_ns()
    cid = cluster_ids(project)
    # Reports outside any duplicate cluster get a unique negative id so they never match
    cl = np.array([cid.get(int(x), -1 - i) for i, x in enumerate(ids)])
    triples = []
    for q in queries:
        qp = pos.loc[q]
        scores = bm25([qp])[0]
        scores[ts >= ts[qp]] = -np.inf          # only reports filed before the query
        scores[cl == cl[qp]] = -np.inf           # never a known duplicate of the query
        scores[qp] = -np.inf
        neg = int(np.argmax(scores))
        if not np.isfinite(scores[neg]):
            continue
        for g in project.gold[q]:
            triples.append((texts[qp], texts[pos.loc[g]], texts[neg]))
    return triples
