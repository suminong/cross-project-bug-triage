"""Why does Firefox training transfer to Thunderbird but not to Spark, VS Code or Cassandra? Text overlap.

Hypothesis: Firefox and Thunderbird are both Mozilla projects and share report templates and
vocabulary, so what the model learns on Firefox still applies there. This script measures, for
each project against the source project, using the same text the model reads (summary + first
600 characters of the description):

  vocab_jaccard      overlap of the two projects' top-N most common words
  freq_cosine        cosine between the two projects' word-frequency profiles
  oov_rate           share of the project's word tokens that never occur in the source
  n_templates        number of the project's "template lines" (lines repeated in >= 1% of reports)
  template_jaccard   overlap of the two projects' template-line sets
  with_src_template  share of the project's reports that contain at least one source template line
  template_share     share of the project's own text that is template lines (how boilerplate it is)

With --curve, the Recall@10 gain of each project at the shortest and longest epoch budget is
added, so overlap can be set next to transfer. No GPU needed; it runs in a few minutes on a laptop.

Example:
    python scripts/analyze_overlap.py --curve results/curve_v2.csv --out results/analysis_overlap.csv
"""

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from bugtriage.data import PROJECTS, load_project

DIGITS = re.compile(r"\d+")


def norm_lines(desc: str, chars: int) -> list[str]:
    """Description lines as the model sees them, lowercased, with numbers (versions, dates) masked."""
    lines = (DIGITS.sub("0", ln.strip().lower()) for ln in desc[:chars].splitlines())
    return [ln for ln in lines if len(ln) >= 10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/gitbugs")
    ap.add_argument("--source", default="firefox")
    ap.add_argument("--targets", nargs="+",
                    default=["thunderbird", "seamonkey", "spark", "cassandra", "hadoop", "hbase", "vscode"])
    ap.add_argument("--top-n", type=int, default=5000)
    ap.add_argument("--line-min-frac", type=float, default=0.01, help="a template line appears in at least this share of reports")
    ap.add_argument("--desc-chars", type=int, default=600)
    ap.add_argument("--curve", default=None, help="a run_curve.py CSV trained on the source, to add transfer gains")
    ap.add_argument("--examples", type=int, default=5, help="template lines to print per project")
    ap.add_argument("--out", default="results/analysis_overlap.csv")
    args = ap.parse_args()

    names = [args.source] + [t for t in args.targets if t != args.source]
    vec = CountVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z_]+\b")
    word_freq, templates, lines_by_report = {}, {}, {}
    for n in names:
        p = load_project(n, args.root)
        # Word counts over the model's input text
        x = vec.fit_transform(p.texts("summary+desc", args.desc_chars))
        word_freq[n] = Counter(dict(zip(vec.get_feature_names_out(), np.asarray(x.sum(axis=0)).ravel())))
        # Template lines: lines that recur across many reports of the same project
        lines = [norm_lines(d, args.desc_chars) for d in p.bugs["description"]]
        df = Counter(ln for ls in lines for ln in set(ls))
        min_count = max(2, int(args.line_min_frac * len(lines)))
        templates[n] = {ln for ln, c in df.items() if c >= min_count}
        lines_by_report[n] = (lines, len(p.bugs))
        print(f"{n}: {len(p.bugs)} reports, {len(templates[n])} template lines")
        for ln, c in sorted(((ln, df[ln]) for ln in templates[n]), key=lambda t: -t[1])[:args.examples]:
            print(f"    {c / len(lines):5.1%}  {ln[:90]}")

    src = args.source
    src_top = {w for w, _ in word_freq[src].most_common(args.top_n)}
    rows = []
    for n in names[1:]:
        top = {w for w, _ in word_freq[n].most_common(args.top_n)}
        vocab = sorted(set(word_freq[src]) | set(word_freq[n]))
        a = np.array([word_freq[src][w] for w in vocab], dtype=float)
        b = np.array([word_freq[n][w] for w in vocab], dtype=float)
        total = sum(word_freq[n].values())
        lines, n_reports = lines_by_report[n]
        own_chars = sum(len(ln) for ls in lines for ln in ls)
        tmpl_chars = sum(len(ln) for ls in lines for ln in ls if ln in templates[n])
        union_t = templates[src] | templates[n]
        rows.append(dict(
            project=n, tracker=PROJECTS[n]["tracker"], n_reports=n_reports,
            vocab_jaccard=len(src_top & top) / len(src_top | top),
            freq_cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
            oov_rate=sum(c for w, c in word_freq[n].items() if w not in word_freq[src]) / total,
            n_templates=len(templates[n]),
            template_jaccard=len(templates[src] & templates[n]) / len(union_t) if union_t else 0.0,
            with_src_template=float(np.mean([any(ln in templates[src] for ln in ls) for ls in lines])),
            template_share=tmpl_chars / own_chars if own_chars else 0.0))

    out = pd.DataFrame(rows)
    if args.curve:
        c = pd.read_csv(args.curve)
        g = c.groupby(["project", "epochs"])["gain"].mean().unstack("epochs")
        lo, hi = g.columns.min(), g.columns.max()
        out = out.merge(g[[lo, hi]].rename(columns={lo: f"gain_E{lo}", hi: f"gain_E{hi}"}),
                        left_on="project", right_index=True, how="left")
        out[f"gain_change_E{lo}_to_E{hi}"] = out[f"gain_E{hi}"] - out[f"gain_E{lo}"]
    out = out.round(4)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\nOverlap with {src} (sorted by vocab_jaccard):\n"
          + out.sort_values("vocab_jaccard", ascending=False).to_string(index=False))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
