"""Close the feedback loop: summarise what users said in the web app / API and turn it into actions.

    python tools/feedback_review.py --feedback feedback.jsonl

Writes results/feedback_summary.csv (verdicts per region) and results/feedback_review_queue.csv: scenes that users
marked as not usable or wrong, to be checked by a person and, if confirmed, excluded from or re-labelled in the
next training round (train with --exclude results/feedback_exclude.txt)."""
import argparse
import json
import os

import pandas as pd


def review(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.DataFrame(recs)
    if df.empty:
        return df, df
    for col in ("region", "scene", "verdict", "reason"):
        if col not in df:
            df[col] = None
    summary = df.groupby(["region", "verdict"], dropna=False).size().unstack(fill_value=0)
    bad = df[df["verdict"].isin(["reject", "wrong_region"]) | df["reason"].notna()]
    queue = bad.groupby(["region", "scene"], dropna=False).agg(reports=("request_id", "size"),
                                                              reasons=("reason", lambda s: ", ".join(sorted(set(map(str, s.dropna())))))
                                                              ).sort_values("reports", ascending=False)
    return summary, queue


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feedback", default="feedback.jsonl")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    summary, queue = review(a.feedback)
    summary.to_csv(os.path.join(a.out, "feedback_summary.csv"))
    queue.to_csv(os.path.join(a.out, "feedback_review_queue.csv"))
    print(summary.to_string() if len(summary) else "no feedback yet")
    print(f"\n{len(queue)} scenes in the review queue -> {a.out}/feedback_review_queue.csv")


if __name__ == "__main__":
    main()
