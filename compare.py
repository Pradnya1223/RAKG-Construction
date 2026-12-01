import os
import sys
import json
import argparse
import statistics


def load_ref(path):
    ref = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("method") == "RAKG":
                ref[int(r["dataid"])] = float(str(r["accuracy"]).strip("%"))
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ref",
                    default="src/eval/result_visualization/accuracy_results.jsonl")
    args = ap.parse_args()

    ref = load_ref(args.ref)
    with open(args.ours, "r", encoding="utf-8") as f:
        s = json.load(f)

    mine = {int(d): v["accuracy"] for d, v in s["per_doc"].items()
            if v.get("complete")}
    common = sorted(set(mine) & set(ref))
    if not common:
        print("No documents completed AND present in the reference file. "
              "Nothing to compare yet.")
        sys.exit(0)

    ours_mean = statistics.mean(mine[d] for d in common)
    ref_mean = statistics.mean(ref[d] for d in common)
    delta = ours_mean - ref_mean

    print(f"docs compared: {len(common)} of 105")
    print(f"ours  (mean): {ours_mean:.2f}%")
    print(f"ref   (mean, same docs): {ref_mean:.2f}%")
    print(f"delta: {delta:+.2f} pp")
    print()
    print(f"{'doc':>4} {'ours':>8} {'ref':>8} {'delta':>8}")
    for d in common:
        print(f"{d:>4} {mine[d]:>7.2f}% {ref[d]:>7.2f}% "
              f"{mine[d]-ref[d]:>+7.2f}")

    print()
    if len(common) < 105:
        print(f"NOTE: {len(common)}/105 documents compared. "
              f"Do NOT compare against the 95.81% all-105 average.")
    print("Reference RAKG mean over all 105 docs (for context only): "
          f"{statistics.mean(ref.values()):.2f}%  "
          f"(n={len(ref)})")


if __name__ == "__main__":
    main()
