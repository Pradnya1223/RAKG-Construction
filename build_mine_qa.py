"""
build_mine_qa.py  --  extract the 105 x 15 reference statements that are
embedded in the repo's own evaluator and write them to mine_qa.json.

The repo ships `src/eval/MINE_eval/evaluate_MINE_RAKG.py` with a Python
literal  questions_answers = [ [ {...}, ... 15 ... ], ... 105 ... ]
hard-coded inside main().  Rather than copy 1,575 statements by hand (which
is where transcription errors come from), this script parses that literal
straight out of the source file using the ast module.

Result: mine_qa.json  ==  { "1": [ {"answer": ...}, ... 15 ... ], "2": [...], ... }

If the source file isn't where we expect, or its shape differs, the script
prints exactly what it found and exits non-zero so you can point --src at the
right path.

Usage:
    python build_mine_qa.py
    python build_mine_qa.py --src src/eval/MINE_eval/evaluate_MINE_RAKG.py `
        --out mine_qa.json
"""

import os
import ast
import json
import argparse
import sys


TARGET_NAMES = ("all_questions_answers", "questions_answers")


def _is_literal_like(node):
    """True only for nodes ast.literal_eval can actually handle."""
    return isinstance(node, (ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Constant))


def find_questions_answers(source: str):
    """Return the Python value assigned to the big Q/A list in source.

    The repo's evaluator names it `all_questions_answers`; older forks may use
    `questions_answers`. We only accept assignments whose RHS is a real list
    literal -- anything else (e.g. `questions_answers = all_questions_answers[i]`)
    is a subscript / name we cannot literal_eval, so we skip it.
    """
    tree = ast.parse(source)
    best = None  # (size, value) -- pick the largest list we find
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in TARGET_NAMES \
                        and _is_literal_like(node.value):
                    return ast.literal_eval(node.value)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in TARGET_NAMES \
                                and _is_literal_like(sub.value):
                            val = ast.literal_eval(sub.value)
                            size = len(val) if isinstance(val, (list, tuple)) else 0
                            if size > (best[0] if best else 0):
                                best = (size, val)
    if best is not None:
        return best[1]
    raise LookupError(
        "No `all_questions_answers = [...]` (or `questions_answers = [...]`) "
        "list-literal assignment found in the source file. Open it, find the "
        "big list literal, and report the variable name it uses so this script "
        "can be adjusted."
    )


def normalize(qa_value):
    """Accept several shapes and return {str(docid): [ {"answer": str}, ... ]}.

      * list of lists of dicts           (the common case, doc i -> index i)
      * list of dicts with 'docid'/'doc'
      * dict {str(docid): [ ... ]}
    """
    out = {}
    if isinstance(qa_value, dict):
        for k, v in qa_value.items():
            out[str(k)] = [_norm_item(x) for x in v]
        return out
    if isinstance(qa_value, list):
        for i, group in enumerate(qa_value, 1):
            if isinstance(group, dict) and ("docid" in group or "doc" in group):
                key = str(group.get("docid") or group.get("doc"))
                items = group.get("qa") or group.get("questions") or group.get("answers") or []
                out[key] = [_norm_item(x) for x in items]
            elif isinstance(group, list):
                out[str(i)] = [_norm_item(x) for x in group]
        return out
    raise ValueError(f"Unexpected questions_answers shape: {type(qa_value)}")


def _norm_item(x):
    if isinstance(x, str):
        return {"answer": x}
    if isinstance(x, dict):
        if "answer" in x:
            return {"answer": x["answer"]}
        # pick the first string-valued field as the statement
        for v in x.values():
            if isinstance(v, str):
                return {"answer": v}
        return {"answer": json.dumps(x)}
    return {"answer": str(x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="src/eval/MINE_eval/evaluate_MINE_RAKG.py")
    ap.add_argument("--out", default="mine_qa.json")
    args = ap.parse_args()

    if not os.path.exists(args.src):
        # try a couple of common alternate locations
        for cand in (
            "src/eval/MINE_eval/evaluate_MINE_RAKG.py",
            "evaluate_MINE_RAKG.py",
            os.path.join("src", "eval", "MINE_eval", "evaluate_MINE_RAKG.py"),
        ):
            if os.path.exists(cand):
                args.src = cand
                break
        else:
            print(f"ERROR: cannot find the repo evaluator at {args.src}. "
                  f"Pass --src <path-to-evaluate_MINE_RAKG.py>.")
            sys.exit(1)

    with open(args.src, "r", encoding="utf-8") as f:
        source = f.read()
    qa = find_questions_answers(source)
    norm = normalize(qa)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(norm, f, ensure_ascii=False, indent=2)

    counts = [len(v) for v in norm.values()]
    print(f"Wrote {args.out}: {len(norm)} docs, "
          f"statements per doc min={min(counts)} max={max(counts)} "
          f"total={sum(counts)}.")
    if len(norm) != 105 or any(c != 15 for c in counts):
        print("NOTE: the repo file did not contain exactly 105 docs x 15 "
              "statements. The evaluator will still run on whatever is here; "
              "just be aware the per-doc accuracy divides by len(qas).")


if __name__ == "__main__":
    main()