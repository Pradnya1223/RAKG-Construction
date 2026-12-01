"""
evaluate_MINE_ollama.py  --  MINE-protocol evaluator, local-Ollama edition.

What it does, per requested document that has a built graph file:
  1. Load the graph JSON written by run_construct_ollama.py
     ({ "entities":[...], "relations":[...] }).
  2. Build a networkx.DiGraph (one edge per source/target pair, like the
     original repo's evaluator -- a documented deviation).
  3. Embed every node with bge-m3 via Ollama (or all-MiniLM-L6-v2 if you set
     --embed-backend sentence-transformers).
  4. For each of the 15 reference statements for that doc (from mine_qa.json):
       - retrieve the top-k nodes by cosine similarity to the statement,
       - expand to a depth-2 subgraph as the retrieved context,
       - ask the local judge LLM: "Does the context support the statement?
         Reply only 1 or 0.",
       - record 1/0.
  5. Save progress after every statement, so you can Ctrl+C and resume.

Outputs:
  <graphs>/eval_ollama/judgements.jsonl   one line per (doc, statement)
  <graphs>/eval_ollama/summary.json       per-doc accuracy + overall mean

mine_qa.json format (built by build_mine_qa.py):
  { "1": [ {"answer": "..."}, ... 15 ... ], "2": [ ... ], ... }

Usage:
    python evaluate_MINE_ollama.py --graphs result/mine_local --docs 1
    python evaluate_MINE_ollama.py --graphs result/mine_local --docs 1-10 `
        --delay 0.3 --max-context-chars 6000
"""

import os
import re
import sys
import json
import time
import argparse
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "src"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import networkx as nx
from llm_provider import get_llm, get_embeddings, safe_invoke, OLLAMA_MODEL


# ----------------------------------------------------------- arg helpers
def parse_docs(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


# ----------------------------------------------------------- graph load
def load_graph(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    G = nx.DiGraph()
    for e in data.get("entities", []):
        name = e.get("name") or e.get("id")
        G.add_node(name, **{k: v for k, v in e.items() if k != "name"})
    for r in data.get("relations", []):
        s, t, rel = r.get("source"), r.get("target"), r.get("relation", "")
        if s and t and s != t:
            # DiGraph keeps one edge per ordered pair; keep the first relation
            if not G.has_edge(s, t):
                G.add_edge(s, t, relation=rel)
    return G, data


# ----------------------------------------------------------- embeddings
def embed_nodes(G, embedder):
    out = {}
    texts = []
    nodes = list(G.nodes)
    for n in nodes:
        d = G.nodes[n]
        parts = [str(n), d.get("type", ""), d.get("description", "")]
        texts.append(" ".join(p for p in parts if p))
    if not texts:
        return out
    vecs = embedder.embed_documents(texts) if hasattr(embedder, "embed_documents") \
        else embedder(texts)
    for n, v in zip(nodes, vecs):
        out[n] = v
    return out


def retrieve_top_k(statement, node_embeddings, embedder, k=8):
    if not node_embeddings:
        return []
    qv = embedder.embed_query(statement) if hasattr(embedder, "embed_query") \
        else embedder([statement])[0]
    scored = []
    for n, v in node_embeddings.items():
        # cosine
        import numpy as np
        a = np.asarray(qv, dtype=float)
        b = np.asarray(v, dtype=float)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            continue
        scored.append((n, float(a @ b / (na * nb))))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [n for n, _ in scored[:k]]


def build_context(top_nodes, G, max_chars):
    """Depth-2 subgraph around top_nodes, serialized to text, truncated."""
    visited = set()
    lines = []
    for root in top_nodes:
        if root not in G:
            continue
        for node, depth in _bfs(root, G, depth=2):
            if node in visited:
                continue
            visited.add(node)
            d = G.nodes[node]
            desc = d.get("description", "")
            line = f"- {node} ({d.get('type','')}): {desc}"
            lines.append(line)
            for _, tgt, edata in G.out_edges(node, data=True):
                if tgt in visited:
                    continue
                lines.append(f"  - {node} --[{edata.get('relation','')}]--> {tgt}")
            text = "\n".join(lines)
            if len(text) > max_chars:
                return text[:max_chars] + "\n[...truncated...]"
    return "\n".join(lines)


def _bfs(root, G, depth=2):
    from collections import deque
    q = deque([(root, 0)])
    seen = {root}
    while q:
        n, d = q.popleft()
        yield n, d
        if d >= depth:
            continue
        for nb in G.successors(n):
            if nb not in seen:
                seen.add(nb)
                q.append((nb, d + 1))
        for nb in G.predecessors(n):
            if nb not in seen:
                seen.add(nb)
                q.append((nb, d + 1))


# --------------------------------------------------------------- judging
_JUDGE_PROMPT = (
    "You are a strict fact checker. Decide whether the CONTEXT below supports "
    "the STATEMENT. A statement is supported (1) only if the context contains "
    "the information needed to confirm it; otherwise it is not (0). "
    "Reply with a single character: 1 or 0. No explanation.\n\n"
    "STATEMENT:\n{stmt}\n\nCONTEXT:\n{ctx}\n\nAnswer (1 or 0):"
)


def judge_one(statement, context, max_chars):
    ctx = context[:max_chars]
    raw = safe_invoke(get_llm(), _JUDGE_PROMPT.format(stmt=statement, ctx=ctx))
    if not raw:
        return 0
    m = re.search(r"[01]", raw.strip())
    return int(m.group(0)) if m else 0


# --------------------------------------------------------------- run
def run_doc(docid, graph_path, qas, embedder, out_dir, args):
    judgements_path = os.path.join(out_dir, "judgements.jsonl")
    done = set()
    if os.path.exists(judgements_path):
        with open(judgements_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("doc") == docid:
                        done.add(r["q"])
                except Exception:
                    pass

    G, _ = load_graph(graph_path)
    node_emb = embed_nodes(G, embedder)

    correct = 0
    judged = 0
    for qi, qa in enumerate(qas, 1):
        if qi in done:
            continue
        stmt = qa.get("answer") or qa.get("statement") or qa.get("text") or ""
        if not stmt:
            continue
        top = retrieve_top_k(stmt, node_emb, embedder, k=args.top_k)
        ctx = build_context(top, G, args.max_context_chars)
        verdict = judge_one(stmt, ctx, args.max_context_chars)
        judged += 1
        correct += verdict
        print(f"doc {docid} q{qi}/{len(qas)}: {verdict}")
        with open(judgements_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"doc": docid, "q": qi, "verdict": verdict,
                                "top_nodes": top}, ensure_ascii=False) + "\n")
        if args.delay:
            time.sleep(args.delay)

    # recount full accuracy including resumed ones
    all_verdicts = {}
    if os.path.exists(judgements_path):
        with open(judgements_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get("doc") == docid:
                        all_verdicts[r["q"]] = r["verdict"]
                except Exception:
                    pass
    total = len(qas)
    judged_n = len(all_verdicts)
    corr = sum(all_verdicts.values())
    acc = round(100 * corr / total, 2) if total else 0.0
    return {
        "accuracy": acc,
        "judged": judged_n,
        "correct": corr,
        "total": total,
        "complete": judged_n >= total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True, help="dir with <docid>.json graphs")
    ap.add_argument("--docs", required=True, help="1 | 1-10 | 1,3,5")
    ap.add_argument("--qa", default="mine_qa.json", help="reference QA file")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--max-context-chars", type=int, default=8000)
    ap.add_argument("--delay", type=float, default=0.5,
                    help="seconds between judge calls")
    args = ap.parse_args()

    with open(args.qa, "r", encoding="utf-8") as f:
        qa_all = json.load(f)
    # accept either {"1":[...]} or {"docs":{"1":[...]}} or [[...],[...]]
    if "docs" in qa_all and isinstance(qa_all["docs"], dict):
        qa_all = qa_all["docs"]
    if isinstance(qa_all, list):
        qa_all = {str(i + 1): v for i, v in enumerate(qa_all)}

    out_dir = os.path.join(args.graphs, "eval_ollama")
    os.makedirs(out_dir, exist_ok=True)
    embedder = get_embeddings()

    requested = parse_docs(args.docs)
    per_doc = {}
    fully = 0
    for docid in requested:
        gp = os.path.join(args.graphs, f"{docid}.json")
        if not os.path.exists(gp):
            print(f"doc {docid}: no graph file, skipped")
            continue
        qas = qa_all.get(str(docid)) or qa_all.get(docid)
        if not qas:
            print(f"doc {docid}: no reference QA in {args.qa}, skipped")
            continue
        print(f"=== doc {docid}: judging {len(qas)} statements")
        res = run_doc(docid, gp, qas, embedder, out_dir, args)
        per_doc[str(docid)] = res
        if res["complete"]:
            fully += 1

    complete_acc = [v["accuracy"] for v in per_doc.values() if v["complete"]]
    summary = {
        "docs_requested": len(requested),
        "docs_fully_judged": fully,
        "mean_accuracy_over_complete_docs": (
            round(statistics.mean(complete_acc), 2) if complete_acc else None
        ),
        "per_doc": per_doc,
        "judge_model": f"OllamaJudge:{OLLAMA_MODEL}",
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
