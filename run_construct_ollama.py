import os
import re
import sys
import json
import time
import argparse
import traceback

# Make `src` importable so `from kgAgent import NERAgent` resolves whether you
# copied this file to the repo root or to src/.
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "src"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from kgAgent import NERAgent            # the fixed drop-in in src/
from llm_provider import get_llm, safe_invoke, DailyQuotaExhausted


# ----------------------------------------------------------- arg parsing
def parse_docs(s):
    """'1' -> [1]; '1-10' -> [1..10]; '1,3,5' -> [1,3,5]."""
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


# ----------------------------------------------------------- text loading
def load_mine(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "data" in raw:
        raw = raw["data"]
    if not isinstance(raw, list):
        raise ValueError(f"Unexpected MINE.json shape: top-level {type(raw)}")

    docs = []
    for i, item in enumerate(raw, 1):
        if isinstance(item, str):
            docs.append({"topic": f"doc_{i}", "content": item})
            continue
        topic = item.get("topic") or item.get("title") or item.get("name") or f"doc_{i}"
        content = item.get("content")
        if content is None:
            content = item.get("text") or item.get("body") or ""
        # flatten content that is a list of strings or list of dicts
        if isinstance(content, list):
            chunks = []
            for c in content:
                if isinstance(c, str):
                    chunks.append(c)
                elif isinstance(c, dict):
                    chunks.append(c.get("text") or c.get("content") or c.get("sentence") or "")
                else:
                    chunks.append(str(c))
            content = "\n".join(chunks)
        if not isinstance(content, str):
            content = str(content)
        docs.append({"topic": topic, "content": content})
    return docs


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(text):
    """Cheap sentence splitter.  Good enough for the construction stage and
    avoids depending on nltk/spaCy being installed."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    return sents or [text]


# ----------------------------------------------------------- relation ext
_REL_PROMPT = """From the text and the entity list below, extract factual relations between the listed entities. Return ONLY a JSON object of the form {{"relations": [{{"source": "<entity name>", "relation": "<short predicate>", "target": "<entity name>"}}, ...]}}. Use only entity names that appear in the list. No prose, no markdown.

Text:
{text}

Entities (name | type):
{ents}

JSON:"""


def extract_relations(sent_text, entities):
    """entities: dict id->obj. Returns list of {source, relation, target}."""
    if not entities:
        return []
    ents_str = "\n".join(
        f"{v.get('name','')} | {v.get('type','')}" for v in entities.values()
    )
    prompt = _REL_PROMPT.format(text=sent_text, ents=ents_str)
    raw = safe_invoke(get_llm(), prompt)
    if not raw:
        return []
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except Exception:
        import ast
        try:
            obj = ast.literal_eval(m.group(0))
        except Exception:
            return []
    rels = obj.get("relations", []) if isinstance(obj, dict) else []
    clean = []
    valid_names = {v.get("name", "") for v in entities.values()}
    for r in rels:
        if not isinstance(r, dict):
            continue
        s, rel, t = r.get("source"), r.get("relation"), r.get("target")
        if s and rel and t:
            # tolerate slight name drift by requiring exact match; the merge
            # step upstream already unified synonyms
            if s in valid_names and t in valid_names:
                clean.append({"source": s, "relation": rel, "target": t})
    return clean


# ----------------------------------------------------------- graph build
def build_graph(topic, text, agent):
    sents = split_sentences(text)
    sentence_to_id = {i: i for i in range(len(sents))}
    entities = agent.extract_from_text_multiply(sents, sentence_to_id)

    all_relations = []
    # relation extraction per sentence, using that sentence's entities only
    per_sentence_ents = {}
    for idx, s in enumerate(sents):
        per_sentence_ents = {k: v for k, v in entities.items()
                             if k.startswith(f"{idx}_")}
        if per_sentence_ents:
            all_relations += extract_relations(s, per_sentence_ents)

    # similarity merge
    same_pairs = agent.similartiy_result(entities)
    merged = agent.entity_Disambiguation(entities, same_pairs)

    # build a old-key -> merged-root-name map for relation remapping
    # (entity_Disambiguation keyed merged by root entity id, value has .name)
    # We need name-based remap: any entity sharing a root -> root's name.
    root_of = {}
    # redo union-find quickly to map every original key to a root id
    parent = {}
    for k in entities:
        parent[k] = k

    def find(x):
        parent[x] = parent.get(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    for a, b in same_pairs:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    root_name = {rid: merged[rid]["name"] for rid in merged}
    name_of = {k: root_name[find(k)] for k in entities}

    # remap relations to merged names, dedupe
    seen = set()
    relations = []
    for r in all_relations:
        # match relation source/target to an original entity by name, then map
        src_root = None
        tgt_root = None
        for k, v in entities.items():
            if v.get("name") == r["source"]:
                src_root = name_of[k]
            if v.get("name") == r["target"]:
                tgt_root = name_of[k]
            if src_root and tgt_root:
                break
        if not src_root or not tgt_root or src_root == tgt_root:
            continue
        key = (src_root, r["relation"].lower(), tgt_root)
        if key in seen:
            continue
        seen.add(key)
        relations.append({"source": src_root, "relation": r["relation"],
                          "target": tgt_root})

    ent_list = [{"id": i + 1, **merged[rid]} for i, rid in enumerate(merged)]
    return {"topic": topic, "entities": ent_list, "relations": relations}


# --------------------------------------------------------------- logging
def log_run(path, entry):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to MINE.json")
    ap.add_argument("--output", required=True, help="output dir")
    ap.add_argument("--docs", required=True,
                    help="e.g. 1 | 1-10 | 1,3,5")
    ap.add_argument("--sim-threshold", type=float, default=None,
                    help="cosine threshold (default RAKG_SIM_THRESHOLD or 0.60)")
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="cap on LLM pair judgements per doc "
                         "(default RAKG_MAX_PAIRS or 150)")
    args = ap.parse_args()

    docs = load_mine(args.input)
    requested = parse_docs(args.docs)
    os.makedirs(args.output, exist_ok=True)
    run_log = os.path.join(args.output, "run_log.jsonl")

    agent = NERAgent(sim_threshold=args.sim_threshold,
                     max_pairs=args.max_pairs)

    for docid in requested:
        if docid < 1 or docid > len(docs):
            print(f"=== doc {docid}: out of range (MINE.json has {len(docs)} docs), skip")
            continue
        out_file = os.path.join(args.output, f"{docid}.json")
        if os.path.exists(out_file):
            print(f"=== doc {docid}/{len(docs)}: already done, skip")
            continue
        topic = docs[docid - 1]["topic"]
        content = docs[docid - 1]["content"]
        print(f"=== doc {docid}/{len(docs)}: {topic}")
        t0 = time.time()
        entry = {"doc": docid, "topic": topic,
                 "sim_threshold": agent.sim_threshold,
                 "max_pairs": agent.max_pairs, "status": "started"}
        try:
            graph = build_graph(topic, content, agent)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(graph, f, ensure_ascii=False, indent=2)
            dt = time.time() - t0
            entry.update(status="ok", seconds=round(dt, 1),
                         entities=len(graph["entities"]),
                         relations=len(graph["relations"]))
            log_run(run_log, entry)
            print(f"    -> {out_file}  "
                  f"({len(graph['entities'])} entities, "
                  f"{len(graph['relations'])} relations, {dt:.1f}s)")
        except DailyQuotaExhausted as e:
            entry.update(status="failed", error=str(e),
                         seconds=round(time.time() - t0, 1))
            log_run(run_log, entry)
            print(f"    !! stopped: {e}")
            print("Re-run the same command after restarting `ollama serve`; "
                  "finished calls are cached and replayed for free.")
            break
        except Exception as e:
            entry.update(status="failed", error=repr(e),
                         seconds=round(time.time() - t0, 1))
            log_run(run_log, entry)
            print(f"    !! failed: {e}")
            traceback.print_exc()
            # continue to next doc rather than abort the whole batch


if __name__ == "__main__":
    main()
