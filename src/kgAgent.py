import os
import re
import json
import ast
from itertools import combinations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from llm_provider import get_llm, get_embeddings, safe_invoke

SIM_THRESHOLD = float(os.environ.get("RAKG_SIM_THRESHOLD", "0.60"))
MAX_PAIRS = int(os.environ.get("RAKG_MAX_PAIRS", "150"))
MAX_PAIR_FAIL_RATIO = float(os.environ.get("RAKG_MAX_PAIR_FAIL_RATIO", "0.20"))


def _parse_similarity_reply(reply: str) -> bool:
    """Return True if the LLM judged the two entities as the same entity.

    Accepts, in order of preference:
      * strict JSON: {"result": true}
      * single-quote JSON-ish: {'result': True}   (what the original prompt asks for)
      * a bare true / false / yes / no / 1 / 0 token anywhere in the reply
    """
    if reply is None:
        return False
    text = reply.strip()
    if not text:
        return False

    # 1) strict JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "result" in obj:
            return bool(obj["result"])
        if isinstance(obj, bool):
            return obj
    except Exception:
        pass

    # 2) single-quote form: Python-literal dict
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, dict) and "result" in obj:
            return bool(obj["result"])
        if isinstance(obj, bool):
            return obj
    except Exception:
        pass

    # 3) first {....} block, then literal_eval
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = ast.literal_eval(m.group(0))
            if isinstance(obj, dict) and "result" in obj:
                return bool(obj["result"])
        except Exception:
            pass

    # 4) bare token
    low = text.lower()
    if re.search(r"\b(true|yes|same|1)\b", low):
        return True
    if re.search(r"\b(false|no|different|0)\b", low):
        return False
    return False


def _repair_json(text: str) -> str:
    """Best-effort fix for the JSON mistakes small models make most:
      * missing comma between entries:   } "k"   ->  }, "k"   and  } {  ->  }, {
      * missing comma between list items: } "    ->  }, "    and  ] "  ->  ], "
      * trailing comma before } or ]
      * single-quoted strings -> double-quoted (naive; good enough for NER output)
    """
    if not text:
        return text
    # single -> double quotes (only when the whole token looks quoted)
    text = re.sub(r"(?<=[:\s,{}\[\]])'", '"', text)
    text = re.sub(r"'(?=\s*[:,}\]\n])", '"', text)
    # add missing commas: } or " directly followed by another key/object
    text = re.sub(r'("\s*)\n(\s*")', r'\1,\n\2', text)        # "value"\n"key"
    text = re.sub(r'(\})\s*(\{)', r'\1,\2', text)             # }{
    text = re.sub(r'(\})\s*(")', r'\1,\2', text)              # }"
    text = re.sub(r'(\])\s*(")', r'\1,\2', text)              # ]"
    text = re.sub(r'("\s*)(\{)', r'\1,\2', text)              # "{
    # remove trailing commas
    text = re.sub(r',\s*([}\]])', r'\1', text)
    return text


def _regex_extract_entities(text: str) -> dict:
    """Last-resort fallback: pull individual entity blocks out of broken JSON.

    Scans for  "entityN": { ... }  and brace-matches each block, then reads the
    name/type/description fields with a permissive regex. Survives missing
    commas, trailing junk, or a half-terminated outer object.
    """
    out = {}
    key_re = re.compile(r'"?(entity\d+)"?\s*:\s*\{', re.IGNORECASE)
    for m in key_re.finditer(text):
        key = m.group(1).lower()
        start = text.find("{", m.start())
        if start < 0:
            continue
        depth, end = 0, None
        for i in range(start, len(text)):
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            continue
        block = text[start:end]
        ent = {}
        for field in ("name", "type", "description"):
            fm = re.search(
                r'"?\s*%s\s*"?\s*:\s*"((?:[^"\\]|\\.)*)"' % field,
                block, re.IGNORECASE | re.DOTALL)
            if fm:
                ent[field] = fm.group(1).encode("utf-8").decode(
                    "unicode_escape", errors="ignore")
            else:
                sm = re.search(
                    r"'\s*%s\s*'\s*:\s*'((?:[^'\\]|\\.)*)'" % field,
                    block, re.IGNORECASE | re.DOTALL)
                if sm:
                    ent[field] = sm.group(1)
        if ent.get("name"):
            # avoid clobbering an earlier, fuller entry
            if key not in out or len(ent) > len(out[key]):
                out[key] = ent
    return out


def _parse_ner_output(raw: str) -> dict:
    """Tolerant parser for the NER stage LLM output. Returns {} on hard failure."""
    if raw is None:
        return {}
    text = raw.strip()
    if not text:
        return {}
    # strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    # keep only the outermost {...}
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        text = m.group(0)

    # 1) strict JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 2) python literal (single-quoted)
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 3) comma-repair + strict JSON
    try:
        obj = json.loads(_repair_json(text))
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # 4) per-block regex extraction
    ents = _regex_extract_entities(text)
    if ents:
        return ents
    return {}


class NERAgent:
    """Entity extraction + similarity-merge agent (RAKG construction stage)."""

    def __init__(self, model=None, embeddings=None, sim_threshold=None,
                 max_pairs=None):
        # Lazy: only create the LLM/embedding client when first needed, so
        # importing this module (e.g. by the eval script) does not require
        # Ollama to be running.
        self._model = model
        self._embeddings = embeddings
        self.sim_threshold = sim_threshold if sim_threshold is not None else SIM_THRESHOLD
        self.max_pairs = max_pairs if max_pairs is not None else MAX_PAIRS

    # ------------------------------------------------------------------ LLM
    def _model_obj(self):
        if self._model is None:
            self._model = get_llm()
        return self._model

    def _embeddings_obj(self):
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings

    # ---------------------------------------------------- entity extraction
    def extract_from_text_single(self, text_single, output_file=None):
        """Ask the LLM to pull named entities out of one sentence.

        Returns a dict {entity_id: {"name":..., "type":..., "description":...}}.
        """
        prompt = (
            "You are an information-extraction assistant. From the text below, "
            "extract every named entity. Return ONLY a JSON object mapping an "
            "entity id (entity1, entity2, ...) to an object with keys "
            "name, type, description. No prose, no markdown.\n\n"
            f"Text:\n{text_single}\n\nJSON:"
        )
        raw = safe_invoke(self._model_obj(), prompt)
        data = _parse_ner_output(raw)
        if not data:
            print(f"[ner] WARNING: extracted 0 entities from sentence; "
                  f"raw reply was {len(raw or '')} chars")
        if output_file:
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
        return data

    def extract_from_text_multiply(self, sentences, sentence_to_id,
                                   output_file=None):
        """Run extract_from_text_single over every sentence and merge.

        sentences        : list[str]  (or list of dicts with a 'text'/'content' key)
        sentence_to_id   : mapping sentence-index -> stable sentence id
        """
        ner_result = {}
        for idx, sent in enumerate(sentences):
            if isinstance(sent, dict):
                sent_text = sent.get("text") or sent.get("content") or ""
            else:
                sent_text = sent
            if not sent_text or not sent_text.strip():
                continue
            single = self.extract_from_text_single(sent_text, output_file=None)
            # rename keys so they don't collide across sentences
            sid = sentence_to_id.get(idx, idx)
            for k, v in single.items():
                ner_result[f"{sid}_{k}"] = v
            if output_file:
                with open(output_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"sentence_id": sid, "entities": single},
                                       ensure_ascii=False) + "\n")
        return ner_result

    # ------------------------------------------------------- pair candidate
    def similarity_candidates(self, entities, threshold=None):
        """Return list of (key_i, key_j, sim) pairs with cosine sim >= threshold,
        sorted by similarity descending and capped at self.max_pairs."""
        threshold = self.sim_threshold if threshold is None else threshold

        def get_embedding_vectors(texts):
            emb = self._embeddings_obj()
            result = emb.embed_documents(texts) if hasattr(emb, "embed_documents") \
                else emb(texts)
            # langchain returns list[list[float]]; ollama Embeddings returns same
            if isinstance(result, list) and result and isinstance(result[0], list):
                return [np.asarray(v, dtype=float) for v in result]
            if isinstance(result, np.ndarray):
                return [np.asarray(v, dtype=float) for v in result]
            return [np.asarray(result, dtype=float)]

        entity_texts = {k: f"{v.get('name','')} {v.get('type','')}".strip()
                        for k, v in entities.items()}
        keys = list(entity_texts.keys())
        if len(keys) < 2:
            return []

        vectors = get_embedding_vectors([entity_texts[k] for k in keys])

        pairs = []
        for i, j in combinations(range(len(keys)), 2):
            # cosine_similarity wants 2-D arrays; reshape and float() the scalar
            sim = float(cosine_similarity(vectors[i].reshape(1, -1),
                                          vectors[j].reshape(1, -1))[0, 0])
            if sim >= threshold:
                pairs.append((keys[i], keys[j], sim))

        pairs.sort(key=lambda p: p[2], reverse=True)
        if self.max_pairs and len(pairs) > self.max_pairs:
            pairs = pairs[: self.max_pairs]
        return pairs

    def similarity_llm_single(self, entity1, entity2):
        """Ask the LLM whether two entities refer to the same thing."""
        prompt = (
            "Decide whether the two entities below refer to the same real-world "
            "thing (same concept, same object, same person, etc.). Reply with "
            "ONLY a JSON object of the form {\"result\": true} or "
            "{\"result\": false}. No prose.\n\n"
            f"Entity A: name={entity1.get('name','')}, type={entity1.get('type','')}, "
            f"description={entity1.get('description','')}\n"
            f"Entity B: name={entity2.get('name','')}, type={entity2.get('type','')}, "
            f"description={entity2.get('description','')}\n\nJSON:"
        )
        raw = safe_invoke(self._model_obj(), prompt)
        return {"result": _parse_similarity_reply(raw)}

    def similartiy_result(self, entities):
        """NOTE: method name keeps the original typo on purpose.

        Step 1: cosine filtering -> candidate pairs.
        Step 2: LLM fine-grained judgement per candidate pair (capped).
        Returns the list of pairs the LLM judged as 'same entity'.
        """
        candidates = self.similarity_candidates(entities)
        print(f"[pairs] candidates after cosine filter: {len(candidates)} "
              f"(cap={self.max_pairs})")

        candidates_result = []
        total = len(candidates)
        failed = 0
        same = 0
        for n, (k1, k2, _sim) in enumerate(candidates, 1):
            e1 = entities.get(k1)
            e2 = entities.get(k2)
            if e1 is None or e2 is None:
                failed += 1
                continue
            try:
                result = self.similarity_llm_single(e1, e2)
                if result.get("result", False):
                    candidates_result.append((k1, k2))
                    same += 1
            except Exception as ex:
                print(f"[pairs] error judging ({k1}, {k2}): {ex}")
                failed += 1
                continue
            if n % 10 == 0 or n == total:
                print(f"[pairs] {n}/{total} judged, same={same}, failed={failed}")

        print(f"Pair judgements: {total} total, {same} judged same, {failed} failed")
        if total and failed / total > MAX_PAIR_FAIL_RATIO:
            raise RuntimeError(
                f"Too many pair judgements failed ({failed}/{total} > "
                f"{MAX_PAIR_FAIL_RATIO:.0%}). The LLM is probably not returning "
                f"parseable JSON. Check the judge model and its num_ctx."
            )
        return candidates_result

    # ------------------------------------------------------------- merge
    def entity_Disambiguation(self, entity_dic, sim_entity_list):
        """Union-find merge. sim_entity_list is a list of (a, b) pairs."""
        parent = {}

        def find(x):
            parent[x] = parent.get(x, x)
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for entity in entity_dic:
            parent[entity] = entity
        for a, b in sim_entity_list:
            if a in entity_dic and b in entity_dic:
                union(a, b)

        merged = {}
        for entity in entity_dic:
            root = find(entity)
            if root not in merged:
                merged[root] = {
                    "name": entity_dic[root].get("name", ""),
                    "type": entity_dic[root].get("type", ""),
                    "description": entity_dic[root].get("description", ""),
                }
            else:
                # enrich description with merged entity text
                extra = entity_dic[entity].get("description", "")
                if extra:
                    merged[root]["description"] = (
                        merged[root]["description"] + " " + extra
                    ).strip()
        return merged