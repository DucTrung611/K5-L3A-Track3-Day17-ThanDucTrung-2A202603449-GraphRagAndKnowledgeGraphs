"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    by_label: dict[str, list[str]] = {}
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section", "Object"):
            continue
        label = canon(str(d.get("label", "")))
        if len(label) < 4 and " " not in label:
            continue                                   # short single words ("map", "id") are noise
        by_label.setdefault(label, []).append(n)

    text = " " + question.lower() + " "
    out: list[str] = []
    for label in sorted(by_label, key=lambda s: (-len(s), s)):          # longest label first
        pat = re.compile(r"(?<![a-z0-9_])" + re.escape(label) + r"(?![a-z0-9_])")
        if not pat.search(text):
            continue
        out.extend(sorted(by_label[label]))
        text = pat.sub(lambda m: " " * len(m.group(0)), text)        # "map mode" hides "mode"
    for c in get_retriever().search(question, k_pages):
        out.append(f"page:{c['slug']}")
    return [n for n in dict.fromkeys(out) if n in g]


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    roots = [s for s in dict.fromkeys(start) if s in g]
    seed_set = set(roots)
    visited = set(roots)
    traversed: dict[tuple, tuple] = {}
    queue = deque((s, 0) for s in roots)
    while queue:
        n, depth = queue.popleft()
        if depth >= hops:
            continue
        if n not in seed_set and g.degree(n) > HUB_DEGREE:
            continue                                   # reach the hub, but do not walk through it
        for u, v, k, d in list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True)):
            if d.get("relation") in SKIP_RELATIONS:
                continue
            traversed.setdefault((u, v, k), (u, v, d))
            other = v if u == n else u
            if other not in visited:
                visited.add(other)
                queue.append((other, depth + 1))
    return visited, list(traversed.values())


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    qt = set(tokenize(question))
    keep = [(u, v, d) for u, v, d in edges
            if d.get("layer") == "llm" or d.get("relation") in ("RELATED", "LINKS_TO", "MENTIONS")]
    keep.sort(key=lambda e: -_edge_score(e[2], qt, g, e[0], e[1]))
    keep = keep[:MAX_FACTS]

    def page_slug(n: str) -> str | None:
        return n[5:] if n.startswith("page:") else None

    cites: dict[str, int] = {}
    facts = []
    for u, v, d in keep:
        src = d.get("source", "")
        cited = [s for s in (src if f"page:{src}" in g else None, page_slug(u), page_slug(v)) if s]
        cited = list(dict.fromkeys(cited))
        for s in cited:
            cites[s] = cites.get(s, 0) + 1
        line = f"{_label(g, u)} -[{d.get('relation')}]-> {_label(g, v)}   [{', '.join(cited) or src}]"
        if d.get("layer") == "llm" and d.get("evidence"):
            line += f' "{d["evidence"]}"'
        facts.append(line)

    # best BM25 chunk of every page for this question (one pass over all chunks)
    ret = get_retriever()
    scores = ret.bm25.scores(list(qt))
    best: dict[str, tuple[float, dict]] = {}
    for i, c in enumerate(ret.chunks):
        if c["slug"] not in best or scores[i] > best[c["slug"]][0]:
            best[c["slug"]] = (scores[i], c)

    reached = {page_slug(n) for n in nodes if n.startswith("page:")} | set(cites)
    ranked = sorted((s for s in reached if s in best), key=lambda s: (-cites.get(s, 0), -best[s][0], s))
    pages = ranked[:MAX_PAGES]
    passages = [f"[{s}] {best[s][1]['text']}" for s in pages]
    context = ("Knowledge-graph facts (head -[RELATION]-> tail   [source pages] \"evidence\"):\n"
               + ("\n".join(facts) or "(none)")
               + "\n\nPassages from the most relevant pages:\n\n" + "\n\n".join(passages))
    return context, pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
