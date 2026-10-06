"""Offline retrieval evaluation: ``gaia-eval init`` and ``gaia-eval run``.

A goldfile lists questions with what a correct hit looks like::

    - q: "What did Mira say about the ember?"
      k: 5                      # optional, default 5
      expect:
        source_contains: [fire]   # substrings of the source path
        title_contains: [Fire]    # substrings of the title
        text_contains: [ember]    # substrings of the chunk text

A hit is correct when it satisfies every list given, each list by at least
one of its entries (case-insensitive). The report gives the hit rate (share of
questions with a correct hit among the top ``k``) and the mean reciprocal rank.
Nothing here touches the network: query translation is always off.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, Field

from gaia.rag.chunker import parse_front_matter
from gaia.rag.ingest import SKIP_DIRS, SKIP_FILES, SUFFIXES
from gaia.rag.schema import KIND_CONVERSATION, KIND_SESSION, kind_of
from gaia.rag.search import KnowledgeSearch
from gaia.rag.store import Hit

logger = logging.getLogger(__name__)

DEFAULT_K = 5
DEFAULT_GOLD = "eval/gold.yaml"
KEY_STATEMENTS_HEADING = "## Key statements"
_MODES = ("hybrid", "vector", "both")


class Expect(BaseModel):
    """What a correct hit looks like; every given list must be matched."""

    source_contains: list[str] = Field(default_factory=list)
    title_contains: list[str] = Field(default_factory=list)
    text_contains: list[str] = Field(default_factory=list)

    def matches(self, hit: Hit) -> bool:
        """Whether ``hit`` satisfies every non-empty list."""
        checks = (
            (self.source_contains, hit.source),
            (self.title_contains, hit.title),
            (self.text_contains, hit.text),
        )
        given = [(needles, field) for needles, field in checks if needles]
        if not given:
            return False
        return all(any(n.lower() in field.lower() for n in needles) for needles, field in given)


class GoldItem(BaseModel):
    """One question of the goldfile."""

    q: str
    k: int = DEFAULT_K
    expect: Expect = Field(default_factory=Expect)


class EvalRow(BaseModel):
    """Outcome for one question."""

    q: str
    rank: int | None = None
    top_source: str = ""


class EvalReport(BaseModel):
    """Aggregated retrieval quality."""

    hit_rate: float = 0.0
    mrr: float = 0.0
    rows: list[EvalRow] = Field(default_factory=list)


class Searcher(Protocol):
    """What ``evaluate`` needs from a search facade."""

    async def search(self, query: str, k: int = 5, **kwargs: Any) -> list[Hit]: ...


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def load_gold(path: Path | str) -> list[GoldItem]:
    """Read a goldfile; raises ``ValueError`` for a malformed one."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        return []
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of questions")
    items: list[GoldItem] = []
    for number, raw in enumerate(data, start=1):
        if not isinstance(raw, dict) or not str(raw.get("q") or "").strip():
            raise ValueError(f"{path}: entry {number} needs a non-empty 'q'")
        expect = raw.get("expect") or {}
        if not isinstance(expect, dict):
            raise ValueError(f"{path}: entry {number}: 'expect' must be a mapping")
        items.append(
            GoldItem(
                q=str(raw["q"]).strip(),
                k=int(raw.get("k") or DEFAULT_K),
                expect=Expect(
                    source_contains=_as_list(expect.get("source_contains")),
                    title_contains=_as_list(expect.get("title_contains")),
                    text_contains=_as_list(expect.get("text_contains")),
                ),
            )
        )
    return items


def _is_distilled(hit: Hit) -> bool:
    value = hit.meta.get("distilled")
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


async def evaluate(
    search: Searcher,
    gold: list[GoldItem],
    *,
    k: int = DEFAULT_K,
    include_distilled: bool = False,
) -> EvalReport:
    """Run every question and score it.

    Each question uses its own ``k`` when it differs from the default,
    otherwise the ``k`` given here. Unless ``include_distilled`` is set, chunks
    of distilled sections (summary, key statements) are discarded first, so only
    the transcript itself counts; rank and top source refer to that list.
    """
    rows: list[EvalRow] = []
    found = 0
    reciprocal = 0.0
    for item in gold:
        limit = item.k if item.k != DEFAULT_K else k
        if include_distilled:
            hits = await search.search(item.q, k=limit)
        else:
            pool = await search.search(item.q, k=max(limit * 4, 20))
            hits = [hit for hit in pool if not _is_distilled(hit)][:limit]
        rank = next((i for i, hit in enumerate(hits, start=1) if item.expect.matches(hit)), None)
        if rank is not None:
            found += 1
            reciprocal += 1.0 / rank
        rows.append(EvalRow(q=item.q, rank=rank, top_source=hits[0].source if hits else ""))
    total = len(gold)
    return EvalReport(
        hit_rate=found / total if total else 0.0,
        mrr=reciprocal / total if total else 0.0,
        rows=rows,
    )


# ---------------------------------------------------------------------- init


def _key_statements(body: str) -> list[str]:
    """The quoted bullets below ``## Key statements``."""
    quotes: list[str] = []
    inside = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            inside = stripped.lower() == KEY_STATEMENTS_HEADING.lower()
            continue
        if inside and stripped[:1] in "-*":
            quote = stripped[1:].strip().strip("\"'“”„‘’«» ").strip()
            if quote:
                quotes.append(quote)
    return quotes


def _session_files(knowledge_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        relative = path.relative_to(knowledge_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if any(part in SKIP_DIRS for part in relative.parts[:-1]):
            continue
        if relative.as_posix() in SKIP_FILES:
            continue
        files.append(path)
    return files


def init_gold(
    knowledge_dir: Path | str,
    out: Path | str,
    per_session: int = 2,
    *,
    force: bool = False,
) -> int:
    """Write a known-item goldfile from the key statements of session files.

    Visitor conversations are never used. Returns the number of questions.
    Raises ``FileExistsError`` when ``out`` exists and ``force`` is not set.
    """
    root = Path(knowledge_dir)
    target = Path(out)
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists — pass --force to overwrite")
    items: list[dict[str, Any]] = []
    for path in _session_files(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        meta, body = parse_front_matter(text)
        relative = path.relative_to(root).as_posix()
        kind = kind_of(meta, relative)
        if kind == KIND_CONVERSATION or kind != KIND_SESSION:
            continue
        for quote in _key_statements(body)[: max(0, per_session)]:
            items.append({"q": quote, "k": DEFAULT_K, "expect": {"source_contains": [path.name]}})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(items, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    return len(items)


# ----------------------------------------------------------------------- CLI


def format_table(label: str, report: EvalReport, *, include_distilled: bool = False) -> str:
    """Render one report as a plain-text table with totals."""
    width = max([len(row.q) for row in report.rows] + [8])
    width = min(width, 60)
    lines = [f"== {label} ==", f"{'question':<{width}}  rank  top source"]
    for row in report.rows:
        question = row.q if len(row.q) <= width else row.q[: width - 1] + "…"
        rank = "-" if row.rank is None else str(row.rank)
        lines.append(f"{question:<{width}}  {rank:>4}  {row.top_source}")
    state = "included" if include_distilled else "excluded"
    lines.append(
        f"questions={len(report.rows)}  hit_rate={report.hit_rate:.3f}  mrr={report.mrr:.3f}"
        f"  distilled={state}"
    )
    return "\n".join(lines)


def _build_search(settings: Any, hybrid: bool) -> KnowledgeSearch:
    from gaia.rag import build_embedder
    from gaia.rag.store import ChromaStore

    store = ChromaStore(settings.chroma_dir)
    embedder = build_embedder(settings)
    min_similarity = 0.0 if embedder.name.startswith("hash") else settings.search_min_similarity
    return KnowledgeSearch(
        store,
        embedder,
        None,  # no translation: offline
        settings.knowledge_language,
        hybrid=hybrid,
        min_similarity=min_similarity,
        recency_weight=settings.search_recency_weight,
        recency_halflife_days=settings.search_recency_halflife_days,
    )


async def _run(args: argparse.Namespace, settings: Any) -> int:
    gold_path = Path(args.gold) if args.gold else Path(settings.knowledge_dir) / DEFAULT_GOLD
    if not gold_path.is_file():
        print(f"{gold_path} does not exist — run `gaia-eval init`.", file=sys.stderr)
        return 2
    try:
        gold = load_gold(gold_path)
    except (ValueError, yaml.YAMLError) as exc:
        print(f"cannot read {gold_path}: {exc}", file=sys.stderr)
        return 2
    if not gold:
        print(f"{gold_path} has no questions.", file=sys.stderr)
        return 2

    modes = ["hybrid", "vector"] if args.mode == "both" else [args.mode]
    worst = 1.0
    for mode in modes:
        search = _build_search(settings, hybrid=mode == "hybrid")
        await search.warm()
        report = await evaluate(search, gold, k=args.k, include_distilled=args.include_distilled)
        print(format_table(mode, report, include_distilled=args.include_distilled))
        print()
        worst = min(worst, report.hit_rate)
    if worst < args.min_hit:
        print(f"hit_rate {worst:.3f} is below --min-hit {args.min_hit:.3f}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """``gaia-eval`` entry point."""
    from gaia.config import get_settings

    parser = argparse.ArgumentParser(prog="gaia-eval", description="Offline retrieval evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    init_p = sub.add_parser("init", help="write a goldfile from session key statements")
    init_p.add_argument("--out", help=f"goldfile to write (default: knowledge/{DEFAULT_GOLD})")
    init_p.add_argument("--per-session", type=int, default=2, help="questions per session file")
    init_p.add_argument("--force", action="store_true", help="overwrite an existing goldfile")
    run_p = sub.add_parser("run", help="measure hit rate and MRR against the index")
    run_p.add_argument("--gold", help=f"goldfile (default: knowledge/{DEFAULT_GOLD})")
    run_p.add_argument("--k", type=int, default=DEFAULT_K, help="hits per question (default 5)")
    run_p.add_argument("--mode", choices=_MODES, default="hybrid", help="search mode")
    run_p.add_argument("--min-hit", type=float, default=0.0, help="exit 1 below this hit rate")
    run_p.add_argument(
        "--include-distilled",
        action="store_true",
        help="also count summary/key-statement chunks (default: transcript only)",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )

    if args.command == "init":
        out = Path(args.out) if args.out else Path(settings.knowledge_dir) / DEFAULT_GOLD
        try:
            count = init_gold(settings.knowledge_dir, out, args.per_session, force=args.force)
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"wrote {count} questions to {out}")
        return 0
    return asyncio.run(_run(args, settings))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
