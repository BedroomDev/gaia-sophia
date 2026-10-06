"""Offline retrieval evaluation: ``gaia-eval init``, ``run`` and ``sweep``.

A goldfile lists questions with what a correct hit looks like::

    - q: "What did Mira say about the ember?"
      k: 5                      # optional, default 5
      kind: paraphrase          # optional, default quote; groups the report
      expect:
        source_contains: [fire]   # substrings of the source path
        title_contains: [Fire]    # substrings of the title
        text_contains: [ember]    # substrings of the chunk text

A hit is correct when it satisfies every list given, each list by at least
one of its entries (case-insensitive). The report gives the hit rate (share of
questions with a correct hit among the top ``k``) and the mean reciprocal rank,
overall and per ``kind`` when the file mixes kinds.

``init --paraphrase`` asks the LLM (OpenRouter) for a visitor question in its
own words per key statement, so a run compares literal quotes with paraphrases.
``sweep`` builds a throw-away index per chunking/``max_seq_length`` variant in
a temporary directory and scores each one; it never writes below ``data/``.
Apart from ``init --paraphrase`` nothing here touches the network: query
translation is always off.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import tempfile
from collections.abc import Callable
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
KIND_QUOTE = "quote"
KIND_PARAPHRASE = "paraphrase"
_MODES = ("hybrid", "vector", "both")
#: ``WORDS:OVERLAP:SEQ`` variants measured by ``gaia-eval sweep`` by default.
DEFAULT_VARIANTS = (
    "400:60:0",
    "400:60:256",
    "400:60:512",
    "250:40:0",
    "250:40:256",
    "250:40:384",
    "180:30:0",
    "180:30:256",
    "120:20:0",
)
PARAPHRASE_MAX_TOKENS = 120
PARAPHRASE_PROMPT = """\
A visitor talks to Gaia, who remembers the talks of a gathering. In the talk \
"{title}" someone said:

"{quote}"

Write one question a visitor might ask whose answer is this statement. Use your \
own words and avoid the distinctive words and phrases of the statement. Write it \
in the language of the statement. Reply with the question only."""

#: ``paraphraser(quote, title)`` — a visitor question for ``quote``, or ``None``.
Paraphraser = Callable[[str, str], str | None]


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
    """One question of the goldfile.

    ``kind`` groups the questions in the report: ``quote`` (the literal key
    statement, the default for files without the field) or ``paraphrase``.
    """

    q: str
    k: int = DEFAULT_K
    kind: str = KIND_QUOTE
    expect: Expect = Field(default_factory=Expect)


class EvalRow(BaseModel):
    """Outcome for one question."""

    q: str
    kind: str = KIND_QUOTE
    rank: int | None = None
    top_source: str = ""


class GroupScore(BaseModel):
    """Scores of the questions of one ``kind``."""

    questions: int = 0
    hit_rate: float = 0.0
    mrr: float = 0.0


class EvalReport(BaseModel):
    """Aggregated retrieval quality, overall and per question ``kind``."""

    hit_rate: float = 0.0
    mrr: float = 0.0
    rows: list[EvalRow] = Field(default_factory=list)
    groups: dict[str, GroupScore] = Field(default_factory=dict)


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
                kind=str(raw.get("kind") or KIND_QUOTE).strip() or KIND_QUOTE,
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
    for item in gold:
        limit = item.k if item.k != DEFAULT_K else k
        if include_distilled:
            hits = await search.search(item.q, k=limit)
        else:
            pool = await search.search(item.q, k=max(limit * 4, 20))
            hits = [hit for hit in pool if not _is_distilled(hit)][:limit]
        rank = next((i for i, hit in enumerate(hits, start=1) if item.expect.matches(hit)), None)
        rows.append(
            EvalRow(q=item.q, kind=item.kind, rank=rank, top_source=hits[0].source if hits else "")
        )
    overall = _score(rows)
    groups: dict[str, GroupScore] = {}
    for kind in dict.fromkeys(row.kind for row in rows):
        groups[kind] = _score([row for row in rows if row.kind == kind])
    return EvalReport(hit_rate=overall.hit_rate, mrr=overall.mrr, rows=rows, groups=groups)


def _score(rows: list[EvalRow]) -> GroupScore:
    """Hit rate and MRR of ``rows``."""
    total = len(rows)
    if not total:
        return GroupScore()
    ranks = [row.rank for row in rows if row.rank is not None]
    return GroupScore(
        questions=total,
        hit_rate=len(ranks) / total,
        mrr=sum(1.0 / rank for rank in ranks) / total,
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
    paraphraser: Paraphraser | None = None,
) -> int:
    """Write a known-item goldfile from the key statements of session files.

    Visitor conversations are never used. Returns the number of questions.
    Raises ``FileExistsError`` when ``out`` exists and ``force`` is not set.

    With a ``paraphraser`` every statement yields two entries with the same
    ``expect``: ``kind: quote`` (the statement itself) and ``kind: paraphrase``
    (the visitor question it returned). A ``None`` from the paraphraser keeps
    only the quote entry; the number of such failures is logged.
    """
    root = Path(knowledge_dir)
    target = Path(out)
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists — pass --force to overwrite")
    items: list[dict[str, Any]] = []
    failed = 0
    for path in _session_files(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        meta, body = parse_front_matter(text)
        relative = path.relative_to(root).as_posix()
        kind = kind_of(meta, relative)
        if kind == KIND_CONVERSATION or kind != KIND_SESSION:
            continue
        title = str(meta.get("title") or "").strip() or path.stem
        for quote in _key_statements(body)[: max(0, per_session)]:
            expect = {"source_contains": [path.name]}
            if paraphraser is None:
                items.append({"q": quote, "k": DEFAULT_K, "expect": expect})
                continue
            items.append({"q": quote, "k": DEFAULT_K, "kind": KIND_QUOTE, "expect": expect})
            question = paraphraser(quote, title)
            question = (question or "").strip()
            if not question:
                failed += 1
                continue
            items.append(
                {
                    "q": question,
                    "k": DEFAULT_K,
                    "kind": KIND_PARAPHRASE,
                    "quote": quote,
                    "expect": dict(expect),
                }
            )
    if failed:
        logger.warning("%d statements got no paraphrase — kept as quotes only", failed)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(items, allow_unicode=True, sort_keys=False, width=100),
        encoding="utf-8",
    )
    return len(items)


# ----------------------------------------------------------------------- CLI


def format_table(label: str, report: EvalReport, *, include_distilled: bool = False) -> str:
    """Render one report as a plain-text table with totals (and per-kind lines)."""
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
    if len(report.groups) > 1:
        for kind, score in report.groups.items():
            lines.append(
                f"  {kind}: questions={score.questions}  hit_rate={score.hit_rate:.3f}"
                f"  mrr={score.mrr:.3f}"
            )
    return "\n".join(lines)


def _make_search(store: Any, embedder: Any, settings: Any, hybrid: bool) -> KnowledgeSearch:
    # Cosine thresholds mean nothing for the bag-of-words hash embedder.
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


def _build_search(settings: Any, hybrid: bool) -> KnowledgeSearch:
    from gaia.rag import build_embedder
    from gaia.rag.store import ChromaStore

    return _make_search(
        ChromaStore(settings.chroma_dir), build_embedder(settings), settings, hybrid
    )


def _read_gold(args: argparse.Namespace, settings: Any) -> tuple[Path, list[GoldItem]] | int:
    """The goldfile named by ``--gold`` (or the default), or an exit code."""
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
    return gold_path, gold


async def _run(args: argparse.Namespace, settings: Any) -> int:
    loaded = _read_gold(args, settings)
    if isinstance(loaded, int):
        return loaded
    _, gold = loaded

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


# --------------------------------------------------------------------- sweep


class Variant(BaseModel):
    """One chunking/embedding variant measured by :func:`sweep`."""

    max_words: int
    overlap_words: int
    max_seq_length: int = 0

    @property
    def label(self) -> str:
        """``WORDS:OVERLAP:SEQ`` as given on the command line."""
        return f"{self.max_words}:{self.overlap_words}:{self.max_seq_length}"


class SweepRow(BaseModel):
    """Score of one question group under one variant and search mode."""

    variant: str
    max_words: int
    overlap_words: int
    max_seq_length: int
    chunks: int
    group: str
    mode: str
    questions: int
    hit_rate: float
    mrr: float


GROUP_ALL = "all"


def parse_variant(text: str) -> Variant:
    """Parse ``WORDS:OVERLAP:SEQ``; raises ``ValueError`` for anything else."""
    parts = text.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"{text!r}: expected WORDS:OVERLAP:SEQ, e.g. 250:40:256")
    try:
        words, overlap, seq = (int(part) for part in parts)
    except ValueError:
        raise ValueError(f"{text!r}: WORDS, OVERLAP and SEQ must be whole numbers") from None
    if words < 1 or not 0 <= overlap < words or seq < 0:
        raise ValueError(f"{text!r}: need WORDS >= 1, 0 <= OVERLAP < WORDS and SEQ >= 0")
    return Variant(max_words=words, overlap_words=overlap, max_seq_length=seq)


def _variant_arg(text: str) -> Variant:
    try:
        return parse_variant(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _group_scores(report: EvalReport) -> dict[str, GroupScore]:
    """``all`` plus one entry per kind when the goldfile mixes kinds."""
    groups = {
        GROUP_ALL: GroupScore(questions=len(report.rows), hit_rate=report.hit_rate, mrr=report.mrr)
    }
    if len(report.groups) > 1:
        groups.update(report.groups)
    return groups


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


async def sweep(
    settings: Any,
    gold: list[GoldItem],
    variants: list[Variant],
    *,
    k: int = DEFAULT_K,
    include_distilled: bool = False,
    progress: Callable[[str], None] | None = _say,
) -> list[SweepRow]:
    """Index ``settings.knowledge_dir`` once per variant and score hybrid and vector.

    Each variant gets its own temporary directory (store, conversation
    collection, manifest), removed afterwards; ``settings.chroma_dir`` and
    ``settings.data_dir`` are never touched. One embedder is built per
    ``max_seq_length`` and shared by the variants that use it.
    """
    from gaia.rag import build_embedder
    from gaia.rag.ingest import Ingestor
    from gaia.rag.store import CONVERSATIONS_COLLECTION, ChromaStore

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    embedders: dict[int, Any] = {}
    rows: list[SweepRow] = []
    for number, variant in enumerate(variants, start=1):
        seq = variant.max_seq_length
        if seq not in embedders:
            embedders[seq] = build_embedder(
                settings.model_copy(update={"local_max_seq_length": seq})
            )
        embedder = embedders[seq]
        say(f"[{number}/{len(variants)}] variant {variant.label}: indexing …")

        def on_file(position: int, total: int, source: str, chunks: int) -> None:
            if position == total or position % 25 == 0:
                say(f"  {position}/{total} files")

        with tempfile.TemporaryDirectory(prefix="gaia-sweep-", ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            store = ChromaStore(root / "chroma")
            ingestor = Ingestor(
                store,
                embedder,
                settings.knowledge_dir,
                root / "manifest.json",
                conversation_store=store.sibling(CONVERSATIONS_COLLECTION),
                max_words=variant.max_words,
                overlap_words=variant.overlap_words,
                batch_size=settings.embed_batch_size,
                progress=on_file,
            )
            await ingestor.ingest()
            chunks = store.count()
            say(f"[{number}/{len(variants)}] variant {variant.label}: {chunks} chunks, scoring …")
            for mode in ("hybrid", "vector"):
                search = _make_search(store, embedder, settings, hybrid=mode == "hybrid")
                await search.warm()
                report = await evaluate(search, gold, k=k, include_distilled=include_distilled)
                for group, score in _group_scores(report).items():
                    rows.append(
                        SweepRow(
                            variant=variant.label,
                            max_words=variant.max_words,
                            overlap_words=variant.overlap_words,
                            max_seq_length=variant.max_seq_length,
                            chunks=chunks,
                            group=group,
                            mode=mode,
                            questions=score.questions,
                            hit_rate=score.hit_rate,
                            mrr=score.mrr,
                        )
                    )
    return rows


def format_sweep(rows: list[SweepRow], *, k: int, include_distilled: bool, gold: Path | str) -> str:
    """One line per (group, variant): chunks plus hit rate and MRR of both modes."""
    state = "included" if include_distilled else "excluded"
    header = ("group", "variant", "chunks", "hybrid_hit", "hybrid_mrr", "vector_hit", "vector_mrr")
    table: dict[tuple[str, str], dict[str, SweepRow]] = {}
    for row in rows:
        table.setdefault((row.group, row.variant), {})[row.mode] = row
    groups = list(dict.fromkeys(row.group for row in rows))
    variants = list(dict.fromkeys(row.variant for row in rows))
    body: list[tuple[str, ...]] = []
    for group in groups:
        for variant in variants:
            modes = table.get((group, variant))
            if not modes:
                continue
            first = next(iter(modes.values()))
            cells = [group, variant, str(first.chunks)]
            for mode in ("hybrid", "vector"):
                found = modes.get(mode)
                cells += [f"{found.hit_rate:.3f}", f"{found.mrr:.3f}"] if found else ["-", "-"]
            body.append(tuple(cells))
    widths = [max(len(line[i]) for line in [header, *body]) for i in range(len(header))]

    def render(cells: tuple[str, ...]) -> str:
        left = [f"{cells[0]:<{widths[0]}}", f"{cells[1]:<{widths[1]}}"]
        right = [f"{cell:>{widths[i]}}" for i, cell in enumerate(cells) if i >= 2]
        return "  ".join(left + right).rstrip()

    lines = [f"== sweep: k={k} distilled={state} gold={gold} ==", render(header)]
    lines += [render(cells) for cells in body]
    return "\n".join(lines)


async def _sweep(args: argparse.Namespace, settings: Any) -> int:
    loaded = _read_gold(args, settings)
    if isinstance(loaded, int):
        return loaded
    gold_path, gold = loaded
    variants = args.variant or [parse_variant(text) for text in DEFAULT_VARIANTS]
    rows = await sweep(settings, gold, variants, k=args.k, include_distilled=args.include_distilled)
    if args.json:
        print(json.dumps([row.model_dump() for row in rows], indent=2))
    else:
        print(
            format_sweep(rows, k=args.k, include_distilled=args.include_distilled, gold=gold_path)
        )
    return 0


# ---------------------------------------------------------------- paraphrase


def _clean_question(answer: str | None) -> str | None:
    """The first non-empty line of ``answer`` without surrounding quotes."""
    if not answer:
        return None
    for line in answer.splitlines():
        question = line.strip().strip("\"'“”„‘’«»").strip()
        if question:
            return question
    return None


def _llm_paraphraser(settings: Any, client: Any) -> Paraphraser:
    """A paraphraser asking ``distill_model or llm_model`` via OpenRouter."""
    from gaia.rag.llm import chat

    model = settings.distill_model or settings.llm_model

    def paraphrase(quote: str, title: str) -> str | None:
        answer = chat(
            client,
            settings.openrouter_api_key,
            model,
            PARAPHRASE_PROMPT.format(quote=quote, title=title),
            max_tokens=PARAPHRASE_MAX_TOKENS,
        )
        return _clean_question(answer)

    return paraphrase


def _init(args: argparse.Namespace, settings: Any) -> int:
    out = Path(args.out) if args.out else Path(settings.knowledge_dir) / DEFAULT_GOLD
    if not args.paraphrase:
        try:
            count = init_gold(settings.knowledge_dir, out, args.per_session, force=args.force)
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"wrote {count} questions to {out}")
        return 0

    if not settings.openrouter_api_key:
        print(
            "--paraphrase needs GAIA_OPENROUTER_API_KEY (an LLM writes the questions)"
            " — nothing written.",
            file=sys.stderr,
        )
        return 1
    import httpx

    asked = 0
    failed = 0
    with httpx.Client() as client:
        llm = _llm_paraphraser(settings, client)

        def counted(quote: str, title: str) -> str | None:
            nonlocal asked, failed
            asked += 1
            question = llm(quote, title)
            if not question:
                failed += 1
            _say(f"[{asked}] {title}: {question or '(no paraphrase)'}")
            return question

        try:
            count = init_gold(
                settings.knowledge_dir, out, args.per_session, force=args.force, paraphraser=counted
            )
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    print(f"wrote {count} questions to {out} ({asked - failed} paraphrased, {failed} failed)")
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
    init_p.add_argument(
        "--paraphrase",
        action="store_true",
        help="add a visitor question in the LLM's own words per statement "
        "(kind: paraphrase, needs GAIA_OPENROUTER_API_KEY)",
    )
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
    sweep_p = sub.add_parser(
        "sweep",
        help="score chunking/max_seq_length variants, each in a temporary index",
        description="Index the knowledge once per variant in a temporary directory "
        "(data/ stays untouched) and score hybrid and vector search.",
    )
    sweep_p.add_argument("--gold", help=f"goldfile (default: knowledge/{DEFAULT_GOLD})")
    sweep_p.add_argument("--k", type=int, default=DEFAULT_K, help="hits per question (default 5)")
    sweep_p.add_argument(
        "--variant",
        action="append",
        type=_variant_arg,
        metavar="WORDS:OVERLAP:SEQ",
        help="chunk words, overlap words and max_seq_length (0 = model default); "
        f"repeatable (default: {' '.join(DEFAULT_VARIANTS)})",
    )
    sweep_p.add_argument(
        "--include-distilled",
        action="store_true",
        help="also count summary/key-statement chunks (default: transcript only)",
    )
    sweep_p.add_argument("--json", action="store_true", help="print the rows as JSON")
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )

    if args.command == "init":
        return _init(args, settings)
    if args.command == "sweep":
        return asyncio.run(_sweep(args, settings))
    return asyncio.run(_run(args, settings))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
