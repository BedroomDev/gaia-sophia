"""gaia-eval: goldfile, scoring, init and CLI table. Hash embedder, tmp Chroma, no network."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from gaia.rag.chunker import Chunk
from gaia.rag.embedder import HashEmbedder
from gaia.rag.eval import (
    EvalReport,
    Expect,
    GoldItem,
    evaluate,
    format_table,
    init_gold,
    load_gold,
)
from gaia.rag.search import KnowledgeSearch
from gaia.rag.store import ChromaStore, Hit

DOCS = {
    "sessions/summer/fire.md": "We sat with the ember until the quartz stone was warm.",
    "sessions/summer/ocean.md": "The ocean keeps no score and gives itself back as rain.",
    "sessions/winter/seeds.md": "Seeds wait in the dark soil for the first light.",
}


def _search(tmp_path: Path, hybrid: bool = False) -> KnowledgeSearch:
    store = ChromaStore(tmp_path / "chroma")
    embedder = HashEmbedder()
    chunks = [
        Chunk(text=text, index=0, source=source, title=Path(source).stem)
        for source, text in DOCS.items()
    ]
    vectors = asyncio.run(embedder.embed([c.text for c in chunks]))
    store.upsert(chunks, vectors)
    return KnowledgeSearch(store, embedder, hybrid=hybrid)


def test_expect_requires_every_list_and_any_entry() -> None:
    hit = Hit(text="An Ember glows", source="sessions/a/fire.md", title="Fire")
    assert Expect(source_contains=["fire.md", "x"], text_contains=["ember"]).matches(hit)
    assert not Expect(source_contains=["fire.md"], text_contains=["ocean"]).matches(hit)
    assert not Expect().matches(hit)


def test_load_gold(tmp_path: Path) -> None:
    path = tmp_path / "gold.yaml"
    path.write_text(
        "- q: ember?\n  k: 3\n  expect:\n    source_contains: [fire]\n- q: rain\n  expect: {}\n",
        encoding="utf-8",
    )
    gold = load_gold(path)
    assert [g.q for g in gold] == ["ember?", "rain"]
    assert gold[0].k == 3 and gold[1].k == 5
    assert gold[0].expect.source_contains == ["fire"]
    path.write_text("- notq: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_gold(path)


@pytest.mark.parametrize("hybrid", [False, True])
def test_evaluate_scores_hits_and_misses(tmp_path: Path, hybrid: bool) -> None:
    search = _search(tmp_path, hybrid)
    gold = [
        GoldItem(q="ember quartz stone warm", expect=Expect(source_contains=["fire.md"])),
        GoldItem(q="ocean keeps no score rain", expect=Expect(source_contains=["ocean.md"])),
        GoldItem(q="seeds dark soil", expect=Expect(source_contains=["nothing-like-this"])),
    ]

    async def run() -> EvalReport:
        await search.warm()
        return await evaluate(search, gold, k=3)

    report = asyncio.run(run())
    assert report.rows[0].rank == 1 and report.rows[0].top_source.endswith("fire.md")
    assert report.rows[1].rank == 1
    assert report.rows[2].rank is None
    assert report.hit_rate == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx(2 / 3)
    table = format_table("vector", report)
    print(table)
    assert "hit_rate=0.667" in table and "sessions/summer/fire.md" in table


def _session(root: Path, rel: str, quotes: list[str], front: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "## Summary\nS.\n\n## Key statements\n" + "\n".join(f'- "{q}"' for q in quotes)
    path.write_text(f"{front}{body}\n\n## People and places\nX\n", encoding="utf-8")


def test_init_gold_uses_sessions_only_and_never_overwrites(tmp_path: Path) -> None:
    kd = tmp_path / "knowledge"
    _session(kd, "sessions/ev/one.md", ["alpha one", "beta two", "gamma three"])
    _session(kd, "conversations/visitor.md", ["private words"])
    _session(kd, "inbox/new.md", ["inbox words"])
    _session(kd, "sessions/ev/chat.md", ["chat words"], front="---\nkind: conversation\n---\n")
    out = kd / "eval" / "gold.yaml"

    assert init_gold(kd, out, per_session=2) == 2
    gold = load_gold(out)
    assert [g.q for g in gold] == ["alpha one", "beta two"]
    assert gold[0].expect.source_contains == ["one.md"]
    assert "private" not in out.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        init_gold(kd, out)
    assert init_gold(kd, out, per_session=1, force=True) == 1


def test_cli_run_prints_table_and_min_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gaia import config
    from gaia.rag import eval as gaia_eval

    search = _search(tmp_path)
    gold = tmp_path / "gold.yaml"
    gold.write_text(
        "- q: ember quartz stone warm\n  expect: {source_contains: [fire.md]}\n"
        "- q: seeds dark soil\n  expect: {source_contains: [missing]}\n",
        encoding="utf-8",
    )
    settings = config.Settings(
        _env_file=None, chroma_dir=tmp_path / "chroma", knowledge_dir=tmp_path, embedder="hash"
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(gaia_eval, "_build_search", lambda s, hybrid: search)

    assert gaia_eval.main(["run", "--gold", str(gold), "--mode", "both"]) == 0
    out = capsys.readouterr().out
    assert "== hybrid ==" in out and "== vector ==" in out and "hit_rate=0.500" in out
    assert gaia_eval.main(["run", "--gold", str(gold), "--min-hit", "0.9"]) == 1


def test_distilled_chunks_are_excluded_by_default(tmp_path: Path) -> None:
    quote = "the lantern remembers every hand that carried it"
    store = ChromaStore(tmp_path / "chroma")
    embedder = HashEmbedder()
    chunks = [
        Chunk(
            text=quote,
            index=0,
            source="sessions/x/lantern.md",
            title="Lantern",
            meta={"distilled": True},
        ),
        Chunk(
            text=f"Long talk before. {quote}. And long talk after.",
            index=1,
            source="sessions/x/lantern.md",
            title="Lantern",
            meta={"distilled": False},
        ),
        Chunk(
            text="only the summary mentions the paper boats",
            index=2,
            source="sessions/x/boats.md",
            title="Boats",
            meta={"distilled": "true"},
        ),
    ]
    store.upsert(chunks, asyncio.run(embedder.embed([c.text for c in chunks])))
    search = KnowledgeSearch(store, embedder)
    gold = [
        GoldItem(q=quote, expect=Expect(source_contains=["lantern.md"])),
        GoldItem(q="paper boats summary", expect=Expect(source_contains=["boats.md"])),
    ]

    default = asyncio.run(evaluate(search, gold))
    assert default.rows[0].rank == 1  # the transcript chunk, distilled one dropped
    assert default.rows[1].rank is None
    assert "distilled=excluded" in format_table("vector", default)

    both = asyncio.run(evaluate(search, gold, include_distilled=True))
    assert both.rows[1].rank == 1
    assert "distilled=included" in format_table("vector", both, include_distilled=True)
