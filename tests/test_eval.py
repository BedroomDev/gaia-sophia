"""gaia-eval: goldfile, scoring, init and CLI table. Hash embedder, tmp Chroma, no network."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import pytest
import yaml

from gaia.config import Settings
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


# ------------------------------------------------------------ kinds (B2)


def test_old_goldfile_without_kind_loads_as_quotes(tmp_path: Path) -> None:
    path = tmp_path / "gold.yaml"
    path.write_text(
        "- q: ember quartz stone warm\n  k: 5\n  expect:\n    source_contains: [fire.md]\n",
        encoding="utf-8",
    )
    gold = load_gold(path)
    assert gold[0].kind == "quote"

    report = asyncio.run(evaluate(_search(tmp_path), gold))
    assert list(report.groups) == ["quote"]
    assert report.groups["quote"].questions == 1
    table = format_table("vector", report)
    assert "  quote:" not in table  # one group: the summary line says it all


def test_groups_are_scored_separately(tmp_path: Path) -> None:
    path = tmp_path / "gold.yaml"
    path.write_text(
        "- q: ember quartz stone warm\n  kind: quote\n  expect: {source_contains: [fire.md]}\n"
        "- q: ocean keeps no score\n  kind: quote\n  expect: {source_contains: [ocean.md]}\n"
        "- q: what about fire?\n  kind: paraphrase\n  quote: ember quartz stone warm\n"
        "  expect: {source_contains: [nothing-like-this]}\n",
        encoding="utf-8",
    )
    gold = load_gold(path)
    assert [g.kind for g in gold] == ["quote", "quote", "paraphrase"]

    report = asyncio.run(evaluate(_search(tmp_path), gold, k=3))
    assert [row.kind for row in report.rows] == ["quote", "quote", "paraphrase"]
    assert report.groups["quote"].questions == 2
    assert report.groups["quote"].hit_rate == pytest.approx(1.0)
    assert report.groups["paraphrase"].hit_rate == 0.0
    assert report.hit_rate == pytest.approx(2 / 3)
    table = format_table("vector", report)
    assert "questions=3  hit_rate=0.667" in table
    assert "  quote: questions=2  hit_rate=1.000  mrr=1.000" in table
    assert "  paraphrase: questions=1  hit_rate=0.000  mrr=0.000" in table


def test_init_gold_with_paraphraser_writes_both_kinds(tmp_path: Path) -> None:
    kd = tmp_path / "knowledge"
    _session(kd, "sessions/ev/one.md", ["alpha one", "beta two"])
    _session(kd, "conversations/visitor.md", ["private words"])
    out = kd / "eval" / "gold.yaml"
    asked: list[tuple[str, str]] = []

    def paraphraser(quote: str, title: str) -> str | None:
        asked.append((quote, title))
        return None if quote == "beta two" else f"What was said first in {title}?"

    assert init_gold(kd, out, paraphraser=paraphraser) == 3
    assert asked == [("alpha one", "one"), ("beta two", "one")]
    raw = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert [(e["kind"], e["q"]) for e in raw] == [
        ("quote", "alpha one"),
        ("paraphrase", "What was said first in one?"),
        ("quote", "beta two"),
    ]
    assert raw[1]["quote"] == "alpha one"
    assert raw[1]["expect"] == raw[0]["expect"] == {"source_contains": ["one.md"]}
    assert [g.kind for g in load_gold(out)] == ["quote", "paraphrase", "quote"]


def _cli_settings(tmp_path: Path, **extra: object) -> Settings:
    return Settings(
        _env_file=None,
        knowledge_dir=tmp_path / "knowledge",
        chroma_dir=tmp_path / "data" / "chroma",
        data_dir=tmp_path / "data",
        embedder="hash",
        openrouter_api_key="",
        **extra,
    )


def test_cli_paraphrase_without_key_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gaia import config
    from gaia.rag import eval as gaia_eval

    settings = _cli_settings(tmp_path)
    _session(settings.knowledge_dir, "sessions/ev/one.md", ["alpha one"])
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    out = tmp_path / "gold.yaml"

    assert gaia_eval.main(["init", "--paraphrase", "--out", str(out)]) == 1
    assert "OPENROUTER" in capsys.readouterr().err
    assert not out.exists()


def test_cli_paraphrase_counts_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gaia import config
    from gaia.rag import eval as gaia_eval

    settings = _cli_settings(tmp_path).model_copy(update={"openrouter_api_key": "test-key"})
    _session(settings.knowledge_dir, "sessions/ev/one.md", ["alpha one", "beta two"])
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    answers = iter(['"Where did it start?"\n', None])

    def fake_llm(s: object, client: object):  # noqa: ANN202
        return lambda quote, title: gaia_eval._clean_question(next(answers))

    monkeypatch.setattr(gaia_eval, "_llm_paraphraser", fake_llm)
    out = tmp_path / "gold.yaml"
    assert gaia_eval.main(["init", "--paraphrase", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "wrote 3 questions" in printed and "(1 paraphrased, 1 failed)" in printed
    gold = load_gold(out)
    assert [(g.kind, g.q) for g in gold] == [
        ("quote", "alpha one"),
        ("paraphrase", "Where did it start?"),
        ("quote", "beta two"),
    ]


# ------------------------------------------------------------- sweep (B1)

TRANSCRIPT = (
    "Mira spoke first. We sat with the ember until the quartz stone was warm, "
    "and nobody wanted to leave the circle. "
    + "The night went on with songs and small talk about the weather. " * 30
    + "Later Jonas said the ocean keeps no score and gives itself back as rain."
)


def _sweep_knowledge(root: Path) -> None:
    path = root / "sessions" / "summer" / "fire.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\ntitle: Fire circle\n---\n# Fire circle\n\n## Summary\nA night at the fire.\n\n"
        '## Key statements\n- "the ember until the quartz stone was warm"\n\n'
        f"## Transcript\n\n{TRANSCRIPT}\n",
        encoding="utf-8",
    )
    other = root / "sessions" / "winter" / "seeds.md"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text(
        "# Seeds\n\n## Transcript\n\nSeeds wait in the dark soil for the first light.\n",
        encoding="utf-8",
    )


def _sweep_gold(path: Path) -> None:
    path.write_text(
        "- q: ember quartz stone warm\n  kind: quote\n  expect: {source_contains: [fire.md]}\n"
        "- q: ocean score rain\n  kind: quote\n  expect: {source_contains: [fire.md]}\n"
        "- q: what grows in darkness\n  kind: paraphrase\n"
        "  expect: {source_contains: [seeds.md]}\n",
        encoding="utf-8",
    )


def test_cli_sweep_measures_variants_without_touching_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gaia import config
    from gaia.rag import eval as gaia_eval

    settings = _cli_settings(tmp_path)
    _sweep_knowledge(settings.knowledge_dir)
    gold = tmp_path / "gold.yaml"
    _sweep_gold(gold)
    own_tmp = tmp_path / "tmp"
    own_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(own_tmp))
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    before = sorted(p.relative_to(tmp_path) for p in settings.knowledge_dir.rglob("*"))

    argv = ["sweep", "--gold", str(gold), "--variant", "400:60:0", "--variant", "20:5:256"]
    assert gaia_eval.main(argv) == 0
    captured = capsys.readouterr()
    lines = captured.out.strip().splitlines()
    assert lines[0] == f"== sweep: k=5 distilled=excluded gold={gold} =="
    assert lines[1].split() == [
        "group", "variant", "chunks",
        "hybrid_hit", "hybrid_mrr", "vector_hit", "vector_mrr",
    ]  # fmt: skip
    rows = [line.split() for line in lines[2:]]
    assert [(r[0], r[1]) for r in rows] == [
        ("all", "400:60:0"),
        ("all", "20:5:256"),
        ("quote", "400:60:0"),
        ("quote", "20:5:256"),
        ("paraphrase", "400:60:0"),
        ("paraphrase", "20:5:256"),
    ]
    big, small = int(rows[0][2]), int(rows[1][2])
    assert small > big >= 2  # smaller chunks, more of them
    assert rows[2][3] == "1.000"  # both quotes found by hybrid search
    assert "variant 20:5:256" in captured.err  # progress goes to stderr

    assert not (tmp_path / "data").exists()  # chroma_dir/data_dir never written
    assert not settings.chroma_dir.exists()
    assert sorted(p.relative_to(tmp_path) for p in settings.knowledge_dir.rglob("*")) == before
    assert not list(own_tmp.iterdir())  # temporary indexes are gone

    assert gaia_eval.main([*argv, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 2 * 3 * 2  # variants x groups x modes
    first = data[0]
    assert set(first) == {
        "variant", "max_words", "overlap_words", "max_seq_length",
        "chunks", "group", "mode", "questions", "hit_rate", "mrr",
    }  # fmt: skip
    assert {(d["variant"], d["max_seq_length"]) for d in data} == {
        ("400:60:0", 0),
        ("20:5:256", 256),
    }
    assert {d["mode"] for d in data} == {"hybrid", "vector"}
    assert not (tmp_path / "data").exists()


def test_sweep_builds_one_embedder_per_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gaia import rag
    from gaia.rag import eval as gaia_eval

    settings = _cli_settings(tmp_path)
    _sweep_knowledge(settings.knowledge_dir)
    gold = tmp_path / "gold.yaml"
    _sweep_gold(gold)
    windows: list[int] = []

    def fake_build(s: Settings) -> HashEmbedder:
        windows.append(s.local_max_seq_length)
        return HashEmbedder()

    monkeypatch.setattr(rag, "build_embedder", fake_build)
    variants = [gaia_eval.parse_variant(v) for v in ("400:60:0", "200:30:0", "200:30:384")]
    rows = asyncio.run(gaia_eval.sweep(settings, load_gold(gold), variants, progress=None))
    assert windows == [0, 384]
    assert settings.local_max_seq_length == 0  # the caller's settings stay as they were
    assert {r.variant for r in rows} == {"400:60:0", "200:30:0", "200:30:384"}


@pytest.mark.parametrize("text", ["400:60", "a:b:c", "40:40:0", "0:0:0", "100:10:-1"])
def test_bad_variants_are_rejected(text: str) -> None:
    from gaia.rag.eval import main, parse_variant

    with pytest.raises(ValueError):
        parse_variant(text)
    with pytest.raises(SystemExit):
        main(["sweep", "--variant", text])


def test_default_variants_parse() -> None:
    from gaia.rag.eval import DEFAULT_VARIANTS, parse_variant

    labels = [parse_variant(text).label for text in DEFAULT_VARIANTS]
    assert labels == list(DEFAULT_VARIANTS)
