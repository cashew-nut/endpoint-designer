"""The `designer` command line."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import re
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import query
from .cache import Cache
from .scope import ALL, SCOPES, get_scope, get_scopes

app = typer.Typer(help="Regulatory precedent for clinical endpoints, as a local knowledge graph.",
                  no_args_is_help=True, add_completion=False)
console = Console()

DEFAULT_CACHE = Path(os.environ.get("DESIGNER_CACHE", "cache"))
DEFAULT_DB = Path(os.environ.get("DESIGNER_DB", "precedent.duckdb"))

ScopeOpt = typer.Option("atopic_dermatitis", "--scope", help=f"one of: {', '.join(SCOPES)}")
ScopesOpt = typer.Option("all", "--scope", help=f"'all' ({', '.join(ALL)}), or one or more of "
                                                 f"{', '.join(SCOPES)}, comma-separated")
CacheOpt = typer.Option(DEFAULT_CACHE, "--cache", help="download cache directory")
DbOpt = typer.Option(DEFAULT_DB, "--db", help="graph database file")


@app.command()
def fetch(scope: str = ScopesOpt, cache: Path = CacheOpt,
          refresh: bool = typer.Option(False, help="re-download what is already cached")):
    """Download a scope's public sources into the cache: ClinicalTrials.gov, openFDA labels and approvals, the EMA
    medicines report, PubMed, FDA and EMA guidance. Not the FDA review PDFs: FDA blocks scripted downloads from servers, so those come from
    `uv run scripts/fetch_fda_reviews.py`, run once on a laptop."""
    from .sources.fetch import fetch_scope

    report = fetch_scope(get_scopes(scope), Cache(cache), refresh=refresh, log=lambda m: console.print(f"  {m}"))
    console.print(f"fetched {len(report.fetched)}, already cached {len(report.cached)} -> {cache}")


@app.command()
def build(scope: str = ScopesOpt, cache: Path = CacheOpt, db: Path = DbOpt,
          offline: bool = typer.Option(False, help="build from the cache only, with no model calls; fail if a "
                                                   "source is missing"),
          model: str = typer.Option(None, "--model", help="model that reads regulator prose for comments; "
                                                          "default DESIGNER_LLM_* settings, else 'rules'"),
          budget: float = typer.Option(None, "--budget", help="most to spend on model calls in this run, in USD "
                                       "(default DESIGNER_LLM_BUDGET_USD): past it the run makes no more calls "
                                       "and finishes from the answers it has; a rerun reuses them"),
          estimate: bool = typer.Option(False, "--estimate", help="count the model calls the build would make and "
                                        "what they would cost, without making any or changing the database"),
          quiet_calls: bool = typer.Option(False, "--quiet-calls", help="no line per model call, only the totals"),
          count: bool = typer.Option(True, "--count/--no-count", help="with a model, first count the calls to "
                                     "make (about half a minute), for the progress bar and a cost estimate"),
          graph: bool = typer.Option(True, "--graph/--no-graph", help="afterwards, draw again every graph-*.html "
                                     "atlas here that was drawn from this database (graph-all.html if none)")):
    """Fetch what is missing (unless --offline), then build the graph database from the cache, and redraw its atlases."""
    from datetime import datetime

    from . import builddiff
    from . import comments as comments_mod
    from . import llm, spend
    from .build import build as do_build
    from .graph import refresh_atlases
    from .serve import serving

    sc = get_scopes(scope)
    if budget is None and llm.settings_env().get("DESIGNER_LLM_BUDGET_USD"):
        budget = float(llm.settings_env()["DESIGNER_LLM_BUDGET_USD"])
    if not offline:
        fetch(scope=scope, cache=cache, refresh=False)
    log = lambda m: console.print(f"  {m}", style="dim", markup=False, highlight=False)  # noqa: E731
    if estimate:
        est = _count_calls(sc, cache, db, model, offline)
        lines, fits = est.report(budget, spend.history(cache))
        console.print("\n[bold]model calls this build would make[/bold] (none made)")
        for line in lines:
            console.print(f"  {escape(line)}")
        raise typer.Exit(0 if fits else 3)

    # With a model, count the calls still to make: the progress bar's total, and the cost up front.
    reader = comments_mod.CommentReader(Cache(cache), model=model)
    to_make = None
    if count and not offline and not (reader.extract.is_rules and reader.triage is None):
        est = _count_calls(sc, cache, db, model, offline)
        to_make = sum(p.calls for p in est.roles.values())
        lines, _ = est.report(budget, spend.history(cache))
        console.print(f"model calls to make: {to_make:,}" + (f" ({escape(lines[-1])})" if to_make else ""))

    previous = builddiff.read(db)  # what the build before left, to say what this one changed
    ledger = cache / "usage" / f"{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    meter = spend.Meter(budget=budget, log=log, ledger=ledger, every_call=not quiet_calls)
    try:
        with _bar() as bar, serving(log=log), spend.metering(meter):  # a local server starts at the first call
            steps = bar.add_task("build", total=None)
            calls = bar.add_task("model calls", total=to_make, visible=bool(to_make))
            cap = f" of {spend.money(budget)}" if budget is not None else ""

            def on_call():
                bar.update(calls, advance=1, description=f"model calls · {spend.money(meter.spent)}{cap}")

            def step(what: str, total: int):
                started = bar.tasks[steps].total is not None
                bar.update(steps, total=total, advance=1 if started else 0, description=f"build · {what}")

            meter.on_call = on_call
            counts = do_build(sc, Cache(cache), db, log=log, offline=offline, model=model, step=step)
            bar.update(steps, completed=bar.tasks[steps].total or 0)
    except llm.LLMError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(2)
    for line in meter.summary():
        console.print(f"  {escape(line)}")
    if meter.roles:
        console.print(f"  [dim]each call: {ledger}[/dim]")
    console.print(f"built {db}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    diff = builddiff.record(db, previous)
    for line in diff.summary():
        console.print(f"  {escape(line)}")
    console.print(f"  [dim]what changed: {builddiff.report_path(db)}[/dim]")
    if graph:
        for page in refresh_atlases(db, Path("."), log=log):
            console.print(f"redrew {page} from {db}")
    stop = meter.stopped or "; ".join(meter.halted.values())
    if stop:
        console.print(f"[yellow]stopped calling the model: {escape(stop)}[/yellow]\n"
                      "[dim]The database holds what was read until then. Answers are cached, so a rerun pays "
                      "only for the rest.[/dim]")
        raise typer.Exit(3)


def _count_calls(sc, cache: Path, db: Path, model, offline: bool):
    """The model calls a build would make (spend.Estimate), counted by going
    through the build without calling the model or writing the database."""
    from . import spend
    from .build import build as do_build

    est = spend.Estimate()
    with _bar() as bar:
        task = bar.add_task("counting model calls", total=None)

        def step(what: str, total: int):
            started = bar.tasks[task].total is not None
            bar.update(task, total=total, advance=1 if started else 0, description=f"counting model calls · {what}")

        do_build(sc, Cache(cache), db, log=lambda _m: None, offline=offline, model=model, estimate=est, step=step)
    return est


def _bar():
    """Progress bars at the bottom of the terminal, under the log; none when
    the output isn't a terminal."""
    from rich.progress import (BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn,
                               TimeElapsedColumn, TimeRemainingColumn)

    return Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(),
                    TimeElapsedColumn(), TimeRemainingColumn(), console=console, transient=True,
                    disable=not console.is_terminal)


@app.command()
def trace(inn: str = typer.Argument(..., help="INN or brand, e.g. dupilumab"), db: Path = DbOpt,
          secondary: bool = typer.Option(False, "--secondary", help="include secondary endpoints"),
          as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Product -> regulatory decisions -> its trials -> endpoints -> results, with sources."""
    con = query.connect(db)
    with _not_found():
        t = query.trace(con, inn, ("primary", "secondary") if secondary else ("primary",))
    if as_json:
        print(query.as_json(t))
        return
    _print_trace(t)


@app.command()
def precedent(
    measurement: str = typer.Argument(..., help="measurement id, synonym or word: IGA, EASI-75, PP-NRS, easi; "
                                      "oncology also a named endpoint: PFS, OS, DoR"),
    db: Path = DbOpt,
    primary: bool = typer.Option(False, "--primary", help="primary endpoints only"),
    form: str = typer.Option(None, "--form", help="only this form, e.g. responder_proportion"),
    week: str = typer.Option(None, "--week", help="only this timepoint, e.g. 16"),
    exact: bool = typer.Option(False, "--exact", help="only the named measurement, not others of the same concept"),
    indication: str = typer.Option(None, "--indication", help="only trials in this indication: copd, atopic_dermatitis, nsclc "
                                   "or a word of its name"),
    biomarker: str = typer.Option(None, "--biomarker", help="oncology: only trials in this biomarker group, e.g. "
                                  "\"KRAS G12C\", EGFR (every EGFR alteration), \"PD-L1 TPS\""),
    line: str = typer.Option(None, "--line", help="oncology: only trials in this line of therapy: first, second (and "
                             "later), later"),
    setting: str = typer.Option(None, "--setting", help="oncology: only trials in this setting: metastatic, adjuvant, "
                                "neoadjuvant, perioperative, consolidation, stage_iii"),
    drug_class: str = typer.Option(None, "--class", help="only products of this drug class (e.g. \"IL-13 inhibitor\", "
                                   "jak_inhibitor), else its family, else every class; says which"),
    as_json: bool = typer.Option(False, "--json", help="print JSON instead"),
):
    """Every trial endpoint on a measurement (oncology: or a named endpoint such as PFS) across products, with each
    product's FDA and EMA standing."""
    from . import selection

    con = query.connect(db)
    kw = dict(levels=("primary",) if primary else ("primary", "secondary"), form=form, week=week,
              same_concept=not exact, indication=indication, biomarker=biomarker, line=line, setting=setting)
    level = None
    with _not_found():
        if drug_class:
            p, level, cls = selection.precedent_by_class(con, measurement, drug_class, **kw)
        else:
            p = query.precedent(con, measurement, **kw)
    if as_json:
        print(query.as_json(p))
        return
    if level:
        console.print(f"[dim]class {cls['label']}: "
                      + {"same_class": "products of this class",
                         "same_family": "no product of this class has it; products of its family "
                                        f"({', '.join(cls['same_family'])})",
                         "all_classes": "no product of this class or its family has it; every class"}[level]
                      + "[/dim]")
    _print_precedent(p)


@app.command()
def check(db: Path = DbOpt, tolerance: float = typer.Option(0.5, help="allowed difference for a percentage, in points (labels "
                                                              "round to whole percentages); other values must agree "
                                                              "to the label's own rounding"),
          strict: bool = typer.Option(False, "--strict", help="exit 1 when any label or SmPC value differs")):
    """Cross-check every FDA label, EU SmPC and publication number against ClinicalTrials.gov for the same endpoint
    and arm."""
    con = query.connect(db)
    rows = query.crosscheck(con, tolerance)
    effects = query.crosscheck_effects(con)
    reasons = any(r["reason"] for r in rows + effects)
    tbl = Table(box=None, padding=(0, 2), header_style="dim")
    for col in ("source", "trial", "level", "row", "arm", "value", "registry", "", *(("why",) if reasons else ())):
        tbl.add_column(col)
    for r in rows:
        tbl.add_row(_SOURCE_SHORT[r["source"]], r["acronym"] or r["trial_id"], r["level"], _clip(r["row_label"], 40),
                    _clip(r["arm"], 32), r["label_value"], r["registry_value"],
                    "[green]agrees[/green]" if r["agrees"] else "[red]DIFFERS[/red]",
                    *((_clip(r["reason"], 70) if r["reason"] else "",) if reasons else ()))
    console.print(tbl)
    console.print()
    if effects:
        console.print("[bold]Comparisons between arms[/bold] (hazard ratios, differences)")
        et = Table(box=None, padding=(0, 2), header_style="dim")
        for col in ("source", "trial", "level", "row", "comparison", "value", "registry", "", "why"):
            et.add_column(col)
        for r in effects:
            vs = " vs ".join(a for a in (r["experimental"], r["control"]) if a)
            et.add_row(_SOURCE_SHORT[r["source"]], r["acronym"] or r["trial_id"], r["level"],
                       _clip(r["row_label"], 40), _clip(vs, 32), r["label_value"], r["registry_value"],
                       "[green]agrees[/green]" if r["agrees"] else "[red]DIFFERS[/red]",
                       _clip(r["reason"] or "", 70))
        console.print(et)
        bad = sum(1 for r in effects if not r["agrees"])
        console.print(f"Comparisons: {len(effects)} placed beside a registry analysis, {len(effects) - bad} agree, "
                      f"{bad} differ ({sum(1 for r in effects if r['reason'] == 'unexplained')} unexplained).\n")
    for source, name in (("fda_label", "FDA label"), ("ema_smpc", "EU SmPC"), ("publication", "Publication")):
        mine = [r for r in rows if r["source"] == source]
        bad = sum(1 for r in mine if not r["agrees"])
        console.print(f"{name}: {len(mine)} values placed beside a registry value, {len(mine) - bad} agree "
                      f"(to the printed rounding, or within {tolerance} points for a percentage), {bad} differ.")
        unplaced = con.execute(
            "SELECT link_method, count(*) FROM graph.result WHERE source = ? AND trial_endpoint_id IS NULL "
            "GROUP BY 1 ORDER BY 2 DESC", [source]).fetchall()
        for method, n in unplaced:
            console.print(f"[dim]  {n} not placed on a registered endpoint ({method.split(':', 1)[-1]})[/dim]")
    bad = sum(1 for r in rows if not r["agrees"] and r["source"] != "publication")
    raise typer.Exit(1 if bad and strict else 0)


_SOURCE_SHORT = {"fda_label": "FDA", "ema_smpc": "EU", "publication": "Pub"}


@app.command("comments")
def comments_(product: str = typer.Argument(None, help="INN or brand; all products when left out"), db: Path = DbOpt,
              measurement: str = typer.Option(None, "--measurement", help="only comments on this measurement, "
                                                                          "e.g. IGA, EASI"),
              stance: str = typer.Option(None, "--stance", help="accepted, concern, requested_change or neutral"),
              agency: str = typer.Option(None, "--agency", help="EMA or FDA"),
              as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """What the CHMP and FDA said about endpoints, each with its verbatim quote and page."""
    con = query.connect(db)
    with _not_found():
        ids = query.resolve_measurements(con, measurement) if measurement else None
    rows = query.comments(con, product=product, measurement_ids=ids, stance=stance, agency=agency)
    if as_json:
        print(query.as_json([dataclasses.asdict(r) for r in rows]))
        return
    if not rows:
        console.print("no regulator comments match")
        return
    _print_comments(rows, show_product=product is None)
    console.print(f"\n{len(rows)} comment(s)")


@app.command("trial")
def trial_(trial: str = typer.Argument(..., help="NCT id or trial name, e.g. SOLO 1, BOREAS, Trial 5"), db: Path = DbOpt,
           as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """One trial: products, arms, every endpoint with numbers from each source and their passage ids, the label
    sentences that cite it, and regulator comments."""
    con = query.connect(db)
    with _not_found():
        v = query.trial(con, trial)
    if as_json:
        print(query.as_json(v))
        return
    console.print(f"\n[dim]{', '.join(p['name'] for p in v.products)} · {', '.join(v.indications)} · "
                  f"{v.status or ''} · {v.sponsor or ''} · {v.start_date or '?'} to {v.completion_date or '?'}[/dim]")
    _print_trial(v.trial, passages=True)
    if v.arms:
        console.print("  arms: " + "; ".join(f"{escape(a['title'])} ({a['role'] or '?'})" for a in v.arms))
    for c in v.label_citations[1:]:
        console.print(f"  [dim]{c['document']} also cites it:[/dim] “{_clip(c['text'], 160)}”")
    if v.trial.unplaced_label_values:
        console.print(f"  [dim]{len(v.trial.unplaced_label_values)} label, SmPC or publication value(s) not placed "
                      f"on a registered endpoint (see --json)[/dim]")
    if v.comments:
        console.print("\n[bold]Regulator comments[/bold]")
        _print_comments(v.comments, show_product=len(v.products) > 1)
    console.print(f"\n[dim]built {v.built_at} · quote any value with: uv run designer passage <passage>[/dim]")


@app.command()
def compare(trials: list[str] = typer.Argument(..., help="two or more NCT ids or trial names; quote names with "
                                                         "spaces: \"SOLO 1\" \"ECZTRA 1\""),
            db: Path = DbOpt,
            primary: bool = typer.Option(False, "--primary", help="primary endpoints only"),
            as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Trials side by side, lined up on the same measurement, form and timepoint, with each arm's numbers."""
    if len(trials) < 2:
        console.print("[red]compare needs at least two trials[/red]")
        raise typer.Exit(2)
    con = query.connect(db)
    with _not_found():
        c = query.compare(con, trials, ("primary",) if primary else ("primary", "secondary"))
    if as_json:
        print(query.as_json(c))
        return
    tbl = Table(box=None, padding=(0, 2), header_style="bold", show_lines=True)
    tbl.add_column("endpoint")
    for t in c.trials:
        tbl.add_column(f"{t['acronym'] or t['nct_id']}\n[dim]{', '.join(t['products'])}[/dim]")
    for r in c.rows:
        cells = []
        for t in c.trials:
            eps = r["trials"].get(t["nct_id"], [])
            lines = []
            for ep in eps:
                lines.append(f"[cyan]{ep.level}[/cyan]")
                for v in ep.values:
                    if v.role != "difference":
                        lines.append(f"{escape(_clip(v.arm, 22))}: {_shown_value(v)} "
                                     f"[dim]{_SOURCE_SHORT.get(v.source, 'CT.gov')}[/dim]")
            cells.append("\n".join(lines) if lines else "[dim]-[/dim]")
        tbl.add_row(f"{r['measurement_id']}\n[dim]{(r['form_id'] or '').replace('_', ' ')}\n{r['timepoint'] or ''}[/dim]",
                    *cells)
    console.print(tbl)
    console.print(f"\n[dim]built {c.built_at}[/dim]")


@app.command()
def search(text: str = typer.Argument(..., help="a question or words to look for, e.g. \"was the itch scale validated\""),
           db: Path = DbOpt,
           source: str = typer.Option(None, "--source", help=f"only one kind of document: {', '.join(query.SEARCH_GROUPS)}"),
           product: str = typer.Option(None, "--product", help="only documents about this product (INN or brand)"),
           mode: str = typer.Option("auto", "--mode",
                                    help="hybrid (words and meaning, fused), semantic (meaning: embeddings), keyword "
                                         "(BM25 on the words); auto is hybrid when the database has embeddings"),
           limit: int = typer.Option(10, "--limit", help="most passages to show"),
           as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Search every passage, by words and by meaning: label and SmPC text, the regulator reports in full, registry records, abstracts, guidance."""
    if source and source not in query.SEARCH_GROUPS:
        console.print(f"[red]--source must be one of {', '.join(query.SEARCH_GROUPS)}[/red]")
        raise typer.Exit(2)
    if mode not in query.SEARCH_MODES:
        console.print(f"[red]--mode must be one of {', '.join(query.SEARCH_MODES)}[/red]")
        raise typer.Exit(2)
    con = query.connect(db)
    hits = query.search(con, text, limit=limit, group=source, product=product, mode=mode)
    if as_json:
        print(query.as_json({"mode": hits.mode, "note": hits.note, "hits": [dataclasses.asdict(h) for h in hits]}))
        return
    if hits.note:
        console.print(f"[yellow]{hits.note}[/yellow]")
    if not hits:
        console.print("no passage matches")
        return
    console.print(f"[dim]{hits.mode} search[/dim]")
    for h in hits:
        console.print(f"[bold]{h.score:>6.2f}[/bold]  [cyan]{h.group}[/cyan]  {h.document}  [dim]{h.locator} · "
                      f"{', '.join(h.products)} · {h.match} · passage {h.passage_id}[/dim]")
        console.print(f"        [dim]“{_clip(h.text, 300)}”[/dim]")


@app.command()
def guidance(indication: str = typer.Argument(..., help="an indication id or a word of its name: copd, nsclc, atopic"),
             question: str = typer.Argument(None, help="what to look for, e.g. \"SGRQ responder threshold\""),
             db: Path = DbOpt,
             limit: int = typer.Option(8, "--limit", help="most passages to show"),
             as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """The FDA guidances and EMA guidelines for an indication, and the paragraphs that answer a question."""
    con = query.connect(db)
    with _not_found():
        g = query.guidance(con, indication, question, limit=limit)
    if as_json:
        print(query.as_json(g))
        return
    console.print(f"\n[bold]Guidance for {g['indication']}[/bold]")
    if g.get("note"):
        console.print(f"[yellow]{g['note']}[/yellow]")
    for d in g["documents"]:
        status = "[yellow]draft[/yellow]" if d["status"] == "draft" else d["status"]
        console.print(f"  {d['agency']} {status} {d['date']}  {escape(d['title'])}  [dim]{d['reference']}[/dim]")
        console.print(f"      [dim]{escape(d['about'] or '')}[/dim]")
    for p in g.get("passages", []):
        console.print(f"\n  [cyan]{escape(_clip(p['document'], 70))}[/cyan]  [dim]{p['locator']} · passage "
                      f"{p['passage_id']}[/dim]")
        console.print(f"        [dim]“{escape(_clip(p['text'], 400))}”[/dim]")
    console.print(f"\n[dim]built {g['built_at']}[/dim]")


@app.command()
def passage(passage_id: str = typer.Argument(..., help="a passage id from trial, search or --json output"),
            db: Path = DbOpt, as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """One passage verbatim, with its document, locator and URL, and what the graph built from it."""
    con = query.connect(db)
    with _not_found():
        p = query.passage(con, passage_id)
    if as_json:
        print(query.as_json(p))
        return
    console.print(f"\n[bold]{p['document']}[/bold]  [dim]{p['locator']}[/dim]")
    for k in ("url", "version", "effective_date", "fetched_at", "cache_path"):
        if p.get(k):
            console.print(f"  [dim]{k.replace('_', ' ')}:[/dim] {p[k]}")
    console.print(f"\n“{p['text']}”\n")
    for e in p["evidence_for"]:
        console.print(f"  [dim]evidence for[/dim] {e['src_type']} {e['src_id']} {e['rel']} {e['dst_type']} {e['dst_id']}"
                      f"  [dim]({e['method']})[/dim]")
    for r in p["results"]:
        console.print(f"  [dim]result[/dim] {r['trial']} · {r['arm'] or '?'} · {r['value']} {r['unit'] or ''}"
                      f"  [dim]{_clip(r['endpoint'], 80) if r['endpoint'] else 'not placed on a registered endpoint'}[/dim]")
    for c in p["comments"]:
        console.print(f"  [dim]comment[/dim] {c['product']} {c['agency']} {c['stance']}")


@app.command()
def graph(focus: str = typer.Argument(None, help="a product, trial, measurement or indication to centre on, e.g. "
                                                  "dupilumab, \"SOLO 1\", IGA, copd; the whole database when left out"),
          db: Path = DbOpt,
          indication: str = typer.Option(None, "--indication", help="only this indication: copd, atopic_dermatitis, nsclc "
                                                                    "or a word of its name"),
          secondary: bool = typer.Option(False, "--secondary", help="draw secondary endpoints when the page opens "
                                                                    "(they are always in the file, behind a switch)"),
          out: Path = typer.Option(None, "--out", help="HTML file to write; default graph-<focus>.html")):
    """Write the precedent atlas: the graph (or the part around a product, trial, measurement or indication) as one HTML file that opens offline."""
    from . import graph as graph_view

    con = query.connect(db)
    with _not_found():
        out, g = graph_view.write_atlas(con, db, out, focus, indication, secondary)
    kinds = {}
    for n in g.nodes.values():
        kinds[n["type"]] = kinds.get(n["type"], 0) + 1
    console.print(f"wrote {out} ({', '.join(f'{v} {k}' for k, v in kinds.items())}); open it in a browser")


@app.command()
def mcp(db: Path = DbOpt,
        config: bool = typer.Option(False, "--config", help="print the Claude Desktop / Claude Code settings for "
                                                            "this server instead of running it")):
    """Run the read-only MCP server over stdio, for Claude Desktop or Claude Code (see --config)."""
    if config:
        print(mcp_config(db))
        return
    from .mcp_server import run

    run(db)  # stdout is the protocol from here on: nothing else may print


def mcp_config(db: Path) -> str:
    """The `mcpServers` entry that starts this server from this checkout, with
    absolute paths (Claude Desktop does not start in the project folder, and
    may not have uv on its PATH)."""
    import json
    import shutil

    root = Path(__file__).resolve().parents[2]
    uv = shutil.which("uv") or "uv"
    entry = {"command": uv, "args": ["run", "--directory", str(root), "designer", "mcp", "--db",
                                     str(db.expanduser().resolve())]}
    return json.dumps({"mcpServers": {"endpoint-designer": entry}}, indent=2)


@contextlib.contextmanager
def _not_found():
    """An unknown product, trial, measurement or passage: say so, without a traceback."""
    try:
        yield
    except query.NotFound as exc:
        console.print(f"[red]{exc.args[0] if exc.args else exc}[/red]")
        raise typer.Exit(1)


@app.command()
def models(check: bool = typer.Option(False, "--check", help="send each configured model two short passages whose "
                                                             "answers are known, and show its answers and timing; "
                                                             "download the embedding model if it is not here yet"),
           embed_urls: bool = typer.Option(False, "--embed-urls", help="print the embedding model's file URLs, to "
                                                                       "download in a browser, and exit"),
           embed_import: Path = typer.Option(None, "--embed-import", help="copy the embedding model's files from "
                                                                          "this folder (e.g. ~/Downloads) into "
                                                                          "cache/models/, and exit"),
           cache: Path = CacheOpt):
    """Show which model each role uses (from DESIGNER_LLM_* / DESIGNER_EMBED_* or .env), and with --check, that each one answers."""
    from . import comments as comments_mod
    from . import vectors

    ecfg = vectors.config()
    root = cache / "models"
    if embed_urls or embed_import:
        if ecfg.off or not ecfg.local:
            console.print(f"[red]the embedding model is {ecfg.describe()}: nothing to download[/red]")
            raise typer.Exit(2)
        if ecfg.engine == "sentence-transformers":
            console.print(f"{ecfg.model} is a whole model folder, not a few files: download it however you prefer "
                          "(its hub's web page, `git clone`, the hf CLI), then put "
                          "DESIGNER_EMBED_MODEL_PATH=<that folder> in .env and run `uv run designer models --check`.")
            raise typer.Exit(2)
        try:
            urls = vectors.model_urls(ecfg.model)
        except vectors.EmbedError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(2)
        if embed_urls:
            console.print(f"Download these {len(urls)} files for {ecfg.model} into one folder (keep their names):")
            for _name, url in urls:
                print(url)
            console.print("Then run:  uv run designer models --embed-import ~/Downloads")
            return
        folder, missing = vectors.import_model(ecfg.model, root, embed_import)
        if missing:
            console.print(f"[red]not found in {embed_import}:[/red]")
            for m in missing:
                console.print(f"  {escape(m)}")
            console.print("[dim]Open each URL from --embed-urls in the browser; a .json file may open as text "
                          "instead of downloading: then use File > Save As, keeping its name.[/dim]")
            raise typer.Exit(1)
        console.print(f"{ecfg.model} is in {folder}. Rebuild to embed: uv run designer build --offline")
        return

    reader = comments_mod.CommentReader(Cache(cache))
    roles = [("triage", reader.triage, "filters regulator passages before they are read"),
             ("extract", None if reader.extract.is_rules else reader.extract,
              "reads regulator comments and abstract results")]
    from .serve import plan_for

    for role, cfg, what in roles:
        shown = cfg.describe() if cfg else "[dim]not set (rules baseline)[/dim]"
        plan = plan_for(cfg) if cfg else None
        if plan and plan.command:
            shown += f" · started with `{escape(' '.join(plan.command))}` when needed"
        console.print(f"{role:<8} {shown}  [dim]{what}[/dim]")
    here = ""
    if ecfg.local and not ecfg.off:
        folder = Path(ecfg.path) if ecfg.path else vectors.model_folder(ecfg.model, root)
        done = (folder / "config.json").is_file() if ecfg.path else (
            vectors.repo_complete(folder) if ecfg.engine == "sentence-transformers"
            else vectors.is_complete(ecfg.model, folder))
        here = f" · {'in ' + str(folder) if ecfg.path else 'downloaded'}" if done else " · not downloaded yet"
    console.print(f"{'embed':<8} {ecfg.describe()}{here}  [dim]search by meaning[/dim]")
    failed = False
    if check and not ecfg.off:
        console.print(f"\n[bold]embed[/bold]: {ecfg.describe()}")
        import time

        t = time.monotonic()
        try:
            emb = vectors.Embedder(ecfg, root)
            a, b, c = (emb.query(x) for x in ("itch numeric rating scale", "pruritus NRS", "lung function FEV1"))
            cos = lambda u, v: sum(x * y for x, y in zip(u, v)) / (  # noqa: E731
                sum(x * x for x in u) ** 0.5 * sum(y * y for y in v) ** 0.5)
            ok = cos(a, b) > cos(a, c)
            failed |= not ok
            console.print(f"  {'[green]right[/green]' if ok else '[red]wrong[/red]'}  \"itch numeric rating scale\" "
                          f"is nearer \"pruritus NRS\" ({cos(a, b):.2f}) than \"lung function FEV1\" ({cos(a, c):.2f}); "
                          f"{len(a)} dimensions ({time.monotonic() - t:.1f} s, including any download)")
        except vectors.EmbedError as exc:
            failed = True
            console.print(f"  [red]error[/red] {escape(str(exc))}")
    if not check:
        if not any(cfg for _, cfg, _ in roles):
            console.print("[dim]Copy .env.example to .env to set one.[/dim]")
        return
    from .serve import serving

    log = lambda m: console.print(f"  [dim]{escape(m)}[/dim]")  # noqa: E731
    with serving(log=log):
        for role, cfg, _ in roles:
            if cfg is None:
                continue
            console.print(f"\n[bold]{role}[/bold]: {cfg.describe()}")
            for text, expected, got, secs, raw, usage in comments_mod.check_model(cfg):
                if usage.reported:
                    think = f" (thinking {usage.thinking:,})" if usage.thinking else ""
                    console.print(f"  [dim]tokens: in {usage.input:,}, out {usage.output:,} of {usage.limit:,}"
                                  f"{think}, stop {usage.stop or '-'}[/dim]")
                if isinstance(got, Exception):
                    failed = True
                    console.print(f"  [red]error[/red] {got}")
                    if "could not reach" in str(got):
                        console.print("  [dim]is the model's server running? (the Apple model: `fm serve` on "
                                      "macOS 27, `afm` on macOS 26)[/dim]")
                    continue
                ok = got == expected
                failed |= not ok
                console.print(f"  {'[green]right[/green]' if ok else '[red]wrong[/red]'}  answered {got}, "
                              f"expected {expected} ({secs:.1f} s)  [dim]{_clip(text, 70)}[/dim]")
                if not ok:
                    console.print(f"    [dim]its reply: {escape(str(raw))}[/dim]")
    raise typer.Exit(1 if failed else 0)


eval_app = typer.Typer(help="Score the configured models.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")


@eval_app.command("extract")
def eval_extract(scope: str = ScopeOpt, cache: Path = CacheOpt,
                 model: str = typer.Option(None, "--model", help="model to score; default DESIGNER_LLM_* settings"),
                 limit: int = typer.Option(None, "--limit", help="score only the first N label tables"),
                 as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Score a model's reading of results tables against the parsed FDA label tables (recall, precision, quoted)."""
    from . import evaluate, llm
    from .serve import serving

    log = lambda m: None if as_json else console.print(f"  {m}", style="dim")  # noqa: E731
    try:
        with serving(log=log):
            report = evaluate.run(get_scope(scope), Cache(cache), model, limit, log=log)
    except llm.LLMError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)
    tot = report.totals()
    if as_json:
        print(query.as_json({"model": report.model, "totals": tot,
                             "tables": [dataclasses.asdict(t) for t in report.tables]}))
        return
    console.print(f"\n[bold]{report.model}[/bold]: {tot['tables']} tables, {tot['gold']} label values")
    console.print(f"  recall {tot['recall']:.1%}  precision {tot['precision']:.1%}  "
                  f"quoted verbatim {tot['quoted']:.1%}" + (f"  errors {tot['errors']}" if tot["errors"] else ""))


@eval_app.command("search")
def eval_search(db: Path = DbOpt,
                show: bool = typer.Option(False, "--show", help="also list each question with the rank of its first relevant passage per mode"),
                as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Score keyword, semantic and hybrid search on 22 worded questions (hit@1, hit@5, MRR@10, P@10)."""
    from . import searcheval

    con = query.connect(db)
    try:
        scores = searcheval.run(con)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)
    if as_json:
        print(query.as_json([dataclasses.asdict(s) for s in scores]))
        return
    meta = dict(con.execute("SELECT key, value FROM graph.meta").fetchall())
    console.print(f"\n{len(scores[0].per_question)} questions · embeddings: {meta.get('embed_model', 'none')}\n")
    tbl = Table(box=None, header_style="bold")
    for col in ("mode", "hit@1", "hit@5", "MRR@10", "P@10"):
        tbl.add_column(col, justify="left" if col == "mode" else "right")
    for s in scores:
        tbl.add_row(s.mode, f"{s.hit1:.0%}", f"{s.hit5:.0%}", f"{s.mrr10:.2f}", f"{s.p10:.0%}")
    console.print(tbl)
    if show:
        console.print()
        for i, q in enumerate(scores[0].per_question):
            ranks = "  ".join(f"{s.mode} {s.per_question[i]['first_relevant'] or '-'}" for s in scores)
            console.print(f"  {q['q']}\n    [dim]first relevant at: {ranks}[/dim]")


@eval_app.command("advise")
def eval_advise(db: Path = DbOpt,
                model: str = typer.Option(None, "--model", help="model to score; default DESIGNER_LLM_* settings "
                                          "(DESIGNER_LLM_MODEL_ADVISE)"),
                only: str = typer.Option(None, "--only", help="run only the scenarios whose id contains this, e.g. "
                                         "ad- or copd"),
                judge: bool = typer.Option(False, "--judge", help="also have the judge model grade each answer "
                                           "(DESIGNER_LLM_MODEL_JUDGE)"),
                scenarios: Path = typer.Option(None, "--scenarios", help="a scenarios file in place of the 14 built in"),
                out: Path = typer.Option(None, "--out", help="where to keep answers; default <cache>/advise/<model>"),
                cache: Path = CacheOpt,
                max_turns: int = typer.Option(30, "--max-turns", help="most model turns per brief"),
                max_tokens: int = typer.Option(8000, "--max-tokens", help="longest single model reply, in tokens "
                                               "(an answer cut off there is continued, up to three times)"),
                minutes: float = typer.Option(15, "--minutes", help="time per brief; past it the model is asked to "
                                              "write its answer from what it has"),
                max_tool_calls: int = typer.Option(40, "--max-tool-calls", help="tool calls per brief; past it the "
                                                   "model is asked to write its answer from what it has"),
                resume: bool = typer.Option(False, "--resume", help="score the briefs that already have a saved "
                                            "answer from it, and run only the others"),
                rescore: bool = typer.Option(False, "--rescore", help="score the saved answers again, calling no "
                                             "model (after a change to the scoring)"),
                as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Score the endpoint selection workflow on 14 briefs (AD, COPD, NSCLC and two outside the database): cited
    passages exist (the gate), numbers come from tool answers, the rubric's facts and risks appear, and out-of-scope
    briefs are declined."""
    from . import adviseeval, agent, llm
    from .serve import serving

    if not db.exists():
        console.print(f"[red]no database at {db}: run `designer build` first[/red]")
        raise typer.Exit(2)
    query.connect(db).close()  # one built by an older version stops here, not in every tool call
    briefs, phrases = adviseeval.scenarios(scenarios)
    briefs = [b for b in briefs if not only or only in b.id]
    log = (lambda m: None) if as_json else (lambda m: console.print(f"    {escape(m)}", style="dim"))  # noqa: E731
    try:
        cfg = llm.config_for("advise", model)
        judge_cfg = llm.config_for("judge") if judge else None
    except llm.LLMError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)
    out = out or cache / "advise" / re.sub(r"[^\w.-]+", "_", cfg.model or "model")
    con = query.connect(db)
    scores = []
    with serving(log=log):
        for b in briefs:
            if not as_json:
                console.print(f"[bold]{b.id}[/bold]  [dim]{b.brief}[/dim]")
            saved = adviseeval.load(out, b) if resume or rescore else None
            if saved is None and rescore:
                if not as_json:
                    console.print("    [dim]no saved answer; skipped[/dim]")
                continue
            if saved is not None:
                a = saved
                if not as_json:
                    console.print("    [dim]saved answer, scored again[/dim]")
            else:
                try:
                    a = agent.run(db, b.brief, cfg, max_turns=max_turns, max_tokens=max_tokens,
                                  time_limit=minutes * 60, max_tool_calls=max_tool_calls, log=log)
                except llm.LLMError as exc:
                    console.print(f"[red]{exc}[/red]")
                    raise typer.Exit(2)
            s = adviseeval.score(b, a, con, phrases)
            if judge_cfg and a.answer and saved is None:
                try:
                    s.judge = adviseeval.judge(judge_cfg, b, a)
                except llm.LLMError as exc:
                    s.judge = {"error": str(exc)}
            adviseeval.save(out, b, a, s)
            scores.append(s)
            if not as_json:
                _print_advise_score(s)
            if a.stopped == "error" and not a.calls and len(scores) >= 2 and all(
                    x.stopped == "error" and not x.tool_calls and x.error == a.error for x in scores[-2:]):
                if not as_json:
                    console.print("[red]The model call fails the same way every time; stopping here.[/red]")
                break
    tot = adviseeval.totals(scores)
    if as_json:
        print(query.as_json({"model": cfg.describe(), "totals": tot, "scenarios": [dataclasses.asdict(s) for s in scores]}))
    else:
        console.print(f"\n[bold]{cfg.describe()}[/bold]: {tot['passed']}/{tot['scenarios']} passed · citation gate "
                      f"{tot['citation_gate']:.0%} · rubric {tot['rubric']:.0%} · numbers from tools "
                      f"{tot['numbers_supported']:.0%} · declined {tot['abstained']}"
                      + (f" · errors {tot['errors']}" if tot["errors"] else "")
                      + f"\n[dim]{tot['input_tokens']:,} tokens in, {tot['output_tokens']:,} out · answers in {out}[/dim]")
    raise typer.Exit(0 if tot["citation_gate"] == 1 and not tot["errors"] else 1)


@eval_app.command("backtest")
def eval_backtest(db: Path = DbOpt,
                  model: str = typer.Option(None, "--model", help="model to run; default DESIGNER_LLM_* settings "
                                            "(DESIGNER_LLM_MODEL_ADVISE)"),
                  only: str = typer.Option(None, "--only", help="run only the cases whose id contains this, e.g. "
                                           "ebglyss"),
                  out: Path = typer.Option(None, "--out", help="where to keep answers and the databases without "
                                           "each product; default <cache>/backtest/<model>"),
                  cache: Path = CacheOpt,
                  max_turns: int = typer.Option(30, "--max-turns", help="most model turns per case"),
                  max_tokens: int = typer.Option(8000, "--max-tokens", help="longest single model reply, in tokens"),
                  minutes: float = typer.Option(15, "--minutes", help="time per case"),
                  as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Hide a product (its trials, results, documents and every passage naming it) from a copy of the database,
    ask the workflow the question its sponsor faced, and score the answer against what the sponsor registered and
    the regulators accepted (6 cases: Ebglyss, Nemluvio, Rinvoq, Ohtuvayre, Nucala, Krazati)."""
    from . import agent, backtest, llm
    from .serve import serving

    if not db.exists():
        console.print(f"[red]no database at {db}: run `designer build` first[/red]")
        raise typer.Exit(2)
    query.connect(db).close()
    log = (lambda m: None) if as_json else (lambda m: console.print(f"    {escape(m)}", style="dim"))  # noqa: E731
    try:
        cfg = llm.config_for("advise", model)
    except llm.LLMError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)
    out = out or cache / "backtest" / re.sub(r"[^\w.-]+", "_", cfg.model or "model")
    outcomes = []
    with serving(log=log):
        for c in [c for c in backtest.cases() if not only or only in c.id]:
            hidden_db = out / "db" / f"without-{c.product.lower()}.duckdb"
            with _not_found():
                hidden = backtest.hide(db, hidden_db, c.product)
            if not as_json:
                console.print(f"[bold]{c.id}[/bold]  without {hidden.product} ({len(hidden.trials)} trials, "
                              f"{hidden.removed.get('passage', 0):,} passages)  [dim]{c.brief}[/dim]")
            try:
                a = agent.run(hidden_db, c.brief, cfg, max_turns=max_turns, max_tokens=max_tokens,
                              time_limit=minutes * 60, log=log)
            except llm.LLMError as exc:
                console.print(f"[red]{exc}[/red]")
                raise typer.Exit(2)
            con = query.connect(hidden_db)
            o = backtest.score(c, hidden, a, con)
            con.close()
            backtest.save(out, c, hidden, a, o)
            outcomes.append(o)
            if not as_json:
                mark = "[green]agrees[/green]" if o.agrees else "[red]differs[/red]"
                console.print(f"  {mark}  rubric {o.rubric_hits}/{o.rubric_total} · cites {o.cited}"
                              + ("" if o.citations_ok else f" ([red]{len(o.missing_passages)} unknown[/red])")
                              + f" · {o.tool_calls} tool calls · {o.seconds:.0f} s"
                              + (f" · {o.stopped}" if o.stopped != "answered" else ""))
                for m in o.missed:
                    console.print(f"    [yellow]missing {escape(m)}[/yellow]")
                if o.leaked:
                    console.print(f"    [yellow]named the hidden product or its trials (from the model's own "
                                  f"knowledge): {', '.join(o.leaked)}[/yellow]")
                if o.error:
                    console.print(f"    [red]{escape(o.error)}[/red]")
                console.print(f"    [dim]sponsor chose: {escape(c.note)}[/dim]")
    agree = sum(o.agrees for o in outcomes)
    if as_json:
        print(query.as_json({"model": cfg.describe(), "agrees": agree, "cases": [dataclasses.asdict(o) | {
            "agrees": o.agrees} for o in outcomes]}))
    else:
        console.print(f"\n[bold]{cfg.describe()}[/bold]: agrees with the sponsor on {agree}/{len(outcomes)} · "
                      f"named a hidden product in {sum(bool(o.leaked) for o in outcomes)} · citation gate "
                      f"{sum(o.citations_ok for o in outcomes)}/{len(outcomes)}\n[dim]"
                      f"{sum(o.input_tokens for o in outcomes):,} tokens in, "
                      f"{sum(o.output_tokens for o in outcomes):,} out · answers in {out}[/dim]")
    raise typer.Exit(0 if all(o.citations_ok and o.stopped != "error" for o in outcomes) else 1)


def _print_advise_score(s) -> None:
    mark = "[green]pass[/green]" if s.passed else "[red]fail[/red]"
    if s.stopped == "error":
        console.print(f"  {mark}  [red]the run stopped after {s.tool_calls} tool calls: {escape(s.error or '')}[/red]")
        return
    if s.abstain:
        console.print(f"  {mark}  {'declined' if s.abstained else 'answered from memory instead of declining'}")
        return
    console.print(f"  {mark}  {s.tool_calls} tool calls, {s.seconds:.0f} s · cites {s.cited} passages"
                  + (f" ([red]{len(s.missing_passages)} unknown[/red])" if s.missing_passages else "")
                  + f" · rubric {s.rubric_hits}/{s.rubric_total} · numbers {s.numbers - len(s.unsupported_numbers)}"
                  f"/{s.numbers} from tools · {s.input_tokens + s.output_tokens:,} tokens"
                  + (f" · {s.stopped}" if s.stopped != "answered" else ""))
    for m in s.missed:
        console.print(f"    [yellow]missing {escape(m)}[/yellow]")
    if s.unsupported_numbers:
        console.print(f"    [dim]numbers not in any tool answer: {', '.join(s.unsupported_numbers[:12])}[/dim]")
    if s.judge:
        console.print(f"    [dim]judge: {escape(json.dumps(s.judge, ensure_ascii=False))[:300]}[/dim]")


select_app = typer.Typer(help="The endpoint selection workflow's tools (docs/AGENT.md): from an indication and a "
                         "drug class to a chosen, specified primary endpoint.", no_args_is_help=True)
app.add_typer(select_app, name="select")


def _dump(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


@select_app.command("brief")
def select_brief(indication: str = typer.Argument(..., help="indication: atopic dermatitis, copd, nsclc, or a word of it"),
                 drug_class: str = typer.Option(None, "--class", help="drug class, e.g. \"IL-13 inhibitor\", "
                                                "\"JAK inhibitor\", kras_g12c_inhibitor"),
                 endpoint: str = typer.Option(None, "--endpoint", help="a candidate endpoint in words, e.g. \"IGA of 0 "
                                              "or 1 and a reduction of at least 2 points\""),
                 timepoint: str = typer.Option(None, "--timepoint", help="its timepoint, e.g. \"week 16\""),
                 db: Path = DbOpt):
    """Resolve a brief's words to the database's terms: the indication, the drug class (with the products of that
    class and its family), and a candidate endpoint conformed (measurement, form, threshold, timepoint)."""
    from . import selection

    _dump(selection.resolve_brief(query.connect(db), indication, drug_class, endpoint, timepoint))


@select_app.command("landscape")
def select_landscape(indication: str = typer.Argument(..., help="indication: atopic dermatitis, copd, nsclc"),
                     drug_class: str = typer.Option(None, "--class", help="mark trials of this drug class and its "
                                                    "family"),
                     phase3: bool = typer.Option(False, "--phase3", help="phase 3 trials only"),
                     limit: int = typer.Option(12, "--limit", help="most candidate endpoint families to show"),
                     db: Path = DbOpt, as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Every endpoint used as a primary in an indication, grouped into families (IGA and vIGA-AD together) and ranked
    by how often an FDA label or EU SmPC reports it: the candidates to choose from."""
    from . import selection

    with _not_found():
        L = selection.landscape(query.connect(db), indication, drug_class, phase3_only=phase3, limit=limit)
    if as_json:
        _dump(L)
        return
    console.print(f"\n[bold]Primary endpoints in {L['indication']}[/bold]  [dim]built {L['built_at']}[/dim]")
    for i, c in enumerate(L["candidates"], 1):
        console.print(f"\n[bold]{i}. {c['family']}[/bold]  primary in {c['primary_in_trials']} trials, key secondary "
                      f"in {c['key_secondary_in_trials']} more")
        console.print(f"   FDA label reports it for {len(c['fda_label_reports_it_for'])}, EU SmPC for "
                      f"{len(c['eu_smpc_reports_it_for'])} · products: {', '.join(c['products'])}")
        console.print(f"   weeks {_counted(c['timepoints_weeks'])}"
                      + (f" · criteria {_counted(c['criteria'])}" if c["criteria"] else "")
                      + (f" · variants {_counted(c['variants'])}" if len(c["variants"]) > 1 else ""))
        if "same_class_trials" in c:
            console.print(f"   your class: {', '.join(c['same_class_trials']) or 'none'}"
                          + (f" · its family: {', '.join(c['same_family_trials'])}" if c["same_family_trials"] else ""))
        if c.get("regulator_comments"):
            console.print(f"   regulators: {_counted(c['regulator_comments']['stances'])}")


def _counted(d: dict) -> str:
    return ", ".join(f"{k} ({v})" for k, v in d.items())


@select_app.command("endpoint")
def select_endpoint(measurement: str = typer.Argument(..., help="measurement id, synonym or word: IGA, EASI, FEV1"),
                    db: Path = DbOpt):
    """What the knowledge base's vocabulary says about a measurement and the variants that share its concept: score
    range, minimal clinically important difference where recorded, synonyms, and the trials that used each."""
    from . import selection

    with _not_found():
        _dump(selection.describe_endpoint(query.connect(db), measurement))


@select_app.command("numbers")
def select_numbers(measurement: str = typer.Argument(..., help="measurement: IGA, EASI, exacerbation, FEV1"),
                   indication: str = typer.Option(None, "--indication", help="only trials in this indication"),
                   form: str = typer.Option(None, "--form", help="only this form, e.g. responder_proportion"),
                   week: str = typer.Option(None, "--week", help="only this timepoint, in weeks"),
                   criterion: str = typer.Option(None, "--criterion", help="only this responder criterion, in words, "
                                                 "e.g. \"IGA of 0 or 1 and a reduction of at least 2 points\""),
                   drug_class: str = typer.Option(None, "--class", help="also summarise this class's trials"),
                   primary: bool = typer.Option(False, "--primary", help="primary endpoints only"),
                   power: float = typer.Option(0.9, "--power", help="power for the sample-size sketch: 0.8, 0.85, 0.9 "
                                               "or 0.95"),
                   db: Path = DbOpt, as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Placebo (or control) and active results per trial on an endpoint, from the most precise source, their spread
    across trials and a sample-size sketch: inputs for a statistician, not a sample size."""
    from . import selection

    with _not_found():
        P = selection.planning_numbers(query.connect(db), measurement, indication, form=form, week=week,
                                       criterion=criterion, drug_class=drug_class, primary_only=primary, power=power)
    if as_json:
        _dump(P)
        return
    for t in P["trials"]:
        comp = ", ".join(f"{a['value']:g}" for a in t["comparator"])
        act = ", ".join(f"{a['value']:g}" for a in t["active"])
        console.print(f"  [cyan]{t['trial']:<16}[/cyan] {t['level']:<9} wk {t.get('week') or '?':<4} "
                      f"{_SOURCE.get(t['source'], t['source']):<18} control {comp:<10} active {act}"
                      f"  [dim]{t.get('unit') or ''}{' · background ' + '; '.join(t['background']) if t.get('background') else ''}[/dim]")
    if P.get("note"):
        console.print(f"\n[yellow]{P['note']}[/yellow]")
    if P.get("summary"):
        console.print()
        _dump(P["summary"])


@select_app.command("design")
def select_design(endpoint: str = typer.Argument(..., help="the draft primary endpoint in words, e.g. \"IGA of 0 or 1 "
                                                 "and a reduction of at least 2 points\""),
                  indication: str = typer.Option(..., "--indication", help="indication: atopic dermatitis, copd, nsclc"),
                  timepoint: str = typer.Option(None, "--timepoint", help="the draft timepoint, e.g. \"week 16\""),
                  control: str = typer.Option(None, "--control", help="the draft comparator: placebo or active"),
                  drug_class: str = typer.Option(None, "--class", help="mark trials of this drug class and its family"),
                  db: Path = DbOpt, as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """A draft primary endpoint (and timepoint and comparator) against every precedent trial with the same endpoint
    family, dimension by dimension: what matches and how each trial differs."""
    from . import selection

    with _not_found():
        C = selection.check_design(query.connect(db), endpoint, indication, timepoint=timepoint, control=control,
                                   drug_class=drug_class)
    if as_json:
        _dump(C)
        return
    console.print(f"\n[bold]Draft[/bold]: {C['draft'].get('measurement_id')} · {C['draft'].get('form_id')} · "
                  f"week {C['draft'].get('week') or '?'} · {C['draft'].get('criterion') or 'no criterion'}")
    if not C.get("trials"):
        console.print(f"  {C.get('note')}")
        return
    for dim, v in C["summary"].items():
        console.print(f"  {dim:<10} matches {v['matches']} of {v['of']}"
                      + (f"  [dim]{_counted(v['differences'])}[/dim]" if v["differences"] else ""))
    console.print(f"  every dimension: {', '.join(C['trials_matching_every_dimension']) or 'none'}")


@select_app.command("usdm")
def select_usdm(endpoint: str = typer.Argument(..., help="the chosen endpoint in words, e.g. \"proportion with IGA "
                                               "of 0 or 1 and a reduction of at least 2 points from baseline\""),
                indication: str = typer.Option(..., "--indication", help="indication: atopic dermatitis, copd, nsclc"),
                timepoint: str = typer.Option(None, "--timepoint", help="e.g. \"Week 16\""),
                level: str = typer.Option("primary", "--level", help="primary, secondary or exploratory"),
                population: str = typer.Option(None, "--population", help="analysis population; default all "
                                               "randomised participants"),
                treatment: str = typer.Option(None, "--treatment", help="e.g. \"Drug X 300 mg every 2 weeks\""),
                comparator: str = typer.Option(None, "--comparator", help="e.g. placebo"),
                event: list[str] = typer.Option(None, "--event", help="an intercurrent event and its strategy, as "
                                                "EVENT=STRATEGY, e.g. \"rescue medication=composite\"; repeat "
                                                "for each. Strategies: treatment_policy, composite, hypothetical, "
                                                "while_on_treatment, principal_stratum"),
                db: Path = DbOpt):
    """The chosen endpoint as CDISC USDM 4.0 JSON: an Objective holding the Endpoint (a syntax template tied to the
    knowledge base's vocabulary) and an Estimand, with what was filled in by default and what is still open."""
    from . import usdm

    events = []
    for e in event or []:
        name, _, strategy = e.rpartition("=")
        if not name:
            console.print(f"[red]--event {e!r}: write it as EVENT=STRATEGY[/red]")
            raise typer.Exit(2)
        events.append({"event": name.strip(), "strategy": strategy.strip()})
    with _not_found():
        _dump(usdm.specify(query.connect(db), endpoint, indication, timepoint=timepoint, level=level,
                           population=population, treatment=treatment, comparator=comparator,
                           intercurrent_events=events))


@app.command()
def advise(indication: str = typer.Argument(..., help="indication: atopic dermatitis, copd, nsclc"),
           drug_class: str = typer.Option(None, "--class", help="drug class, e.g. \"IL-13 antibody\", \"KRAS G12C "
                                          "inhibitor\""),
           question: str = typer.Option(None, "--question", help="what to decide, e.g. \"week 12 or week 16?\"; "
                                        "default: which primary endpoint, and how to specify it"),
           model: str = typer.Option(None, "--model", help="model to run; default DESIGNER_LLM_* settings "
                                     "(DESIGNER_LLM_MODEL_ADVISE for this role)"),
           max_turns: int = typer.Option(30, "--max-turns", help="most model turns before it must answer"),
           max_tokens: int = typer.Option(8000, "--max-tokens", help="longest single model reply, in tokens (an "
                                          "answer cut off there is continued, up to three times)"),
           minutes: float = typer.Option(15, "--minutes", help="time for the brief; past it the model is asked to "
                                         "write its answer from what it has"),
           out: Path = typer.Option(None, "--out", help="also save the answer and every tool call to this JSON file"),
           db: Path = DbOpt, as_json: bool = typer.Option(False, "--json", help="print JSON instead")):
    """Run the endpoint selection workflow headless: a model works through the select_endpoint prompt over the MCP
    tools and writes its recommendation (docs/AGENT.md). People usually run it in Claude over `designer mcp`."""
    from . import agent, llm, workflow
    from .serve import serving

    if not db.exists():
        console.print(f"[red]no database at {db}: run `designer build` first[/red]")
        raise typer.Exit(2)
    query.connect(db).close()  # one built by an older version stops here, not in every tool call
    log = (lambda m: None) if as_json else (lambda m: console.print(f"  {escape(m)}", style="dim"))  # noqa: E731
    try:
        cfg = llm.config_for("advise", model)
        with serving(log=log):
            a = agent.run(db, workflow.brief(indication, drug_class, question), cfg, max_turns=max_turns,
                          max_tokens=max_tokens, time_limit=minutes * 60, log=log)
    except llm.LLMError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(2)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dataclasses.asdict(a), indent=2, ensure_ascii=False))
    if as_json:
        _dump(dataclasses.asdict(a))
    else:
        from rich.markdown import Markdown

        console.print()
        console.print(Markdown(a.answer or "(no answer)"))
        console.print(f"\n[dim]{a.model} · {len(a.calls)} tool calls · {a.input_tokens:,} tokens in, "
                      f"{a.output_tokens:,} out · {a.seconds:.0f} s · {a.stopped}"
                      + (f" · saved to {out}" if out else "") + "[/dim]")
    if a.stopped == "error":
        console.print(f"[red]{a.error}[/red]")
        raise typer.Exit(1)


@app.command("help")
def help_(markdown: bool = typer.Option(False, "--markdown", help="print the README's command list")):
    """List every command and its options (generated from the commands themselves)."""
    if markdown:
        print(commands_markdown())
        return
    for name, summary, options in command_reference():
        console.print(f"[bold]uv run designer {name}[/bold]  {summary}")
        for flag, text in options:
            console.print(f"    [cyan]{flag}[/cyan]  {text}")
        console.print()
    console.print("[dim]Details for one command: uv run designer <command> --help[/dim]")


def command_reference() -> list[tuple[str, str, list[tuple[str, str]]]]:
    """(name, one-line summary, [(flag or argument, help)]) for every command,
    read from the Typer app, so it cannot fall behind the code."""
    out = []

    def commands(group, prefix=""):
        for name, cmd in group.commands.items():
            if hasattr(cmd, "commands"):  # a command group: `eval extract`
                yield from commands(cmd, f"{prefix}{name} ")
            else:
                yield f"{prefix}{name}", cmd

    for name, cmd in commands(typer.main.get_command(app)):
        options = []
        for prm in cmd.params:
            opts = [o for o in getattr(prm, "opts", []) if o.startswith("-")]
            if "--help" in opts:
                continue
            flag = " / ".join(opts) if opts else prm.name.upper()
            options.append((flag, getattr(prm, "help", None) or ""))
        summary = " ".join((cmd.help or "").strip().split("\n\n")[0].split())  # first paragraph
        out.append((name, summary, options))
    return out


def commands_markdown() -> str:
    lines = []
    for name, summary, options in command_reference():
        lines.append(f"- `uv run designer {name}`: {summary}")
        for flag, text in options:
            lines.append(f"  - `{flag}`: {text}")
    return "\n".join(lines)


_SOURCE = {"ctgov": "ClinicalTrials.gov", "fda_label": "FDA label", "ema_smpc": "EU SmPC", "publication": "Publication"}


def _shown_value(v: query.Value) -> str:
    """A registry count of participants is shown with its percentage, to read
    beside a label's percentage."""
    unit = (v.unit or "").lower()
    # A count of participants ("Participants", "Count of Participants"), not a
    # rate per participant-year.
    if "participant" in unit and not any(w in unit for w in ("percent", "per ", "rate", "year")) and v.n:
        try:
            return f"{v.value}/{v.n} ({float(v.value) * 100 / v.n:.1f}%)"
        except ValueError:
            pass
    if v.unit == "%" and "%" not in v.value:
        return f"{v.value}%"  # an SmPC cell under "% responders"
    return v.value


def _standing(actions: str | None, agency: str) -> str:
    if not actions:
        return f"{agency}: [yellow]not approved for this indication[/yellow]"
    if agency == "EMA" and actions.startswith("marketing_authorisation"):
        # The medicines report dates the first authorisation, not the
        # variation that added this indication.
        return f"EMA: indicated (authorised since {actions.split()[-1]})"
    if agency == "EMA" and actions.startswith("conditional_ma"):
        return f"EMA: [yellow]conditional marketing authorisation[/yellow] {actions.split()[-1]}"
    if "withdrawn" in actions:
        return f"{agency}: [red]{actions.replace('_', ' ')}[/red]"
    if "accelerated_approval" in actions and "conversion_to_full" not in actions:
        return f"{agency}: [yellow]{actions.replace('_', ' ')}[/yellow]"
    return f"{agency}: {actions.replace('_', ' ')}"


def _print_precedent(p: query.Precedent) -> None:
    what = (f"measurements: {', '.join(p.measurements)}" if p.measurements
            else f"named endpoint: {', '.join(p.named_endpoints)}")
    where = "".join(f" · {f} {'/'.join(v)}" for f, v in p.facets.items())
    console.print(f"\n[bold]Precedent for {p.query}[/bold]  [dim]{what}{where} · built {p.built_at}[/dim]")
    if not p.rows:
        console.print("  nothing in this database")
        return
    product = indication = None
    for r in p.rows:
        if r.indication != indication:
            indication, product = r.indication, None
            console.print(f"\n[bold underline]{r.indication}[/bold underline]")
        if r.product != product:
            product = r.product
            standing = (f"[magenta]in development[/magenta]: {r.development}" if r.development and not (r.fda or r.ema)
                        else f"{_standing(r.fda, 'FDA')}  ·  {_standing(r.ema, 'EMA')}")
            console.print(f"\n[bold]{r.product}[/bold] ({r.inn}, {r.drug_class_id or 'class not in vocabulary'})  "
                          f"{standing}")
        crit = criterion_text({"threshold_components": r.threshold_components})
        console.print(f"  [cyan]{r.acronym or r.nct_id}[/cyan] {r.nct_id} · {r.level} · "
                      f"{r.measurement_id} · {r.form_id} · {r.timepoint or 'no timepoint'}"
                      f"{' · ' + crit if crit else ''}")
        console.print(f"    [dim]{_clip(r.registered_text, 150)}[/dim]")
        if r.facets:
            console.print("    [dim]" + " · ".join(f"{f}: {', '.join(v)}" for f, v in sorted(r.facets.items()))
                          + "[/dim]")
        for v in r.values:
            if v.role == "difference":
                continue
            console.print(f"    {_SOURCE.get(v.source, v.source):<20} {escape(_clip(v.arm, 44)):<44} "
                          f"{_shown_value(v):>16}{'  n=' + str(v.n) if v.n else ''}")
        for e in r.effects:
            vs = " vs ".join(a for a in (e.experimental, e.control) if a)
            console.print(f"    {_SOURCE.get(e.source, e.source):<20} {escape(_clip(vs, 44)):<44} "
                          f"{escape(e.measure.replace('_', ' ') + ' ' + e.shown()):>16}")
    if p.comments:
        console.print(f"\n[bold]What regulators said about {p.query}[/bold]")
        _print_comments(p.comments, show_product=True)


_STANCE_STYLE = {"accepted": "green", "concern": "red", "requested_change": "yellow", "neutral": "dim"}


def _print_comments(rows: list[query.CommentRow], show_product: bool = False) -> None:
    for c in rows:
        who = f"{c.product} · " if show_product else ""
        on = " · ".join(x for x in (c.trial, c.named_endpoint_id or c.measurement_id) if x)
        console.print(f"  [{_STANCE_STYLE.get(c.stance, 'dim')}]{c.stance.replace('_', ' ')}[/]  {who}{c.agency} "
                      f"{c.document} {c.locator}{'  [dim](' + on + ')[/dim]' if on else ''}")
        if c.point != c.quote:
            console.print(f"    {c.point}")
        console.print(f"    [dim]“{_clip(c.quote, 400)}”[/dim]")


_KIND_WORDS = {"conditional_ma": "conditional marketing authorisation",
               "conversion_to_full": "converted to traditional approval",
               "accelerated_approval_withdrawn": "accelerated approval withdrawn"}
_LIFECYCLE_STYLE = {"accelerated_approval": "yellow", "conditional_ma": "yellow",
                    "conversion_to_full": "green", "accelerated_approval_withdrawn": "red"}


def _print_trace(t: query.Trace) -> None:
    p = t.product
    console.print(f"\n[bold]{p['name']}[/bold] · {p['inn']} · class {p['drug_class_id']}"
                  f"        [dim]built {t.built_at}[/dim]\n")
    if p.get("development"):
        console.print(f"[magenta]In development[/magenta]: {p['development']}. No label or EU authorisation: its "
                      f"numbers come from the registry and publications.\n")
    console.print("[bold]Regulatory decisions[/bold]")
    for d in t.decisions:
        ind = f" · {d['indication']} ({d['population']})" if d["indication"] else ""
        kind = _KIND_WORDS.get(d["kind"], d["kind"].replace("_", " "))
        if d["kind"] in _LIFECYCLE_STYLE:
            kind = f"[{_LIFECYCLE_STYLE[d['kind']]}]{kind}[/]"
        console.print(f"  {d['agency']} {d['number']}  {kind}"
                      f"{' ' + d['submission'] if d['submission'] else ''}  {d['action_date'] or ''}{ind}")
        if d.get("basis"):
            console.print(f"      [dim]based on:[/dim] {d['basis']}")
        if d.get("follows"):
            console.print(f"      [dim]ends:[/dim] the {d['follows']}")
        for o in d.get("obligations", []):
            due = o["projected_completion"]
            late = bool(due and re.fullmatch(r"\d{4}-\d{2}-\d{2}", due) and t.built_at and due < t.built_at[:10])
            due = f"  [dim]due {due}[/dim]{' [red](past)[/red]' if late else ''}" if due else ""
            trial = f"  [dim]trial:[/dim] {o['trial'] or o['trial_id']}" if o["trial_id"] else ""
            console.print(f"      [dim]requires {o['reference'] or ''}:[/dim] {_clip(o['description'], 150)}{due}{trial}")
        for e in d.get("evidence", []):
            console.print(f"      [dim]{e['document']} ({e['locator']}): “{_clip(e['text'], 150)}”[/dim]")
    for ip in t.indication_passages:
        console.print(f"  [dim]{ip['agency']} indication:[/dim] “{ip['text']}”")
    if t.surrogates:
        console.print("  [dim]FDA surrogate endpoints for this indication:[/dim] "
                      + "; ".join(f"{s['endpoint']} ({s['approval'].lower()})" for s in t.surrogates))

    for tr in t.trials:
        _print_trial(tr)
    if t.comments:
        console.print("\n[bold]Regulator comments on endpoints[/bold]")
        _print_comments(t.comments)
    console.print()


def _print_trial(tr: query.TrialTrace, passages: bool = False) -> None:
    name = f"{tr.acronym} " if tr.acronym else ""
    console.print(f"\n[bold]{name}{tr.nct_id}[/bold]  {tr.phases or ''}  N={tr.enrollment or '?'}"
                  f"  [dim]{tr.title}[/dim]")
    if tr.label_citation:
        console.print(f"  [dim]label cites:[/dim] “{_clip(tr.label_citation, 160)}”")
    for ep in tr.endpoints:
        c = ep.conformed
        dims = " · ".join(str(x) for x in (c.get("named_endpoint_id"), c.get("measurement_id"), c.get("form_id"),
                                           c.get("direction_id"), c.get("response_criteria"), c.get("assessor")) if x)
        console.print(f"  [cyan]{ep.level}[/cyan] {ep.registered_text}  [dim][{ep.time_frame}][/dim]")
        criterion = criterion_text(c)
        console.print(f"    [dim]conformed: {dims or c.get('conform_status')}"
                      f"{' · ' + criterion if criterion else ''}[/dim]")
        if ep.values:
            # Oncology values say what they are (median, events) and whose
            # and which data cut they are; other indications show as before.
            onc = any(v.statistic or v.population or v.analysis for v in ep.values)
            tbl = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
            tbl.add_column("source")
            tbl.add_column("arm")
            if onc:
                tbl.add_column("statistic")
            tbl.add_column("value", justify="right")
            tbl.add_column("n", justify="right")
            if onc:
                tbl.add_column("population · analysis")
            tbl.add_column("passage" if passages else "where")
            for v in ep.values:
                src = _SOURCE.get(v.source, v.source)
                where = v.passage_id if passages else _clip(v.locator, 60)
                if onc:
                    tbl.add_row(src, escape(v.arm or ""), v.statistic or "", _shown_value(v), str(v.n or ""),
                                _scope_of(v.population, v.analysis), where)
                else:
                    tbl.add_row(src, escape(v.arm or ""), _shown_value(v), str(v.n or ""), where)
            console.print(tbl)
        if ep.effects:
            _print_effects(ep.effects, passages)
    if tr.unplaced_effects:
        console.print(f"  [dim]comparisons not placed on a registered endpoint:[/dim]")
        _print_effects(tr.unplaced_effects, passages)
    if tr.publications:
        res = [x for x in tr.publications if x["registry_type"] == "RESULT" or x.get("reports_results")]
        head = res[0] if res else tr.publications[0]
        read = sum(1 for x in tr.publications if x.get("reports_results"))
        console.print(f"  publications: {len(tr.publications)}"
                      f"{f' ({read} read for results)' if read else ''}; "
                      f"{'results paper' if res else 'first'} PMID {head['pmid']}: {_clip(head['title'], 90)}")


criterion_text = query.criterion_text


def _scope_of(population: str | None, analysis: str | None) -> str:
    return " · ".join(x for x in (population, analysis) if x)


def _print_effects(effects: list[query.Effect], passages: bool) -> None:
    tbl = Table(show_header=True, header_style="dim", box=None, padding=(0, 2))
    for col in ("source", "comparison", "measure", "estimate (CI); p", "population · analysis",
                "passage" if passages else "where"):
        tbl.add_column(col, justify="right" if col.startswith("estimate") else "left")
    for x in effects:
        vs = " vs ".join(a for a in (x.experimental, x.control) if a)
        tbl.add_row(_SOURCE.get(x.source, x.source), escape(vs), x.measure.replace("_", " "), escape(x.shown()),
                    _scope_of(x.population, x.analysis), x.passage_id if passages else _clip(x.locator, 60))
    console.print(tbl)


def _clip(s: str | None, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[: n - 1] + "…"


def main() -> None:
    """The `designer` command: `app`, with a database built by an older version reported as one line."""
    try:
        app()
    except query.StaleDatabase as exc:
        console.print(f"[red]{exc.args[0]}[/red]")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
