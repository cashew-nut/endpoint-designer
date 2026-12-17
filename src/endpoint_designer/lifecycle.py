"""Oncology approval lifecycle: accelerated approvals (FDA) and conditional
marketing authorisations (EMA), what each rests on, what it obliges, and how
it ended (converted to traditional approval, or withdrawn).

Sources, all cached by `designer fetch`:
  - FDA's lists of cancer accelerated approvals, ongoing (with the
    post-marketing requirement), verified and withdrawn (fda_web);
  - the label's section 1 sentence "approved under accelerated approval
    based on ...";
  - Drugs@FDA submissions, to find the action an accelerated approval or its
    conversion was (matched by action date);
  - the EMA medicines report's conditional approval flag, and Annex II.E of
    the product information (the specific obligations);
  - FDA's table of surrogate endpoints, as guidance for the indication.
"""
from __future__ import annotations

import json
import re

from .cache import Cache, CacheEntry
from .parse import regulatory
from .parse import smpc as smpc_parse
from .scope import ProductScope, Scope
from .sources.fetch import FDA_ONCOLOGY_PAGES, fda_applications

PAGES = ("ongoing", "verified", "withdrawn")


def _names(text: str, terms: tuple[str, ...]) -> bool:
    t = text.lower()
    return any(term.lower() in t for term in terms)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def trial_named(g, text: str, p: ProductScope, trials: list[str]) -> tuple[str | None, str | None]:
    """The product's trial a requirement names: by acronym or another name
    the registry, label or scope gives it, else by a quoted registered
    title. (nct, how) or (None, None)."""
    candidates = list(dict.fromkeys([*trials, *(n for _, n in p.trial_names)]))
    for nct in candidates:
        names = {*g.trial_names.get(nct, []), g.rows.get("trial", {}).get(nct, {}).get("acronym")}
        for n in sorted(filter(None, names), key=len, reverse=True):
            if len(n) >= 4 and re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text, re.I):
                return nct, "name"
    for quoted in re.findall(r"[“\"]([^”\"]{20,})[”\"]", text):
        q = _norm(quoted)
        for nct in candidates:
            if any(q == _norm(t) for t in g.titles.get(nct, ())):
                return nct, "title"
    return None, None


def fda_accelerated(g, cache: Cache, p: ProductScope, scope: Scope, ind_id: str, label: dict | None,
                    label_doc: str | None, trials: list[str]) -> None:
    """The product's accelerated approvals in this indication from FDA's
    three lists: the approving action (by date among its Drugs@FDA
    submissions), the basis the label states, the post-marketing
    requirement, and the conversion or withdrawal that ended it."""
    from .build import hid

    brand = (p.fda_brand or p.product).lower()  # a withdrawn product may have no label left
    rows: list[tuple[CacheEntry, regulatory.AcceleratedApproval]] = []
    for page in PAGES:
        key = f"{page}_cancer_accelerated_approvals"
        if not cache.has("fda_web", key, "html"):
            continue
        entry = cache.entry("fda_web", key, "html")
        rows += [(entry, r) for r in regulatory.fda_accelerated_approvals(entry.path.read_text(errors="replace"), page)
                 if r.brand.lower() == brand and _names(r.indication, scope.indication_terms)]
    if not rows:
        return

    subs = []  # (app, drugsfda document, index, submission)
    for app in fda_applications(cache, p):
        entry = cache.entry("openfda_drugsfda", app, "json")
        doc = g.document(entry, kind="drugsfda_record", source="openfda_drugsfda", title=f"Drugs@FDA {app}", key=app)
        for i, s in enumerate(regulatory.fda_submissions(json.loads(entry.path.read_text()))):
            subs.append((app, doc, i, s))
    home_app = p.fda_application.removeprefix("NDA").removeprefix("BLA") if p.fda_application else None
    home = next((a for a, *_ in subs if home_app and a.endswith(home_app)), subs[0][0] if subs else None)
    if home is None:
        return

    def on(date):
        return [x for x in subs if date and x[3].action_date == date and (x[3].status or "AP") == "AP"]

    def decision(kind: str, date: str | None, population: str, pid: str) -> str:
        """The decision for an action on `date`: an accelerated approval is
        the submission approved that day (a curated one keeps its population
        and gets the kind); a conversion or withdrawal is its own decision,
        naming the submission when only one was approved that day."""
        hits = on(date)
        if kind == "accelerated_approval" and len(hits) == 1:
            app, doc, i, s = hits[0]
            dec_id = hid("decision", app, s.submission_type, s.submission_number)
        else:
            app = hits[0][0] if len({h[0] for h in hits}) == 1 else home
            dec_id = hid("decision", app, kind, date)
        existing = g.rows.get("decision", {}).get(dec_id)
        if existing is not None:
            existing["kind"] = kind
            return dec_id
        app_id = hid("application", "FDA", app)
        one = hits[0][3] if len(hits) == 1 else None
        g.add("decision", dec_id, decision_id=dec_id, application_id=app_id, agency="FDA", kind=kind,
              submission=f"{one.submission_type} {one.submission_number}" if one else None,
              status=one.status if one else None, action_date=date, population=population)
        if one is not None:
            app, doc, i, s = hits[0]
            spid = g.passage(doc, "structured", f"results[0].submissions[{i}]",
                             f"{app} {s.submission_type} {s.submission_number} {s.class_description or ''} "
                             f"status {s.status} on {s.action_date}")
            g.edge("application", app_id, "DECIDED", "decision", dec_id, method="registry_api", passage_id=spid)
        else:
            g.edge("application", app_id, "DECIDED", "decision", dec_id, method="structured_parse", passage_id=pid)
        g.edge("decision", dec_id, "FOR_INDICATION", "indication", ind_id, method="structured_parse",
               passage_id=pid, attrs={"population": population})
        return dec_id

    basis = regulatory.accelerated_basis(" ".join(label.get("indications_and_usage", [])),
                                         scope.indication_terms) if label else []
    ongoing = [r for _, r in rows if r.page == "ongoing"]
    for entry, r in rows:
        doc = g.document(entry, kind="fda_accelerated_approvals", source="fda_web",
                         title=f"FDA {r.page} cancer accelerated approvals", url=FDA_ONCOLOGY_PAGES.get(entry.key),
                         key=entry.key)
        pid = g.passage(doc, "structured", f"row {r.row}", r.text)
        aa = decision("accelerated_approval", r.aa_date, r.indication, pid)
        g.edge("decision", aa, "LISTED_IN", "document", doc, method="structured_parse", passage_id=pid,
               attrs={"list": r.page})
        if r.page == "ongoing":
            # The label states the basis per indication; with one open
            # accelerated approval here, its sentence is this one's.
            if len(ongoing) == 1 and len(basis) == 1 and label_doc:
                sentence, words = basis[0]
                g.rows["decision"][aa]["basis"] = words
                bpid = g.passage(label_doc, "prose", "indications_and_usage · accelerated approval", sentence)
                g.edge("decision", aa, "BASIS_STATED_IN", "document", label_doc, method="structured_parse",
                       passage_id=bpid)
            for ref, desc in r.requirements:
                oid = hid("obligation", "FDA", ref)
                nct, how = trial_named(g, desc, p, trials)
                g.add("obligation", oid, obligation_id=oid, decision_id=aa, agency="FDA", reference=ref,
                      description=desc, projected_completion=r.projected_completion, trial_id=nct, passage_id=pid)
                g.edge("decision", aa, "REQUIRES", "obligation", oid, method="structured_parse", passage_id=pid)
                if nct:
                    g.edge("obligation", oid, "TO_BE_MET_BY", "trial", nct, method=f"trial_{how}", passage_id=pid)
        elif r.page == "verified" and r.traditional_date:
            conv = decision("conversion_to_full", r.traditional_date, r.indication, pid)
            g.edge("decision", conv, "CONVERTS", "decision", aa, method="structured_parse", passage_id=pid)
        elif r.page == "withdrawn" and r.withdrawal_date:
            wd = decision("accelerated_approval_withdrawn", r.withdrawal_date, r.indication, pid)
            g.edge("decision", wd, "WITHDRAWS", "decision", aa, method="structured_parse", passage_id=pid)


def ema_conditional(g, entry: CacheEntry, p: ProductScope, m: regulatory.EmaMedicine, trials: list[str]) -> None:
    """A conditional marketing authorisation's specific obligations, from
    Annex II.E of the product information."""
    from .build import hid

    dec_id = hid("decision", m.product_number, "MA")
    if dec_id not in g.rows.get("decision", {}):
        return
    doc = g.document(entry, kind="eu_smpc", source="ema_pi", title=f"{p.product} EU product information (SmPC)",
                     key=p.smpc_slug)
    for i, ob in enumerate(smpc_parse.specific_obligations(entry.path.read_bytes()), start=1):
        pid = g.passage(doc, "prose", f"Annex II.E p.{ob.page} · obligation {i}", f"{ob.description} {ob.due}")
        oid = hid("obligation", "EMA", m.product_number, i)
        nct, how = trial_named(g, ob.description, p, trials)
        g.add("obligation", oid, obligation_id=oid, decision_id=dec_id, agency="EMA", reference=f"Annex II.E {i}",
              description=ob.description, projected_completion=ob.first_due, trial_id=nct, passage_id=pid)
        g.edge("decision", dec_id, "REQUIRES", "obligation", oid, method="structured_parse", passage_id=pid)
        if nct:
            g.edge("obligation", oid, "TO_BE_MET_BY", "trial", nct, method=f"trial_{how}", passage_id=pid)


def surrogates(g, cache: Cache, scope: Scope, ind_id: str) -> None:
    """FDA's table of surrogate endpoints that were the basis of an approval:
    the rows naming this indication, as guidance on what an accelerated or
    traditional approval here has rested on. One edge from the table to the
    indication carries the rows (endpoint, approval type, passage)."""
    key = "surrogate_endpoints"
    if not cache.has("fda_web", key, "html"):
        return
    entry = cache.entry("fda_web", key, "html")
    found = regulatory.fda_surrogate_endpoints(entry.path.read_text(errors="replace"), scope.indication_terms)
    if not found:
        return
    doc = g.document(entry, kind="fda_surrogate_table", source="fda_web",
                     title="FDA table of surrogate endpoints that were the basis of drug approval",
                     url=FDA_ONCOLOGY_PAGES.get(key), key=key)
    rows = []
    for s in found:
        pid = g.passage(doc, "structured", f"row {s.row}", s.text)
        rows.append({"endpoint": s.endpoint, "approval": s.approval, "passage_id": pid})
    g.edge("document", doc, "LISTS_SURROGATES_FOR", "indication", ind_id, method="structured_parse",
           passage_id=rows[0]["passage_id"], attrs={"rows": rows})
