"""What a build changed: rows per table, and the trials, endpoints, regulatory
decisions and results that came or went since the previous build.

`designer build` reads the previous build before it starts (from the database
itself, or from the snapshot beside it when the database is gone), snapshots
the new one when it is done, prints a few lines on the difference and writes
the whole of it next to the database:

    precedent.snapshot.json   row count of every graph table, ids of the rows worth naming
    precedent.diff.md         what changed since the build before

Endpoint ids hash the conformed dimensions, so an endpoint that conforms
differently reads as one removed and one added.
"""
from __future__ import annotations

import dataclasses
import json
from collections import Counter
from pathlib import Path

import duckdb

# The rows worth naming, as (id, label). Rows with the same label are counted together.
KEYED = {
    "trial": "SELECT trial_id, concat_ws(' ', trial_id, acronym) FROM graph.trial",
    "endpoint": """
        SELECT endpoint_id, coalesce(named_endpoint_id, measurement_id, 'not conformed'), form_id,
               threshold_comparator, threshold_value, threshold_unit,
               json_extract_string(timepoint, '$.value'), json_extract_string(timepoint, '$.unit')
        FROM graph.endpoint""",
    "decision": """
        SELECT d.decision_id, d.agency, d.kind, coalesce(p.name, a.number), d.action_date
        FROM graph.decision d
        LEFT JOIN graph.application a USING (application_id)
        LEFT JOIN graph.product p ON p.product_id = a.product_id""",
    "result": "SELECT result_id, coalesce(trial_id, 'not placed'), source FROM graph.result",
}
PLURAL = {"trial": "trials", "endpoint": "endpoints", "decision": "regulatory decisions", "result": "results"}


def _num(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def _endpoint_label(name, form, comp, value, unit, tp_value, tp_unit) -> str:
    threshold = f"{comp or ''}{_num(value)}{' ' + unit if unit else ''}" if value is not None else None
    timepoint = " ".join(x for x in (tp_unit, tp_value) if x) or None
    return " · ".join(x for x in (name, form, threshold, timepoint) if x)


LABEL = {
    "trial": lambda label: label,
    "endpoint": _endpoint_label,
    "decision": lambda agency, kind, product, date: " ".join(x for x in (agency, kind, product, date) if x),
    "result": lambda trial, source: f"{trial} · {source}",
}


def snapshot_path(db: Path) -> Path:
    return Path(db).with_suffix(".snapshot.json")


def report_path(db: Path) -> Path:
    return Path(db).with_suffix(".diff.md")


def snapshot(con) -> dict:
    """Row counts of every graph table and the keyed rows' labels, from an open database."""
    tables = sorted(t for (t,) in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'graph'").fetchall())
    counts = {t: con.execute(f"SELECT count(*) FROM graph.{t}").fetchone()[0] for t in tables if t != "meta"}
    keys = {}
    for kind, sql in KEYED.items():
        try:
            keys[kind] = {row[0]: LABEL[kind](*row[1:]) for row in con.execute(sql).fetchall()}
        except duckdb.Error:  # a database from before a column existed
            continue
    meta = dict(con.execute("SELECT key, value FROM graph.meta").fetchall()) if "meta" in tables else {}
    return {"built_at": meta.get("built_at"), "scope": meta.get("scope"), "counts": counts, "keys": keys}


def read(db: Path) -> dict | None:
    """The build in `db`: from the database when it can be opened, else from
    its snapshot file, else None (no build here yet)."""
    db = Path(db)
    if db.exists():
        try:
            con = duckdb.connect(str(db), read_only=True)
            try:
                return snapshot(con)
            finally:
                con.close()
        except duckdb.Error:  # held by another process, or not a database we can read
            pass
    path = snapshot_path(db)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except ValueError:
            return None
    return None


@dataclasses.dataclass
class Change:
    kind: str
    added: dict[str, str]
    removed: dict[str, str]

    @staticmethod
    def groups(rows: dict[str, str]) -> list[tuple[str, int]]:
        return sorted(Counter(rows.values()).items(), key=lambda kv: (-kv[1], kv[0]))


@dataclasses.dataclass
class Diff:
    previous: dict | None
    current: dict

    @property
    def counts(self) -> list[tuple[str, int, int]]:
        """(table, before, after) for every table in either build."""
        old = (self.previous or {}).get("counts", {})
        new = self.current["counts"]
        return [(t, old.get(t, 0), new.get(t, 0)) for t in sorted(set(old) | set(new))]

    @property
    def changes(self) -> list[Change]:
        old = (self.previous or {}).get("keys", {})
        out = []
        for kind, rows in self.current["keys"].items():
            if kind not in old:  # nothing to compare with
                continue
            before = old[kind]
            out.append(Change(kind, {k: v for k, v in rows.items() if k not in before},
                              {k: v for k, v in before.items() if k not in rows}))
        return out

    @property
    def unchanged(self) -> bool:
        return (all(b == a for _, b, a in self.counts)
                and not any(c.added or c.removed for c in self.changes))

    def _since(self) -> str:
        p = self.previous or {}
        return f"the build of {p['built_at']}" if p.get("built_at") else "the previous build"

    def summary(self, examples: int = 3) -> list[str]:
        """A few lines for the terminal."""
        if self.previous is None:
            return ["first build here: nothing to compare with yet"]
        if self.unchanged:
            return [f"no change since {self._since()}"]
        lines = [f"since {self._since()}:"]
        for c in self.changes:
            if not (c.added or c.removed):
                continue
            line = f"  {PLURAL[c.kind]} +{len(c.added):,} -{len(c.removed):,}"
            groups = [f"+{_group(*g)}" for g in Change.groups(c.added)]
            groups += [f"-{_group(*g)}" for g in Change.groups(c.removed)]
            line += f"  ({'; '.join(groups[:examples])}{'; ...' if len(groups) > examples else ''})"
            lines.append(line)
        moved = [f"{t} {a - b:+,}" for t, b, a in self.counts if a != b and t not in KEYED]  # keyed: above
        if moved:
            lines.append("  other rows: " + ", ".join(moved))
        return lines

    def markdown(self, db: Path, limit: int = 200) -> str:
        """The whole comparison, for the report file."""
        cur = self.current
        head = [f"# What changed in {Path(db).name}", ""]
        built = f"Built {cur.get('built_at') or '(time not recorded)'}" + (f", scope {cur['scope']}" if cur.get("scope") else "")
        if self.previous is None:
            return "\n".join(head + [built + ". First build here: nothing to compare with yet.", ""])
        prev = self.previous
        head.append(built + f", compared with {self._since()}"
                    + (f" (scope {prev['scope']})" if prev.get("scope") and prev.get("scope") != cur.get("scope") else "")
                    + ("." if not self.unchanged else ". Nothing changed."))
        out = head + ["", "## Rows per table", "", "| table | before | after | change |", "|---|---:|---:|---:|"]
        out += [f"| {t} | {b:,} | {a:,} | {a - b:+,} |" if a != b else f"| {t} | {b:,} | {a:,} | |"
                for t, b, a in self.counts]
        for c in self.changes:
            out += ["", f"## {PLURAL[c.kind].capitalize()}: {len(c.added):,} added, {len(c.removed):,} removed"]
            for word, rows in (("Added", c.added), ("Removed", c.removed)):
                if not rows:
                    continue
                groups = Change.groups(rows)
                out += ["", f"{word}:", ""] + [f"- {_group(*g)}" for g in groups[:limit]]
                if len(groups) > limit:
                    out.append(f"- ... and {len(groups) - limit:,} more")
        return "\n".join(out) + "\n"


def _group(label: str, n: int) -> str:
    return label if n == 1 else f"{label} (x{n:,})"


def record(db: Path, previous: dict | None) -> Diff:
    """Snapshot the build just written to `db`, compare it with `previous`
    (from `read` before the build), and write the snapshot and the report."""
    con = duckdb.connect(str(db), read_only=True)
    try:
        current = snapshot(con)
    finally:
        con.close()
    diff = Diff(previous, current)
    snapshot_path(db).write_text(json.dumps(current, sort_keys=True))
    report_path(db).write_text(diff.markdown(db))
    return diff
