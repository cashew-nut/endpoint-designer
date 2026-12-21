"""What model calls cost: each call's tokens against its limit, the running
total, a hard budget, and an estimate made before any money is spent.

Inside a `metering(meter)` block every model call (llm.call_tool) goes
through the meter:

  before   it reserves the call's worst case (its prompt, plus every output
           token it may use). When that would take the run past the budget,
           the call is not made: the run stops calling the model and finishes
           from the answers it already has (BudgetExceeded).
  after    it records what the server says was used: input and output
           tokens, how many of those were thinking, the stop reason, and the
           cost, then prints one line:

    model extract #12  in 2,431  out 640 of 800 (thinking 512)  80%  stop length  $0.0123  run $4.56 of $50.00

A role whose first 5 calls all run out of tokens before answering is
stopped too, with the reason: those calls cost money and give nothing.

Prices, in USD per million tokens, come from DESIGNER_LLM_PRICE_INPUT and
DESIGNER_LLM_PRICE_OUTPUT (per role too: DESIGNER_LLM_EXTRACT_PRICE_INPUT),
else from PRICES below for Claude models, else from a `cost` the server puts
in its usage (OpenRouter does). A model on this machine (localhost) costs
nothing. With a budget set, a hosted model with no known price is refused
before the first call, since its spend could not be held to the budget.

Each call is also written to <cache>/usage/<time>.jsonl, which a later
`build --estimate` reads to learn how long this model's answers really are.
"""
from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Anthropic list prices, USD per million tokens (input, output), 2026-11.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Characters per token: an estimate (chars / 3.5) for planning, and a
# cautious one (chars / 3) for the budget's worst case.
CHARS_PER_TOKEN = 3.5
CHARS_PER_TOKEN_CAUTIOUS = 3.0
# A role is stopped when this many calls in a row ran out of tokens before
# any call of that role answered.
TRUNCATED_STOP = 5
NEAR_LIMIT = 0.9


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Usage:
    """What one call used, as the server reported it."""
    limit: int = 0  # max output tokens asked for
    input: int = 0
    output: int = 0
    thinking: int = 0  # part of `output`
    cached_input: int = 0
    stop: str = ""
    cost: float | None = None  # USD, when the server says
    reported: bool = False  # the server sent a usage block
    timeouts: int = 0  # requests that timed out (may be billed, unseen)

    @property
    def share(self) -> float:
        return self.output / self.limit if self.limit else 0.0

    @property
    def ran_out(self) -> bool:
        return self.stop in ("length", "max_tokens")


def read_usage(resp: dict, provider: str, usage: Usage) -> None:
    """Fill `usage` from a reply, on either wire."""
    u = resp.get("usage") or {}
    if provider == "anthropic":
        usage.input = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0)
        usage.cached_input = int(u.get("cache_read_input_tokens") or 0)
        usage.input += usage.cached_input
        usage.output = int(u.get("output_tokens") or 0)
        usage.stop = str(resp.get("stop_reason") or "")
        # Thinking blocks are counted in output_tokens; Anthropic doesn't split them out.
        usage.thinking = sum(math.ceil(len(b.get("thinking") or "") / CHARS_PER_TOKEN)
                             for b in resp.get("content") or [] if b.get("type") == "thinking")
    else:
        usage.input = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        usage.output = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        details = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
        usage.thinking = int(details.get("reasoning_tokens") or 0)
        usage.cached_input = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        choice = (resp.get("choices") or [{}])[0]
        usage.stop = str(choice.get("finish_reason") or "")
        if not usage.thinking:  # servers that return the thinking text but don't count it
            msg = choice.get("message") or {}
            text = msg.get("reasoning_content") or msg.get("reasoning") or ""
            usage.thinking = min(usage.output or 10**9, math.ceil(len(text) / CHARS_PER_TOKEN)) if text else 0
    if isinstance(u.get("cost"), (int, float)):
        usage.cost = float(u["cost"])
    usage.reported = bool(u)


def tokens(chars: int, cautious: bool = False) -> int:
    return math.ceil(chars / (CHARS_PER_TOKEN_CAUTIOUS if cautious else CHARS_PER_TOKEN))


def price_for(cfg, env: dict[str, str] | None = None) -> tuple[float, float] | None:
    """(input, output) USD per million tokens for a role's model, or None
    when unknown. Free for a model on this machine."""
    from . import llm

    e = llm.settings_env(env)
    r = cfg.role.upper()

    def get(name: str) -> str:
        return (e.get(f"DESIGNER_LLM_{r}_{name}") or e.get(f"DESIGNER_LLM_{name}") or "").strip()

    pin, pout = get("PRICE_INPUT"), get("PRICE_OUTPUT")
    if pin or pout:
        try:
            return float(pin or 0), float(pout or 0)
        except ValueError as exc:
            raise llm.LLMError(f"DESIGNER_LLM_PRICE_INPUT/OUTPUT must be numbers (USD per million tokens), "
                               f"not {pin!r}/{pout!r}") from exc
    if cfg.is_local:
        return 0.0, 0.0
    return PRICES.get(cfg.model)


def money(x: float | None) -> str:
    if x is None:
        return "$?"
    return f"${x:,.4f}" if x < 0.1 else f"${x:,.2f}"


@dataclass
class RoleTally:
    model: str = ""
    calls: int = 0
    answered: int = 0
    ran_out: int = 0
    near_limit: int = 0
    failed: int = 0
    input: int = 0
    output: int = 0
    thinking: int = 0
    cost: float = 0.0
    unpriced: int = 0  # calls whose cost isn't known
    peak_share: float = 0.0
    truncated_run: int = 0  # calls in a row that ran out, before any answer


@dataclass
class Meter:
    """One command's model spend. Thread-safe: calls run several at a time."""
    budget: float | None = None
    log: Callable[[str], None] = lambda _m: None
    ledger: Path | None = None
    every_call: bool = True
    env: dict[str, str] | None = None
    on_call: Callable[[], None] | None = None  # after each call, answered or not: a progress bar
    spent: float = 0.0
    reserved: float = 0.0
    stopped: str = ""  # why the run stopped calling models, once it has
    roles: dict[str, RoleTally] = field(default_factory=dict)
    halted: dict[str, str] = field(default_factory=dict)  # role -> why it was stopped
    _n: int = 0

    def __post_init__(self):
        self._lock = threading.Lock()
        self._prices: dict[tuple[str, str, str], tuple[float, float] | None] = {}
        if self.ledger is not None:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)

    # ── before a call ────────────────────────────────────────────────────

    def price(self, cfg) -> tuple[float, float] | None:
        key = (cfg.role, cfg.model, cfg.base_url)
        if key not in self._prices:
            self._prices[key] = price_for(cfg, self.env)
        return self._prices[key]

    def check(self, cfgs) -> None:
        """Before a run with a budget: every hosted model must have a price."""
        from . import llm

        if self.budget is None:
            return
        for cfg in cfgs:
            if cfg is not None and not cfg.is_rules and self.price(cfg) is None:
                raise llm.LLMError(
                    f"no price for {cfg.model} ({cfg.role}), so a budget can't be kept: set "
                    "DESIGNER_LLM_PRICE_INPUT and DESIGNER_LLM_PRICE_OUTPUT (USD per million tokens) "
                    "in .env, from your provider's price list")

    def worst(self, cfg, chars: int, max_tokens: int) -> float:
        p = self.price(cfg) or (0.0, 0.0)
        return (tokens(chars, cautious=True) * p[0] + max_tokens * p[1]) / 1e6

    def reserve(self, cfg, chars: int, max_tokens: int) -> float:
        """Hold the call's worst case against the budget, or raise
        BudgetExceeded (and stop the run's calls) when it doesn't fit."""
        w = self.worst(cfg, chars, max_tokens)
        with self._lock:
            if self.stopped:
                raise BudgetExceeded(self.stopped)
            if cfg.role in self.halted:
                raise BudgetExceeded(self.halted[cfg.role])
            if self.budget is not None and self.spent + self.reserved + w > self.budget:
                self.stopped = (f"budget reached: {money(self.spent)} spent of {money(self.budget)}, and the next "
                                f"{cfg.role} call could cost up to {money(w)}")
                self.log(f"STOP {self.stopped}. No more model calls in this run; it finishes from the answers "
                         "it has.")
                raise BudgetExceeded(self.stopped)
            self.reserved += w
        return w

    # ── after a call ─────────────────────────────────────────────────────

    def settle(self, cfg, reserved: float, usage: Usage, *, ok: bool, error: str = "") -> None:
        p = self.price(cfg)
        if usage.cost is not None:
            cost: float | None = usage.cost
        elif usage.reported and p is not None:
            cost = (usage.input * p[0] + usage.output * p[1]) / 1e6
        elif not usage.reported and usage.timeouts:
            cost = reserved * usage.timeouts  # timed out: may be billed, so count the worst case
        elif not usage.reported:
            cost = 0.0  # refused before it ran (an error status): not billed
        else:
            cost = None
        with self._lock:
            self.reserved = max(0.0, self.reserved - reserved)
            self.spent += cost or 0.0
            self._n += 1
            n = self._n
            t = self.roles.setdefault(cfg.role, RoleTally(model=cfg.model))
            t.calls += 1
            t.input += usage.input
            t.output += usage.output
            t.thinking += usage.thinking
            t.cost += cost or 0.0
            t.unpriced += cost is None
            t.peak_share = max(t.peak_share, usage.share)
            t.near_limit += usage.share >= NEAR_LIMIT
            if ok:
                t.answered += 1
                t.truncated_run = 0
            else:
                t.failed += 1
            if usage.ran_out and not ok:
                t.ran_out += 1
                t.truncated_run += 1
                if not t.answered and t.truncated_run >= TRUNCATED_STOP and cfg.role not in self.halted:
                    self.halted[cfg.role] = (
                        f"{cfg.role}: the first {t.truncated_run} calls all ran out of tokens before answering "
                        f"(the last used {usage.output} of {usage.limit}, {usage.thinking} of them thinking). "
                        + thinking_hint(usage))
                    self.log(f"STOP {self.halted[cfg.role]} No more {cfg.role} calls in this run.")
            spent = self.spent
        if self.every_call and (usage.reported or error):
            self.log(self._line(cfg, n, usage, cost, spent, error))
        if self.on_call is not None:
            self.on_call()
        if self.ledger is not None:
            rec = {"t": round(time.time(), 1), "role": cfg.role, "model": cfg.model, "ok": ok, "cost": cost,
                   **{k: v for k, v in asdict(usage).items() if k != "reported"}}
            with self._lock, self.ledger.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def _line(self, cfg, n, u: Usage, cost, spent, error) -> str:
        think = f" (thinking {u.thinking:,})" if u.thinking else ""
        flag = "  LIMIT" if u.ran_out else ("  near limit" if u.share >= NEAR_LIMIT else "")
        cap = f" of {money(self.budget)}" if self.budget is not None else ""
        tail = f"  failed: {error[:120]}" if error else ""
        return (f"model {cfg.role} #{n}  in {u.input:,}  out {u.output:,} of {u.limit:,}{think}  {u.share:.0%}"
                f"{flag}  stop {u.stop or '-'}  {money(cost)}  run {money(spent)}{cap}{tail}")

    # ── at the end ───────────────────────────────────────────────────────

    def summary(self) -> list[str]:
        out = []
        for role, t in self.roles.items():
            unpriced = f" (+{t.unpriced} calls unpriced)" if t.unpriced else ""
            out.append(f"model {role} ({t.model}): {t.calls:,} calls, {t.answered:,} answered, "
                       f"{t.ran_out:,} ran out of tokens, {t.near_limit:,} within 10% of their limit "
                       f"(peak {t.peak_share:.0%}); in {t.input:,}, out {t.output:,} (thinking {t.thinking:,}) "
                       f"tokens; {money(t.cost)}{unpriced}")
        if self.roles:
            cap = f" of a {money(self.budget)} budget" if self.budget is not None else ""
            out.append(f"model spend this run: {money(self.spent)}{cap}")
        return out


def thinking_hint(u: Usage) -> str:
    if u.thinking:
        return ("It is a thinking model: set DESIGNER_LLM_THINKING=off to ask the server to answer without "
                "thinking, or DESIGNER_LLM_THINKING=4000 to give each call that many more tokens to think in.")
    return "Raise its limit with DESIGNER_LLM_THINKING=<extra tokens per call>."


_active: Meter | None = None


@contextlib.contextmanager
def metering(meter: Meter) -> Iterator[Meter]:
    """Every model call inside this block goes through `meter`."""
    global _active
    outer, _active = _active, meter
    try:
        yield meter
    finally:
        _active = outer


def active() -> Meter | None:
    return _active


# ── estimate before a run ─────────────────────────────────────────────────


@dataclass
class Planned:
    calls: int = 0
    input: int = 0  # tokens, estimated from characters
    limit: int = 0  # sum of every call's output limit


@dataclass
class Estimate:
    """The model calls a build would make: counted, not sent (`build --estimate`)."""
    roles: dict[str, Planned] = field(default_factory=dict)
    cfgs: dict[str, object] = field(default_factory=dict)
    cached: int = 0  # asks already answered in the cache (free)
    _seen: set = field(default_factory=set)

    def __post_init__(self):
        self._lock = threading.Lock()

    def add(self, cfg, key: str, chars: int, max_tokens: int) -> None:
        with self._lock:
            if key in self._seen:
                return
            self._seen.add(key)
            self.cfgs[cfg.role] = cfg
            p = self.roles.setdefault(cfg.role, Planned())
            p.calls += 1
            p.input += tokens(chars)
            p.limit += max_tokens

    def hit(self, key: str) -> None:
        with self._lock:
            if key not in self._seen:
                self._seen.add(key)
                self.cached += 1

    def report(self, budget: float | None, history: dict[tuple[str, str], float], env=None) -> tuple[list[str], bool]:
        """Lines to print, and whether the likely cost fits the budget.
        `history`: (role, model) -> the share of its output limit this model
        really used in earlier runs (from the usage ledgers)."""
        lines, likely_total, worst_total, known = [], 0.0, 0.0, True
        for role, p in self.roles.items():
            cfg = self.cfgs[role]
            price = price_for(cfg, env)
            share = history.get((role, cfg.model))
            used = share if share is not None else 0.5
            out_likely = int(p.limit * used)
            basis = (f"{used:.0%} of each limit, as this model used in earlier runs" if share is not None
                     else "a guess of half of each limit; a short paid run with --budget teaches it the real share")
            if price is None:
                known = False
                cost = "no price: set DESIGNER_LLM_PRICE_INPUT/OUTPUT"
            else:
                likely = (p.input * price[0] + out_likely * price[1]) / 1e6
                worst = (p.input * price[0] + p.limit * price[1]) / 1e6
                likely_total += likely
                worst_total += worst
                cost = f"likely {money(likely)}, at most {money(worst)}"
            lines.append(f"{role} ({cfg.model}): {p.calls:,} calls; in ~{p.input:,} tokens, out up to "
                         f"{p.limit:,} (likely ~{out_likely:,}: {basis}); {cost}")
        if self.cached:
            lines.append(f"{self.cached:,} more asks are answered in the cache already: free")
        if not self.roles:
            lines.append("no model calls to make: every answer is cached, or no model is configured")
        fits = True
        if known and self.roles:
            lines.append(f"total: likely {money(likely_total)}, at most {money(worst_total)} if every reply used its "
                         "whole limit")
            if budget is not None:
                fits = likely_total <= budget
                lines.append(f"budget {money(budget)}: "
                             + ("the worst case fits" if worst_total <= budget else
                                "the likely cost fits; the cap stops the run if replies run long" if fits else
                                "the likely cost does NOT fit; the cap would stop the run part way"))
        return lines, fits


def history(cache_root: Path) -> dict[tuple[str, str], float]:
    """(role, model) -> the share of its output limit the model used, over
    the answered calls in earlier runs' usage ledgers."""
    used: dict[tuple[str, str], list[int]] = {}
    for f in sorted((cache_root / "usage").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            with contextlib.suppress(ValueError, KeyError, TypeError):
                r = json.loads(line)
                if r.get("ok") and r.get("limit"):
                    acc = used.setdefault((r["role"], r["model"]), [0, 0])
                    acc[0] += int(r["output"])
                    acc[1] += int(r["limit"])
    return {k: o / lim for k, (o, lim) in used.items() if lim}
