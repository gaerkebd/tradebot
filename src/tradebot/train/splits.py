"""Purged walk-forward splits with a held-out vault.

  |---- train (24m) ----|e|-- val (3m) --|e|-- test (3m) --|        roll forward 3m ...   | VAULT (12m) |
e = embargo sessions dropped between blocks. Labels never cross a session close, so with an
embargo of >= 1 session no training label window can overlap validation or test bars.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


def add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, 1)


@dataclass(frozen=True)
class Fold:
    k: int
    train: tuple[date, date]  # [start, end) by session date
    val: tuple[date, date]
    test: tuple[date, date]


def make_folds(all_sessions: list[date], sp) -> tuple[list[Fold], date]:
    """Return folds over the development period and the first session of the vault."""
    ss = sorted(all_sessions)
    first, last = ss[0], ss[-1]
    vault_start = add_months(date(last.year, last.month, 1), -(sp.vault_months - 1)) if sp.vault_months else add_months(last, 1)
    dev = [s for s in ss if s < vault_start]
    folds: list[Fold] = []
    a = date(first.year, first.month, 1)
    k = 0
    while True:
        tr_end = add_months(a, sp.train_months)
        va_end = add_months(tr_end, sp.val_months)
        te_end = add_months(va_end, sp.test_months)
        if te_end > vault_start:
            break
        tr = _embargo((a, tr_end), dev, sp.embargo_sessions)
        va = _embargo((tr_end, va_end), dev, sp.embargo_sessions)
        folds.append(Fold(k, tr, va, (va_end, te_end)))
        k += 1
        a = add_months(a, sp.step_months)
    return folds, vault_start


def _embargo(rng: tuple[date, date], sessions: list[date], n: int) -> tuple[date, date]:
    """Shorten [start, end) by dropping its last n sessions."""
    inside = [s for s in sessions if rng[0] <= s < rng[1]]
    if n <= 0 or len(inside) <= n:
        return rng
    return (rng[0], inside[-n])
