"""Fitting several texts into one character budget. Imports nothing from the package, so graph.py and agents.py
(which imports graph.py) can both use it."""

TRUNC_NOTE = "\n[… truncated to fit the model's input budget]"


def fit_parts(parts: list[str], budget: int) -> list[str]:
    """Cut the parts to `budget` chars in total, giving each a fair share (share a short part doesn't use flows
    to the longer ones), so a long first part can never push the later ones out entirely."""
    lens = [len(p) for p in parts]
    alloc, remaining, left = [0] * len(parts), list(range(len(parts))), max(0, budget)
    while remaining:
        share = left // len(remaining)
        fits = [i for i in remaining if lens[i] <= share]
        if not fits:
            for i in remaining:
                alloc[i] = share
            break
        for i in fits:
            alloc[i] = lens[i]
            left -= lens[i]
        remaining = [i for i in remaining if i not in fits]
    return [part if len(part) <= cap else part[:max(0, cap - len(TRUNC_NOTE))].rstrip() + TRUNC_NOTE
            for part, cap in zip(parts, alloc, strict=True)]


def fit_sections(sections: list[str], budget: int) -> str:
    """Join sections within `budget` chars, each cut to its fair share; empty ones are left out."""
    parts = [s for s in sections if s]
    return "\n\n".join(fit_parts(parts, budget - 2 * (len(parts) - 1)))
