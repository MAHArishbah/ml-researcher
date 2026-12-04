"""Which of the user's own files a reply cites, for the Sources panel under each reply.

Briefs cite notes as "(3routestoFisher.pdf)" and code as "train.py :: fit". cited() finds every indexed file
name that occurs in a reply (local string matching, no model calls); the panel then offers each file for
download and shows the passages the researchers actually read from it (kept for the latest research turn).
"""
import re
from collections import defaultdict
from pathlib import PurePath

MIN_NAME = 5                         # ignore very short names ("a.py") that would match by accident


def name_index(paths) -> dict:
    """file name -> [paths], for every indexed file (two folders may hold the same name)."""
    out = defaultdict(list)
    for p in paths:
        name = PurePath(p).name
        if len(name) >= MIN_NAME and "." in name:
            out[name].append(p)
    return dict(out)


def cited(text: str, names: dict) -> list:
    """[(name, [paths])] of indexed files named in text, in order of first mention. A name must stand alone:
    "model.py" doesn't match inside "my_model.py"."""
    found = []
    for name, paths in names.items():
        m = re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", text)
        if m:
            found.append((m.start(), name, paths))
    return [(name, paths) for _, name, paths in sorted(found)]


def passages(hits: list, paths: list) -> list:
    """The passages (from this turn's source_hits) that came from these files, each passage once."""
    seen, out = set(), []
    for h in hits or []:
        key = (h.get("path"), h.get("chunk"), h.get("line"))
        if h.get("path") in paths and key not in seen:
            seen.add(key)
            out.append(h)
    return out
