"""Drawing a `Trace` as a self-contained HTML page."""

import json
from importlib.resources import files
from pathlib import Path

from .trace import Trace

__all__ = ["render", "write"]

_TEMPLATE = "graph.html"


def _embed(data: object) -> str:
    """`data` as JSON that is safe inside a `<script>` element."""
    return json.dumps(data).replace("</", "<\\/")


def render(trace: Trace, title: str) -> str:
    """The HTML page drawing `trace`.

    The page needs nothing beyond itself: the trace is embedded in it, and it
    is drawn without any external script.

    Args:
        trace (Trace): The trace to draw.
        title (str): What was traced, usually its source text.

    Returns:
        The page, as a string.
    """
    template = files(__package__).joinpath(_TEMPLATE).read_text(encoding="utf-8")
    return template.replace("/*@@TRACE@@*/", _embed(trace.to_json())).replace(
        "/*@@TITLE@@*/", _embed(title)
    )


def write(trace: Trace, title: str, path: Path) -> Path:
    """Write the page drawing `trace` to `path`.

    Args:
        trace (Trace): The trace to draw.
        title (str): What was traced, usually its source text.
        path (Path): Where to write the page.

    Returns:
        `path`.
    """
    path.write_text(render(trace, title), encoding="utf-8")
    return path
