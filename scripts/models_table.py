"""Generate the README catalogue and the per-build checks in docs/models.md from verified.py.

uv run python scripts/models_table.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from ippon import names
from ippon.verified import MODELS

START, END = "<!-- builds: scripts/models_table.py -->", "<!-- /builds -->"


def catalogue() -> str:
    """Show what a bare family name downloads, with its creator's page and the inputs that build reads, in a table
    for each group of models by what they read (names.group)."""
    rows: list[str] = []
    heading = ""
    for family, builds in names.families().items():
        chosen = names.recommended(builds)
        if chosen is None:
            raise SystemExit(f"{family} has no default build for the README")
        named = chosen[0]
        model = named.entry
        if names.group(model) != heading:
            heading = names.group(model)
            rows += [*([""] if rows else []), f"#### {heading}", ""]
            rows += [
                "| Model | Pull | Inputs | Creator | Parameters | Download | Licence |",
                "|---|---|---|---|---:|---:|---|",
            ]
        repo = model.builds[0].load.partition("@")[0]
        weights = f"{named.size:.1f} GB"
        if named.build.resident is not None:
            weights += f" ({named.resident:.1f} GB resident)"
        elif named.form != "full":
            weights += f" ({named.form})"
        rows.append(
            f"| [{model.name}](https://huggingface.co/{repo}) | `{family}` | {', '.join(named.reads)} "
            f"| {model.creator} | {model.parameters} | {weights} | {model.licence} |"
        )
    return "\n".join(rows)


def table() -> str:
    """A section per model, so that each has its own link (docs/models.md#d1-2b): how to pull it, where its creator
    publishes it, its licence, and every build with what was checked of it."""
    sections = []
    for model in MODELS:
        first = model.builds[0]
        family, repo = first.name.partition(":")[0], first.load.partition("@")[0]
        rows = [f"| `{b.load}` | {b.weights} | {b.answers} |" for b in model.builds]
        sections.append(
            f"### {model.name}\n\n"
            f"`ippon pull {family}` downloads the build that `ippon pull --list` stars. Its creator publishes it at\n"
            f"[{repo}](https://huggingface.co/{repo}), and its licence is {model.licence}.\n\n"
            "| Load | Weights | Checked |\n|---|---:|---|\n" + "\n".join(rows)
        )
    return "\n\n".join(sections)


def write(path: Path, content: str) -> None:
    head, _, rest = path.read_text().partition(START)
    _, end, tail = rest.partition(END)
    if not end:
        raise SystemExit(f"{path}: missing {START} ... {END} block")
    path.write_text(f"{head}{START}\n{content}\n{END}{tail}")


if __name__ == "__main__":
    for target in sys.argv[1:] or ["docs/models.md", "README.md"]:
        path = Path(target)
        write(path, catalogue() if path.name == "README.md" else table())
