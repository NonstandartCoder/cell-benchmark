"""Leaderboard scaffold: protocol first, numbers only from real runs.

The leaderboard is generated from results CSVs, never hand-edited. Full
training runs do not exist yet (GPU access pending), so by default it renders
the scaffold: the exact columns, their directions and the run statuses that
will fill them. Proof-run artifacts exist but are deliberately excluded from
the default view — they are smoke tests of executability with a tiny
optimization budget and one seed, not a ranking. ``--include-proof`` opts in
and labels those rows explicitly as ``proof``.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "configs" / "leaderboard.yaml"


def load_config(path: str | Path | dict | None = None) -> dict:
    if isinstance(path, dict):
        return path
    path = Path(path) if path is not None else DEFAULT_CONFIG
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _collect_source_frames(results_dir: Path, config: dict, include_proof: bool) -> list[pd.DataFrame]:
    frames = []
    for source in config.get("sources", []):
        status = source.get("status", "full")
        if status == "proof" and not include_proof:
            continue
        for path in sorted(results_dir.glob(source["pattern"])):
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            if frame.empty:
                continue
            frame = frame.copy()
            frame["run_status"] = status
            frame["source_file"] = path.name
            frames.append(frame)
    return frames


def build_leaderboard(results_dir: str | Path, config: dict, include_proof: bool = False) -> pd.DataFrame:
    """Combine available run summaries into one leaderboard table."""
    results_dir = Path(results_dir)
    frames = _collect_source_frames(results_dir, config, include_proof)
    columns = [column["key"] for column in config.get("columns", [])]
    if not frames:
        return pd.DataFrame(columns=columns + ["run_status"])
    combined = pd.concat(frames, ignore_index=True, sort=False)
    if "model" not in combined.columns:
        return pd.DataFrame(columns=columns + ["run_status"])
    keep = ["dataset", "model", "run_status"] + [column for column in columns if column in combined.columns]
    keep = list(dict.fromkeys(keep))
    leaderboard = combined[keep].copy()
    for column in config.get("columns", []):
        if column["key"] not in leaderboard.columns:
            leaderboard[column["key"]] = float("nan")
    return leaderboard


def _markdown_table(frame: pd.DataFrame, formats: dict[str, str]) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for column, value in zip(columns, row):
            if isinstance(value, float):
                cells.append("—" if value != value else f"{value:{formats.get(column, '.4f')}}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_leaderboard_markdown(
    results_dir: str | Path,
    config: dict | None = None,
    include_proof: bool = False,
) -> str:
    """Render the leaderboard markdown, scaffold included."""
    config = config or load_config()
    leaderboard = build_leaderboard(results_dir, config, include_proof)
    title = config.get("title", "Cell Dynamics Benchmark — leaderboard")
    formats = {column["key"]: column.get("format", ".4f") for column in config.get("columns", [])}
    column_titles = {column["key"]: column["title"] for column in config.get("columns", [])}
    has_identity = "dataset" in leaderboard.columns and "model" in leaderboard.columns

    header = [f"# {title}", ""]
    header.append(config.get("protocol_note", ""))
    header.append("")

    if leaderboard.empty:
        header.append(config.get("pending_note", "Полные прогоны ожидают доступа к GPU; пока лидерборд пуст."))
        header.append("")
        header.append("Колонки, которые появятся после полных прогонов:")
        for column in config.get("columns", []):
            marker = {"lower_is_better": "↓", "higher_is_better": "↑", "closer_to_nominal_is_better": "↔", "context": "·"}.get(
                column.get("direction"), "·"
            )
            title = column["title"]
            if marker not in title:
                title = f"{title} ({marker})"
            header.append(f"- **{title}** — {column.get('description', '')}")
        header.append("")
        return "\n".join(header)

    rows = []
    if has_identity:
        ordered = leaderboard.sort_values(["dataset", "model"]).rename(columns=column_titles)
        rows.append(_markdown_table(ordered, {column_titles.get(key, key): value for key, value in formats.items()}))
    body = "\n\n".join(rows)
    footer = ["", f"Сгенерировано: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · статусы прогонов: "
              f"{sorted(set(leaderboard['run_status'])) if 'run_status' in leaderboard else []}"]
    return "\n".join(header) + body + "\n" + "\n".join(footer)


def generate_leaderboard(
    results_dir: str | Path,
    config_path: str | Path | None = None,
    include_proof: bool = False,
) -> Path:
    """Write leaderboard.md and leaderboard.csv into the results directory."""
    results_dir = Path(results_dir)
    config = load_config(config_path)
    markdown = render_leaderboard_markdown(results_dir, config, include_proof)
    destination = results_dir / "leaderboard.md"
    destination.write_text(markdown, encoding="utf-8")
    leaderboard = build_leaderboard(results_dir, config, include_proof)
    leaderboard.to_csv(results_dir / "leaderboard.csv", index=False)
    return destination
