"""Split large interactive-platform xlsx into smaller parts (same schema, same glob pattern).

Used before `ifactor infer` so tqdm advances per smaller file and a stuck shard is easier to retry.
Does not change `ifactor train` (training reads `labels.jsonl`, not raw xlsx).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from tqdm import tqdm

from interactive_factor.data_io import discover_xlsx_files


def _cell_value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (int, float, bool)):
        return v
    return str(v)


def _write_shard_xlsx(path: Path, header_row: tuple[Any, ...], data_rows: list[tuple[Any, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    ws = wb.create_sheet()
    ws.append([_cell_value(c) for c in header_row])
    for tup in data_rows:
        ws.append([_cell_value(c) for c in tup])
    wb.save(path)


def shard_interactive_xlsx_corpus(
    *,
    data_dir: Path,
    out_dir: Path,
    rows_per_shard: int,
    max_files: int | None = None,
    smallest_first: bool = False,
) -> dict[str, Any]:
    """Copy each matching xlsx into one or more smaller xlsx under ``out_dir`` (mirrors relative paths)."""
    data_dir = data_dir.resolve()
    out_dir = out_dir.resolve()
    if out_dir == data_dir:
        raise ValueError("--out-dir and --data-dir must differ")
    try:
        out_dir.relative_to(data_dir)
    except ValueError:
        pass
    else:
        raise ValueError(
            "--out-dir must not be inside --data-dir (otherwise discovery would mix shards with originals)"
        )
    if rows_per_shard < 500:
        raise ValueError("rows_per_shard too small (min 500); use larger shards for sane xlsx size")

    files = discover_xlsx_files(data_dir)
    if smallest_first:
        files = sorted(files, key=lambda p: p.stat().st_size)
    if max_files is not None:
        files = files[: max(0, int(max_files))]

    total_out = 0
    per_source: list[dict[str, Any]] = []

    for src in tqdm(files, desc="shard sources"):
        rel = src.relative_to(data_dir)
        base_out = out_dir / rel.parent
        stem = src.stem
        suffix = src.suffix

        wb_in = load_workbook(src, read_only=True, data_only=True)
        shard_idx = 0
        buf: list[tuple[Any, ...]] = []
        n_out_here = 0
        try:
            ws = wb_in.active
            rows_it = ws.iter_rows(values_only=True)
            header = next(rows_it)
            if header is None:
                per_source.append({"source": str(rel), "shards": 0, "note": "empty sheet"})
                continue

            for values in rows_it:
                if values is None:
                    continue
                buf.append(tuple(values))
                if len(buf) >= rows_per_shard:
                    shard_idx += 1
                    name = f"{stem}_part{shard_idx:04d}{suffix}"
                    _write_shard_xlsx(base_out / name, header, buf)
                    buf.clear()
                    n_out_here += 1
                    total_out += 1

            if buf:
                shard_idx += 1
                name = f"{stem}_part{shard_idx:04d}{suffix}"
                _write_shard_xlsx(base_out / name, header, buf)
                n_out_here += 1
                total_out += 1
        finally:
            wb_in.close()

        per_source.append({"source": str(rel), "shards": n_out_here})

    summary = {
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "rows_per_shard": int(rows_per_shard),
        "source_files": len(files),
        "wrote_xlsx": total_out,
        "by_source": per_source,
    }
    manifest = out_dir / "_shard_manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["manifest"] = str(manifest)
    return summary
