"""Parquet I/O helpers: atomic writes, schema metadata, typed arrays."""
from __future__ import annotations

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TZ = "Asia/Bangkok"


def write_table_atomic(
    table: pa.Table,
    path: str | Path,
    compression: str = "zstd",
    row_group_size: int | None = None,
    metadata: dict | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if metadata:
        md = dict(table.schema.metadata or {})
        for k, v in metadata.items():
            md[k.encode("utf-8") if isinstance(k, str) else k] = (
                v.encode("utf-8") if isinstance(v, str) else v
            )
        table = table.replace_schema_metadata(md)
    tmp = path.parent / (path.name + ".tmp")
    pq.write_table(table, tmp, compression=compression, row_group_size=row_group_size)
    os.replace(tmp, path)
    return path


def write_dataframe_atomic(
    df,
    path: str | Path,
    schema: pa.Schema | None = None,
    compression: str = "zstd",
    row_group_size: int | None = None,
    metadata: dict | None = None,
) -> Path:
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    return write_table_atomic(
        table,
        path,
        compression=compression,
        row_group_size=row_group_size,
        metadata=metadata,
    )


def table_from_arrays(data: dict, schema: pa.Schema) -> pa.Table:
    """Build a pyarrow Table from numpy arrays / arrow arrays following schema order."""
    arrays = []
    for field in schema:
        v = data[field.name]
        if isinstance(v, pa.Array):
            arrays.append(v)
        else:
            arrays.append(pa.array(v, type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def assume_bangkok(naive_ts_array: pa.Array) -> pa.Array:
    """Attach Asia/Bangkok timezone to naive wall-clock timestamps (no shift)."""
    return pa.compute.assume_timezone(naive_ts_array, TZ)
