"""Typed CSV event records written by the mission supervisor.

A row is one JSON object flattened to leaf paths: every column name is the JSON
list of keys leading to a value, every cell is the JSON encoding of that value
(small vectors keep their JSON array syntax). Empty means absent, ``null``
means an explicitly absent value. Fields that first appear after the header was
written go to the ``_extra`` column. ``read_records`` restores the objects and
also reads legacy ``.jsonl`` files.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path


def evidence_path(path):
    """The existing file for ``path``: its ``.csv`` twin is preferred to a ``.jsonl`` name."""
    path = Path(path)
    if path.suffix != '.jsonl':
        return path
    alternate = path.with_suffix('.csv')
    if path.exists() and alternate.exists():
        raise ValueError(f'ambiguous evidence formats: {path}')
    return alternate if alternate.exists() else path


def _flatten(row, prefix=()):
    result = {}
    for key, value in row.items():
        if not isinstance(key, str):
            raise ValueError('record keys must be strings')
        path = prefix + (key,)
        if isinstance(value, dict) and value:
            result.update(_flatten(value, path))
        else:
            result[json.dumps(path, separators=(',', ':'))] = value
    return result


def _unflatten(row):
    result = {}
    for column, value in row.items():
        keys = json.loads(column)
        node = result
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return result


def read_records(path):
    source = evidence_path(path)
    if not source.exists():
        return
    with source.open(newline='', encoding='utf-8') as stream:
        if source.suffix == '.jsonl':
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        else:
            for row in csv.DictReader(stream):
                extra = json.loads(row.pop('_extra', '') or '{}')
                values = {key: json.loads(value) for key, value in row.items() if value != ''}
                values.update(extra)
                yield _unflatten(values)


class RecordWriter:
    """Append JSON objects to ``<path>.csv`` (the suffix of ``path`` is replaced)."""

    def __init__(self, path, *, append=False):
        self.path = Path(path).with_suffix('.csv')
        self.columns = None
        if append and self.path.exists():
            with self.path.open(newline='', encoding='utf-8') as source:
                self.columns = next(csv.reader(source), None)
        self.file = self.path.open('a' if append else 'x', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)

    def write_record(self, row):
        flat = _flatten(row)
        if self.columns is None:
            self.columns = list(flat) + ['_extra']
            self.writer.writerow(self.columns)
        extra = {key: value for key, value in flat.items() if key not in self.columns}
        self.writer.writerow([json.dumps(extra, allow_nan=False, separators=(',', ':')) if key == '_extra'
                              else json.dumps(flat[key], allow_nan=False, separators=(',', ':')) if key in flat else ''
                              for key in self.columns])

    def write(self, encoded):
        """Write every JSON line of ``encoded`` as one record."""
        for line in encoded.splitlines():
            if line.strip():
                self.write_record(json.loads(line))
        return len(encoded)

    def flush(self):
        self.file.flush()

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
