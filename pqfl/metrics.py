"""Append-only CSV logger used for every benchmark number in the paper."""
from __future__ import annotations

import csv
import os
import threading
import time


class CsvLog:
    def __init__(self, path: str, fields: list[str]):
        self.path = path
        self.fields = ["ts"] + fields
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self._f = open(path, "a", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.fields, extrasaction="ignore")
        if new:
            self._w.writeheader()
            self._f.flush()

    def write(self, **row):
        row.setdefault("ts", f"{time.time():.6f}")
        with self._lock:
            self._w.writerow(row)
            self._f.flush()

    def close(self):
        self._f.close()
