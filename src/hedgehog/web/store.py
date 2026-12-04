"""In-memory datasets for the public demo and try-without-an-account uploads.

Signed-in users' data lives in the database (custom dashboards). These
anonymous datasets are kept in process memory with LRU eviction.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass

import pandas as pd

from hedgehog.fit import FitReport, Objective
from hedgehog.ingest import SourceInfo


@dataclass
class Dataset:
    id: str
    name: str
    df: pd.DataFrame
    sources: tuple[SourceInfo, ...] = ()

    @property
    def has_revenue(self) -> bool:
        return bool(self.df["revenue"].sum() > 0)

    def fits(self, objective: Objective) -> FitReport:
        from hedgehog.web.common import fit_cache

        return fit_cache.get(("memory", self.id, objective), lambda: self.df)


class DatasetStore:
    def __init__(self, capacity: int = 32) -> None:
        self._items: OrderedDict[str, Dataset] = OrderedDict()
        self._capacity = capacity
        self._lock = threading.Lock()

    def add(self, name: str, df: pd.DataFrame, sources: tuple[SourceInfo, ...] = (),
            dataset_id: str | None = None) -> Dataset:
        ds = Dataset(id=dataset_id or uuid.uuid4().hex[:12], name=name, df=df, sources=sources)
        with self._lock:
            self._items[ds.id] = ds
            self._items.move_to_end(ds.id)
            while len(self._items) > self._capacity:
                victim = next((k for k in self._items if k != "demo"), None)
                if victim is None:
                    break
                del self._items[victim]
        return ds

    def get(self, dataset_id: str) -> Dataset | None:
        with self._lock:
            ds = self._items.get(dataset_id)
            if ds is not None:
                self._items.move_to_end(dataset_id)
            return ds
