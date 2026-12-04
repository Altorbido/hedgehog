"""In-memory dataset store.

Uploaded datasets live in process memory with LRU eviction. That's enough for
a single-user local tool; persistent storage is on the roadmap.
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

import pandas as pd

from hedgehog.fit import FitReport, Objective, fit_dataset
from hedgehog.ingest import SourceInfo


@dataclass
class Dataset:
    id: str
    name: str
    df: pd.DataFrame
    sources: tuple[SourceInfo, ...] = ()
    _fits: dict[str, FitReport] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def has_revenue(self) -> bool:
        return bool(self.df["revenue"].sum() > 0)

    @property
    def summary(self) -> str:
        n_campaigns = self.df.groupby(["platform", "campaign"]).ngroups
        platforms = sorted(self.df["platform"].unique())
        start, end = self.df["date"].min(), self.df["date"].max()
        # Built by hand: "%-d" (no zero padding) isn't portable to Windows.
        first = f"{start:%b} {start.day}" + ("" if start.year == end.year else f", {start.year}")
        last = f"{end:%b} {end.day}, {end.year}"
        return f"{n_campaigns} campaigns · {', '.join(platforms)} · {first} – {last}"

    def fits(self, objective: Objective) -> FitReport:
        """Fit once per objective; later plan tweaks only re-run the allocator."""
        with self._lock:
            if objective not in self._fits:
                self._fits[objective] = fit_dataset(self.df, objective)
            return self._fits[objective]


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
                oldest = next(iter(self._items))
                if oldest == "demo":  # the demo is never evicted
                    self._items.move_to_end(oldest)
                    oldest = next(iter(self._items))
                del self._items[oldest]
        return ds

    def get(self, dataset_id: str) -> Dataset | None:
        with self._lock:
            ds = self._items.get(dataset_id)
            if ds is not None:
                self._items.move_to_end(dataset_id)
            return ds
