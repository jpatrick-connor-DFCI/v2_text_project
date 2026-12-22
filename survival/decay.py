"""Incremental time-decayed means over independent patient partitions."""
import numpy as np
import polars as pl


class DecayPool:
    def __init__(self, patients, notes, vectors, types, decay, time_col):
        self.ids = patients
        self.types = types
        self.vectors = vectors
        self.decay = decay
        self.last = None
        self.next = 0
        selected = (notes.filter(pl.col("NOTE_TYPE").is_in(types) & pl.col(time_col).is_not_null())
                    .join(patients.to_frame().with_row_index("_patient"), on="DFCI_MRN")
                    .sort(time_col, maintain_order=True))
        self.days = selected[time_col].to_numpy().astype(float)
        self.rows = selected["EMBEDDING_INDEX"].to_numpy()
        self.groups = (selected["_patient"].to_numpy().astype(np.int64) * len(types)
                       + selected["NOTE_TYPE"].replace_strict(dict(zip(types, range(len(types)))),
                                                             return_dtype=pl.Int64).to_numpy())
        self.early = (selected["NOTE_DATETIME"].cast(pl.String).str.split("-").list.first()
                      .cast(pl.Int64) < 2015).to_numpy()
        n = len(patients) * len(types)
        self.sums = np.zeros((n, vectors.shape[1]))
        self.weights = np.zeros(n)
        self.count = np.zeros(n)
        self.pre = np.zeros(n)

    def advance(self, day):
        if self.last is not None:
            if day < self.last:
                raise ValueError("Landmarks must be chronological")
            factor = np.exp(-self.decay * (day - self.last))
            self.sums *= factor
            self.weights *= factor
        stop = np.searchsorted(self.days, day, side="left")
        for start in range(self.next, stop, 4096):
            s = slice(start, min(start + 4096, stop))
            g = self.groups[s]
            w = np.exp(-self.decay * (day - self.days[s]))
            block = self.vectors[self.rows[s]].astype(np.float32, copy=False)
            weighted = block * w[:, None]
            weighted[np.isnan(weighted)] = 0
            np.add.at(self.sums, g, weighted)
            np.add.at(self.weights, g, w)
            np.add.at(self.count, g, 1)
            np.add.at(self.pre, g, self.early[s])
        self.next, self.last = stop, day

    def frame(self, eligible):
        """Return only eligible histories, retaining missing types as NaN."""
        columns = {"DFCI_MRN": self.ids.filter(eligible)}
        for i, name in enumerate(self.types):
            idx = np.flatnonzero(eligible) * len(self.types) + i
            weight = self.weights[idx]
            values = self.sums[idx] / np.where(weight > 0, weight, 1)[:, None]
            values[self.count[idx] == 0] = np.nan
            if name in ("Imaging", "Pathology"):
                columns[f"PERCENT_{name.upper()}_NOTES_PRE_2015"] = (
                    self.pre[idx] / np.where(self.count[idx], self.count[idx], np.nan))
            for j in range(values.shape[1]):
                columns[f"{name.upper()}_EMBEDDING_{j}"] = values[:, j]
        return pl.DataFrame(columns)
