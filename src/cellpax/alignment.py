"""Alignments: maps that bring one dataset's cells into another's feature space.

:func:`~cellpax.join_datasets` and :meth:`~cellpax.FeatureTable.realign` take any
:class:`Alignment`. The table does the bookkeeping (unit factors, per-feature
transforms, which cells are fitted on, ids, saving), so an alignment only ever sees
finite numeric matrices, one per dataset, and returns a :class:`FittedAlignment` that
maps any cell of any of those datasets, including ones it was not fitted on.

Built in:

- :class:`Coral` matches each dataset's overall mean and covariance to the reference's.
- :class:`AnchoredCoral` does it from within-group statistics of groups the datasets
  share, and uses the groups' means to fix the rotation covariance matching leaves free.
- :class:`Precomputed` takes coordinates made elsewhere.

Anything else, a trained autoencoder say, is a pair of small subclasses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl

_FITTED_KINDS: dict[str, type["FittedAlignment"]] = {}


class FittedAlignment(ABC):
    """A fitted map from each dataset's features into one shared space.

    Subclasses implement :meth:`transform`. To be saved with a table they also set
    ``kind`` (a unique name, which registers the class for loading) and implement
    :meth:`to_state` and :meth:`from_state`; without those a table still saves, but
    after a reload it can no longer bring in new cells with ``harmonize``. A subclass
    of a class with a ``kind`` needs its own.

    Attributes
    ----------
    kind : str or None
        Name the class is registered under for loading.
    columns : list of str
        Output column names, in the order :meth:`transform` returns them.
    """

    kind: ClassVar[str | None] = None
    columns: list[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        kind = cls.__dict__.get("kind")
        if kind is not None:
            _FITTED_KINDS[kind] = cls

    @abstractmethod
    def transform(self, X: np.ndarray, dataset: str) -> np.ndarray:
        """Map cells of one dataset into the shared space.

        Parameters
        ----------
        X : numpy.ndarray
            ``(n_cells, n_features)`` in the column order the fit saw.
        dataset : str
            Which dataset the cells come from.

        Returns
        -------
        numpy.ndarray
            ``(n_cells, len(columns))``.
        """

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """What to save: JSON-safe settings, and named numeric arrays of any shape.

        Arrays come back in the same shape as ``float64``.

        Returns
        -------
        tuple of (dict, dict)
            Settings and arrays, as :meth:`from_state` takes them.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot be saved")

    @classmethod
    def from_state(
        cls, meta: dict[str, Any], arrays: dict[str, np.ndarray]
    ) -> "FittedAlignment":
        """Rebuild from :meth:`to_state` output.

        Parameters
        ----------
        meta : dict
            Settings.
        arrays : dict of str to numpy.ndarray
            Arrays.

        Returns
        -------
        FittedAlignment
            The rebuilt map.
        """
        raise NotImplementedError(f"{cls.__name__} cannot be loaded")


class Alignment(ABC):
    """Settings for an alignment; :meth:`fit` does the work.

    Attributes
    ----------
    output : {'features', 'latent'}
        ``'features'``: the result has the same columns, in the reference dataset's
        units, so it can be plotted, named from, and fitted once per direction
        (``symmetric=True``). ``'latent'``: the result has columns of its own, which
        become the joined table's features; the originals stay as plain columns. Latent
        axes carry their own scale, so that table does not standardise them by default
        (it would blow an axis the model left unused up into noise).
    """

    output: ClassVar[Literal["features", "latent"]] = "features"

    @abstractmethod
    def fit(
        self,
        X: Mapping[str, np.ndarray],
        columns: Sequence[str],
        *,
        reference: str,
        strata: Mapping[str, np.ndarray] | None = None,
    ) -> FittedAlignment:
        """Fit the map on each dataset's fit cells.

        Parameters
        ----------
        X : mapping of str to numpy.ndarray
            Dataset name to ``(n_cells, n_features)``: that dataset's fit cells only,
            finite, unit factors and per-feature transforms already applied.
        columns : sequence of str
            Feature names, in column order.
        reference : str
            The dataset whose space the others are mapped into. With ``symmetric=True``
            the alignment is fitted once per dataset, each in turn the reference.
        strata : mapping of str to numpy.ndarray, optional
            Dataset name to one label per row of ``X`` (``None`` where a cell has none).
            The same label means the same kind of cell in every dataset.

        Returns
        -------
        FittedAlignment
            The fitted map.
        """


# --------------------------------------------------------------------------- #
# linear maps
# --------------------------------------------------------------------------- #


@dataclass
class _Map:
    """One dataset's part of a linear alignment: centre, rotate, re-centre."""

    center: np.ndarray | None = None  # None: unchanged (the reference itself)
    matrix: np.ndarray | None = None
    offset: np.ndarray | None = None
    # Only set on maps saved when the output was clipped too, so that harmonize still
    # reproduces the values stored with them. New fits clip their statistics only.
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.lower is not None:
            X = np.clip(X, self.lower, self.upper)
        if self.matrix is None:
            return X
        return (X - self.center) @ self.matrix + self.offset


@dataclass
class LinearAlignment(FittedAlignment):
    """What :class:`Coral` and :class:`AnchoredCoral` fit: one linear map per dataset.

    Attributes
    ----------
    columns : list of str
        Feature names, the same in and out.
    reference : str
        Dataset the others were mapped into. Its own cells are unchanged.
    maps : dict
        The map of each dataset.
    info : dict
        What the fit used; see :meth:`table`.
    """

    kind: ClassVar[str | None] = "linear"

    columns: list[str]
    reference: str
    maps: dict[str, _Map]
    info: dict[str, Any] = field(default_factory=dict)

    def transform(self, X: np.ndarray, dataset: str) -> np.ndarray:
        """Map cells of one dataset into the reference's units.

        Parameters
        ----------
        X : numpy.ndarray
            ``(n_cells, n_features)`` in :attr:`columns` order.
        dataset : str
            Which dataset the cells come from.

        Returns
        -------
        numpy.ndarray
            The same shape.
        """
        if dataset not in self.maps:
            raise KeyError(f"unknown dataset {dataset!r}; fitted: {list(self.maps)}")
        return self.maps[dataset](X)

    def table(self) -> pl.DataFrame:
        """The anchor groups the fit used, one row each.

        Returns
        -------
        polars.DataFrame
            Group, its weight, and per dataset its cell count and the share trimmed
            from its statistics. A high ``trimmed_*`` means that dataset's group is
            mixed. Empty for an alignment without anchors.
        """
        return pl.DataFrame(self.info.get("groups", {}))

    def to_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Settings and arrays to save.

        Returns
        -------
        tuple of (dict, dict)
            As :meth:`from_state` takes them.
        """
        arrays = {
            f"{i}/{name}": value
            for i, m in enumerate(self.maps.values())
            for name, value in vars(m).items()
            if value is not None
        }
        meta = {
            "columns": list(self.columns),
            "reference": self.reference,
            "datasets": list(self.maps),
            "info": self.info,
        }
        return meta, arrays

    @classmethod
    def from_state(
        cls, meta: dict[str, Any], arrays: dict[str, np.ndarray]
    ) -> "LinearAlignment":
        """Rebuild from :meth:`to_state` output.

        Parameters
        ----------
        meta : dict
            Settings.
        arrays : dict of str to numpy.ndarray
            Arrays.

        Returns
        -------
        LinearAlignment
            The rebuilt map.
        """
        names = ("lower", "upper", "center", "matrix", "offset")
        maps = {
            d: _Map(**{k: arrays.get(f"{i}/{k}") for k in names})
            for i, d in enumerate(meta["datasets"])
        }
        return cls(list(meta["columns"]), meta["reference"], maps, meta["info"])


def _symmetric_power(c: np.ndarray, power: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(c)
    return (vectors * np.clip(values, 1e-12, None) ** power) @ vectors.T


def _spread_and_correlation(
    cov: np.ndarray, x: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(sd, correlation)`` of ``cov``, with ``eps`` on the correlation's diagonal.

    Powers are taken of the correlation, not of ``cov``, so the features' units cannot
    matter. A feature that does not vary has an ``sd`` of exactly 0 and correlates with
    nothing; "does not vary" is judged against its spread and size over all of ``x``.
    """
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    sd = np.where(sd > 1e-6 * x.std(0) + 1e-12 * np.abs(x).max(0), sd, 0.0)
    unit = np.where(sd > 0, sd, 1.0)
    corr = cov / unit / unit[:, None]
    flat = sd == 0
    corr[flat, :] = corr[:, flat] = 0
    np.fill_diagonal(corr, 1 + eps)
    return sd, corr


def _paired_scales(own: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scales to divide by and multiply back, equal where either is unknown.

    A feature that does not vary in one dataset's fit cells says nothing about the
    ratio of spreads, so it is shifted but not stretched.
    """
    own_scale = np.where(own > 0, own, np.where(ref > 0, ref, 1.0))
    return own_scale, np.where(ref > 0, ref, own_scale)


def _nearest_rotation(c: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(c)
    return u @ vt


def _core(x: np.ndarray, trim: float | None) -> np.ndarray:
    """Rows near the group's median: robust distance at most ``trim`` times the median one."""
    if not trim:
        return np.ones(len(x), dtype=bool)
    med = np.median(x, axis=0)
    mad = 1.4826 * np.median(np.abs(x - med), axis=0)
    mad = np.where(mad > 0, mad, x.std(0) + 1e-12)
    dist = np.sqrt(np.mean(((x - med) / mad) ** 2, axis=1))
    return dist <= trim * np.median(dist)


def _winsorised(x: np.ndarray, clip: float) -> np.ndarray:
    """``x`` with every feature held to its ``[clip, 1 - clip]`` quantiles."""
    if not 0 <= clip < 0.5:
        raise ValueError(f"clip must be in [0, 0.5), got {clip}")
    if not clip:
        return x
    # an observed value, not an interpolated one, as polars' quantile gives
    lower, upper = np.quantile(x, [clip, 1 - clip], axis=0, method="nearest")
    return np.clip(x, lower, upper)


@dataclass(frozen=True)
class Coral(Alignment):
    """Match each dataset's overall mean and covariance to the reference's.

    CORAL (Sun, Feng & Saenko 2016) on correlations: a dataset's cells are standardised,
    whitened by their own correlation matrix, recoloured with the reference's, and given
    the reference's means and spreads. It uses no labels, which is also its limit: the
    overall covariance contains the differences *between* cell types, so two datasets
    with different proportions of the same types get a map that partly undoes a
    difference in composition. Use :class:`AnchoredCoral` when shared groups are known.

    Parameters
    ----------
    eps : float, default 0.05
        Added to the diagonal of each correlation matrix before it is inverted.
    clip : float, default 0.005
        Winsorise every feature to its ``[clip, 1 - clip]`` quantiles within each dataset
        while estimating means and covariances, which tails would dominate. The mapped
        cells themselves are never clipped. ``0`` turns it off.
    """

    eps: float = 0.05
    clip: float = 0.005

    def fit(
        self,
        X: Mapping[str, np.ndarray],
        columns: Sequence[str],
        *,
        reference: str,
        strata: Mapping[str, np.ndarray] | None = None,
    ) -> LinearAlignment:
        """Fit one linear map per dataset. ``strata`` is ignored.

        Parameters
        ----------
        X : mapping of str to numpy.ndarray
            Each dataset's fit cells.
        columns : sequence of str
            Feature names.
        reference : str
            Dataset to map into.
        strata : mapping of str to numpy.ndarray, optional
            Not used.

        Returns
        -------
        LinearAlignment
            The fitted map.
        """
        stats = {}
        for d, x in X.items():
            x = _winsorised(x, self.clip)
            cov = np.atleast_2d(np.cov(x, rowvar=False))
            stats[d] = (x.mean(0), *_spread_and_correlation(cov, x, self.eps))
        mean, sd, corr = stats[reference]
        color = _symmetric_power(corr, 0.5)
        maps = {d: _Map() for d in X}
        for d, m in maps.items():
            if d == reference:
                continue
            m.center, own_sd, own_corr = stats[d]
            own_scale, scale = _paired_scales(own_sd, sd)
            white = _symmetric_power(own_corr, -0.5)
            m.matrix = (white / own_scale[:, None]) @ (color * scale)
            m.offset = mean
        return LinearAlignment(list(columns), reference, maps)


@dataclass(frozen=True)
class AnchoredCoral(Alignment):
    """CORAL from groups the datasets share, with the rotation fixed by the groups.

    Three things differ from :class:`Coral`:

    - **Covariance within groups.** Means and covariances are taken inside each shared
      group and averaged with the same weights in every dataset, so a difference in how
      common a cell type is cannot pass for a difference in measurement.
      As in :class:`Coral`, the covariance is matched as correlations and spreads
      separately, which gives the same covariance but a map that ignores units.
    - **A fitted rotation.** Matching covariances leaves any rotation of the whitened
      data equally good. The one taking a dataset's group means onto the reference's is
      used (orthogonal Procrustes), held towards no rotation where few groups leave it
      undetermined.
    - **Core cells only.** Each group's statistics come from the cells near its median,
      so some mislabelled cells in a group do not steer the map.

    With few groups the fit can match them closely and still miss everything else: the
    groups' means pin the map only along the directions separating them. Judge it on a
    type left out of ``strata``, not on the anchors, and expect it to carry over to other
    types only when many groups are shared.

    The groups come from ``strata``. A cell without a label, or in a group too small in
    some dataset, takes no part in the fit but is mapped like any other.

    Parameters
    ----------
    eps : float, default 0.05
        Added to the diagonal of each within-group correlation matrix.
    clip : float, default 0.005
        Winsorise every feature within each dataset while estimating the statistics; the
        mapped cells themselves are never clipped. ``0`` turns it off.
    min_cells : int, default 20
        Smallest group, in every dataset, used as an anchor.
    trim : float or None, default 2.0
        Keep a group's cells within ``trim`` times its median robust distance from its
        median. ``None`` keeps all of them.
    procrustes : float, default 0.1
        How strongly the rotation is held to the identity.
    """

    eps: float = 0.05
    clip: float = 0.005
    min_cells: int = 20
    trim: float | None = 2.0
    procrustes: float = 0.1

    def fit(
        self,
        X: Mapping[str, np.ndarray],
        columns: Sequence[str],
        *,
        reference: str,
        strata: Mapping[str, np.ndarray] | None = None,
    ) -> LinearAlignment:
        """Fit one linear map per dataset from the groups all of them share.

        Parameters
        ----------
        X : mapping of str to numpy.ndarray
            Each dataset's fit cells.
        columns : sequence of str
            Feature names.
        reference : str
            Dataset to map into.
        strata : mapping of str to numpy.ndarray
            Each fit cell's group, ``None`` where it has none. Required.

        Returns
        -------
        LinearAlignment
            The fitted map; :meth:`LinearAlignment.table` lists the anchors.

        Raises
        ------
        ValueError
            If ``strata`` is missing, or no group has ``min_cells`` in every dataset.
        """
        if strata is None:
            raise ValueError(
                "AnchoredCoral needs strata= naming the groups the datasets share; "
                "use Coral() to align without labels"
            )
        counts = {
            d: {g: int((strata[d] == g).sum()) for g in set(strata[d]) - {None}}
            for d in X
        }
        groups = sorted(
            g
            for g in counts[reference]
            if all(c.get(g, 0) >= self.min_cells for c in counts.values())
        )
        if not groups:
            raise ValueError(
                f"no group has min_cells={self.min_cells} fit cells in every dataset; "
                f"group sizes: {counts}"
            )
        weights = np.array(
            [min(c[g] for c in counts.values()) for g in groups], dtype=float
        )
        weights /= weights.sum()
        p = len(columns)
        stats, trimmed = {}, {}
        for d, x in X.items():
            x = _winsorised(x, self.clip)
            means, cov, trimmed[d] = [], np.zeros((p, p)), []
            for g, w in zip(groups, weights):
                rows = x[strata[d] == g]
                core = _core(rows, self.trim)
                trimmed[d].append(float(1 - core.mean()))
                rows = rows[core]
                means.append(rows.mean(0))
                cov += w * np.cov(rows - means[-1], rowvar=False)
            means = np.array(means)
            stats[d] = (
                np.sum(means * weights[:, None], axis=0),
                *_spread_and_correlation(cov, x, self.eps),
                means,
            )
        center_t, sd_t, corr_t, means_t = stats[reference]
        white_t, color_t = _symmetric_power(corr_t, -0.5), _symmetric_power(corr_t, 0.5)
        maps = {d: _Map() for d in X}
        for d, m in maps.items():
            if d == reference:
                continue
            center, sd, corr, means = stats[d]
            scale, scale_t = _paired_scales(sd, sd_t)
            white = _symmetric_power(corr, -0.5)
            source = (means - center) / scale @ white
            target = (means_t - center_t) / scale_t @ white_t
            cross = (source * weights[:, None]).T @ target
            hold = self.procrustes * np.linalg.svd(cross, compute_uv=False).sum() / p
            rotation = _nearest_rotation(cross + hold * np.eye(p))
            m.center, m.offset = center, center_t
            m.matrix = (white / scale[:, None]) @ rotation @ (color_t * scale_t)
        info: dict[str, Any] = {"group": groups, "weight": weights.round(3).tolist()}
        info |= {f"n_{d}": [counts[d][g] for g in groups] for d in X}
        info |= {f"trimmed_{d}": np.round(t, 3).tolist() for d, t in trimmed.items()}
        return LinearAlignment(list(columns), reference, maps, {"groups": info})


# --------------------------------------------------------------------------- #
# coordinates made elsewhere
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Precomputed(Alignment):
    """Coordinates computed outside cellpax, one frame per dataset.

    The quickest way to try an integration method: run it anywhere and hand over its
    embedding. New cells cannot be mapped later (``harmonize`` raises); wrap the model in
    an :class:`Alignment` for that.

    Parameters
    ----------
    frames : mapping of str to polars.DataFrame
        Dataset name to a frame holding the table's id column and the coordinate
        columns, the same ones in every dataset. Rows are matched by id; every joined
        cell needs one.
    """

    output: ClassVar[Literal["features", "latent"]] = "latent"

    frames: Mapping[str, pl.DataFrame]

    def fit(
        self,
        X: Mapping[str, np.ndarray],
        columns: Sequence[str],
        *,
        reference: str,
        strata: Mapping[str, np.ndarray] | None = None,
    ) -> FittedAlignment:
        """Not used: the coordinates are looked up by cell id instead.

        Parameters
        ----------
        X : mapping of str to numpy.ndarray
            Not used.
        columns : sequence of str
            Not used.
        reference : str
            Not used.
        strata : mapping of str to numpy.ndarray, optional
            Not used.

        Returns
        -------
        FittedAlignment
            Never returns.
        """
        raise TypeError("Precomputed coordinates are looked up by cell id, not fitted")

    def _lookup(self, dataset: str, id_column: str, ids: pl.Series) -> pl.DataFrame:
        if dataset not in self.frames:
            raise ValueError(f"no precomputed frame for dataset {dataset!r}")
        frame = self.frames[dataset]
        if id_column not in frame.columns:
            raise ValueError(f"the frame for {dataset!r} has no {id_column!r} column")
        if frame[id_column].n_unique() != frame.height:
            raise ValueError(f"the frame for {dataset!r} repeats some ids")
        columns = [c for c in frame.columns if c != id_column]
        found = pl.DataFrame({id_column: ids}).join(
            frame, on=id_column, how="left", maintain_order="left"
        )
        out = found.select(pl.col(columns).cast(pl.Float64))
        bad = out.select(
            pl.any_horizontal(~pl.col(columns).is_finite().fill_null(False))
        ).to_series()
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} cells of {dataset!r} have no finite coordinates"
            )
        return out


@dataclass
class _Unavailable(FittedAlignment):
    """Stands in for a map that was not, or could not be, restored."""

    columns: list[str]
    reason: str
    # what was stored, when only its class is missing: saving again writes it back
    stored: tuple[dict[str, Any], dict[str, np.ndarray]] | None = None

    def transform(self, X: np.ndarray, dataset: str) -> np.ndarray:
        raise ValueError(f"new cells cannot be mapped into this table: {self.reason}")


def _fitted_records(
    fitted: FittedAlignment,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """``(record, arrays)`` for the manifest; a map that cannot be saved records why."""
    record: dict[str, Any] = {"columns": list(fitted.columns), "kind": None}
    if isinstance(fitted, _Unavailable):
        if fitted.stored is not None:
            return fitted.stored
        return record | {"reason": fitted.reason}, {}
    name = type(fitted).__name__
    if type(fitted).kind is None:
        return record | {"reason": f"{name} was not saved (it sets no kind)"}, {}
    if "kind" not in vars(type(fitted)):
        # it would be restored as the parent class, without this class's transform
        reason = f"{name} was not saved (it inherits its kind; give it its own)"
        return record | {"reason": reason}, {}
    try:
        meta, arrays = fitted.to_state()
    except NotImplementedError:
        return record | {"reason": f"{name} was not saved (it has no to_state)"}, {}
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    record |= {"shapes": {k: list(v.shape) for k, v in arrays.items()}}
    flat = {k: v.ravel() for k, v in arrays.items()}
    return record | {"kind": type(fitted).kind, "meta": meta}, flat


def _fitted_from_records(
    record: dict[str, Any], arrays: dict[str, np.ndarray]
) -> FittedAlignment:
    kind = record["kind"]
    if kind is None:
        return _Unavailable(list(record["columns"]), record["reason"])
    if kind not in _FITTED_KINDS:
        return _Unavailable(
            list(record["columns"]),
            f"its alignment is a {kind!r}; import the module defining it, then reload",
            stored=(record, arrays),
        )
    if "shapes" in record:
        arrays = {
            k: arrays.get(k, np.empty(0)).reshape(shape)
            for k, shape in record["shapes"].items()
        }
    return _FITTED_KINDS[kind].from_state(record["meta"], arrays)
