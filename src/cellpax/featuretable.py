"""The FeatureTable container — a flexible, polars-native, maskable cell table.

Steps 1–2 of the FeatureTable-centered redesign (see DESIGN_PROPOSAL.md): the
core container — construction, ``add_column``, masks (with hierarchical
``based_on``), feature columns, and ``dataframe(mask, scaled=…)`` backed by lazy,
single, per-mask scalers — plus composable feature collections and the unified
``preprocess`` layer (ihs skew correction). Regress-out, embeddings, labels,
clustering, comparison, and DataFolio persistence arrive in later steps.

Design principles honored here (from the dfc audit):
- ``dataframe(mask, scaled=…)`` is the primary surface (principle 1).
- ``FittedScaler`` = per-feature transforms + a fitted scaler, re-fit per mask
  (principle 2); step 1 uses identity transforms until ``preprocess`` lands.
- masks are boolean columns with hierarchical ``based_on`` (principle 3).
- ``add_column(data, name, mask=, fill_value=)`` (principle 4).
- scalers are lazy and single — one per mask, fit on demand (principle 10).
- polars-first, explicit accessors, no ``__getattr__`` passthrough (principle 14).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import warnings
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from cellpax.space import FittedSpace

if TYPE_CHECKING:
    from anndata import AnnData

    from cellpax.alignment import Alignment, FittedAlignment
    from cellpax.assign import Assignment
    from cellpax.bridge import TransferBridge
    from cellpax.clustering import Clustering, SimilarityMatrix
    from cellpax.compare import Comparison
    from cellpax.gradient import Gradient
    from cellpax.labels import LabelSet
    from cellpax.propagate import Propagation
    from cellpax.validate import TransferScore

_DEFAULT_MASK = "all"
_MASK_PREFIX = "_mask_"


def _jsonable(value: Any) -> bool:
    """Whether a recorded parameter survives a JSON manifest round trip."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_jsonable(v) for v in value)
    return False


@dataclass
class FittedScaler:
    """A fitted scaler paired with the per-feature transforms decided at fit time.

    In step 1 ``transforms`` is all ``None`` (identity); the unified ``preprocess``
    layer will populate it with ``"ihs"`` / ``"log"`` / ``"sqrt"`` per feature.

    Attributes
    ----------
    scaler : object
        Scikit-learn-compatible transformer providing ``fit`` and ``transform``.
    transforms : list of str or None
        Per-feature transform names in matrix-column order.
    shifts : list of float, optional
        Fitted additive shifts for logarithmic transforms. ``None`` before fit.
    """

    scaler: Any
    transforms: list[str | None]
    shifts: list[float] | None = None
    """Per-feature ``log`` shifts, decided once at fit time.

    A ``log`` feature's shift must come from the fit, not from whatever batch is
    being transformed — otherwise the same raw value lands at a different
    transformed value per batch, and ``project`` silently re-fits the one thing
    it promises to hold fixed. ``None`` means the scaler has not been fit yet.
    """

    def fit(self, features: np.ndarray) -> "FittedScaler":
        """Decide per-feature shifts and fit the scaler.

        Parameters
        ----------
        features : numpy.ndarray
            ``(n_cells, n_features)`` raw matrix.

        Returns
        -------
        FittedScaler
            This fitted transform/scaler pair.
        """
        features = np.asarray(features, dtype=float)
        self.shifts = [
            0.0
            if transform != "log" or features[:, index].min() > 0
            else float(1e-9 - features[:, index].min())
            for index, transform in enumerate(self.transforms)
        ]
        with warnings.catch_warnings():
            # a rank transform caps its landmarks at the fit population's size; that is
            # the documented behaviour, not a problem, and a small mask hits it every fit
            warnings.filterwarnings("ignore", message=r"n_quantiles \(\d+\) is greater")
            self.scaler.fit(self.apply_transforms(features))
        return self

    def apply_transforms(self, features: np.ndarray) -> np.ndarray:
        """Apply the fitted per-feature nonlinear transforms.

        Parameters
        ----------
        features : numpy.ndarray
            ``(n_cells, n_features)`` raw feature matrix.

        Returns
        -------
        numpy.ndarray
            Transformed features with the same shape. When every transform is
            identity, the input array is returned unchanged.

        Raises
        ------
        ValueError
            If logarithmic shifts have not been fit, values fall outside a
            fitted transform's domain, or a transform name is unknown.
        """
        if all(transform is None for transform in self.transforms):
            return features
        if self.shifts is None and "log" in self.transforms:
            raise ValueError(
                "this scaler carries a 'log' transform but no fitted shifts; the "
                "log shift is a fitted parameter and cannot be derived from the "
                "batch — call fit() (or re-save the analysis to record shifts)"
            )
        features = features.astype(float, copy=True)
        for index, transform in enumerate(self.transforms):
            if transform is None:
                continue
            column = features[:, index]
            if transform == "ihs":
                features[:, index] = np.arcsinh(column)
            elif transform == "sqrt":
                if column.min() < 0:
                    raise ValueError(
                        f"feature {index} has negative values, outside the domain "
                        f"of its fitted 'sqrt' transform; these cells cannot be "
                        f"projected into this scaling"
                    )
                features[:, index] = np.sqrt(column)
            elif transform == "log":
                shifted = column + self.shifts[index]
                if shifted.min() <= 0:
                    raise ValueError(
                        f"feature {index} has values at or below the fitted 'log' "
                        f"shift ({-self.shifts[index]:g}); these cells are outside "
                        f"the domain the transform was fit on"
                    )
                features[:, index] = np.log(shifted)
            else:
                raise ValueError(f"Unknown per-feature transform {transform!r}")
        return features

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Apply the nonlinear transforms and fitted scaler.

        Parameters
        ----------
        features : numpy.ndarray
            ``(n_cells, n_features)`` raw feature matrix.

        Returns
        -------
        numpy.ndarray
            Scaled matrix with one row per input cell.
        """
        return self.scaler.transform(self.apply_transforms(features))

    def invert_transforms(self, features: np.ndarray) -> np.ndarray:
        """Undo the per-feature nonlinear transforms: ``sinh``, square, ``exp`` - shift.

        Parameters
        ----------
        features : numpy.ndarray
            ``(n_cells, n_features)`` matrix in transformed units.

        Returns
        -------
        numpy.ndarray
            Matrix in raw feature units. When every transform is identity, the input
            array is returned unchanged.

        Raises
        ------
        ValueError
            If logarithmic shifts have not been fit or a transform name is unknown.
        """
        if all(transform is None for transform in self.transforms):
            return features
        if self.shifts is None and "log" in self.transforms:
            raise ValueError(
                "this scaler carries a 'log' transform but no fitted shifts, so the "
                "transform cannot be inverted; call fit() first"
            )
        features = np.asarray(features, dtype=float).copy()
        for index, transform in enumerate(self.transforms):
            if transform is None:
                continue
            column = features[:, index]
            if transform == "ihs":
                features[:, index] = np.sinh(column)
            elif transform == "sqrt":
                features[:, index] = np.square(np.clip(column, 0.0, None))
            elif transform == "log":
                features[:, index] = np.exp(column) - self.shifts[index]
            else:
                raise ValueError(f"Unknown per-feature transform {transform!r}")
        return features

    def inverse_transform(self, features: np.ndarray) -> np.ndarray:
        """Map scaled values back to raw feature units — the inverse of ``transform``.

        Runs the scaler's own ``inverse_transform`` and then undoes the per-feature
        transforms. Exact wherever the forward map is invertible; values a clipping
        step moved stay at their bound, and a rank transform returns landmark-
        interpolated values.

        Parameters
        ----------
        features : numpy.ndarray
            ``(n_cells, n_features)`` matrix in scaled units.

        Returns
        -------
        numpy.ndarray
            Matrix in raw feature units.

        Raises
        ------
        TypeError
            If the underlying scaler has no ``inverse_transform``.
        """
        inverse = getattr(self.scaler, "inverse_transform", None)
        if inverse is None:
            raise TypeError(
                f"{type(self.scaler).__name__} has no inverse_transform, so values "
                f"cannot be mapped back into raw units"
            )
        return self.invert_transforms(inverse(np.asarray(features, dtype=float)))


@dataclass
class _DatasetJoin:
    """How a table was assembled by :func:`~cellpax.datasets.join_datasets`.

    ``scalers`` holds one fitted scaler per ``(dataset, stratum)`` that took part in a
    mapping — the reference's as well as each other dataset's — keyed with a ``None``
    stratum when the join was unstratified. ``entries`` is one record per dataset in
    join order: its original id column name, fit mask, strata column, cell count, id
    block offset, and the factory tag.
    """

    column: str
    source_id_column: str
    stratum_column: str | None
    reference: str
    features: list[str]
    entries: list[dict[str, Any]]
    scalers: dict[tuple[str, str | None], FittedScaler]
    units: dict[str, dict[str, float]] = field(default_factory=dict)
    """Factors applied to a dataset's raw features before anything else."""
    stages: list[list[Any]] = field(default_factory=list)
    """The alignments applied, in order; each is a list of ``datasets._View``."""

    @property
    def datasets(self) -> list[str]:
        return [entry["name"] for entry in self.entries]

    @property
    def views(self) -> list[tuple[str, list[str]]]:
        """``(reference, columns)`` of each copy of the features; the first is primary."""
        if not self.stages:
            return [(self.reference, list(self.features))]
        return [(view.reference, list(view.outputs)) for view in self.stages[-1]]


@dataclass
class FittedEmbedding:
    """The estimator behind a stored embedding, plus the space it was fit in.

    ``model`` is the scikit-learn ``PCA`` or ``umap.UMAP`` that produced the
    coordinates ``embedding`` returns, kept so later cells can be pushed *into* that
    embedding rather than fitting a new one that lands somewhere else entirely.
    ``columns`` records which features it saw, already scaled by the mask's
    :class:`FittedScaler` — ``transform`` expects that same scaled space, which is
    what ``FeatureTable.project`` assembles for you.

    Lives for the session only: it is deliberately not persisted, since coordinates
    can be re-derived but a UMAP fit is neither small nor reproducible across
    versions. After a ``load`` you have the coordinates and must re-``embed`` to
    project anything new.

    Attributes
    ----------
    model : object
        Fitted embedding estimator.
    method : str
        Backend name, such as ``"pca"`` or ``"umap"``.
    columns : tuple of str
        Input features in fitted column order.
    n_components : int
        Number of output coordinates.
    space : str
        Human-readable label for the fitted input representation.
    fitted_space : FittedSpace, optional
        Frozen representation applied before the embedding estimator.
    internal_reduction : str, optional
        Additional reduction performed internally by the backend.
    params : dict, optional
        JSON-safe parameters describing the fit.
    """

    model: Any
    method: str
    columns: tuple[str, ...]
    n_components: int
    space: str = "scaled"
    fitted_space: Any = None
    internal_reduction: str | None = None
    """What the backend did to the input on its own, if anything.

    ``None`` for a backend that embeds what it is handed. ``pacmap`` and ``localmap``
    truncated-SVD to 100 dimensions when given more than that, so the space they
    actually built pairs in is not the space they were passed — which matters only
    because :meth:`FeatureTable.graph_provenance` would otherwise report a space that
    was not used.
    """
    params: dict[str, Any] | None = None
    """The call that produced this fit — method, seed, and backend kwargs.

    Recorded so a stored embedding is re-derivable rather than merely present;
    persisted with the coordinates even though the model itself is not.
    """

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Coordinates for new rows over ``columns``.

        With a ``fitted_space``, ``features`` must be **raw**: the space applies
        its own frozen scaler, so a space fit on one mask stays coherent when
        the embedding serves another. Without one, ``features`` are the scaled
        rows the model was fit on, exactly as before.

        Parameters
        ----------
        features : ndarray
            New rows in the fitted column order.

        Returns
        -------
        ndarray
            Embedded coordinates with one row per input row.
        """
        if self.fitted_space is not None:
            scaled = self.fitted_space.transform(features)
        else:
            scaled = features
        # pacmap/localmap query their saved faiss index here, and a faiss *search* is
        # an OpenMP parallel region just as the build is — so ``project`` needs the
        # same guard ``embed`` uses. See :func:`_faiss_single_thread`.
        guard = (
            _faiss_single_thread() if self.method in _FAISS_BACKED else nullcontext()
        )
        with guard:
            return np.asarray(self.model.transform(scaled))


#: Backends that reach faiss and therefore need :func:`_faiss_single_thread`.
_FAISS_BACKED = frozenset({"pacmap", "localmap"})


@contextmanager
def _faiss_single_thread() -> Iterator[None]:
    """Pin faiss to one OpenMP thread for the duration, then restore the old count.

    Guards against an uninterruptible hang, not a slow path. pacmap and localmap build
    their neighbour index with faiss, whose wheel vendors a private ``libomp``; sklearn
    vendors a second one; and xgboost's macOS wheel links ``@rpath`` against Homebrew's.
    A process that has imported all three is holding three OpenMP runtimes. When one of
    them opens a parallel region, the master can end up waiting on a barrier owned by a
    *different* runtime than the worker pool it is waiting for — neither side ever
    signals the other, and the process parks at 0% CPU forever. ``KeyboardInterrupt``
    cannot rescue it, because the main thread is blocked in native code and never
    returns to the interpreter to notice the signal.

    A team size of one makes faiss run the region on the calling thread with no barrier,
    so there is nothing to deadlock. Measured cost is nil at the sizes this is used on
    (30k cells x 80 features embeds in ~5s either way), which is a good trade against a
    hang that can only be cleared by killing the kernel.

    Restoring the previous count is the reason this is a context manager rather than a
    one-shot call: pacmap sets the same knob itself whenever it is given a
    ``random_state`` and never puts it back, silently leaving faiss single-threaded for
    the rest of the session.

    A no-op when faiss is not installed, which is the case for every backend except
    pacmap and localmap.
    """
    try:
        import faiss
    except ImportError:
        yield
        return
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(previous)


@dataclass(frozen=True)
class EmbeddingView:
    """A stored embedding's coordinates together with the columns that address them.

    Plotting an embedding needs two things that used to be fetched separately: the tidy
    frame, and the names of the coordinate columns inside it. Since those columns are
    prefixed with the embedding's name — ``umap_core0``, ``umap_core1`` — reconstructing
    them by hand meant writing that name three times per call, twice as a string prefix and
    once as ``dataframe(embedding=…)``. This carries both, so it is written once.

    Every consumer of these coordinates passes column *names* to a plotting call with
    ``data=`` rather than passing arrays, and several use them as polars predicates rather
    than as axes at all, so names are what this hands back:

    >>> v = ft.embedding_view("l23", name="umap_core", labels=lbl)   # doctest: +SKIP
    >>> sns.scatterplot(**v.xy, data=v.frame, hue=lbl.name,          # doctest: +SKIP
    ...                 palette=lbl.color_map())
    >>> v.frame.filter(pl.col(v.x) > 10)                             # doctest: +SKIP

    On dimensionality: :attr:`coords`, indexing and :attr:`n_components` describe however
    many components the embedding actually has, while :attr:`xy` names its own
    two-dimensionality rather than pretending the rest do not exist. A three-component
    embedding plotted through :attr:`xy` shows the first two axes; :meth:`pair` makes any
    other projection a stated choice.

    Attributes
    ----------
    name : str
        The embedding's stored name.
    mask : str
        The mask whose cells it covers.
    frame : pl.DataFrame
        The tidy view — metadata, features, coordinates, and any ``labels`` joined on.
    coords : tuple of str
        The coordinate column names within ``frame``, in component order.
    """

    name: str
    mask: str
    frame: pl.DataFrame
    coords: tuple[str, ...]

    @property
    def n_components(self) -> int:
        """How many components the stored embedding has."""
        return len(self.coords)

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int) -> str:
        """The column addressing component ``index``."""
        return self._axis(index)

    def __iter__(self) -> Iterator[str]:
        return iter(self.coords)

    @property
    def x(self) -> str:
        """The first component's column — an alias for ``view[0]``."""
        return self._axis(0)

    @property
    def y(self) -> str:
        """The second component's column — an alias for ``view[1]``."""
        return self._axis(1)

    @property
    def xy(self) -> dict[str, str]:
        """The first two components, ready to splat into a plotting call.

        Named for the pair it returns, so reaching for it on a higher-dimensional
        embedding is visibly a 2-D projection rather than an oversight. Use :meth:`pair`
        for any other two axes.

        Returns
        -------
        dict of str to str
            ``{"x": coords[0], "y": coords[1]}``. Raises when the embedding has fewer
            than two components.
        """
        return {"x": self._axis(0), "y": self._axis(1)}

    def pair(self, i: int = 0, j: int = 1) -> dict[str, str]:
        """``{"x": …, "y": …}`` for any two components.

        Parameters
        ----------
        i, j : int, default 0 and 1
            Which components to put on each axis.

        Returns
        -------
        dict of str to str
            Splats into any call taking ``x=`` and ``y=``.
        """
        return {"x": self._axis(i), "y": self._axis(j)}

    def _axis(self, index: int) -> str:
        if not -self.n_components <= index < self.n_components:
            raise IndexError(
                f"embedding {self.name!r} has {self.n_components} component(s), so "
                f"component {index} does not exist. Re-run ft.embed(..., "
                f"n_components={index + 1}) if you meant to compute it."
            )
        return self.coords[index]

    def __repr__(self) -> str:
        return (
            f"EmbeddingView(name={self.name!r}, mask={self.mask!r}, "
            f"n_components={self.n_components}, coords={self.coords})"
        )


def _pacmap_reduction(n_features: int, kwargs: dict[str, Any]) -> str | None:
    """Whether pacmap/localmap will reduce the input before constructing pairs.

    Mirrors their own condition — ``distance != "hamming" and n_features > 100 and
    apply_pca`` — so the recorded provenance says what actually happened rather than what
    was requested. Below 100 features the flag has no effect at all, which is worth
    knowing before treating it as a knob.
    """
    if not kwargs.get("apply_pca", True):
        return None
    if kwargs.get("distance", "euclidean") == "hamming":
        return None
    return "tsvd(100)" if n_features > 100 else None


def _default_scaler_factory():
    from sklearn.preprocessing import StandardScaler

    return StandardScaler()


def _validate_scaler_factory(factory: Any) -> Any:
    """Check ``scaler_factory`` is a zero-arg callable yielding a fresh scaler.

    Guards the easy mistake of passing a scaler *instance* (e.g.
    ``make_clipped_scaler()``) instead of the factory itself
    (``make_clipped_scaler``), which would otherwise fail obscurely at scale time.
    """
    if not callable(factory):
        raise TypeError(
            "scaler_factory must be a zero-argument callable returning a fresh "
            f"scaler, not a {type(factory).__name__} instance. Pass the factory "
            "itself (e.g. make_clipped_scaler) rather than calling it "
            "(make_clipped_scaler()); use clipped_scaler_factory(...) to set "
            "custom percentiles."
        )
    try:
        scaler = factory()
    except TypeError as error:
        raise TypeError(
            "scaler_factory must be callable with no arguments; "
            f"calling it raised: {error}"
        ) from error
    if not (hasattr(scaler, "fit") and hasattr(scaler, "transform")):
        raise TypeError(
            "scaler_factory must return an object with fit/transform methods "
            f"(a scikit-learn scaler or Pipeline), got {type(scaler).__name__}"
        )
    return factory


def _dedup(columns: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(columns))


def _columns_label(
    columns: str | FeatureCollection | Sequence[str] | None,
) -> str | None:
    """A human name for ``columns``, if it carries one (a str or FeatureCollection)."""
    if isinstance(columns, FeatureCollection):
        return columns.name
    if isinstance(columns, str):
        return columns
    return None


def _labelled(stored: Any, cluster_id: int, name: str) -> Any:
    """A ``Label`` for ``cluster_id``, keeping a stored color/description if any.

    The table column is authoritative for the name; everything else comes from
    what ``attach`` recorded, since a column can't hold it.
    """
    from cellpax.labels import Label

    if stored is None:
        return Label(id=cluster_id, name=name)
    return Label(
        id=cluster_id,
        name=name,
        color=stored.color,
        description=stored.description,
    )


def _skew(values: np.ndarray) -> float:
    """Fisher-Pearson skewness (matches scipy.stats.skew, bias=True)."""
    values = values.astype(float)
    std = values.std()
    if std == 0:
        return 0.0
    return float((((values - values.mean()) / std) ** 3).mean())


@dataclass(frozen=True)
class FeatureCollection:
    """A named, ordered, composable set of feature columns.

    Supports set algebra: ``a | b`` (union), ``a & b`` (intersection), ``a - b``
    (difference), each returning a new ``FeatureCollection``.

    Attributes
    ----------
    name : str
        Collection name used by :class:`FeatureTable` accessors.
    columns : tuple of str
        Ordered, deduplicated feature names.
    """

    name: str
    columns: tuple[str, ...]

    def __or__(self, other: "FeatureCollection") -> "FeatureCollection":
        return FeatureCollection(
            f"{self.name}|{other.name}", _dedup(self.columns + other.columns)
        )

    def __and__(self, other: "FeatureCollection") -> "FeatureCollection":
        rhs = set(other.columns)
        return FeatureCollection(
            f"{self.name}&{other.name}",
            tuple(c for c in self.columns if c in rhs),
        )

    def __sub__(self, other: "FeatureCollection") -> "FeatureCollection":
        rhs = set(other.columns)
        return FeatureCollection(
            f"{self.name}-{other.name}",
            tuple(c for c in self.columns if c not in rhs),
        )

    def __iter__(self):
        return iter(self.columns)

    def __len__(self) -> int:
        return len(self.columns)


def _is_frame(data: Any) -> bool:
    """Whether ``data`` is DataFrame-shaped — polars, pandas, or a look-alike."""
    return isinstance(data, pl.DataFrame) or (
        hasattr(data, "columns") and getattr(data, "ndim", None) == 2
    )


def _squeeze_frame(data: Any, what: str) -> Any:
    """Reduce a one-column DataFrame to its column, and refuse a wider one.

    ``df.select(expr)`` is the natural thing to write when the expression is the
    point, but it hands back a frame, and a frame of width 1 becomes one length-1
    row per cell — a silent ``Array(Boolean, shape=(1,))`` column that surfaces
    much later, wherever the values are finally read. Squeeze it here instead;
    anything wider was never one value per cell.
    """
    if not _is_frame(data):
        return data
    width = data.shape[1]
    if width != 1:
        raise ValueError(
            f"{what} is a DataFrame with {width} columns; pass one value per "
            f"cell (a Series, list, or 1-column DataFrame)"
        )
    return data.to_series() if isinstance(data, pl.DataFrame) else data[data.columns[0]]


def _apply_id_map(
    frame: pl.DataFrame,
    id_map: Any,
    id_column: str,
    *,
    on: str | None = None,
) -> pl.DataFrame:
    """Left-join ``id_map`` to bring an ``id_column`` into ``frame``.

    ``id_map`` carries ``id_column`` plus a key column already in ``frame`` (e.g.
    ``root_id``). The key is ``on`` if given, else inferred as the single shared
    column. Every row of ``frame`` must map, and ids must be unique.
    """
    if not isinstance(id_map, pl.DataFrame):
        id_map = pl.from_pandas(id_map)
    if id_column not in id_map.columns:
        raise ValueError(f"id_map must contain the id column {id_column!r}")
    if on is None:
        shared = [c for c in id_map.columns if c != id_column and c in frame.columns]
        if len(shared) != 1:
            raise ValueError(
                f"cannot infer the id_map join key; shared columns={shared}. "
                "Pass the key explicitly."
            )
        on = shared[0]
    elif on not in frame.columns or on not in id_map.columns:
        raise ValueError(f"id_map join key {on!r} must be in both the table and map")
    if id_map[on].n_unique() != id_map.height:
        raise ValueError(f"id_map has duplicate {on!r} keys")
    joined = frame.join(id_map.select(on, id_column), on=on, how="left")
    unmapped = joined.filter(pl.col(id_column).is_null())
    if unmapped.height:
        sample = unmapped[on].head(5).to_list()
        raise ValueError(
            f"{unmapped.height} rows have no {id_column!r} in id_map; "
            f"sample {on}={sample}"
        )
    return joined


class _CollectionAccessor:
    """``ft.collections["axon"]`` access to defined feature collections.

    ``names`` lists what has been defined — the counterpart of ``ft.masks`` and
    ``ft.labels``, which are plain lists because nothing is indexed off them.
    Iterating yields the same names, ``len`` counts them, and ``catalog()`` is the
    dataframe view with each collection's columns alongside.
    """

    def __init__(self, table: "FeatureTable") -> None:
        self._table = table

    @property
    def names(self) -> list[str]:
        """Names of every defined collection, in definition order."""
        return self._table._collection_names

    def catalog(self) -> pl.DataFrame:
        """One row per collection: ``name`` / ``n_features`` / ``columns``."""
        return pl.DataFrame(
            [
                {
                    "name": name,
                    "n_features": len(self[name]),
                    "columns": list(self[name].columns),
                }
                for name in self.names
            ],
            schema={
                "name": pl.String,
                "n_features": pl.Int64,
                "columns": pl.List(pl.String),
            },
            orient="row",
        )

    def __getitem__(self, name: str) -> FeatureCollection:
        return self._table._collection(name)

    def __iter__(self):
        return iter(self._table._collection_names)

    def __len__(self) -> int:
        return len(self._table._collection_names)

    def __contains__(self, name: str) -> bool:
        return name in self._table._collection_names

    def __repr__(self) -> str:
        return f"FeatureCollections({self.names})"


@dataclass(frozen=True)
class _SpaceSpec:
    """A declared space: everything ``FittedSpace`` needs, held until first use."""

    mask: str
    columns: str | tuple[str, ...] | None
    scaler: Any
    weights: Any
    boost: Mapping[str, float] | None
    explained_variance: float | int
    alpha: float
    eigenvalue_floor: float
    seed: int | None


def _accepts_space_name(mask_param: str | None):
    """Let a ``space=`` consumer take the name of a :meth:`FeatureTable.define_space`.

    A name resolves to its fitted space, and when the method's population argument
    (``mask_param``) is left ``None`` it defaults to the space's own mask — the
    population the space was declared for. An explicit population still goes
    through the method's usual ``_validated_space`` check.
    """

    def decorate(method):
        signature = inspect.signature(method)

        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            space = bound.arguments.get("space")
            if isinstance(space, str):
                spec = self._space_spec(space)
                bound.arguments["space"] = self.fitted_space(space)
                if mask_param is not None and bound.arguments.get(mask_param) is None:
                    bound.arguments[mask_param] = spec.mask
                return method(*bound.args, **bound.kwargs)
            return method(self, *args, **kwargs)

        return wrapper

    return decorate


class FeatureTable:
    """A polars-native cell table with named masks and on-the-fly scaling.

    Parameters
    ----------
    df : polars.DataFrame
        The per-cell data (polars ``DataFrame``; a pandas frame is accepted and
        converted). Holds the id column, feature columns, and any metadata.
    features : sequence of str
        The feature column names to cluster/scale on.
    id_column : str, default 'cell_id'
        The unique per-cell key. Default ``"cell_id"``.
    id_map : polars.DataFrame, optional
        Optional ``[<key>, id_column]`` frame joined in when ``id_column`` is not
        already present (e.g. mapping ``root_id`` → ``cell_id``). See
        ``set_id_column`` to do this after construction.
    feature_metadata : polars.DataFrame, optional
        Per-feature annotations keyed by a ``feature_id`` column.
    scaler_factory : callable, optional
        Zero-argument callable returning a fresh unfitted scaler. Default
        ``StandardScaler``.
    seed : int, default 0
        Table-level seed from which stochastic operations derive stable seeds.
    """

    def __init__(
        self,
        df: pl.DataFrame,
        features: Sequence[str],
        *,
        id_column: str = "cell_id",
        id_map: pl.DataFrame | None = None,
        feature_metadata: pl.DataFrame | None = None,
        scaler_factory: Any = None,
        seed: int = 0,
    ) -> None:
        if not isinstance(df, pl.DataFrame):
            df = pl.from_pandas(df)
        frame = df.clone()

        if id_column not in frame.columns and id_map is not None:
            frame = _apply_id_map(frame, id_map, id_column)
        if id_column not in frame.columns:
            raise ValueError(f"id_column {id_column!r} is not a column")
        if frame[id_column].null_count() or frame[id_column].n_unique() != frame.height:
            raise ValueError(f"{id_column!r} must be non-null and unique")

        features = list(features)
        if not features:
            raise ValueError("A FeatureTable requires at least one feature column")
        missing = [column for column in features if column not in frame.columns]
        if missing:
            raise ValueError(f"Feature columns not found: {missing}")
        non_numeric = [
            column for column in features if not frame.schema[column].is_numeric()
        ]
        if non_numeric:
            raise TypeError(f"Feature columns must be numeric: {non_numeric}")

        reserved = [
            column for column in frame.columns if column.startswith(_MASK_PREFIX)
        ]
        if reserved:
            raise ValueError(
                f"Column names starting with {_MASK_PREFIX!r} are reserved: {reserved}"
            )

        if feature_metadata is not None:
            if "feature_id" not in feature_metadata.columns:
                raise ValueError("feature_metadata requires a 'feature_id' column")
            self._var = pl.DataFrame({"feature_id": features}).join(
                feature_metadata.filter(pl.col("feature_id").is_in(features)),
                on="feature_id",
                how="left",
            )
        else:
            self._var = pl.DataFrame({"feature_id": features})

        self._df = frame.with_columns(pl.lit(True).alias(_mask_column(_DEFAULT_MASK)))
        self._id_column = id_column
        self._features = features
        self._scaler_factory = _validate_scaler_factory(
            scaler_factory or _default_scaler_factory
        )
        self._scaler_cache: dict[tuple[str, tuple[str, ...]], FittedScaler] = {}
        # (factory, scaler cache, space cache) set aside by each enclosing
        # using_scaler_factory block, restored on exit
        self._scaler_stack: list[tuple[Any, dict, dict]] = []
        # define_space declarations, and the fits of those with their own scaler
        # (the rest live in _space_cache via space()), keyed by name with the
        # columns they were fit on so a redefined collection refits
        self._space_specs: dict[str, _SpaceSpec] = {}
        self._named_space_cache: dict[str, tuple[tuple[str, ...], FittedSpace]] = {}
        # the scaling+PCA a clustering is computed in, keyed on the *fit* only: alpha and
        # eigenvalue_floor are views over it, so a whitening sweep cannot refit the space
        self._space_cache: dict[
            tuple[str, tuple[str, ...], float, Any], FittedSpace
        ] = {}
        self._collections: dict[str, FeatureCollection] = {}
        self._transforms: dict[str, str | None] = {}
        self._clusterings: dict[str, Clustering] = {}
        self._embeddings: dict[tuple[str, str], pl.DataFrame] = {}
        # the estimators behind those coordinates, so new cells can be projected in;
        # session-only, unlike the coordinates, which persist
        self._embedding_models: dict[tuple[str, str], FittedEmbedding] = {}
        # coordinates registered via add_embedding: (space label, n_components). Session
        # only, like the models — the coordinates themselves persist either way.
        self._external_embeddings: dict[tuple[str, str], tuple[str, int]] = {}
        # the call behind each embedding's coordinates (method, seed, kwargs);
        # persists in the manifest even though the fitted model does not
        self._embedding_params: dict[tuple[str, str], dict[str, Any]] = {}
        # attached label column -> {"mask": str | None, "labels": {id: Label}},
        # the cluster identity a name + id column pair can't carry on its own
        self._label_meta: dict[str, dict[str, Any]] = {}
        # feature -> mask name: the cells this feature is *informative* for.
        # Absent means valid everywhere. See set_validity.
        self._validity: dict[str, str] = {}
        # set by join_datasets: the per-dataset fits and the source-id bookkeeping
        self._join: _DatasetJoin | None = None
        self._seed = int(seed)

    @property
    def seed(self) -> int:
        """The table-level seed every stochastic verb derives its own seed from."""
        return self._seed

    def _derive_seed(self, op: str, mask: str | None, name: str | None) -> int:
        """A deterministic per-call seed from the table seed and the call's identity.

        Derived from what the *user* names — the verb, the mask, and the run name —
        and deliberately not from the data or the feature list: comparing two
        feature sets under the same name should hold the seed fixed so the features
        are the only thing that changed. Uses ``crc32`` rather than ``hash()``,
        which is salted per process and would break across sessions.
        """
        parts = [self._seed & 0xFFFFFFFF] + [
            zlib.crc32(str(part).encode())
            for part in (op, mask or _DEFAULT_MASK, name or "")
        ]
        return int(np.random.SeedSequence(parts).generate_state(1)[0])

    # -- accessors -------------------------------------------------------------

    @property
    def id_column(self) -> str:
        """Name of the unique cell-identifier column."""
        return self._id_column

    @property
    def feature_columns(self) -> list[str]:
        """The feature column names."""
        return list(self._features)

    @property
    def n_cells(self) -> int:
        """Number of rows in the table."""
        return self._df.height

    @property
    def n_features(self) -> int:
        """Number of columns currently designated as features."""
        return len(self._features)

    @property
    def masks(self) -> list[str]:
        """Names of all defined masks (including the implicit ``'all'``)."""
        return [
            column[len(_MASK_PREFIX) :]
            for column in self._df.columns
            if column.startswith(_MASK_PREFIX)
        ]

    @property
    def columns(self) -> list[str]:
        """Non-internal columns (everything except the ``_mask_*`` columns)."""
        return [c for c in self._df.columns if not c.startswith(_MASK_PREFIX)]

    @property
    def labels(self) -> list[str]:
        """Names of label columns previously joined in via ``attach``.

        Attached labels are recorded directly, so this never mistakes a
        coincidental ``{name}`` + ``{name}_id`` column pair (``root`` /
        ``root_id``, say) for a label. The name-pair convention is used only as
        a fallback for tables whose label metadata predates the record, and
        then only where the name column is string-typed and the id column is
        integer-typed — the shape ``attach`` actually writes.
        """
        cols = set(self.columns)
        recorded = [c for c in self._label_meta if c in cols and f"{c}_id" in cols]
        if recorded:
            return recorded
        return [
            c
            for c in self.columns
            if f"{c}_id" in cols
            and self._df.schema[c] in (pl.Utf8, pl.Categorical, pl.Enum)
            and self._df.schema[f"{c}_id"].is_integer()
        ]

    def mask_series(self, mask: str | None = None) -> pl.Series:
        """Return boolean membership for a mask.

        Parameters
        ----------
        mask : str, optional
            Mask name; ``None`` selects ``"all"``.

        Returns
        -------
        polars.Series
            Full-table boolean membership series.
        """
        name = mask or _DEFAULT_MASK
        column = _mask_column(name)
        if column not in self._df.columns:
            raise KeyError(f"Unknown mask {name!r}; available: {self.masks}")
        return self._df[column]

    def _cell_ids(self, mask: str | None = None) -> np.ndarray:
        """Id-column values for a mask's cells, in ``features(mask)`` row order."""
        return self._df.filter(self.mask_series(mask))[self._id_column].to_numpy()

    # -- construction / mutation ----------------------------------------------

    def add_column(
        self,
        data: Sequence[Any] | np.ndarray | pl.Series | pl.DataFrame,
        name: str,
        *,
        mask: str | None = None,
        fill_value: Any = None,
        overwrite: bool = False,
    ) -> "FeatureTable":
        """Add or replace a column, writing ``data`` into a masked subset.

        ``data`` must have one value per True entry of ``mask``; the remaining
        rows are filled with ``fill_value``. Dtype is inferred by polars.

        A one-column DataFrame (``df.select(expr)``, a pandas frame) or an
        ``(n, 1)`` array is squeezed to its column, since that is what the caller
        meant; a wider frame raises rather than becoming an array-valued column.

        Feature columns and the id column cannot be replaced this way: a feature
        write would leave every scaler, space, and model fit on the old values
        serving stale numbers, and an id write would bypass the uniqueness
        invariant. Pass ``overwrite=True`` to replace a *feature* deliberately —
        the fits that saw the old values are dropped. The id column always
        refuses; use ``set_id_column``.

        Parameters
        ----------
        data : sequence, numpy.ndarray, polars.Series, or DataFrame
            One value per selected cell; one-column inputs are squeezed.
        name : str
            Destination column name.
        mask : str, optional
            Rows receiving ``data``; ``None`` selects all rows.
        fill_value : object, optional
            Value written outside ``mask``.
        overwrite : bool, default False
            Permit replacement of an existing feature and invalidate its fits.

        Returns
        -------
        FeatureTable
            This mutated table.
        """
        if name.startswith(_MASK_PREFIX):
            raise ValueError(f"Column names cannot start with {_MASK_PREFIX!r}")
        if name == self._id_column:
            raise ValueError(
                f"{name!r} is the id column; use set_id_column to re-key the table"
            )
        if self._join is not None and name in self._join_columns():
            raise ValueError(
                f"{name!r} records where each cell came from in this joined table; "
                f"the id lookups and harmonize() read it, so it cannot be replaced"
            )
        if name in self._features and not overwrite:
            raise ValueError(
                f"{name!r} is a feature column; pass overwrite=True to replace its "
                f"values (fits that saw the old values will be dropped)"
            )
        mask_np = self.mask_series(mask).to_numpy()
        data = _squeeze_frame(data, f"data for column {name!r}")
        if isinstance(data, pl.Series):
            values = data.to_list()
        else:
            array = np.asarray(data)
            if array.ndim == 2 and array.shape[1] == 1:
                array = array[:, 0]
            values = list(array)
        positions = np.flatnonzero(mask_np)
        if len(values) != len(positions):
            raise ValueError(
                f"data has {len(values)} values but mask selects {len(positions)} cells"
            )
        column = [fill_value] * self._df.height
        for position, value in zip(positions, values):
            column[position] = value
        self._df = self._df.with_columns(pl.Series(name, column))
        if name in self._features:
            self._invalidate_feature_fits(f"feature {name!r} was overwritten")
        return self

    def add_mask(
        self,
        name: str,
        predicate: pl.Expr | pl.Series | pl.DataFrame | np.ndarray | Sequence[bool],
        *,
        based_on: str | None = None,
    ) -> "FeatureTable":
        """Define a named boolean mask.

        ``predicate`` is a polars expression evaluated over the full table, or a
        full-length boolean array/Series. ``based_on`` intersects the result with
        an existing (parent) mask, so hierarchical subsets stay nested.

        A null result counts as ``False`` — a cell the predicate can't decide isn't
        in the subset. That's what makes masking on a label column work directly
        (``pl.col("subclass_nn") == "L23IT"``) even though unassigned cells compare
        null, which is the move that carves the next round of clustering out of a
        propagated label.

        Parameters
        ----------
        name : str
            New mask name.
        predicate : polars expression or array-like of bool
            Full-table membership rule.
        based_on : str, optional
            Parent mask intersected with the predicate.

        Returns
        -------
        FeatureTable
            This table with the named mask added.
        """
        if not name or name.startswith(_MASK_PREFIX) or name == _DEFAULT_MASK:
            raise ValueError(f"Invalid mask name {name!r}")
        if "/" in name:
            raise ValueError(
                f"Invalid mask name {name!r}: '/' would corrupt the item paths a "
                f"saved analysis stores embeddings under"
            )
        predicate = _squeeze_frame(predicate, f"predicate for mask {name!r}")
        if isinstance(predicate, pl.Expr):
            series = self._df.select(predicate.alias("m")).to_series()
        elif isinstance(predicate, pl.Series):
            series = predicate.rename("m")
        else:
            series = pl.Series("m", list(predicate))
        if series.dtype != pl.Boolean:
            raise TypeError("mask predicate must be boolean")
        if series.len() != self._df.height:
            raise ValueError("mask length must match the number of cells")
        if series.null_count():
            series = series.fill_null(False)
        if based_on is not None:
            series = series & self.mask_series(based_on)
        self._df = self._df.with_columns(series.alias(_mask_column(name)))
        self._invalidate_scaler_cache(name)
        return self

    def drop_mask(self, name: str) -> "FeatureTable":
        """Remove a named mask, the inverse of ``add_mask``.

        Drops the mask's boolean column and any scalers cached for it. The
        implicit ``"all"`` mask can't be dropped. Masks defined ``based_on``
        this one were already flattened to their own boolean column at
        creation time, so they're unaffected.

        Parameters
        ----------
        name : str
            Mask to remove.

        Returns
        -------
        FeatureTable
            This table without the mask and its derived fits.
        """
        if name == _DEFAULT_MASK:
            raise ValueError(f"Cannot drop the implicit {_DEFAULT_MASK!r} mask")
        column = _mask_column(name)
        if column not in self._df.columns:
            raise KeyError(f"Unknown mask {name!r}; available: {self.masks}")
        declared = sorted(
            n for n, spec in self._space_specs.items() if spec.mask == name
        )
        if declared:
            raise ValueError(
                f"mask {name!r} is the population of space(s) {declared}; drop_space "
                f"or redefine them before dropping it"
            )
        backed = sorted(f for f, m in self._validity.items() if m == name)
        if backed:
            raise ValueError(
                f"mask {name!r} is the validity domain of {backed}; clear or move "
                f"those domains (set_validity) before dropping it"
            )
        self._df = self._df.drop(column)
        self._invalidate_scaler_cache(name, reason=f"mask {name!r} was dropped")
        return self

    def _invalidate_scaler_cache(self, mask: str, *, reason: str | None = None) -> None:
        self._scaler_cache = {
            key: fitted for key, fitted in self._scaler_cache.items() if key[0] != mask
        }
        # a mask redefined inside a using_scaler_factory block is stale for the
        # set-aside rules too, or exiting the block would restore the old membership
        for _, scalers, spaces in self._scaler_stack:
            for cache in (scalers, spaces):
                for key in [key for key in cache if key[0] == mask]:
                    del cache[key]
        for space_name, spec in self._space_specs.items():
            if spec.mask == mask:
                self._named_space_cache.pop(space_name, None)
        # an embedding model fit in the old scaled space would silently project new
        # cells into coordinates the stored ones no longer share, so it goes too
        self._embedding_models = {
            key: model
            for key, model in self._embedding_models.items()
            if key[0] != mask
        }
        # same argument for the clustering space: it holds the old scaler, so keeping it
        # would freeze preprocessing that no longer exists
        self._space_cache = {
            key: space for key, space in self._space_cache.items() if key[0] != mask
        }
        # ...and for stored results: coordinates and clusterings computed on the old
        # membership/scaling would be served as current. External embeddings stay —
        # they were never derived from the scaled features.
        stale_embeddings = [
            key
            for key in self._embeddings
            if key[0] == mask and key not in self._external_embeddings
        ]
        stale_clusterings = [
            name for name, clus in self._clusterings.items() if clus.mask == mask
        ]
        self._drop_stale_results(
            stale_embeddings,
            stale_clusterings,
            reason or f"mask {mask!r} was redefined",
        )

    def _invalidate_feature_fits(self, reason: str) -> None:
        """Drop every fit and stored result whose scaled space no longer exists."""
        self._clear_set_aside_caches()
        self._named_space_cache = {}
        self._scaler_cache = {}
        self._embedding_models = {}
        self._space_cache = {}
        stale_embeddings = [
            key for key in self._embeddings if key not in self._external_embeddings
        ]
        self._drop_stale_results(stale_embeddings, list(self._clusterings), reason)

    def _drop_stale_results(
        self,
        embedding_keys: list[tuple[str, str]],
        clustering_names: list[str],
        reason: str,
    ) -> None:
        for key in embedding_keys:
            del self._embeddings[key]
            self._embedding_params.pop(key, None)
        for name in clustering_names:
            del self._clusterings[name]
        dropped = [f"embedding {m!r}/{n!r}" for m, n in embedding_keys]
        dropped += [f"clustering {n!r}" for n in clustering_names]
        if dropped:
            warnings.warn(
                f"{reason}: dropped {', '.join(dropped)} — they were computed in a "
                f"space that no longer exists; re-run embed()/cluster() (a saved "
                f"analysis is unaffected until you save over it)",
                stacklevel=3,
            )

    def describe(self) -> str:
        """The table at a glance, as formatted text — ``print(ft.describe())``.

        Everything a session accumulates that ``repr`` is too short for:
        masks with sizes, collections, validity domains, stored clusterings
        (with their space and run counts), embeddings (and whether a fitted
        model is still live or only coordinates survive), attached labels,
        plus the scaler rule, transforms, and the table seed. The companion
        to ``folio.describe()`` on the persistence side.

        Returns
        -------
        str
            Multiline human-readable analysis summary.
        """
        from collections import Counter

        lines: list[str] = []
        lines.append(
            f"FeatureTable — {self.n_cells:,} cells × {self.n_features} features "
            f"(id: {self._id_column!r}, seed: {self._seed})"
        )
        try:
            from cellpax.persist import _scaler_tag

            tag = _scaler_tag(self._scaler_factory)
            if isinstance(tag, dict) and tag.get("kind") == "quantile":
                scaler = _describe_quantile_tag(tag)
            elif isinstance(tag, dict):
                # show only the parameters the mode actually uses
                mode = tag.get("mode", "percentile")
                relevant = (
                    ("kind", "mode", "n_sigma")
                    if mode == "sigma"
                    else ("kind", "mode", "lower", "upper")
                )
                scaler = ", ".join(f"{k}={tag[k]}" for k in relevant if k in tag)
            else:
                scaler = str(tag)
        except Exception:  # noqa: BLE001 — a display, never a failure
            scaler = type(self._scaler_factory).__name__
        transform_counts = Counter(
            self._transforms.get(c) or "none" for c in self._features
        )
        transforms = (
            ", ".join(f"{k}×{v}" for k, v in transform_counts.most_common())
            if self._transforms
            else "not preprocessed"
        )
        lines.append(f"scaler: {scaler} · transforms: {transforms}")

        if self._join is not None:
            join = self._join
            factory = join.entries[0].get("factory")
            if isinstance(factory, dict) and factory.get("kind") == "quantile":
                factory = _describe_quantile_tag(factory)
            elif isinstance(factory, dict):
                factory = ", ".join(f"{k}={v}" for k, v in factory.items())
            strata = (
                f"stratified by {join.stratum_column!r}"
                if join.stratum_column
                else "unstratified"
            )
            lines.append(
                f"\ndatasets ({len(join.entries)}) — column {join.column!r}, "
                f"reference {join.reference!r}, {strata}, "
                f"harmonizer: {factory or 'unrecorded'}"
            )
            counts = dict(self._df.group_by(join.column).len().iter_rows())
            for entry in join.entries:
                fit = f"  fit on {entry['fit_mask']!r}" if entry.get("fit_mask") else ""
                marker = "  [reference]" if entry["name"] == join.reference else ""
                lines.append(
                    f"  {entry['name']:<24} {counts.get(entry['name'], 0):>9,}"
                    f"  source ids: {join.source_id_column!r}{fit}{marker}"
                )

        domain_masks = set(self._validity.values())
        lines.append(f"\nmasks ({len(self.masks)})")
        for mask_name in self.masks:
            count = int(self.mask_series(mask_name).sum())
            marker = "  [validity domain]" if mask_name in domain_masks else ""
            lines.append(f"  {mask_name:<24} {count:>9,}{marker}")

        if self._collections:
            lines.append(f"\ncollections ({len(self._collections)})")
            for cname, collection in self._collections.items():
                lines.append(f"  {cname:<24} {len(collection.columns):>3} columns")

        if self._space_specs:
            lines.append(f"\nspaces ({len(self._space_specs)})")
            for row in self.spaces.iter_rows(named=True):
                lines.append(
                    f"  {row['name']:<24} on {row['mask']!r}: {row['columns']} "
                    f"({row['n_features']}), scaler {row['scaler']}, "
                    f"weights {row['weights']}"
                )

        if self._validity:
            lines.append("\nvalidity domains")
            by_mask: dict[str, list[str]] = {}
            for feature, mask_name in self._validity.items():
                by_mask.setdefault(mask_name, []).append(feature)
            for mask_name, features in by_mask.items():
                shown = ", ".join(features[:3])
                more = f" (+{len(features) - 3} more)" if len(features) > 3 else ""
                lines.append(f"  {mask_name} ← {shown}{more}")

        if self._clusterings:
            lines.append(f"\nclusterings ({len(self._clusterings)})")
            for cname, clus in self._clusterings.items():
                runs = (
                    f"  runs={clus.partitions.n_runs}"
                    if getattr(clus, "partitions", None) is not None
                    else "  runs=–"
                )
                seed_note = ""
                if clus.params and clus.params.get("seed") is not None:
                    seed_note = f"  seed={clus.params['seed']}"
                lines.append(
                    f"  {cname:<16} mask={clus.mask}  n={clus.shape[0]:,}  "
                    f"space={clus.space or 'unknown'}{runs}{seed_note}"
                )

        if self._embeddings:
            lines.append(f"\nembeddings ({len(self._embeddings)})")
            for (mask_name, ename), frame in self._embeddings.items():
                dims = len(frame.columns) - 1
                if (mask_name, ename) in self._external_embeddings:
                    origin, _ = self._external_embeddings[(mask_name, ename)]
                    source = f"external ({origin})"
                elif (mask_name, ename) in self._embedding_models:
                    model = self._embedding_models[(mask_name, ename)]
                    source = f"{model.method}, model live"
                else:
                    params = self._embedding_params.get((mask_name, ename)) or {}
                    source = f"{params.get('method', '?')}, coords only"
                lines.append(f"  {mask_name}/{ename:<20} {dims}D  {source}")

        attached = self.labels
        if attached:
            lines.append(f"\nlabels ({len(attached)})")
            for column in attached:
                series = self._df[f"{column}_id"]
                n_clusters = series.drop_nulls().n_unique()
                record = self._label_meta.get(column, {})
                mask_note = f"  mask={record['mask']}" if record.get("mask") else ""
                confidence = (
                    "  +confidence"
                    if f"{column}_confidence" in self._df.columns
                    else ""
                )
                lines.append(
                    f"  {column:<20} {n_clusters:>3} clusters{mask_note}{confidence}"
                )

        internal = (
            {self._id_column}
            | set(self._features)
            | {c for lbl in attached for c in (lbl, f"{lbl}_id", f"{lbl}_confidence")}
        )
        metadata = [c for c in self.columns if c not in internal]
        if metadata:
            shown = ", ".join(metadata[:8])
            more = f", … (+{len(metadata) - 8} more)" if len(metadata) > 8 else ""
            lines.append(f"\nmetadata columns ({len(metadata)}): {shown}{more}")
        return "\n".join(lines)

    def set_scaler_factory(self, scaler_factory: Any) -> "FeatureTable":
        """Swap the scaler factory — reuse an existing table under a new rule.

        The way to move a saved analysis from, say, the percentile clip to the
        sigma clip without rebuilding the table: swap the factory and every
        scaler refits lazily under the new rule the next time a scaled view is
        asked for. Everything computed in the *old* scaled space — cached
        scalers and spaces, fitted models, stored embeddings and clusterings —
        is dropped with a warning naming what went, because serving results
        from a scaling that no longer exists is the audit bug this machinery
        was built to prevent. A saved analysis on disk is unaffected until
        you save over it, so A/B-ing two rules is swap → measure → swap back
        (or hold two loaded tables).

        ``load_feature_table(..., scaler_factory=…)`` is the load-time form of
        the same thing. There is deliberately no *per-call* factory choice:
        that would key every scaler cache on the factory and resurrect the
        combinatorial fitting the redesign removed.

        Parameters
        ----------
        scaler_factory : callable
            Zero-argument callable returning an unfitted scikit-learn transformer.

        Returns
        -------
        FeatureTable
            This table, after invalidating results fitted in the old scaled space.
        """
        if self._scaler_stack:
            raise RuntimeError(
                "set_scaler_factory inside a using_scaler_factory block; the block "
                "restores its outer factory on exit, so swap after it instead"
            )
        validated = _validate_scaler_factory(scaler_factory)
        if validated is self._scaler_factory:
            return self
        self._scaler_factory = validated
        self._invalidate_feature_fits(
            "the scaler factory was swapped, changing every scaled value"
        )
        return self

    @contextmanager
    def using_scaler_factory(self, scaler_factory: Any) -> Iterator["FeatureTable"]:
        """Scale under a different rule for the duration of a ``with`` block.

        The temporary form of :meth:`set_scaler_factory`, for a one-off pass in
        another space — clustering on a pre-tuned embedding under the identity
        scaler, say, in a table that otherwise sigma-clips::

            with ft.using_scaler_factory(cpx.identity_scaler_factory()):
                ft.cluster("exc", columns="zembed", name="z_subclass")

        Scalers and clustering spaces are fit fresh inside the block and
        discarded on exit, when the outer factory and its cached fits come back
        untouched. Nothing else is managed: embeddings, clusterings, and labels
        made inside the block stay on the table afterwards, and keeping track of
        which rule produced them is up to you. ``save`` and
        ``set_scaler_factory`` are refused inside the block, since either would
        record a rule the table is about to drop.

        Parameters
        ----------
        scaler_factory : callable
            Zero-argument callable returning an unfitted scikit-learn transformer.

        Returns
        -------
        contextmanager
            Yields this table, scaling under ``scaler_factory``.
        """
        validated = _validate_scaler_factory(scaler_factory)
        self._scaler_stack.append(
            (self._scaler_factory, self._scaler_cache, self._space_cache)
        )
        self._scaler_factory = validated
        self._scaler_cache = {}
        self._space_cache = {}
        try:
            yield self
        finally:
            self._scaler_factory, self._scaler_cache, self._space_cache = (
                self._scaler_stack.pop()
            )

    def _clear_set_aside_caches(self) -> None:
        for _, scalers, spaces in self._scaler_stack:
            scalers.clear()
            spaces.clear()

    def set_id_column(
        self,
        name: str,
        *,
        id_map: Any = None,
        on: str | None = None,
    ) -> "FeatureTable":
        """Set (or bring in) the unique cell-id column after construction.

        If ``name`` is already a column it just becomes the id. Otherwise pass an
        ``id_map`` (a ``[<key>, name]`` frame, e.g. ``['root_id', 'cell_id']``); it
        is left-joined on the shared key (or ``on``) to add ``name``. Every cell
        must map and ids must be unique.

        Parameters
        ----------
        name : str
            Existing or incoming column to use as the cell identifier.
        id_map : dataframe-like, optional
            Two-column mapping used when ``name`` is not already present.
        on : str, optional
            Join key shared by the table and ``id_map``.

        Returns
        -------
        FeatureTable
            This table with its identifier column updated.

        Raises
        ------
        ValueError
            If the identifier cannot be added or is null or non-unique.
        """
        if name not in self._df.columns:
            if id_map is None:
                raise ValueError(f"{name!r} is not a column; pass an id_map to add it")
            self._df = _apply_id_map(self._df, id_map, name, on=on)
        column = self._df[name]
        if column.null_count() or column.n_unique() != self._df.height:
            raise ValueError(f"{name!r} must be non-null and unique")
        previous = self._id_column
        self._id_column = name
        if previous != name:
            self._rekey_stored_results(previous, name)
        return self

    def _rekey_stored_results(self, old: str, new: str) -> None:
        """Carry stored embeddings and clusterings across an id-column change.

        Both hold cell ids — embedding frames as a column, clusterings as an
        array — so leaving them keyed by the old ids would break every read
        that joins on the new ones.
        """
        if not self._embeddings and not self._clusterings:
            return
        mapping_frame = self._df.select(old, new)
        rekeyed = {}
        for key, frame in self._embeddings.items():
            if old in frame.columns:
                coordinate_columns = [c for c in frame.columns if c != old]
                frame = frame.join(mapping_frame, on=old, how="left").select(
                    new, *coordinate_columns
                )
            rekeyed[key] = frame
        self._embeddings = rekeyed
        mapping = dict(zip(mapping_frame[old].to_list(), mapping_frame[new].to_list()))
        for clus in self._clusterings.values():
            clus._cell_ids = np.asarray([mapping[c] for c in clus._cell_ids])

    def add_features(
        self,
        source: pl.DataFrame,
        features: Sequence[str] | None = None,
        *,
        on: str | None = None,
        feature_metadata: pl.DataFrame | None = None,
        allow_missing: bool = False,
        collection: str | None = None,
    ) -> "FeatureTable":
        """Join additional feature columns from another source and register them.

        ``source`` is keyed on ``on`` (default: the id column). ``features``
        defaults to every column of ``source`` except ``on``; pass a list to
        select a subset. They are left-joined onto the table and added to the
        feature set; ``feature_metadata`` (a ``feature_id`` + attribute frame)
        extends ``var`` for them. By default every cell must be covered
        (``allow_missing=True`` permits nulls, which then can't be scaled). Pass
        ``collection`` to also define a feature collection of exactly these
        features in the same call.

        Parameters
        ----------
        source : polars.DataFrame
            Keyed frame containing the feature columns to add.
        features : sequence of str, optional
            Columns to add; by default all columns except the join key.
        on : str, optional
            Join key, defaulting to :attr:`id_column`.
        feature_metadata : polars.DataFrame, optional
            Metadata keyed by ``feature_id`` for the new features.
        allow_missing : bool, default=False
            Whether cells without matching feature values are permitted.
        collection : str, optional
            Name of a collection to create from the added features.

        Returns
        -------
        FeatureTable
            This table with the features registered.

        Raises
        ------
        ValueError
            If keys, features, or coverage are invalid.
        TypeError
            If a selected feature is not numeric.
        """
        if not isinstance(source, pl.DataFrame):
            source = pl.from_pandas(source)
        on = on or self._id_column
        if on not in source.columns or on not in self._df.columns:
            raise ValueError(f"join key {on!r} must be in both the table and source")
        if features is None:
            features = [c for c in source.columns if c != on]
        else:
            features = list(features)
        if not features:
            raise ValueError("no feature columns to add")
        if source[on].n_unique() != source.height:
            raise ValueError(f"source has duplicate {on!r} keys")
        missing = [f for f in features if f not in source.columns]
        if missing:
            raise ValueError(f"features not in source: {missing}")
        clash = [f for f in features if f in self._df.columns]
        if clash:
            raise ValueError(f"features already present in the table: {clash}")
        non_numeric = [f for f in features if not source.schema[f].is_numeric()]
        if non_numeric:
            raise TypeError(f"features must be numeric: {non_numeric}")
        reserved = [f for f in features if f.startswith(_MASK_PREFIX)]
        if reserved:
            raise ValueError(
                f"feature names cannot start with {_MASK_PREFIX!r}: {reserved}"
            )

        joined = self._df.join(source.select(on, *features), on=on, how="left")
        if not allow_missing:
            uncovered = [f for f in features if joined[f].null_count()]
            if uncovered:
                raise ValueError(
                    f"source does not cover every cell for: {uncovered} "
                    "(pass allow_missing=True to permit nulls)"
                )
        if self._join is not None:
            warnings.warn(
                f"{features} were added to a joined table without harmonization; "
                f"their values are still in each dataset's own units",
                stacklevel=2,
            )
        self._df = joined
        self._features = self._features + features
        new_var = pl.DataFrame({"feature_id": features})
        if feature_metadata is not None:
            new_var = new_var.join(
                feature_metadata.filter(pl.col("feature_id").is_in(features)),
                on="feature_id",
                how="left",
            )
        self._var = pl.concat([self._var, new_var], how="diagonal")
        self._clear_set_aside_caches()
        self._named_space_cache.clear()
        self._scaler_cache.clear()
        self._embedding_models.clear()
        self._space_cache.clear()
        if collection is not None:
            self.define_features(collection, columns=features)
        return self

    # -- feature collections ---------------------------------------------------

    @property
    def var(self) -> pl.DataFrame:
        """Per-feature metadata frame (``feature_id`` + any supplied columns)."""
        return self._var

    @property
    def collections(self) -> _CollectionAccessor:
        """Accessor for defined feature collections: ``ft.collections['axon']``."""
        return _CollectionAccessor(self)

    @property
    def transforms(self) -> dict[str, str | None]:
        """Per-feature preprocessing transforms resolved by ``preprocess``."""
        return dict(self._transforms)

    @property
    def _collection_names(self) -> list[str]:
        return list(self._collections)

    def _collection(self, name: str) -> FeatureCollection:
        if name not in self._collections:
            raise KeyError(
                f"Unknown collection {name!r}; defined: {self._collection_names}"
            )
        return self._collections[name]

    def define_features(
        self,
        name: str,
        *,
        columns: Sequence[str] | None = None,
        family: str | Sequence[str] | None = None,
        modality: str | Sequence[str] | None = None,
        predicate: pl.Expr | None = None,
        valid_where: str | None = None,
    ) -> "FeatureTable":
        """Define a named, composable feature collection.

        Provide exactly one selector: an explicit ``columns`` list, a ``family`` or
        ``modality`` value(s) (requires that column in ``feature_metadata``), or a
        polars ``predicate`` over the feature metadata.

        ``valid_where`` names a mask and declares the selected features' validity
        domain in the same call — shorthand for a following ``set_validity``. See
        :meth:`set_validity` for what a validity domain means.

        Parameters
        ----------
        name : str
            Collection name.
        columns : sequence of str, optional
            Explicit feature names.
        family, modality : str or sequence of str, optional
            Values selected from the corresponding feature-metadata column.
        predicate : polars.Expr, optional
            Expression evaluated against feature metadata.
        valid_where : str, optional
            Existing mask declaring where the selected features are valid.

        Returns
        -------
        FeatureTable
            This table with the collection registered.

        Raises
        ------
        ValueError
            If the selector is ambiguous or selects invalid or no features.
        """
        selectors = [
            columns is not None,
            family is not None,
            modality is not None,
            predicate is not None,
        ]
        if sum(selectors) != 1:
            raise ValueError(
                "Provide exactly one of columns / family / modality / predicate"
            )
        if columns is not None:
            chosen = list(columns)
        elif predicate is not None:
            chosen = self._var.filter(predicate)["feature_id"].to_list()
        else:
            key = "family" if family is not None else "modality"
            want = family if family is not None else modality
            if key not in self._var.columns:
                raise ValueError(f"No {key!r} column in feature_metadata")
            want = [want] if isinstance(want, str) else list(want)
            chosen = self._var.filter(pl.col(key).is_in(want))["feature_id"].to_list()
        unknown = [c for c in chosen if c not in self._features]
        if unknown:
            raise ValueError(f"Collection references non-feature columns: {unknown}")
        if not chosen:
            raise ValueError(f"Collection {name!r} selects no features")
        self._collections[name] = FeatureCollection(name, _dedup(chosen))
        if valid_where is not None:
            self.set_validity(columns=chosen, where=valid_where)
        return self

    # -- validity domains --------------------------------------------------------

    def set_validity(
        self,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        *,
        where: str | None,
    ) -> "FeatureTable":
        """Declare the validity domain of features: the mask where they inform.

        A feature can be measurable for a cell and still be meaningless for it —
        a truncated reconstruction yields an axon length, it just says nothing
        about the cell's type. That distinction cannot be recovered from the
        values (the numbers look fine), so it has to be declared, and this is
        the declaration: ``where`` names a mask, and the selected features are
        informative *only for cells in it*. Everywhere else they are garbage
        that happens to parse.

        The domain is a first-class input, not advice: ``propagate_labels``
        warns when asked to propagate on features whose domain doesn't cover
        the target, and ``ladder=`` uses the domains to give each cell the
        richest features that are actually valid for it. ``validity()`` /
        ``fully_valid()`` / ``validity_patterns()`` are the read side.

        ``where=None`` clears the selected features back to valid-everywhere.
        The mask must already exist (``add_mask`` first) — a domain is
        provenance, and a named mask is the only form of it that persists,
        composes with ``based_on``, and shows in ``ft.masks``. A mask that
        backs a validity domain can't be dropped while it does.

        Parameters
        ----------
        columns : str, FeatureCollection, sequence of str, or None
            Features whose validity domain is changed.
        where : str or None
            Existing mask name, or ``None`` to clear the restriction.

        Returns
        -------
        FeatureTable
            This table with updated validity metadata.

        Raises
        ------
        ValueError
            If a feature or mask is unknown or ``where`` is ``"all"``.
        """
        chosen = self._resolve_columns(columns)
        if where is None:
            for column in chosen:
                self._validity.pop(column, None)
            return self
        if where == _DEFAULT_MASK:
            raise ValueError(
                "the 'all' mask is the default domain; pass where=None to clear"
            )
        self.mask_series(where)  # raises with the available masks if unknown
        # a column holds one domain, so a second declaration replaces the first —
        # declaring per-class domains over shared columns silently keeps only the last
        replaced = {
            self._validity[c] for c in chosen if self._validity.get(c, where) != where
        }
        if replaced:
            n = sum(1 for c in chosen if self._validity.get(c, where) != where)
            warnings.warn(
                f"set_validity replaced the domain of {n} column(s) previously valid "
                f"on {sorted(replaced)} with {where!r}; a column has one domain, so "
                f"to keep both, declare a mask covering their union",
                stacklevel=2,
            )
        for column in chosen:
            self._validity[column] = where
        return self

    @property
    def validity_domains(self) -> dict[str, str]:
        """Feature → mask name, for features with a restricted validity domain."""
        return dict(self._validity)

    def validity(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> np.ndarray:
        """Boolean ``(n_cells, n_features)`` validity, aligned with ``features()``.

        Entry ``(i, j)`` is whether column *j* is informative for cell *i* of
        ``mask`` — membership of the cell in the column's validity mask, or
        ``True`` everywhere for a column with no declared domain.

        Parameters
        ----------
        mask : str, optional
            Cell mask defining output rows.
        columns : str, FeatureCollection, sequence of str, or None
            Features defining output columns.

        Returns
        -------
        ndarray of bool
            Validity matrix with shape ``(n_selected_cells, n_features)``.
        """
        cols = self._resolve_columns(columns)
        member = self.mask_series(mask).to_numpy()
        out = np.ones((int(member.sum()), len(cols)), dtype=bool)
        for j, column in enumerate(cols):
            domain = self._validity.get(column)
            if domain is not None:
                out[:, j] = self.mask_series(domain).to_numpy()[member]
        return out

    def fully_valid(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> np.ndarray:
        """Per-cell boolean: every selected column is valid for this cell.

        The coverage question a collection answers as a whole — ``mask`` row
        order, ready to combine with ``features(mask)``.

        Parameters
        ----------
        mask : str, optional
            Cell mask defining output rows.
        columns : str, FeatureCollection, sequence of str, or None
            Features to require.

        Returns
        -------
        ndarray of bool
            One value per selected cell.
        """
        return self.validity(mask, columns=columns).all(axis=1)

    def validity_patterns(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> pl.DataFrame:
        """The distinct per-cell validity patterns and how many cells hold each.

        One row per pattern, largest first: ``n_cells``, ``n_invalid``, and
        ``invalid_features`` (the columns that are *not* valid under it).
        Truncation is positional, so in practice a table collapses to a handful
        of patterns — the shape that makes per-pattern models viable later.

        Parameters
        ----------
        mask : str, optional
            Cell mask to summarize.
        columns : str, FeatureCollection, sequence of str, or None
            Features defining each pattern.

        Returns
        -------
        polars.DataFrame
            Distinct patterns with counts and invalid feature names.
        """
        cols = self._resolve_columns(columns)
        matrix = self.validity(mask, columns=cols)
        patterns, counts = np.unique(matrix, axis=0, return_counts=True)
        order = np.argsort(counts)[::-1]
        return pl.DataFrame(
            {
                "n_cells": counts[order].astype(np.int64),
                "n_invalid": (~patterns[order]).sum(axis=1).astype(np.int64),
                "invalid_features": [
                    [cols[j] for j in np.flatnonzero(~row)] for row in patterns[order]
                ],
            }
        )

    def _resolve_columns(
        self, columns: str | FeatureCollection | Sequence[str] | None
    ) -> list[str]:
        if columns is None:
            return list(self._features)
        if isinstance(columns, FeatureCollection):
            chosen = list(columns.columns)
        elif isinstance(columns, str):
            chosen = list(self._collection(columns).columns)
        else:
            chosen = list(columns)
        unknown = [c for c in chosen if c not in self._features]
        if unknown:
            raise ValueError(f"Not declared as features: {unknown}")
        return chosen

    def _validated_space(
        self,
        space: FittedSpace,
        mask: str | None,
        columns: str | FeatureCollection | Sequence[str] | None,
        *,
        population: str = "the mask",
        cross_mask: bool = False,
    ) -> list[str]:
        """Check a caller-supplied ``space=`` against the columns and cells it serves.

        Every ``space=`` consumer routes through here, so a new one cannot quietly
        skip a check — which is how ``triage_labels`` came to be the only one
        without the population check after the others gained it.

        Returns the space's own columns. They *replace* ``columns`` rather than
        merely agreeing with it: a space carries its column order, and
        ``transform`` expects rows in that order.

        The population check is on by default. ``cross_mask=True`` opts out, for
        the consumers where a space fit elsewhere is deliberate — ``cluster``
        documents passing a parent's space for a child mask, and ``embed`` and
        ``parametrize`` follow it. A space built directly through
        :meth:`~cellpax.space.FittedSpace.fit` carries no mask and is never
        checked, which is the escape hatch for a deliberate cross-population
        comparison.

        Parameters
        ----------
        space : FittedSpace
            The caller's representation.
        mask : str or None
            The population the space is about to be applied to.
        columns : str, FeatureCollection, sequence of str, or None
            The caller's column choice, which must not contradict the space's.
        population : str, default 'the mask'
            Noun phrase naming ``mask`` in the error message.
        cross_mask : bool, default False
            Skip the population check.

        Returns
        -------
        list of str
            The space's columns, in its own order.

        Raises
        ------
        ValueError
            If ``columns`` contradicts the space, or it was fit on another mask.
        """
        cols = list(space.columns)
        if columns is not None and self._resolve_columns(columns) != cols:
            raise ValueError(
                f"space= was fit on {cols}, which disagrees with columns=; "
                f"omit columns= to use the space's own"
            )
        if not cross_mask and space.mask is not None and space.mask != mask:
            raise ValueError(
                f"space= was fit on mask {space.mask!r}, but {population} is "
                f"{mask!r}; a PCA rotates to its own population's correlation "
                f"structure (and any feature_weights with it), so the two have to "
                f"be the same mask — refit with ft.space({mask!r}, ...)"
            )
        return cols

    # -- preprocessing ---------------------------------------------------------

    def preprocess(
        self,
        *,
        skew_screen: bool = True,
        method: str | None = "ihs",
        threshold: float = 1.5,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> "FeatureTable":
        """Resolve per-feature transforms applied before scaling (unified layer).

        With ``skew_screen`` (default), each selected feature whose right-skewness
        exceeds ``threshold`` is transformed with ``method`` (``"ihs"`` by default —
        it handles zeros and negatives; ``"log"``/``"sqrt"`` are skipped for
        features with negative values). With ``skew_screen=False`` the screen is
        bypassed and ``method`` is applied to *every* selected feature (still
        skipping ``"log"``/``"sqrt"`` on negatives) — the way to set a transform
        explicitly. ``method=None`` clears the selected features back to identity.
        Transforms are recorded per feature and applied whenever features are
        scaled; changing them drops every fit and stored result computed under
        the old transforms.

        Parameters
        ----------
        skew_screen : bool, default=True
            Apply the transform only to sufficiently right-skewed features.
        method : {"ihs", "log", "sqrt"} or None, default="ihs"
            Transform to record, or ``None`` to restore identity transforms.
        threshold : float, default=1.5
            Skewness threshold used when ``skew_screen`` is true.
        columns : str, FeatureCollection, sequence of str, or None
            Features to update.

        Returns
        -------
        FeatureTable
            This table after invalidating feature-dependent fitted results.

        Raises
        ------
        ValueError
            If ``method`` is unsupported or a feature collection is unknown.
        """
        if method is not None and method not in {"ihs", "log", "sqrt"}:
            raise ValueError("method must be 'ihs', 'log', 'sqrt', or None")
        for column in self._resolve_columns(columns):
            transform: str | None = None
            if method is not None:
                sample = self._df[column].drop_nulls().to_numpy()
                eligible = not (
                    method in {"log", "sqrt"}
                    and sample.size
                    and float(sample.min()) < 0
                )
                if skew_screen:
                    if sample.size and _skew(sample) > threshold and eligible:
                        transform = method
                elif eligible:
                    transform = method
            self._transforms[column] = transform
        self._invalidate_feature_fits("preprocess() changed the per-feature transforms")
        return self

    # -- clustering ------------------------------------------------------------

    def _group_values(
        self, column: str, mask: str | None, *, allow_null: bool = False
    ) -> np.ndarray:
        """A column's values over a mask, as strings, for grouping its cells."""
        if column not in self._df.columns:
            raise KeyError(f"unknown column {column!r}")
        values = self._df.filter(self.mask_series(mask))[column].cast(pl.String)
        if values.null_count() and not allow_null:
            raise ValueError(f"{values.null_count()} cells have no {column!r}")
        return np.asarray(values.to_list(), dtype=object if allow_null else str)

    @_accepts_space_name("mask")
    def cluster(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        n_neighbors: int | Sequence[int] = 30,
        resolution: float | Sequence[float] = 1.0,
        n_times: int = 1,
        min_cluster_size: int = 1,
        mutual_only: bool = False,
        graph_type: str | Sequence[str] = "knn",
        prune: float = 0.0,
        metric: str = "minkowski",
        normalize: bool = True,
        method: str = "average",
        pca: bool | float = 0.95,
        alpha: float = 0.0,
        eigenvalue_floor: float = 0.0,
        space: FittedSpace | str | None = None,
        feature_weights: np.ndarray | None = None,
        seed: int | None = None,
        n_jobs: int = -1,
        name: str | None = None,
        order_by: str | None = None,
        order_agg: Literal["mean", "median"] = "mean",
        order_ascending: bool = True,
        balance: str | None = None,
        prior: str | None = None,
        prior_strength: float = 1.0,
    ) -> "Clustering":
        """Consensus-cluster a mask's scaled features into a ``Clustering``.

        Parameters
        ----------
        mask : str, optional
            Which cells to cluster. ``None`` uses every cell.
        columns : str or FeatureCollection or sequence of str, optional
            Which features to compare on. ``None`` uses every feature.
        n_neighbors : int or sequence of int, default 30
            Neighbourhood size for the kNN graph. A sequence sweeps it as a consensus
            axis; a population smaller than ``n_neighbors`` cannot form its own community.
        resolution : float or sequence of float, default 1.0
            Leiden resolution. A sequence sweeps it. See the notes — this is the parameter
            that bounds how many clusters are reachable at all.
        n_times : int, default 1
            Repeats per ``(graph_type, n_neighbors, resolution)`` combination, each with
            its own seed.
        min_cluster_size : int, default 1
            Clusters smaller than this become ``-1`` in each run.
        mutual_only : bool, default False
            Keep only mutual kNN edges. Applies to ``graph_type="knn"`` only; the weighted
            forms are symmetrised by their own rule.
        graph_type : str or sequence of str, default 'knn'
            Edge weighting: ``'knn'`` (unweighted), ``'knn_distance'``, ``'snn_jaccard'``,
            or ``'umap_fuzzy'``. A sequence sweeps it as a third consensus axis. See
            :func:`~cellpax.clustering.kneighbor_graph` for how they differ.
        prune : float, default 0.0
            Jaccard floor for ``graph_type="snn_jaccard"``: edges at or below it are
            dropped. Ignored by every other weighting. Seurat uses ``1/15``. Raising it
            denoises dense regions but can strand cells in sparse ones, which
            ``kneighbor_graph`` counts as ``n_isolated`` and warns about.
        metric : str, default="minkowski"
            Distance metric used to construct nearest-neighbor graphs.
        normalize : bool, default True
            Divide co-clustering counts by the runs that kept both cells, giving
            similarities in ``[0, 1]`` rather than raw counts.
        method : {'average', 'single', 'complete'}, default 'average'
            Linkage for the hierarchy built over the consensus.
        pca : bool or float, default 0.95
            Cumulative explained variance to keep before building the graph, or ``False``
            for the raw scaled features at full dimensionality. ``True`` means ``0.95``.
        alpha : float, default 0.0
            Whitening strength: component *j* is scaled by ``λ_j ** (-alpha/2)``. ``0.0``
            leaves PCA's own scaling alone, ``1.0`` equalises the retained components.
            Requires ``pca`` to be on.
        eigenvalue_floor : float, default 0.0
            Added to each eigenvalue before the ``alpha`` scaling, bounding how much a
            near-degenerate component can be amplified. ``ft.space(mask).noise_floor`` is
            the recommended value whenever ``alpha > 0``.
        space : FittedSpace or str, optional
            Pre-fitted representation. It cannot be combined with ``pca``, ``alpha``,
            ``eigenvalue_floor``, or ``feature_weights`` choices.
        feature_weights : ndarray, optional
            Per-feature multipliers frozen into the fitted PCA space.
        seed : int, optional
            Seeds every run reproducibly.
        n_jobs : int, default -1
            Parallel workers for the Leiden runs.
        name : str, optional
            Store the result under this name for later ``label`` / ``clustering`` /
            ``compare`` use, and for persistence.
        order_by : str, optional
            Column whose per-cluster aggregate orders the cluster ids at every cut.
        order_agg : {'mean', 'median'}, default 'mean'
            How ``order_by`` is aggregated within a cluster.
        order_ascending : bool, default True
            Direction of that ordering, so cluster 0 is the smallest by default.
        balance : str, optional
            Column of groups, typically a joined table's dataset column. Every cell takes
            ``n_neighbors // n_groups`` of its neighbours from each group rather than its
            nearest overall, so a small offset between datasets cannot make a cluster of
            its own. A type only one dataset has still tends to come out, with a minority
            of the other dataset's cells in it.
        prior : str, optional
            Column of labels that nudge the graph, null where a cell has none. Edges
            between cells with the same label are multiplied by ``1 + prior_strength``,
            edges between different labels divided by it, and the rest left alone.
        prior_strength : float, default 1.0
            How hard ``prior`` pulls; ``0`` ignores it.

        Returns
        -------
        Clustering
            A :class:`~cellpax.clustering.Clustering` — a ``SimilarityMatrix`` that also
            remembers the mask, cell ids, columns and space, so
            ``clus.label(distance_threshold=…)`` needs no mask restated, and that carries
            the individual runs as ``clus.partitions``.

        Notes
        -----
        Clustering runs on the mask's *scaled* features, so ``preprocess`` transforms and
        the per-mask scaler apply, reduced by PCA before the kNN graph is built.

        ``resolution`` is the one parameter that decides how many clusters you can
        possibly get, because the consensus is never coarser than the runs it
        averages. It defaults to Leiden's own ``1.0``, which on a kNN graph of a few
        thousand cells splits into a dozen or more communities per run.

        Sweeping wide does not buy you every grain at once. Pooled runs of differing
        grain average together, so two cells that only the coarse runs group land at
        the fraction of runs that were coarse enough — a middling similarity that then
        needs exactly the threshold you were hoping not to have to guess. The way out
        is to sweep geometrically, ``np.geomspace(0.02, 1.5, 12)``, so the low end is
        sampled densely enough to resolve the coarse structure; read
        ``clus.partitions.by_setting()``, where cluster count plateaus against
        resolution and each plateau is a grain the data supports; then cut one band at
        a time with ``clus.restrict(resolution_max=…)``. Within a band the runs agree,
        the consensus is near-binary, and every threshold gives the same answer.

        ``pca`` is the explained variance kept — ``0.95`` by default, matching
        ``propagate_labels``, so clusters and the propagation of those clusters live
        in one space. This is the space phenograph-style clustering is conventionally
        run in: correlated features stop each counting separately toward the neighbor
        distances, and the graph is built on a denoised, cheaper matrix. Pass
        ``False`` for the raw scaled features at full dimensionality.

        A reduced space can split more finely than the full one — components that
        contributed little variance also contributed little separation, so groups
        that held together on their strength come apart. Re-read
        ``threshold_scan()`` when changing ``pca`` rather than reusing a threshold
        chosen under the other setting.

        ``alpha`` partially whitens the retained components, scaling component *j* by
        ``λ_j ** (-alpha/2)``. ``0.0`` is the default and leaves component scales as PCA
        produced them. Worth sweeping because truncating PCA is a rotation plus a
        truncation and not a reweighting: a block of features measuring one thing several
        ways collapses into a single high-eigenvalue component that then dominates
        Euclidean distance exactly as much as the raw block did. With dozens of
        engineered features rather than thousands of genes that does not average out.
        ``1.0`` equalises the retained components entirely.

        Two things to watch with ``alpha``. Whitening amplifies the *smallest retained*
        component most, so a truncation chosen by cumulative variance becomes a
        discontinuity — the last kept component gets full weight and the first dropped
        one gets none. ``eigenvalue_floor=ft.space(mask).noise_floor`` bounds that. And
        the clustering space diverges from the space ``embed`` builds a UMAP in, so at
        ``alpha > 0`` labels will look *worse* on an existing UMAP even when the
        clustering improved; score the change on ``cellpax.validate``, not on the figure.

        ``feature_weights`` (from :func:`~cellpax.diagnostics.block_weights`)
        folds per-feature multipliers into the space the graph is built in, so
        a correlated block counts once rather than once per column — the
        pre-rotation counterpart of ``alpha``, and they compose. ``space=``
        goes further and supplies the whole representation as a prebuilt
        :class:`~cellpax.space.FittedSpace`, the same object ``embed`` and
        ``overcluster`` accept — which is how one weighted (or whitened) fit
        provably serves every consumer. A passed space *is* the representation
        choice, so combining it with ``pca=`` / ``alpha=`` /
        ``feature_weights=`` raises rather than picking one silently; apply
        whitening via ``space.with_alpha(...)`` before passing. One
        bookkeeping consequence: weights are arrays, so ``params`` records
        their digest rather than their values — replaying a weighted run goes
        through the persisted space, not through ``params`` alone.

        ``graph_type`` selects the edge weighting, and may be a list to sweep it as a
        third consensus axis alongside resolution and seed — see
        :func:`~cellpax.clustering.kneighbor_graph` for the three weightings and their
        different failure modes. Sweeping it marginalises over a choice the consensus
        otherwise takes on faith. But resolution is not comparable across weightings, so
        pool on realised grain (``clus.restrict(n_clusters_min=…, n_clusters_max=…)``)
        and check ``axis_stability(clus.partitions, reference)`` (a module-level
        function) to see that no one weighting is being averaged in against the rest.

        ``order_by`` names a column — typically ``"soma_depth_um"`` — whose values
        are carried onto the ``Clustering`` so every ``label()`` cut of it comes back
        with cluster ids already ordered by that column's per-cluster ``order_agg``
        (``ascending`` by default, so cluster 0 is the shallowest). Ordering at cut
        time rather than after the fact is what keeps two thresholds of the same
        clustering numbered consistently; without it each cut numbers clusters in
        whatever order the dendrogram happens to produce.
        """
        from cellpax.clustering import Clustering, _leiden_partitions

        cols = self._resolve_columns(columns)
        # the space seed keeps the user's value (None = deterministic full-SVD fit,
        # shared across runs); only the ensemble gets a derived per-call seed, so a
        # sweep of named runs still shares one PCA rather than refitting it
        resolved_seed = (
            seed if seed is not None else self._derive_seed("cluster", mask, name)
        )
        weight_digest = (
            None
            if feature_weights is None
            else hashlib.blake2b(
                np.asarray(feature_weights, dtype=float).tobytes(), digest_size=8
            ).hexdigest()
        )
        if space is not None:
            # a passed space already embodies the representation choices, so
            # arguments that would re-make them are conflicts, not preferences
            if feature_weights is not None:
                raise ValueError(
                    "pass feature_weights when cluster builds the space, or bake "
                    "them into the space you pass — not both"
                )
            if pca is not True and pca != 0.95:
                raise ValueError(
                    "space= already fixes the representation; drop pca= (it would "
                    "be silently ignored otherwise)"
                )
            if alpha or eigenvalue_floor:
                raise ValueError(
                    "space= already fixes the representation; apply alpha via "
                    "space.with_alpha(...) before passing it"
                )
            cols = self._validated_space(space, mask, columns, cross_mask=True)
            pca = None  # params marker: representation came from a passed space
            # the space applies ITS OWN frozen scaler (transform, not
            # transform_scaled): a parent's space passed for a child mask must
            # not be fed the child's rescaled values — that would silently mix
            # child scaling with parent rotation
            data = space.transform(self.features(mask, scaled=False, columns=cols))
            space_label = space.label
        elif pca is False:
            if alpha:
                raise ValueError(
                    "alpha weights PCA components, so it needs pca to be on; pass "
                    "pca=0.95 (or a component count) alongside alpha"
                )
            if feature_weights is not None:
                raise ValueError(
                    "feature_weights are frozen into the fitted space, so they "
                    "need pca to be on; pass pca=0.95 (or a component count)"
                )
            data = self.features(mask, scaled=True, columns=cols)
            space_label = "scaled"
        else:
            variance = 0.95 if pca is True else float(pca)
            fitted = self.space(
                mask,
                columns=cols,
                explained_variance=variance,
                alpha=alpha,
                eigenvalue_floor=eigenvalue_floor,
                feature_weights=feature_weights,
                seed=seed,
            )
            data = fitted.transform_scaled(
                self.features(mask, scaled=True, columns=cols)
            )
            space_label = fitted.label
        if prior_strength < 0:
            raise ValueError(f"prior_strength must be >= 0, got {prior_strength}")
        groups = None if balance is None else self._group_values(balance, mask)
        codes = None
        if prior is not None:
            values = self._group_values(prior, mask, allow_null=True)
            known = sorted({v for v in values if v is not None})
            code = {v: i for i, v in enumerate(known)}
            codes = np.array([code.get(v, -1) for v in values], dtype=np.int64)
        partitions = _leiden_partitions(
            data,
            groups=groups,
            prior=codes,
            prior_strength=prior_strength,
            n_neighbors=list(n_neighbors)
            if isinstance(n_neighbors, (list, tuple))
            else n_neighbors,
            resolution_parameter=list(resolution)
            if isinstance(resolution, (list, tuple))
            else resolution,
            graph_type=graph_type,
            prune=prune,
            metric=metric,
            n_times=n_times,
            min_cluster_size=min_cluster_size,
            mutual_only=mutual_only,
            seed=resolved_seed,
            n_jobs=n_jobs,
        )
        params = {
            "columns": list(cols),
            "n_neighbors": list(np.atleast_1d(n_neighbors).tolist()),
            "resolution": list(np.atleast_1d(resolution).tolist()),
            "n_times": n_times,
            "min_cluster_size": min_cluster_size,
            "mutual_only": mutual_only,
            "graph_type": list(np.atleast_1d(graph_type).tolist()),
            "prune": prune,
            "metric": metric,
            "normalize": normalize,
            "method": method,
            "pca": pca,
            "alpha": alpha,
            "eigenvalue_floor": eigenvalue_floor,
            # arrays can't ride in a JSON manifest: the digest identifies the
            # weights, and the weighted space itself persists — so replaying a
            # weighted run goes through the stored space, not params alone
            "feature_weights": weight_digest,
            "space": space_label,
            "seed": resolved_seed,
        }
        if balance is not None:
            params["balance"] = balance
        if prior is not None:
            params |= {"prior": prior, "prior_strength": float(prior_strength)}
        order_values = None
        if order_by is not None:
            if order_by not in self._df.columns:
                raise KeyError(f"Unknown column {order_by!r} for order_by")
            frame = self._df.filter(self.mask_series(mask))
            order_values = frame[order_by].cast(pl.Float64).to_numpy()
        result = Clustering(
            None,  # the consensus is derived from the runs only if something reads it
            cell_ids=self._cell_ids(mask),
            mask=mask or _DEFAULT_MASK,
            columns=tuple(cols),
            space=space_label,
            normalized=normalize,
            method=method,
            order_by=order_by,
            order_values=order_values,
            order_agg=order_agg,
            order_ascending=order_ascending,
            partitions=partitions,
            params=params,
        )
        if name is not None:
            self._clusterings[name] = result
        return result

    @_accepts_space_name("mask")
    def neighborhood_purity(
        self,
        labels: "LabelSet | str",
        *,
        mask: str | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        n_neighbors: int = 20,
        space: FittedSpace | str | None = None,
    ) -> pl.DataFrame:
        """Per-cell label purity among self-excluded nearest feature-space neighbors.

        ``labels`` is a ``LabelSet`` or the name of an (attached) label column
        (see ``labelset``). For each cell, looks at its ``n_neighbors`` nearest
        *other* cells in scaled feature space and reports the fraction that
        share its label — 1.0 means a cell's whole neighborhood agrees with
        it, 0.0 means none of it does. A quick check of how well a clustering
        respects local structure (ported from dfc's neighborhood purity).

        Parameters
        ----------
        labels : LabelSet or str
            Labels, or the name of an attached label column.
        mask : str, optional
            Cells on which to evaluate purity.
        columns : str, FeatureCollection, sequence of str, or None
            Feature space used to find neighbors.
        n_neighbors : int, default=20
            Number of self-excluded neighbors per cell.
        space : FittedSpace or str, optional
            The representation neighbors are found in, from :meth:`space`. ``None``
            — the default — uses the **raw scaled features at full
            dimensionality**, unlike ``cluster``, which reduces to ``pca(0.95)``.
            Pass ``ft.space(mask, columns=…, feature_weights=w)`` to measure purity
            in the space the labels were actually built in: purity read off an
            unweighted space is a verdict about a geometry the clustering never
            used. Must have been fit on the mask being evaluated.

        Returns
        -------
        polars.DataFrame
            Cell identifiers, per-cell purity, and ``mutual_fraction`` — the share
            of each cell's neighbours that name it back. Low purity reads two ways,
            and the reciprocity separates them: reciprocated, the cell really is
            among cells of another label; unreciprocated, it is in a sparse region
            and merely has nothing closer, which indicts the reconstruction rather
            than the label.
        """
        from cellpax.clustering import neighborhood_purity as _neighborhood_purity

        labels = self._resolve_labels(labels, mask=mask)
        name = mask or (labels.mask if labels is not None else None) or _DEFAULT_MASK
        cell_ids = self._cell_ids(name)
        label_array = self._align_over_clustering(labels, cell_ids)
        if space is None:
            features = self.features(name, scaled=True, columns=columns)
        else:
            self._validated_space(
                space, name, columns, population="the mask being evaluated"
            )
            # the space's own frozen scaler, so a cross-mask space stays coherent
            features = space.transform(
                self.features(name, scaled=False, columns=list(space.columns))
            )
        purity, mutual = _neighborhood_purity(
            features, label_array, n_neighbors=n_neighbors, with_mutual=True
        )
        return pl.DataFrame(
            {
                self._id_column: cell_ids,
                "purity": purity,
                "mutual_fraction": mutual,
            }
        )

    @_accepts_space_name("to")
    def propagate_labels(
        self,
        labels: "LabelSet | str",
        *,
        to: str | None = None,
        method: Literal["vote", "spread"] = "vote",
        columns: str | FeatureCollection | Sequence[str] | None = None,
        ladder: Sequence[str | FeatureCollection] | None = None,
        n_neighbors: int = 30,
        pca: bool | float = 0.95,
        space: FittedSpace | str | None = None,
        weights: Literal["uniform", "distance"] | None = None,
        preserve_labeled: bool = True,
        min_confidence: float | None = None,
        mutual: bool = True,
        alpha: float = 0.8,
        agreement_folds: int | None = None,
        on_invalid: Literal["warn", "raise", "ignore"] = "warn",
        name: str | None = None,
        seed: int | None = None,
    ) -> "Propagation":
        """Carry a curated subset's labels out to a larger population.

        The dfc workflow: cluster a high-quality core, then label everything that
        looks like it. ``labels`` is a ``LabelSet`` (or an attached column name)
        over a subset of mask ``to``. Returns a
        :class:`~cellpax.propagate.Propagation` — the new ``LabelSet`` (same
        cluster ids, names and colors as ``labels``, named ``{labels.name}_nn`` by
        default), per-cell confidence, and ``self_agreement()``. Nothing is
        attached; ``ft.attach`` it when you're happy.

        ``method="vote"`` (default) gives each cell the majority label of its
        ``n_neighbors`` nearest labeled cells — cheap, and every cell gets a label.
        ``method="spread"`` diffuses labels along a mutual-nearest-neighbor graph
        instead: evidence scales with how much labeled signal is actually nearby,
        and a cell with no mutual path to any labeled cell stays unassigned, which
        is the right answer for a cell unlike anything in the reference. ``mutual``
        and ``alpha`` apply to ``"spread"``; ``weights`` defaults to ``"uniform"``
        for the vote and ``"distance"`` for diffusion.

        One feature space is fit over all of ``to`` — scaling and PCA are
        mask-relative, so the reference must live inside ``to`` (this raises
        otherwise) rather than being scaled on its own. ``pca`` is the explained
        variance kept (``0.95`` by default, ``False`` for raw scaled features).
        ``columns`` narrows to a feature collection, which is how you restrict
        propagation to features that are valid for every cell rather than only for
        the core — compare ``self_agreement()`` across column sets to see what a
        restricted set can still carry. That number is exact leave-one-out for the
        vote and 5-fold for diffusion; pass ``agreement_folds`` to put both on the
        same footing before comparing methods (see
        :class:`~cellpax.propagate.Recovery`). When the chosen columns carry
        declared validity domains (:meth:`set_validity`) that don't cover the
        whole target, this warns — the votes for the uncovered cells would be
        built from uninformative values; ``on_invalid`` escalates that to a
        raise or silences it.

        The vote happens in the target mask's ``pca(0.95)`` fit by default, which
        matches ``cluster``'s default and so is the space the labels came from —
        unless the clustering was built with ``feature_weights`` or its own
        ``space=``, in which case pass that same
        :class:`~cellpax.space.FittedSpace` as ``space=`` here. A ``LabelSet``
        carries no provenance, so an unweighted default cannot be caught for you
        the way ``boundary_report`` catches it from a clustering's recorded digest.

        ``ladder`` replaces the single global column choice with a per-cell
        fallback: an ordered list of collections, richest first, and each cell
        is labeled with the first one whose columns are all *valid for it*.
        Each rung runs as its own propagation — its own scaler and PCA over
        only the participating cells — so a well-reconstructed cell keeps the
        distinctions the full feature set supports while a truncated one falls
        back to what its features can honestly say, and a cell no rung covers
        stays unassigned. The result records which rung labeled each cell
        (``result.rungs`` / a ``{name}_rung`` column in ``result.frame()``) and
        per-rung recovery (``result.rung_recovery``); confidence is comparable
        within a rung, not across rungs.

        With ``preserve_labeled`` (the default) the reference cells keep their own
        labels and only unlabeled cells are filled in. Pass ``False`` to relabel
        every cell from its neighborhood, which smooths a noisy clustering — dfc's
        ``preserve_original_labels=False``.

        ``min_confidence`` unassigns cells whose ``confidence`` — the winning
        label's share of the support that reached them, in ``[0, 1]`` — falls below
        the cut, the reference exempt under ``preserve_labeled``. There is no
        scale-free good value, so don't guess one: the winner among ``c`` locally
        competing clusters can't score below ``1/c``, and with ``weights="uniform"``
        the shares are quantized to ``1/n_neighbors``, so many cuts are exact
        no-ops. Calibrate instead — propagate once with ``preserve_labeled=False``
        (which puts the reference's confidence on the same footing as the rest) and
        read the kept-set error rate against the reference's known labels at each
        candidate cut; the guide's "Choosing ``min_confidence``" walks through it.
        Note it gates *ambiguity*, not *distance*: under ``"vote"`` a cell far from
        the entire reference still comes back unanimous at ``1.0``, and abstaining
        on those is what ``"spread"`` and ``mutual`` are for.

        Parameters
        ----------
        labels : LabelSet or str
            Reference labels or an attached label-column name.
        to : str, optional
            Target mask, defaulting to all cells. The population the reference is
            drawn from, so a label column is resolved over its own recorded mask
            and then validated against this one — unlike ``project_labels``, whose
            ``mask`` is the space the reference must sit in and so narrows it.
        method : {"vote", "spread"}, default="vote"
            Nearest-neighbor voting or graph diffusion.
        columns : str, FeatureCollection, sequence of str, or None
            One feature set used for every target cell.
        ladder : sequence of str or FeatureCollection, optional
            Richest-to-coarsest feature collections used per cell.
        n_neighbors : int, default=30
            Neighborhood size.
        pca : bool or float, default=0.95
            PCA switch or explained-variance target.
        space : FittedSpace or str, optional
            Pre-fitted representation to propagate in, replacing the target
            mask's default fit; required to match a clustering built with
            ``feature_weights`` or its own space. Must have been fit on ``to``.
            Cannot be combined with ``pca`` or ``ladder``.
        weights : {"uniform", "distance"}, optional
            Neighbor weighting; defaults depend on ``method``.
        preserve_labeled : bool, default=True
            Keep reference-cell labels unchanged.
        min_confidence : float, optional
            Unassign propagated cells below this confidence.
        mutual : bool, default=True
            Restrict diffusion to mutual-neighbor edges.
        alpha : float, default=0.8
            Diffusion clamping strength.
        agreement_folds : int, optional
            Cross-validation folds used for reference recovery.
        on_invalid : {"warn", "raise", "ignore"}, default="warn"
            Response when chosen features are invalid for target cells.
        name : str, optional
            Name for the propagated labels.
        seed : int, optional
            Random seed for fitted representations and assessment.

        Returns
        -------
        Propagation
            Propagated labels, confidence, and recovery diagnostics.

        Raises
        ------
        ValueError
            If options conflict or reference cells lie outside the target.
        """
        from cellpax.propagate import Propagation, propagate_knn, propagate_spread

        if method not in ("vote", "spread"):
            raise ValueError(f"method must be 'vote' or 'spread', got {method!r}")
        labels = self._resolve_labels(labels)
        target = to or _DEFAULT_MASK
        target_ids = self._cell_ids(target)
        reference_ids = labels.cell_ids[labels.assigned]
        outside = np.setdiff1d(reference_ids, target_ids)
        if outside.size:
            raise ValueError(
                f"{outside.size} of {reference_ids.size} reference cells are outside "
                f"mask {target!r}; propagation needs the reference inside the target "
                f"mask, so one feature space covers both"
            )
        if ladder is not None:
            if columns is not None:
                raise ValueError(
                    "pass either columns= (one feature set for every cell) or "
                    "ladder= (per-cell fallback through several), not both"
                )
            if space is not None:
                raise ValueError(
                    "space= fixes one representation, but each ladder rung is "
                    "its own space; pass one or the other"
                )
            return self._propagate_ladder(
                labels,
                target=target,
                target_ids=target_ids,
                ladder=list(ladder),
                method=method,
                n_neighbors=n_neighbors,
                pca=pca,
                weights=weights,
                preserve_labeled=preserve_labeled,
                min_confidence=min_confidence,
                mutual=mutual,
                alpha=alpha,
                agreement_folds=agreement_folds,
                name=name,
                seed=seed,
            )
        invalid = ~self.fully_valid(target, columns=columns)
        if invalid.any() and on_invalid != "ignore":
            cols = self._resolve_columns(columns)
            offending = sorted(
                {
                    c
                    for c in cols
                    if self._validity.get(c) is not None
                    and not self.mask_series(self._validity[c])
                    .to_numpy()[self.mask_series(target).to_numpy()]
                    .all()
                }
            )
            message = (
                f"{int(invalid.sum())} of {len(target_ids)} cells in mask "
                f"{target!r} are outside the validity domain of propagation "
                f"columns {offending}; their votes and labels will be built from "
                f"uninformative values. Restrict columns= to a valid collection, "
                f"pass ladder= to fall back per cell, or on_invalid='ignore' to "
                f"accept it"
            )
            if on_invalid == "raise":
                raise ValueError(message)
            warnings.warn(message)
        if space is not None:
            if pca is not True and pca != 0.95:
                raise ValueError(
                    "space= already fixes the representation; drop pca= (it would "
                    "be silently ignored otherwise)"
                )
            self._validated_space(space, target, columns, population="the target mask")
            # the space applies ITS OWN frozen scaler (transform, not
            # transform_scaled), so a weighted or whitened fit built elsewhere
            # stays the geometry the labels were clustered in
            features = space.transform(
                self.features(target, scaled=False, columns=list(space.columns))
            )
            space_label = space.label
            pca = None  # params marker: representation came from a passed space
        elif pca is False:
            features = self.features(target, scaled=True, columns=columns)
            space_label = "scaled"
        else:
            variance = 0.95 if pca is True else float(pca)
            features = self.features_pca(
                target, columns=columns, explained_variance=variance, seed=seed
            )
            space_label = f"pca({variance:g})"
        reference_codes = labels.codes_for(target_ids)
        if method == "vote":
            codes, confidence, recovery = propagate_knn(
                features,
                reference_codes,
                n_neighbors=n_neighbors,
                weights=weights or "uniform",
                preserve_labeled=preserve_labeled,
                min_confidence=min_confidence,
                agreement_folds=0 if agreement_folds is None else agreement_folds,
                seed=seed,
            )
        else:
            codes, confidence, recovery = propagate_spread(
                features,
                reference_codes,
                n_neighbors=n_neighbors,
                mutual=mutual,
                weights=weights or "distance",
                preserve_labeled=preserve_labeled,
                alpha=alpha,
                min_confidence=min_confidence,
                agreement_folds=5 if agreement_folds is None else agreement_folds,
                seed=seed,
            )
        propagated = labels.with_codes(
            target_ids, codes, name=name or f"{labels.name}_nn", mask=target
        )
        return Propagation(
            propagated,
            labels,
            confidence,
            recovery,
            method=method,
            n_neighbors=n_neighbors,
            space=space_label,
            params={
                "method": method,
                "columns": self._resolve_columns(columns),
                "n_neighbors": n_neighbors,
                "pca": pca,
                "weights": weights or ("uniform" if method == "vote" else "distance"),
                "preserve_labeled": preserve_labeled,
                "min_confidence": min_confidence,
                "mutual": mutual,
                "alpha": alpha,
                "agreement_folds": agreement_folds,
                "seed": seed,
            },
        )

    def _incoming_rows(
        self,
        data: pl.DataFrame | np.ndarray,
        cols: list[str],
        cell_ids: Sequence[Any] | np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Raw feature matrix + cell ids for rows that aren't in the table."""
        ids = None if cell_ids is None else np.asarray(cell_ids).reshape(-1)
        if isinstance(data, pl.DataFrame):
            missing = [c for c in cols if c not in data.columns]
            if missing:
                raise ValueError(f"data is missing feature columns: {missing}")
            matrix = data.select(cols).to_numpy()
            if ids is None and self._id_column in data.columns:
                ids = data[self._id_column].to_numpy()
        else:
            matrix = np.asarray(data, dtype=float)
            if matrix.ndim != 2:
                raise ValueError(f"data must be 2-dimensional, got {matrix.ndim}d")
            if matrix.shape[1] != len(cols):
                raise ValueError(
                    f"data has {matrix.shape[1]} columns but the fit covers "
                    f"{len(cols)} ({cols}); pass a polars frame to match by name"
                )
        if ids is None:
            raise ValueError(
                f"the new rows need cell ids: give data a {self._id_column!r} column "
                f"or pass cell_ids="
            )
        if ids.shape[0] != matrix.shape[0]:
            raise ValueError(
                f"got {ids.shape[0]} cell ids for {matrix.shape[0]} rows of data"
            )
        return matrix, ids

    @_accepts_space_name("mask")
    def project_labels(
        self,
        data: pl.DataFrame | np.ndarray,
        labels: "LabelSet | str",
        *,
        mask: str | None = None,
        cell_ids: Sequence[Any] | np.ndarray | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        method: Literal["vote", "spread"] = "vote",
        n_neighbors: int = 30,
        pca: bool | float = 0.95,
        space: FittedSpace | str | None = None,
        weights: Literal["uniform", "distance"] | None = None,
        min_confidence: float | None = None,
        mutual: bool = True,
        alpha: float = 0.8,
        agreement_folds: int | None = None,
        name: str | None = None,
        seed: int | None = None,
    ) -> "Propagation":
        """Label cells that aren't in this table, in a mask's *existing* space.

        ``propagate_labels`` for rows from elsewhere: ``project`` pushes ``data``
        through ``mask``'s frozen scaler and PCA, and the reference votes on the
        result. Nothing is re-fit and nothing is stored, and the table is untouched
        — the difference from adding the rows and running ``propagate_labels`` over
        a widened mask.

        The default fit is ``mask``'s plain ``pca(0.95)``, which is the space the
        reference was clustered in **only if the clustering used that same fit**. A
        clustering built with ``feature_weights`` or its own ``space=`` lives in a
        different geometry, and judging new cells in the unweighted one quietly asks
        a different question — so pass that fit here as ``space=``
        (``ft.space(mask, columns=…, feature_weights=w)``), the same
        :class:`~cellpax.space.FittedSpace` ``cluster`` and ``embed`` accept. Unlike
        a clustering, a ``LabelSet`` records no provenance, so *that* cannot be
        checked for you: if the labels came from a weighted space and you leave
        ``space=`` off, nothing will complain. What *is* checked is the
        population — a space carries the mask it was fit on, and one fit
        elsewhere raises, since a PCA rotates to its own population's
        correlation structure.

        ``data`` is a polars frame carrying the feature columns by name (extra
        columns ignored, order irrelevant) or a raw ``(n, len(columns))`` array in
        the resolved column order. Cell ids come from ``data``'s id column or from
        ``cell_ids``; without either this raises, since a ``LabelSet`` with invented
        ids would silently collide with real ones. ``mask`` names the frozen space
        and the reference has to live in it, which a column name and a ``LabelSet``
        reach from opposite ends: a *column* is rebuilt over ``mask``, keeping the
        cluster ids, names and colors ``attach`` recorded and dropping only clusters
        with no member inside it — that is how a ``*_nn`` column from an earlier
        propagation votes with its core rows and not the periphery it has since
        spread to. A ``LabelSet`` is taken as handed over, so one whose assigned
        cells reach outside ``mask`` raises rather than being quietly trimmed.
        Without ``mask``, nothing narrows: the column's recorded mask, or the label
        set's own, is the space. Contrast ``propagate_labels``, where ``to`` is the
        target population the reference is drawn from and so is validated, never
        narrowed.

        Returns a :class:`~cellpax.propagate.Propagation` over **just the new
        cells** — the reference is in the vote, not in the result — carrying the
        reference's cluster ids, names and colors. Its ``LabelSet`` has no mask,
        because these cells are in no mask of this table; ``self_agreement()`` still
        reports how well the reference recovers itself in this space, which is the
        honest ceiling on what the projected labels can be worth.

        The caveats are ``propagate_labels``', sharpened by distance: ``"vote"``
        casts exactly ``n_neighbors`` votes and so hands every incoming cell a
        label however far it sits from the reference, and ``confidence`` measures
        neighbor *disagreement*, never *distance*. Rows from another dataset are
        exactly where that bites, so reach for ``method="spread"`` (which abstains
        when nothing is mutually near) or :meth:`assign` when "none of these" has
        to be an available answer. Feature validity domains aren't checked here —
        they're properties of cells in the table, and these rows aren't.

        Parameters
        ----------
        data : polars.DataFrame or ndarray
            New raw feature rows, named or in resolved column order.
        labels : LabelSet or str
            Reference labels or an attached label-column name.
        mask : str, optional
            Mask whose frozen feature space supplies the reference; a column name
            is rebuilt over it, a ``LabelSet`` must already fit inside it.
        cell_ids : sequence, optional
            Identifiers for array input or frames without the id column.
        columns : str, FeatureCollection, sequence of str, or None
            Features used by the frozen space.
        method : {"vote", "spread"}, default="vote"
            Nearest-neighbor voting or graph diffusion.
        n_neighbors : int, default=30
            Neighborhood size.
        pca : bool or float, default=0.95
            PCA switch or explained-variance target.
        space : FittedSpace or str, optional
            Pre-fitted representation both populations go through, replacing
            the mask's default fit; required to match a clustering built with
            ``feature_weights`` or its own space. Must have been fit on the
            same mask the reference comes from. Cannot be combined with ``pca``.
        weights : {"uniform", "distance"}, optional
            Neighbor weighting; defaults depend on ``method``.
        min_confidence : float, optional
            Unassign projected cells below this confidence.
        mutual : bool, default=True
            Restrict diffusion to mutual-neighbor edges.
        alpha : float, default=0.8
            Diffusion clamping strength.
        agreement_folds : int, optional
            Cross-validation folds used for reference recovery.
        name : str, optional
            Name for the projected labels.
        seed : int, optional
            Random seed for fitting and assessment.

        Returns
        -------
        Propagation
            Labels and confidence for the new rows plus reference diagnostics.

        Raises
        ------
        ValueError
            If the input shape, identifiers, options, or reference mask are invalid.
        """
        from cellpax.propagate import Propagation, propagate_knn, propagate_spread

        if method not in ("vote", "spread"):
            raise ValueError(f"method must be 'vote' or 'spread', got {method!r}")
        labels = self._resolve_labels(labels, mask=mask)
        source = mask or labels.mask or _DEFAULT_MASK
        source_ids = self._cell_ids(source)
        outside = np.setdiff1d(labels.cell_ids[labels.assigned], source_ids)
        if outside.size:
            raise ValueError(
                f"{outside.size} reference cells are outside mask {source!r}; the "
                f"space is fit on that mask, so the reference must live in it"
            )
        if space is not None:
            if pca is not True and pca != 0.95:
                raise ValueError(
                    "space= already fixes the representation; drop pca= (it would "
                    "be silently ignored otherwise)"
                )
            cols = self._validated_space(
                space, source, columns, population="the reference's mask"
            )
        else:
            cols = self._resolve_columns(columns)
        matrix, new_ids = self._incoming_rows(data, cols, cell_ids)

        # both populations go through one frozen fit — that is the whole point
        if space is not None:
            fitted: Any = space
            space_label = space.label
            pca = None  # params marker: representation came from a passed space
        elif pca is False:
            fitted = self.scaler(source, columns=cols)
            space_label = "scaled"
        else:
            variance = 0.95 if pca is True else float(pca)
            fitted = self.space(
                source, columns=cols, explained_variance=variance, seed=seed
            )
            space_label = f"pca({variance:g})"
        source_codes = labels.codes_for(source_ids)
        voting = source_codes != -1
        reference = fitted.transform(self.features(source, columns=cols))[voting]
        incoming = fitted.transform(matrix)

        features = np.vstack([reference, incoming])
        codes = np.concatenate(
            [source_codes[voting], np.full(incoming.shape[0], -1, dtype=np.int64)]
        )
        if method == "vote":
            out, confidence, recovery = propagate_knn(
                features,
                codes,
                n_neighbors=n_neighbors,
                weights=weights or "uniform",
                preserve_labeled=True,
                min_confidence=min_confidence,
                agreement_folds=0 if agreement_folds is None else agreement_folds,
                seed=seed,
            )
        else:
            out, confidence, recovery = propagate_spread(
                features,
                codes,
                n_neighbors=n_neighbors,
                mutual=mutual,
                weights=weights or "distance",
                preserve_labeled=True,
                alpha=alpha,
                min_confidence=min_confidence,
                agreement_folds=5 if agreement_folds is None else agreement_folds,
                seed=seed,
            )
        n_reference = int(voting.sum())
        projected = labels.with_codes(
            new_ids, out[n_reference:], name=name or f"{labels.name}_nn", mask=None
        )
        return Propagation(
            projected,
            labels,
            confidence[n_reference:],
            recovery,
            method=method,
            n_neighbors=n_neighbors,
            space=space_label,
            params={
                "method": method,
                "columns": cols,
                "mask": source,
                "n_neighbors": n_neighbors,
                "pca": pca,
                "weights": weights or ("uniform" if method == "vote" else "distance"),
                "min_confidence": min_confidence,
                "mutual": mutual,
                "alpha": alpha,
                "agreement_folds": agreement_folds,
                "seed": seed,
            },
        )

    def _propagate_ladder(
        self,
        labels: Any,
        *,
        target: str,
        target_ids: np.ndarray,
        ladder: list[Any],
        method: str,
        n_neighbors: int,
        pca: bool | float,
        weights: str | None,
        preserve_labeled: bool,
        min_confidence: float | None,
        mutual: bool,
        alpha: float,
        agreement_folds: int | None,
        name: str | None,
        seed: int | None,
    ) -> "Clustering":
        """Per-cell fallback propagation: each cell gets the richest valid rung.

        A global ``columns=`` choice coarsens every cell to the worst cell's
        validity. Here each rung is a collection, listed richest first; a cell
        is assigned the first *usable* rung whose columns are all valid for it
        (usable: at least two reference cells are valid on it too), and each
        rung runs as its own propagation — its own scaler and PCA fit over only
        the cells participating in it, so invalid values never contaminate a
        fit. Cells no usable rung covers stay unassigned: abstention is the
        honest answer for a cell whose informative features don't exist.
        """
        from cellpax.propagate import Propagation, propagate_knn, propagate_spread

        if not ladder:
            raise ValueError("ladder needs at least one collection")
        rung_columns = [self._resolve_columns(rung) for rung in ladder]
        rung_names = [
            rung
            if isinstance(rung, str)
            else getattr(rung, "name", None) or f"rung_{position}"
            for position, rung in enumerate(ladder)
        ]
        n = len(target_ids)
        reference_codes = labels.codes_for(target_ids)
        is_reference = reference_codes != -1

        valid = [self.fully_valid(target, columns=cols) for cols in rung_columns]
        usable = [(v & is_reference).sum() >= 2 for v in valid]
        if not any(usable):
            raise ValueError(
                "no ladder rung has at least two valid reference cells; check the "
                "validity domains against the reference"
            )
        skipped = [rung_names[r] for r in range(len(ladder)) if not usable[r]]
        if skipped:
            warnings.warn(
                f"ladder rungs {skipped} have fewer than two valid reference "
                f"cells and were skipped; cells fall through to the next rung"
            )

        rung = np.full(n, -1, dtype=np.int64)
        for position in range(len(ladder)):
            if not usable[position]:
                continue
            unclaimed = (rung == -1) & valid[position]
            rung[unclaimed] = position

        frame = self._df.filter(self.mask_series(target))
        codes = np.full(n, -1, dtype=np.int64)
        confidence = np.zeros(n, dtype=float)
        recoveries: dict[str, Any] = {}
        for position in range(len(ladder)):
            if not usable[position]:
                recoveries[rung_names[position]] = None
                continue
            voters = valid[position] & is_reference
            queried = rung == position
            rows = np.flatnonzero(voters | queried)
            matrix = frame.select(rung_columns[position]).to_numpy()[rows]
            transforms = [self._transforms.get(c) for c in rung_columns[position]]
            fitted = FittedScaler(
                scaler=self._scaler_factory(), transforms=transforms
            ).fit(matrix)
            data = fitted.transform(matrix)
            if pca is not False:
                from sklearn.decomposition import PCA

                variance = 0.95 if pca is True else pca
                if isinstance(variance, (int, np.integer)) and not isinstance(
                    variance, bool
                ):
                    components: int | float = min(
                        int(variance), data.shape[0], data.shape[1]
                    )
                else:
                    components = float(variance)
                data = PCA(n_components=components, svd_solver="full").fit_transform(
                    data
                )
            row_codes = np.where(voters[rows], reference_codes[rows], -1)
            # a rung whose queried cells are all reference cells (typical for the
            # richest rung: only the well-reconstructed core is fully valid on it)
            # runs as a probe — preserve_labeled would leave it nothing to do —
            # and the global preserve restores their codes below. Confidence for
            # those cells is therefore the probe's winner-share.
            run_preserve = preserve_labeled and bool((queried & ~is_reference).any())
            if method == "vote":
                out_codes, out_confidence, recovery = propagate_knn(
                    data,
                    row_codes,
                    n_neighbors=n_neighbors,
                    weights=weights or "uniform",
                    preserve_labeled=run_preserve,
                    min_confidence=min_confidence,
                    agreement_folds=0 if agreement_folds is None else agreement_folds,
                    seed=seed,
                )
            else:
                out_codes, out_confidence, recovery = propagate_spread(
                    data,
                    row_codes,
                    n_neighbors=n_neighbors,
                    mutual=mutual,
                    weights=weights or "distance",
                    preserve_labeled=run_preserve,
                    alpha=alpha,
                    min_confidence=min_confidence,
                    agreement_folds=5 if agreement_folds is None else agreement_folds,
                    seed=seed,
                )
            recoveries[rung_names[position]] = recovery
            take = queried[rows]
            codes[rows[take]] = out_codes[take]
            confidence[rows[take]] = out_confidence[take]

        if preserve_labeled:
            codes[is_reference] = reference_codes[is_reference]

        propagated = labels.with_codes(
            target_ids, codes, name=name or f"{labels.name}_nn", mask=target
        )
        return Propagation(
            propagated,
            labels,
            confidence,
            None,
            method=method,
            n_neighbors=n_neighbors,
            space=f"ladder({', '.join(rung_names)})",
            params={
                "method": method,
                "ladder": [list(cols) for cols in rung_columns],
                "ladder_names": rung_names,
                "n_neighbors": n_neighbors,
                "pca": pca,
                "weights": weights or ("uniform" if method == "vote" else "distance"),
                "preserve_labeled": preserve_labeled,
                "min_confidence": min_confidence,
                "mutual": mutual,
                "alpha": alpha,
                "agreement_folds": agreement_folds,
                "seed": seed,
            },
            rungs=rung,
            rung_names=rung_names,
            rung_recovery=recoveries,
        )

    @_accepts_space_name("mask")
    def overcluster(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        resolution: float = 2.0,
        n_neighbors: int = 30,
        mutual_only: bool = False,
        graph_type: str = "knn",
        prune: float = 0.0,
        min_cluster_size: int = 1,
        space: FittedSpace | str | None = None,
        seed: int | None = None,
        name: str = "leiden",
    ) -> "LabelSet":
        """A single Leiden partition of a mask's scaled features, as a ``LabelSet``.

        Parameters
        ----------
        mask : str, optional
            Which cells to partition. ``None`` uses every cell.
        columns : str or FeatureCollection or sequence of str, optional
            Which features to compare on. ``None`` uses every feature.
        resolution : float, default 2.0
            Leiden resolution. The default is tuned for *over*-clustering — many small
            clusters — the deliberate over-split downstream merging starts from.
            Pass a lower value for a standalone, one-shot clustering.
        n_neighbors : int, default 30
            Neighbourhood size for the kNN graph.
        mutual_only : bool, default False
            Keep only mutual kNN edges. ``graph_type="knn"`` only.
        graph_type : str, default 'knn'
            Edge weighting — see :func:`~cellpax.clustering.kneighbor_graph`.
        prune : float, default 0.0
            Jaccard floor for ``graph_type="snn_jaccard"``; ignored otherwise.
        min_cluster_size : int, default 1
            Clusters smaller than this become ``-1``.
        space : FittedSpace or str, optional
            The representation to partition, from :meth:`space`. ``None`` — the default —
            uses the **raw scaled features at full dimensionality**, unlike ``cluster``,
            which reduces to ``pca(0.95)``. That asymmetry used to be implicit; pass
            ``ft.space(mask, columns=…)`` to put this in the clustering space, or a space
            built with an ``alpha`` to share a whitened one. The two are not
            interchangeable, so which is in use should be a decision rather than a default
            nobody noticed.
        seed : int, optional
            Leiden seed.
        name : str, default 'leiden'
            Name for the returned ``LabelSet``.

        Returns
        -------
        LabelSet
            Mask-aligned labels.
        """
        from cellpax.clustering import cluster_leiden, kneighbor_graph
        from cellpax.labels import LabelSet

        seed = (
            seed if seed is not None else self._derive_seed("overcluster", mask, name)
        )
        if space is None:
            data = self.features(mask, scaled=True, columns=columns)
        else:
            self._validated_space(space, mask, columns, cross_mask=True)
            # the space's own frozen scaler, so a cross-mask space stays coherent
            data = space.transform(
                self.features(mask, scaled=False, columns=list(space.columns))
            )
        graph = kneighbor_graph(
            data,
            n_neighbors=n_neighbors,
            mutual_only=mutual_only,
            graph_type=graph_type,  # type: ignore[arg-type]
            prune=prune,
        )
        labels = cluster_leiden(
            graph,
            resolution_parameter=resolution,
            seed=seed,
            min_cluster_size=min_cluster_size,
        )
        return LabelSet(
            self._cell_ids(mask), labels, name=name, mask=mask or _DEFAULT_MASK
        )

    def _align_over_clustering(
        self, over_clustering: Any, cell_ids: np.ndarray
    ) -> np.ndarray:
        """Coerce an over-clustering (array or LabelSet) to feature-row order."""
        if hasattr(over_clustering, "codes_for"):  # a LabelSet
            # codes_for aligns by id and returns -1 for uncovered cells, with no
            # assumption that ids are integers or that column order is stable
            return over_clustering.codes_for(cell_ids)
        values = np.asarray(over_clustering)
        if values.shape[0] != len(cell_ids):
            raise ValueError("over_clustering length must match the mask's cells")
        return values

    def clustering(self, name: str) -> "Clustering":
        """Return a stored clustering by name.

        Parameters
        ----------
        name : str
            Stored clustering name.

        Returns
        -------
        Clustering
            The stored result; no copy is made.

        Raises
        ------
        KeyError
            If ``name`` is not stored.
        """
        if name not in self._clusterings:
            raise KeyError(
                f"Unknown clustering {name!r}; stored: {list(self._clusterings)}"
            )
        return self._clusterings[name]

    def label(
        self,
        similarity: "SimilarityMatrix | str",
        *,
        mask: str | None = None,
        distance_threshold: float,
        min_cluster_size: int = 1,
        name: str = "label",
    ) -> "LabelSet":
        """Cut a clustering into a :class:`~cellpax.labels.LabelSet` for a mask.

        ``similarity`` is a ``Clustering``, a bare ``SimilarityMatrix``, or the name
        of a stored one. Prefer ``clus.label(distance_threshold=…)``, which takes the
        mask from the clustering itself; this form exists for bare
        ``SimilarityMatrix`` objects computed outside the table.

        With a ``Clustering`` and no ``mask``, its own mask is used. Passing a
        ``mask`` that disagrees with it raises rather than pairing the matrix with
        the wrong cells — the mistake this whole signature invites, since rows are
        matched to mask members by position, not by id.

        Parameters
        ----------
        similarity : SimilarityMatrix or str
            Similarity object or stored clustering name.
        mask : str, optional
            Mask aligned to a bare similarity matrix.
        distance_threshold : float
            Hierarchical-cut distance threshold.
        min_cluster_size : int, default=1
            Clusters smaller than this are marked unassigned.
        name : str, default="label"
            Result name.

        Returns
        -------
        LabelSet
            Cell-aligned labels for the selected cut.

        Raises
        ------
        ValueError
            If an explicit mask conflicts with a stored clustering.
        """
        from cellpax.clustering import Clustering
        from cellpax.labels import LabelSet

        if isinstance(similarity, str):
            similarity = self.clustering(similarity)
        if isinstance(similarity, Clustering):
            if mask is not None and mask != similarity.mask:
                raise ValueError(
                    f"clustering was computed on mask {similarity.mask!r}, not "
                    f"{mask!r}; its rows describe {similarity.mask!r}'s cells in "
                    f"order, so cutting it against another mask would mislabel them. "
                    f"Omit mask= to use {similarity.mask!r}."
                )
            # the Clustering knows its own mask and ordering; don't reimplement them
            return similarity.label(
                distance_threshold=distance_threshold,
                min_cluster_size=min_cluster_size,
                name=name,
            )
        cell_ids = self._cell_ids(mask)
        return LabelSet.from_clustering(
            similarity,
            cell_ids,
            distance_threshold=distance_threshold,
            min_cluster_size=min_cluster_size,
            name=name,
            mask=mask or _DEFAULT_MASK,
        )

    def reorder_labels(
        self,
        labels: "LabelSet | str",
        column: str,
        *,
        mask: str | None = None,
        agg: Literal["mean", "median"] = "mean",
        ascending: bool = True,
    ) -> "LabelSet":
        """Reorder a ``LabelSet`` by an aggregate of one of this table's columns.

        ``labels`` is a ``LabelSet`` or the name of an (attached) label column
        (see ``labelset``). ``column`` may be any column (feature or metadata,
        e.g. ``"soma_depth_um"``) — values are matched to ``labels`` by cell id
        via :meth:`~cellpax.labels.LabelSet.reorder_by`, so row order doesn't
        matter.

        Parameters
        ----------
        labels : LabelSet or str
            Labels or an attached label-column name.
        column : str
            Numeric table column used to order clusters.
        mask : str, optional
            Mask used when reconstructing labels from a column.
        agg : {"mean", "median"}, default="mean"
            Within-cluster summary statistic.
        ascending : bool, default=True
            Sort lower summaries first.

        Returns
        -------
        LabelSet
            Reordered copy of the labels.
        """
        labels = self._resolve_labels(labels, mask=mask)
        frame = self._df.filter(self.mask_series(mask))
        mapping = dict(zip(frame[self._id_column].to_list(), frame[column].to_list()))
        return labels.reorder_by(mapping, agg=agg, ascending=ascending)

    def attach(
        self,
        labels: "LabelSet | Propagation | Gradient",
        *,
        name: str | None = None,
        overwrite: bool = False,
    ) -> "FeatureTable":
        """Attach a ``LabelSet`` as name + id columns, joined on the id column.

        Cells outside the label set get a null name and id — e.g. ``"subclass"``
        and ``"subclass_id"``, the latter for ``pl.col(...) == an_int_enum_member``
        comparisons (see ``LabelSet.to_enum``).

        Colors, descriptions and the label set's mask ride along out-of-band (a
        table column can only hold the name), so ``labelset`` gives back an
        equivalent ``LabelSet`` and ``save`` keeps them.

        Attaching over an existing label column raises, because replacing a labelling
        the rest of a session is already reading is worth being deliberate about.
        ``overwrite=True`` says you mean it and swaps the pair in place — the way to
        re-attach after re-cutting a clustering, which is otherwise a ``detach`` every
        time round the loop. ``LabelSet``'s default name is ``"label"``, so an
        unnamed cut collides with the last unnamed cut; ``name=`` on either
        ``label(...)`` or here keeps them apart.

        A :class:`~cellpax.propagate.Propagation` attaches directly: its labels
        go on as usual and its per-cell confidence lands alongside as
        ``{name}_confidence``, so the number that says how much to trust each
        label is no longer dropped on the floor at exactly the moment the label
        becomes a column.

        Parameters
        ----------
        labels : LabelSet, Propagation, or Gradient
            Result to join by cell identifier.
        name : str, optional
            Destination column name.
        overwrite : bool, default=False
            Replace conflicting attached-result columns.

        Returns
        -------
        FeatureTable
            This table with the result attached.

        Raises
        ------
        ValueError
            If columns conflict and ``overwrite`` is false.
        """
        if hasattr(labels, "coordinate") and hasattr(labels, "bin"):  # a Gradient
            gradient = labels
            column = name or gradient.name
            if column in self._df.columns:
                if not overwrite:
                    raise ValueError(
                        f"[{column!r}] already in the table; pass overwrite=True "
                        f"or name= to attach the gradient elsewhere"
                    )
                self._df = self._df.drop(column)
            frame = gradient.to_frame(id_column=self._id_column).rename(
                {gradient.name: column}
            )
            self._df = self._df.join(frame, on=self._id_column, how="left")
            return self
        confidence: np.ndarray | None = None
        if hasattr(labels, "labels") and hasattr(labels, "confidence"):
            propagation = labels
            labels = propagation.labels
            confidence = np.asarray(propagation.confidence, dtype=float)
        column = name or labels.name
        clash = [
            c
            for c in (column, f"{column}_id", f"{column}_confidence")
            if c in self._df.columns
        ]
        if clash and overwrite:
            self._df = self._df.drop(clash)
            self._label_meta.pop(column, None)
        elif clash:
            # a lone clashing column is not attach's own leftovers, so it may well be
            # the caller's data — say so before pointing at anything that deletes it
            remedy = (
                f"pass overwrite=True to replace it, detach({column!r}) first, "
                f"or pass name="
                if column in self.labels
                else f"not as an attached label pair, so this may be your own data — "
                f"pass name= to attach elsewhere, or detach({column!r}) to drop "
                f"{clash} if you do want them gone"
            )
            raise ValueError(f"{clash} already in the table; {remedy}")
        frame = labels.to_frame(id_column=self._id_column).rename(
            {labels.name: column, f"{labels.name}_id": f"{column}_id"}
        )
        keep = [self._id_column, column, f"{column}_id"]
        if confidence is not None:
            frame = frame.with_columns(pl.Series(f"{column}_confidence", confidence))
            keep.append(f"{column}_confidence")
        self._df = self._df.join(frame.select(keep), on=self._id_column, how="left")
        self._label_meta[column] = {"mask": labels.mask, "labels": labels.meta}
        return self

    def detach(self, name: str) -> "FeatureTable":
        """Drop an attached label's ``name`` + ``name_id`` columns, the inverse of ``attach``.

        Drops whichever of the pair is present rather than insisting on both, so a
        half-written pair — the state that made ``attach``'s own advice impossible to
        follow — is still removable. Raises only when neither column exists.

        Parameters
        ----------
        name : str
            Attached result name.

        Returns
        -------
        FeatureTable
            This table after removing the attached columns and metadata.

        Raises
        ------
        KeyError
            If no matching attached columns exist.
        """
        present = [
            c
            for c in (name, f"{name}_id", f"{name}_confidence")
            if c in self._df.columns
        ]
        if not present:
            raise KeyError(f"Unknown label {name!r}; attached: {self.labels}")
        self._df = self._df.drop(present)
        self._label_meta.pop(name, None)
        return self

    def labelset(self, column: str, *, mask: str | None = None) -> "LabelSet":
        """Reconstruct a ``LabelSet`` from a column, the reverse of ``attach``.

        Lets any method that wants a ``LabelSet`` (``compare``, ``dataframe``,
        ``reorder_labels``, ``neighborhood_purity``) be handed a plain column
        name instead — no need to keep the original ``LabelSet`` object around
        once it's been attached, or to build one at all for a column that
        arrived some other way (e.g. an externally supplied cell type column).

        If a companion ``{column}_id`` integer column exists (as ``attach``
        produces), it's used directly and ``column``'s values become the
        cluster names. Otherwise ``column``'s own values are factorized via
        :meth:`~cellpax.labels.LabelSet.from_labels`. Null/missing values
        become unassigned (``-1``).

        For a column that came from ``attach``, the colors, descriptions and mask
        recorded then are restored too — so ``ft.attach(labels)`` followed by
        ``ft.labelset(...)`` round-trips, here or after a ``save``/``load``. The
        column itself still decides the names, since that's what the table shows.
        An explicit ``mask`` overrides the recorded one.

        Parameters
        ----------
        column : str
            Label-name column.
        mask : str, optional
            Cells to include, overriding stored mask metadata.

        Returns
        -------
        LabelSet
            Reconstructed labels in table row order.
        """
        from cellpax.labels import Label, LabelSet

        stored = self._label_meta.get(column, {})
        if mask is None:
            recorded = stored.get("mask")
            if recorded in self.masks:
                mask = recorded
        identities: dict[int, Label] = stored.get("labels", {})
        frame = self._df.filter(self.mask_series(mask))
        cell_ids = frame[self._id_column].to_numpy()
        id_column = f"{column}_id"
        if id_column in frame.columns:
            raw_ids = frame[id_column].to_list()
            raw_names = frame[column].to_list()
            labels = np.array(
                [-1 if i is None else int(i) for i in raw_ids], dtype=np.int64
            )
            meta = {
                int(i): _labelled(identities.get(int(i)), int(i), str(n))
                for i, n in zip(raw_ids, raw_names)
                if i is not None and int(i) >= 0
            }
            return LabelSet(
                cell_ids, labels, meta=meta, name=column, mask=mask or _DEFAULT_MASK
            )
        return LabelSet.from_labels(
            cell_ids, frame[column].to_list(), name=column, mask=mask or _DEFAULT_MASK
        )

    def _resolve_labels(
        self, labels: "LabelSet | str", *, mask: str | None = None
    ) -> "LabelSet":
        """Coerce a ``LabelSet`` or column-name string into a ``LabelSet``."""
        return self.labelset(labels, mask=mask) if isinstance(labels, str) else labels

    def flatten_labels(
        self,
        labels: Sequence["LabelSet | str"],
        *,
        mask: str | None = None,
        name: str = "label",
        fill: str | None = None,
        source_name: str | None = None,
    ) -> "LabelSet | tuple[LabelSet, LabelSet]":
        """Collapse labels built over different masks into one, in priority order.

        Each cell takes its label from the **first** entry of ``labels`` that
        assigned it; an entry that covers a cell but left it unassigned falls
        through to the next. That's the way out of the recursive descent, where
        every round leaves its own column and a cell has a ``subtype_nn`` only
        where ``family_nn`` sent it down that branch — list them most-specific
        first and the coarse labels fill the holes the fine ones left.

        ``labels`` are attached column names (see ``labelset``) or ``LabelSet``
        objects, mixed freely. Clusters are matched by name across entries, so
        colors and descriptions merge along with the values and the first entry
        to define a name wins — this is
        :meth:`~cellpax.labels.LabelSet.combine` in ``mode="priority"``, then
        :meth:`~cellpax.labels.LabelSet.reindex` onto ``mask``.

        ``mask`` scopes the result: the label set covers exactly that mask's
        cells, in table order. Cells outside it are dropped even where an entry
        labels them, and cells inside it that nothing labels are unassigned —
        or land in the cluster named ``fill``, if you give one.

        With ``source_name`` a second ``LabelSet`` of that name comes back
        alongside, recording which entry won each cell (by the entries' own
        names), for checking how much each mask actually contributed. Neither is
        attached: ``ft.attach(flat)`` when you're happy with it.

        Parameters
        ----------
        labels : sequence of LabelSet or str
            Labels in highest-to-lowest priority order.
        mask : str, optional
            Cells covered by the result.
        name : str, default="label"
            Flattened-label name.
        fill : str, optional
            Cluster name assigned where all inputs are unassigned.
        source_name : str, optional
            If given, also return labels identifying the winning input.

        Returns
        -------
        LabelSet or tuple of LabelSet
            Flattened labels, plus source labels when ``source_name`` is given.

        Raises
        ------
        ValueError
            If ``labels`` is empty.
        KeyError
            If an attached label name is unknown.
        """
        from cellpax.labels import Label, LabelSet

        entries = list(labels)
        if not entries:
            raise ValueError("flatten_labels needs at least one label")
        unknown = [
            item
            for item in entries
            if isinstance(item, str) and item not in self._df.columns
        ]
        if unknown:
            raise KeyError(f"Unknown label {unknown[0]!r}; attached: {self.labels}")
        sources = [self._resolve_labels(item) for item in entries]
        cell_ids = self._cell_ids(mask)
        flat = (
            sources[0]
            .combine(*sources[1:], mode="priority")
            .reindex(cell_ids, fill=fill, name=name, mask=mask or _DEFAULT_MASK)
        )
        if source_name is None:
            return flat

        origin = np.full(cell_ids.shape[0], -1, dtype=np.int64)
        for position, source in enumerate(sources):
            unclaimed = (origin == -1) & (source.codes_for(cell_ids) != -1)
            origin[unclaimed] = position
        taken: set[str] = set()
        meta: dict[int, Label] = {}
        for position, source in enumerate(sources):
            label_name = source.name
            if label_name in taken:  # two entries can share a name; keep them apart
                label_name = f"{label_name} ({position})"
            taken.add(label_name)
            meta[position] = Label(id=position, name=label_name)
        return flat, LabelSet(
            cell_ids, origin, meta=meta, name=source_name, mask=mask or _DEFAULT_MASK
        )

    # -- embeddings ------------------------------------------------------------

    @_accepts_space_name("mask")
    def embed(
        self,
        mask: str | None = None,
        *,
        method: str = "pca",
        columns: str | FeatureCollection | Sequence[str] | None = None,
        n_components: int = 2,
        name: str | None = None,
        space: FittedSpace | str | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> pl.DataFrame:
        """Compute a low-dimensional embedding of a mask's scaled features.

        Parameters
        ----------
        mask : str, optional
            Which cells to embed. ``None`` uses every cell.
        method : {'pca', 'umap', 'pacmap', 'localmap'}, default 'pca'
            Backend. ``'pca'`` uses scikit-learn and is always available; the other
            three are optional installs, imported lazily
            (``pip install 'cellpax[embeddings]'``).
        columns : str or FeatureCollection or sequence of str, optional
            Which features to embed. ``None`` uses every feature.
        n_components : int, default 2
            Output dimensionality.
        name : str, optional
            Key the coordinates are stored under, and the prefix of the returned
            coordinate columns. Defaults to ``method``, with ``columns``' own name folded
            in when it has one (a collection name, or ``FeatureCollection.name``) so that
            embedding two column sets with the same ``method`` does not silently overwrite
            one another. A raw column list carries no name, so pass ``name`` explicitly
            when embedding one.
        space : FittedSpace or str, optional
            The representation to embed, from :meth:`space`. ``None`` — the default —
            embeds the mask's **raw scaled features at full dimensionality**. Passing one
            embeds ``space.transform_scaled(...)`` instead, so the picture is of a reduced
            or partially whitened space rather than the raw one. The choice is recorded on
            the stored :class:`FittedEmbedding` and reused by :meth:`project`, so cells
            added later are pushed through the *same* space rather than the raw features.
        seed : int, optional
            Random state, forwarded to whichever backend is used. All four accept one;
            without it, no figure can be regenerated.
        **kwargs
            Passed to the backend, so ``n_neighbors=``, ``min_dist=`` (umap),
            ``MN_ratio=``/``FP_ratio=`` (pacmap) or ``low_dist_thres=`` (localmap) are all
            available. Note pacmap and localmap default to ``n_neighbors=10`` against
            umap's 15, so they are not a like-for-like swap.

        Returns
        -------
        pl.DataFrame
            ``cell_id`` plus ``{name}0 … {name}{n_components-1}``, one row per cell in the
            mask. Also stored, so :meth:`embedding` returns it again and
            ``dataframe(embedding=name)`` joins it onto the tidy view.

        Notes
        -----
        Why ``space`` defaults to ``None`` rather than to the clustering space: ``cluster``
        reduces to ``pca(0.95)``, so leaving this alone means **the embedding is not a
        picture of the space you clustered**. That is deliberate. Comparing
        embedding-space neighbourhoods against feature-space neighbourhoods is only
        informative while the two are built separately — make the embedding a view of the
        clustering space and the comparison becomes circular while still producing
        agreeable-looking numbers. So reach for ``space`` when you want to *see* the
        clustering space, and keep a separately-built embedding around if you also want
        that comparison. :meth:`graph_provenance` reports which each one got, and warns
        when a clustering and an embedding on the same mask share a space.

        One interaction worth knowing: ``space`` also switches pacmap and localmap's own
        ``apply_pca`` off, since reducing an already-reduced-and-whitened space would
        partly undo the weighting.

        The backends differ in whether they reduce the input themselves, which is the
        thing that makes that check non-trivial:

        - ``umap-learn`` does **not**. The neighbour graph is built on whatever matrix it
          is handed; PCA enters only as an optional layout initialisation
          (``init="pca"``, not the default). The contrary impression comes from scanpy,
          where ``sc.pp.neighbors`` reduces first.
        - ``pacmap`` and ``localmap`` **do**, conditionally: with ``apply_pca=True``
          (their default) and more than 100 input features, they truncated-SVD down to 100
          before constructing pairs. Below 100 features nothing happens. Passing
          ``space=`` sets ``apply_pca=False`` automatically, since reducing an already
          reduced-and-whitened space would partly undo the weighting; whatever ends up in
          force is recorded and shows in :meth:`graph_provenance`.

        ``pacmap`` and ``localmap`` are built with ``save_tree=True`` so ``project(...,
        embedding=name)`` works — their ``transform`` otherwise requires the original
        training matrix to be handed back. That keeps the neighbour index in memory.

        Both build that index with faiss, and faiss is pinned to a single OpenMP thread
        for the duration of the call (restored afterwards). That is a deadlock guard
        rather than a performance choice: faiss, sklearn and xgboost can each bring a
        *different* ``libomp`` into one process, and a parallel region opened in one
        runtime can block forever on a barrier owned by another, at 0% CPU and immune to
        ``KeyboardInterrupt``. See :func:`_faiss_single_thread`. The cost is
        unmeasurable at these sizes; if a whole session needs the same protection for
        sklearn and xgboost too, set ``OMP_NUM_THREADS=1`` before importing anything.

        Extra keyword arguments go to the backend, so ``n_neighbors=`` and
        ``MN_ratio=``/``FP_ratio=`` (pacmap) or ``low_dist_thres=`` (localmap) are
        available. Note pacmap's ``n_neighbors`` defaults to 10 against UMAP's 15, so the
        two are not a like-for-like swap out of the box.
        """
        columns_label = _columns_label(columns)
        label = name or (f"{method}_{columns_label}" if columns_label else method)
        seed = seed if seed is not None else self._derive_seed("embed", mask, label)
        if space is None:
            cols = self._resolve_columns(columns)
            data = self.features(mask, scaled=True, columns=cols)
        else:
            # a space carries its own columns; a conflicting columns= would be
            # silently discarded otherwise, so it raises like cluster's does
            cols = self._validated_space(space, mask, columns, cross_mask=True)
            # the space's own frozen scaler, so a cross-mask space stays coherent
            data = space.transform(self.features(mask, scaled=False, columns=cols))
        internal_reduction: str | None = None
        if method == "pca":
            from sklearn.decomposition import PCA

            model: Any = PCA(n_components=n_components, random_state=seed, **kwargs)
        elif method == "umap":
            try:
                import umap
            except ImportError as error:
                raise ImportError(
                    "method='umap' requires the optional 'umap-learn' package; "
                    "pip install 'cellpax[umap]'"
                ) from error
            model = umap.UMAP(n_components=n_components, random_state=seed, **kwargs)
        elif method in _FAISS_BACKED:
            try:
                import pacmap
            except ImportError as error:
                raise ImportError(
                    f"method={method!r} requires the optional 'pacmap' package; "
                    "pip install 'cellpax[pacmap]'"
                ) from error
            # Reducing a space that is already a reduction would partly undo its
            # weighting, so a caller-supplied space wins unless they say otherwise.
            kwargs.setdefault("apply_pca", space is None)
            kwargs.setdefault("save_tree", True)
            factory = pacmap.PaCMAP if method == "pacmap" else pacmap.LocalMAP
            model = factory(n_components=n_components, random_state=seed, **kwargs)
            internal_reduction = _pacmap_reduction(data.shape[1], kwargs)
        else:
            raise ValueError(
                f"Unknown embedding method {method!r}; expected one of "
                "'pca', 'umap', 'pacmap', 'localmap'"
            )
        guard = _faiss_single_thread() if method in _FAISS_BACKED else nullcontext()
        with guard:
            coords = model.fit_transform(data)
        self._embedding_models[(mask or _DEFAULT_MASK, label)] = FittedEmbedding(
            model=model,
            method=method,
            columns=tuple(cols),
            n_components=n_components,
            space="scaled" if space is None else space.label,
            fitted_space=space,
            internal_reduction=internal_reduction,
            params={
                "method": method,
                "n_components": n_components,
                "seed": seed,
                **{k: v for k, v in kwargs.items() if _jsonable(v)},
            },
        )
        self._embedding_params[(mask or _DEFAULT_MASK, label)] = self._embedding_models[
            (mask or _DEFAULT_MASK, label)
        ].params
        cell_ids = self._cell_ids(mask)
        frame = pl.DataFrame(
            {
                self._id_column: cell_ids,
                **{f"{label}{i}": coords[:, i] for i in range(n_components)},
            }
        )
        self._embeddings[(mask or _DEFAULT_MASK, label)] = frame
        return frame

    def graph_provenance(self) -> pl.DataFrame:
        """Which space and graph every clustering and embedding on this table received.

        One row per consumer: ``consumer`` (``"clustering"`` or ``"embedding"``),
        ``name``, ``mask``, ``space``, ``graph_type``, ``n_neighbors``, ``n_columns``.

        Worth reading because one comparison in this workflow depends on two objects
        staying distinct. Checking feature-space neighbourhoods against embedding-space
        neighbourhoods is a real diagnostic while the embedding is built separately from
        the graph the clustering used; build both from one graph and the comparison
        becomes a tautology that still produces agreeable-looking numbers. This makes the
        answer a table rather than an assumption, and a clustering sharing both space and
        graph construction with an embedding on the same mask warns.

        Embeddings are listed from their stored coordinates, so a reloaded table still
        reports them — but ``space``, ``graph_type`` and ``n_columns`` are null there,
        because the fitted model that knew those is session-only. Null is the honest
        answer; re-run ``embed`` to recover it.

        Returns
        -------
        polars.DataFrame
            One row per stored clustering or embedding.
        """
        rows: list[dict[str, Any]] = []
        for name, clustering in self._clusterings.items():
            partitions = getattr(clustering, "partitions", None)
            graph_types = (
                sorted(set(partitions.graph_type.tolist()))
                if partitions is not None
                else []
            )
            neighbors = (
                sorted(set(partitions.n_neighbors.tolist()))
                if partitions is not None
                else []
            )
            rows.append(
                {
                    "consumer": "clustering",
                    "name": name,
                    "mask": getattr(clustering, "mask", None),
                    "space": getattr(clustering, "space", "") or "",
                    "graph_type": ",".join(graph_types) if graph_types else None,
                    "n_neighbors": ",".join(str(k) for k in neighbors)
                    if neighbors
                    else None,
                    "n_columns": len(getattr(clustering, "columns", ()) or ()),
                }
            )
        # Iterate the *coordinates*, which persist, not the fitted models, which are
        # session-only — otherwise a reloaded table reports no embeddings at all while
        # holding every one of their coordinate frames.
        for mask, name in sorted(self._embeddings):
            model = self._embedding_models.get((mask, name))
            external = self._external_embeddings.get((mask, name))
            space: str | None = None
            graph_type: str | None = None
            n_columns: int | None = None
            if external is not None:
                space, graph_type = external[0], "external"
            if model is not None:
                space = model.space
                if model.internal_reduction is not None:
                    # the backend reduced the input itself, so the space it built pairs in
                    # is not the one it was handed; saying only the latter would be a lie
                    space = f"{space} -> {model.internal_reduction}"
                # an embedding builds its own neighbour structure internally; it is never
                # one of the Leiden graph_type objects, which is the point
                graph_type = f"internal:{model.method}"
                n_columns = len(model.columns)
            rows.append(
                {
                    "consumer": "embedding",
                    "name": name,
                    "mask": mask,
                    # null rather than a guess: after a reload the coordinates are all
                    # that survived, so how they were made is genuinely unknown
                    "space": space,
                    "graph_type": graph_type,
                    "n_neighbors": None,
                    "n_columns": n_columns,
                }
            )
        frame = pl.DataFrame(
            rows,
            schema={
                "consumer": pl.Utf8,
                "name": pl.Utf8,
                "mask": pl.Utf8,
                "space": pl.Utf8,
                "graph_type": pl.Utf8,
                "n_neighbors": pl.Utf8,
                "n_columns": pl.Int64,
            },
        )
        self._warn_shared_graphs(frame)
        return frame

    @staticmethod
    def _warn_shared_graphs(frame: pl.DataFrame) -> None:
        """Warn when a clustering and an embedding on one mask share a representation."""
        clusterings = frame.filter(pl.col("consumer") == "clustering")
        embeddings = frame.filter(pl.col("consumer") == "embedding")
        for row in clusterings.iter_rows(named=True):
            shared = embeddings.filter(
                (pl.col("mask") == row["mask"]) & (pl.col("space") == row["space"])
            )
            for other in shared.iter_rows(named=True):
                warnings.warn(
                    f"clustering {row['name']!r} and embedding {other['name']!r} on "
                    f"mask {row['mask']!r} were both built in space {row['space']!r}; "
                    "comparing their neighbourhoods is close to circular, so treat "
                    "agreement between them as uninformative",
                    stacklevel=3,
                )

    @_accepts_space_name("mask")
    def triage_labels(
        self,
        labels: "LabelSet | str",
        *,
        mask: str | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        n_neighbors: int = 30,
        majority: float = 0.5,
        space: FittedSpace | str | None = None,
    ) -> pl.DataFrame:
        """Classify each cell by what its feature-space neighbours are labelled.

        The follow-up to spotting a cell sitting inside a differently-coloured cloud on a
        UMAP: pull its nearest neighbours in the *clustering* space and see what they
        are. Three outcomes, and they call for different things —

        ============================ ==========================================
        neighbours mostly...         reading
        ============================ ==========================================
        its own label                embedding artifact; the UMAP misplaced it
        the surrounding label        the label is wrong, or it is a real outlier
        mixed, no majority           the consensus was ambiguous there
        ============================ ==========================================

        Parameters
        ----------
        labels : LabelSet or str
            The labels to triage, or the name of an attached label column.
        mask : str, optional
            Which cells to consider. Defaults to the labels' own mask.
        columns : str or FeatureCollection or sequence of str, optional
            Which features define the space, when ``space`` is not given.
        n_neighbors : int, default 30
            How many nearest neighbours each cell's verdict is based on. Small values are
            noisy per cell; large ones blur genuinely local disagreement.
        majority : float, default 0.5
            Fraction of assigned neighbours a label must reach to decide the verdict.
            Below it on every label, the cell is ``"mixed"``. Raising it moves cells from
            ``"own"``/``"other"`` into ``"mixed"``, i.e. demands more agreement before
            calling a cell explained.
        space : FittedSpace or str, optional
            The representation neighbours are found in. ``None`` uses the mask's
            ``pca(0.95)`` fit, matching ``cluster``'s default, so the verdict is about the
            space the labels came from. Pass one built with an ``alpha`` to triage in a
            whitened space, or a weighted one to triage in the space a weighted
            clustering actually used. Must have been fit on the mask being triaged:
            a verdict read off another population's geometry is a verdict about a
            geometry these labels never came from.

        Returns
        -------
        pl.DataFrame
            One row per cell with ``own_fraction``, ``top_other_label``,
            ``top_other_fraction`` and ``verdict`` in ``{"own", "other", "mixed",
            "unassigned"}`` — so ``.group_by("verdict").len()`` turns "dots scattered here
            and there" into three countable groups. For the mixed ones,
            ``Clustering.cell_stability`` is the cross-check.
        """
        from cellpax.clustering import neighbor_label_composition

        resolved = self._resolve_labels(labels, mask=mask)
        name = (
            mask or (resolved.mask if resolved is not None else None) or _DEFAULT_MASK
        )
        cell_ids = self._cell_ids(name)
        codes = self._align_over_clustering(resolved, cell_ids)
        if space is not None:
            self._validated_space(
                space, name, columns, population="the mask being triaged"
            )
        fitted = space if space is not None else self.space(name, columns=columns)
        # the space's own frozen scaler (transform, not transform_scaled), so a
        # cross-mask space stays coherent; identical for the same-mask default
        data = fitted.transform(
            self.features(name, scaled=False, columns=list(fitted.columns))
        )
        return neighbor_label_composition(
            data,
            codes,
            cell_ids=cell_ids,
            n_neighbors=n_neighbors,
            majority=majority,
            names=dict(zip(resolved.ids, resolved.names)),
            id_column=self._id_column,
        )

    def assign(
        self,
        labels: "LabelSet | str",
        *,
        to: str | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        pca: bool | float = 0.95,
        classifier: Any = None,
        calibration_fraction: float = 0.25,
        mondrian: Literal["class"] | None = "class",
        shift_covariates: Sequence[str] | None = None,
        on_invalid: Literal["warn", "raise", "ignore"] = "warn",
        name: str | None = None,
        seed: int | None = None,
    ) -> "Assignment":
        """Conformal label assignment: per-cell, per-label p-values with a
        coverage certificate — see :mod:`cellpax.assign`.

        The curated reference (``labels``, inside mask ``to``) is split
        stratified into a training part and a calibration part; a classifier
        is fit on the first, its nonconformity on the second becomes the
        yardstick, and every cell of ``to`` gets a p-value per label.
        ``alpha`` is deliberately *not* a parameter here: the returned
        :class:`~cellpax.assign.Assignment` holds the evidence, and sets,
        hard labels (``to_labelset``), and coverage checks are derived at
        read time.

        ``mondrian="class"`` (default) calibrates per class, so the
        guarantee holds for the rare types and not just on average; classes
        with too few calibration cells for a requested ``alpha`` are named in
        a warning when you ask. ``classifier`` is any sklearn-style
        estimator with ``predict_proba`` (default: a seeded
        ``RandomForestClassifier``); the guarantee does not depend on its
        quality — only the set sizes do.

        The same validity discipline as ``propagate_labels`` applies: the
        guarantee assumes the cells are exchangeable with the calibration
        cells, which is exactly what invalid features break, so propagating
        this onto cells outside the columns' validity domain warns
        (``on_invalid``).

        ``shift_covariates`` names metadata columns (completeness metrics,
        above all) along which the target population is *known* to drift away
        from the curated core. The p-values are then computed with weighted
        conformal prediction (Tibshirani et al. 2019): calibration cells that
        resemble each test cell in the covariates count for more, restoring
        coverage under the shift the covariates capture — at the price of
        larger sets where comparable calibration cells are scarce, and no
        guarantee at all where they don't exist. See
        :func:`cellpax.assign.conditional_prediction_set` for the
        conditional-coverage alternative (optional ``conditional`` extra).

        One blind spot by construction: the reference cells the classifier
        *trained* on are scored by a model that memorised them, so their
        p-values read flatteringly high. Harmless when mapping outward; when
        the question is the labelling itself, use ``assess_labels``, which
        cross-fits so every reference cell is judged out-of-fold.

        Parameters
        ----------
        labels : LabelSet or str
            Curated reference labels or an attached label-column name.
        to : str, optional
            Target mask, defaulting to all cells.
        columns : str, FeatureCollection, sequence of str, or None
            Features used for classification.
        pca : bool or float, default=0.95
            PCA switch or explained-variance target.
        classifier : classifier, optional
            Scikit-learn-style estimator implementing ``predict_proba``.
        calibration_fraction : float, default=0.25
            Per-class fraction reserved for conformal calibration.
        mondrian : {"class"} or None, default="class"
            Whether calibration is class conditional.
        shift_covariates : sequence of str, optional
            Metadata columns used for covariate-shift weighting.
        on_invalid : {"warn", "raise", "ignore"}, default="warn"
            Response to invalid features in the target population.
        name : str, optional
            Assignment name.
        seed : int, optional
            Random seed.

        Returns
        -------
        Assignment
            Per-cell class p-values and calibration metadata.

        Raises
        ------
        ValueError
            If the reference, split, or validity configuration is unusable.
        """
        from crepes import WrapClassifier

        from cellpax.assign import Assignment

        labels = self._resolve_labels(labels)
        target = to or _DEFAULT_MASK
        target_ids = self._cell_ids(target)
        reference_ids = labels.cell_ids[labels.assigned]
        outside = np.setdiff1d(reference_ids, target_ids)
        if outside.size:
            raise ValueError(
                f"{outside.size} of {reference_ids.size} reference cells are "
                f"outside mask {target!r}; assignment needs the reference inside "
                f"the target mask, so one feature space covers both"
            )
        invalid = ~self.fully_valid(target, columns=columns)
        if invalid.any() and on_invalid != "ignore":
            message = (
                f"{int(invalid.sum())} of {len(target_ids)} cells in mask "
                f"{target!r} are outside the validity domain of the assignment "
                f"columns; the coverage guarantee assumes exchangeability with "
                f"the calibration cells, which invalid features break. Restrict "
                f"columns=, or on_invalid='ignore' to accept it"
            )
            if on_invalid == "raise":
                raise ValueError(message)
            warnings.warn(message)

        resolved_seed = (
            seed
            if seed is not None
            else self._derive_seed("assign", target, name or labels.name)
        )
        cols = self._resolve_columns(columns)
        if pca is False:
            data = self.features(target, scaled=True, columns=cols)
            space = "scaled"
        else:
            fitted = self.space(
                target, columns=cols, explained_variance=0.95 if pca is True else pca
            )
            data = fitted.transform_scaled(
                self.features(target, scaled=True, columns=cols)
            )
            space = fitted.label

        reference_codes = labels.codes_for(target_ids)
        is_reference = reference_codes != -1
        if not 0 < calibration_fraction < 1:
            raise ValueError("calibration_fraction must be in (0, 1)")

        # stratified split: every class keeps at least one cell on each side,
        # so the classifier sees every class and every class can calibrate
        rng = np.random.default_rng(resolved_seed)
        calibration = np.zeros(target_ids.shape[0], dtype=bool)
        for class_id in np.unique(reference_codes[is_reference]):
            members = np.flatnonzero(reference_codes == class_id)
            if members.size < 2:
                warnings.warn(
                    f"class id {class_id} has {members.size} reference cell(s); "
                    f"it needs at least 2 (one to train on, one to calibrate on) "
                    f"and is excluded from the assignment"
                )
                reference_codes = reference_codes.copy()
                reference_codes[members] = -1
                continue
            n_calibration = max(1, int(round(members.size * calibration_fraction)))
            n_calibration = min(n_calibration, members.size - 1)
            chosen = rng.choice(members, size=n_calibration, replace=False)
            calibration[chosen] = True
        is_reference = reference_codes != -1
        train = is_reference & ~calibration
        if train.sum() < 2 or calibration.sum() < 2:
            raise ValueError(
                "assignment needs at least two training and two calibration "
                "reference cells after the stratified split"
            )

        if classifier is None:
            from sklearn.ensemble import RandomForestClassifier

            classifier = RandomForestClassifier(random_state=resolved_seed)
        if shift_covariates is None:
            wrapped = WrapClassifier(classifier)
            wrapped.fit(data[train], reference_codes[train])
            wrapped.calibrate(
                data[calibration],
                reference_codes[calibration],
                class_cond=mondrian == "class",
            )
            p_values = wrapped.predict_p(data, seed=resolved_seed)
            class_ids = np.asarray(wrapped.learner.classes_, dtype=np.int64)
        else:
            from cellpax.assign import density_ratio_weights, weighted_p_values

            missing = [c for c in shift_covariates if c not in self._df.columns]
            if missing:
                raise KeyError(f"Unknown shift covariate columns: {missing}")
            covariates = (
                self._df.filter(self.mask_series(target))
                .select(list(shift_covariates))
                .to_numpy()
                .astype(float)
            )
            classifier.fit(data[train], reference_codes[train])
            class_ids = np.asarray(classifier.classes_, dtype=np.int64)
            weights_calibration, weights_all = density_ratio_weights(
                covariates[calibration], covariates, seed=resolved_seed
            )
            # hinge nonconformity from the same classifier crepes would use:
            # 1 - p_model(candidate class)
            proba_calibration = classifier.predict_proba(data[calibration])
            column_of = {int(k): j for j, k in enumerate(class_ids)}
            own = np.array([column_of[int(c)] for c in reference_codes[calibration]])
            calibration_scores = 1.0 - proba_calibration[np.arange(own.size), own]
            test_scores = 1.0 - classifier.predict_proba(data)
            p_values = weighted_p_values(
                calibration_scores,
                reference_codes[calibration],
                test_scores,
                class_ids=class_ids,
                calibration_weights=weights_calibration,
                test_weights=weights_all,
            )

        probabilities = None
        try:
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.frozen import FrozenEstimator

            calibrated = CalibratedClassifierCV(
                FrozenEstimator(classifier), method="sigmoid"
            )
            calibrated.fit(data[calibration], reference_codes[calibration])
            probabilities = calibrated.predict_proba(data)
        except Exception as error:  # noqa: BLE001 — probabilities are optional
            warnings.warn(
                f"probability calibration failed ({error}); the Assignment "
                f"carries conformal p-values only"
            )

        counts = {
            int(class_id): int(((reference_codes == class_id) & calibration).sum())
            for class_id in class_ids
        }
        result_name = name or f"{labels.name}_assign"
        return Assignment(
            target_ids,
            p_values,
            probabilities,
            class_ids=class_ids,
            reference=labels,
            calibration_counts=counts,
            name=result_name,
            mask=target,
            params={
                "columns": list(cols),
                "pca": pca,
                "space": space,
                "classifier": type(classifier).__name__,
                "calibration_fraction": calibration_fraction,
                "mondrian": mondrian,
                "shift_covariates": (
                    None if shift_covariates is None else list(shift_covariates)
                ),
                "seed": resolved_seed,
            },
        )

    def assess_labels(
        self,
        labels: "LabelSet | str",
        *,
        to: str | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        pca: bool | float = 0.95,
        classifier: Any = None,
        folds: int = 5,
        mondrian: Literal["class"] | None = "class",
        on_invalid: Literal["warn", "raise", "ignore"] = "warn",
        name: str | None = None,
        seed: int | None = None,
    ) -> "Assignment":
        """Cross-fitted conformal p-values *for the labelling itself* — see
        :func:`cellpax.assign.crossfit_assessment`.

        ``assign`` answers "which labels can this cell defensibly be given?"
        with a single reference split, which is the right tool for mapping
        outward but the wrong one for auditing: the reference cells the
        classifier trained on get flattering p-values, and those are exactly
        the cells an audit is about. This is the survey mode: the reference
        is split into ``folds`` stratified folds, every reference cell is
        scored by the fold that held it out, and non-reference cells in
        ``to`` are scored by all folds and pooled — so the returned
        :class:`~cellpax.assign.Assignment` covers every cell in the mask
        with no cell judged by a model that saw it.

        Same evidence-first contract as ``assign``: the p-value matrix is
        the result, ``alpha`` belongs to the readers. Two readings this mode
        exists for. Each reference cell's *own-label* p-value is its label
        softness in the global label space — every class competes, no
        hierarchy conditioning — and screening those p-values for atypical
        cells is a multiple-testing problem: use Benjamini–Hochberg, which
        stays valid for conformal p-values despite the shared calibration
        (Bates, Candès, Lei, Romano & Sesia 2023), and prefer flag
        *frequency* across seeds to a single flagged list. And
        ``coverage()`` is now a genuine cross-validated self-check rather
        than a partial resubstitution.

        The certificate is the cross-conformal one: worst-case ``1 -
        2*alpha`` rather than split conformal's exact ``1 - alpha``, in
        practice indistinguishable — read ``coverage()`` for the receipt.
        Classes need ``folds`` reference cells rather than 2; smaller ones
        are excluded with a warning. ``shift_covariates`` is deliberately
        absent: the audience here is the curated core itself, which defines
        the covariate distribution — for mapping onto a shifted population,
        use ``assign``.

        Parameters
        ----------
        labels : LabelSet or str
            Labels to assess or an attached label-column name.
        to : str, optional
            Mask containing the labeled cells.
        columns : str, FeatureCollection, sequence of str, or None
            Features used for classification.
        pca : bool or float, default=0.95
            PCA switch or explained-variance target.
        classifier : classifier, optional
            Scikit-learn-style estimator implementing ``predict_proba``.
        folds : int, default=5
            Number of cross-fitting folds.
        mondrian : {"class"} or None, default="class"
            Whether calibration is class conditional.
        on_invalid : {"warn", "raise", "ignore"}, default="warn"
            Response to invalid features.
        name : str, optional
            Assessment name.
        seed : int, optional
            Random seed.

        Returns
        -------
        Assignment
            Out-of-fold conformal assessment for labeled cells.

        Raises
        ------
        ValueError
            If the labels or fold configuration cannot support assessment.
        """
        from cellpax.assign import Assignment, crossfit_assessment

        labels = self._resolve_labels(labels)
        target = to or _DEFAULT_MASK
        target_ids = self._cell_ids(target)
        reference_ids = labels.cell_ids[labels.assigned]
        outside = np.setdiff1d(reference_ids, target_ids)
        if outside.size:
            raise ValueError(
                f"{outside.size} of {reference_ids.size} reference cells are "
                f"outside mask {target!r}; assessment needs the reference inside "
                f"the target mask, so one feature space covers both"
            )
        invalid = ~self.fully_valid(target, columns=columns)
        if invalid.any() and on_invalid != "ignore":
            message = (
                f"{int(invalid.sum())} of {len(target_ids)} cells in mask "
                f"{target!r} are outside the validity domain of the assessment "
                f"columns; the coverage guarantee assumes exchangeability with "
                f"the calibration cells, which invalid features break. Restrict "
                f"columns=, or on_invalid='ignore' to accept it"
            )
            if on_invalid == "raise":
                raise ValueError(message)
            warnings.warn(message)

        resolved_seed = (
            seed
            if seed is not None
            else self._derive_seed("assess", target, name or labels.name)
        )
        cols = self._resolve_columns(columns)
        if pca is False:
            data = self.features(target, scaled=True, columns=cols)
            space = "scaled"
        else:
            fitted = self.space(
                target, columns=cols, explained_variance=0.95 if pca is True else pca
            )
            data = fitted.transform_scaled(
                self.features(target, scaled=True, columns=cols)
            )
            space = fitted.label

        if classifier is None:
            from sklearn.ensemble import RandomForestClassifier

            classifier = RandomForestClassifier(random_state=resolved_seed)

        reference_codes = labels.codes_for(target_ids)
        p_values, probabilities, class_ids, counts = crossfit_assessment(
            data,
            reference_codes,
            classifier=classifier,
            folds=folds,
            mondrian=mondrian == "class",
            seed=resolved_seed,
        )
        return Assignment(
            target_ids,
            p_values,
            probabilities,
            class_ids=class_ids,
            reference=labels,
            calibration_counts=counts,
            name=name or f"{labels.name}_assess",
            mask=target,
            params={
                "columns": list(cols),
                "pca": pca,
                "space": space,
                "classifier": type(classifier).__name__,
                "folds": folds,
                "mondrian": mondrian,
                "seed": resolved_seed,
            },
        )

    @_accepts_space_name("mask")
    def parametrize(
        self,
        mask: str | None = None,
        *,
        labels: "LabelSet | str | None" = None,
        clusters: Sequence[str] | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        pca: bool | float = 0.95,
        span: float = 0.1,
        space: FittedSpace | str | None = None,
        orient_by: str | None = None,
        nuisance: Sequence[str] | None = None,
        dimension_gate: float = 2.5,
        name: str = "gradient",
        seed: int | None = None,
    ) -> "Gradient":
        """Fit a 1-D coordinate along a continuum — the follow-through on a
        ``"continuous"`` boundary verdict.

        Fits a Hastie–Stuetzle principal curve (see :mod:`cellpax.gradient`)
        through the selected cells' representation and returns a
        :class:`~cellpax.gradient.Gradient`: arc length per cell in
        ``[0, 1]``, feature loadings computed at fit time, and ``bin()`` to
        get back to honest named labels. ``ft.attach(gradient)`` writes the
        coordinate as a float column.

        ``space`` fits the curve in a representation you already have, exactly as
        ``cluster`` and ``embed`` take one. Pass the space the clusters were found
        in — otherwise this refits a plain PCA, and a curve through a different
        rotation than the clusters it parametrizes has loadings that describe
        geometry nothing else in the analysis used. It matters most with block
        weights: without them a block of correlated features counts once per
        column, so the axis tracks whichever block is widest.

        ``labels`` + ``clusters`` restrict the fit to the cells of specific
        clusters — the usual move after ``boundary_report`` calls their
        boundaries continuous. ``orient_by`` names a column the coordinate
        should correlate positively with (orientation is otherwise the first
        principal component's, which is arbitrary in sign).

        Two warnings are part of the contract. The **dimension gate**: the
        intrinsic dimension is estimated first (TwoNN) and a value above
        ``dimension_gate`` warns that a curve will compress structure that
        isn't a curve. The **nuisance tripwire**: pass completeness metrics
        (or any covariate that would make the axis an artifact) as
        ``nuisance=`` column names, and a strong rank correlation with the
        fitted coordinate warns — truncation manufactures fake gradients, and
        a coordinate that tracks reconstruction quality is not biology
        acquiring a name.

        Parameters
        ----------
        mask : str, optional
            Cells to parametrize.
        labels : LabelSet, str, or None
            Optional labels defining selected clusters.
        clusters : sequence of int or str, optional
            Label identities retained from ``labels``.
        columns : str, FeatureCollection, sequence of str, or None
            Features used to fit the curve.
        pca : bool or float, default=0.95
            PCA switch or explained-variance target.
        span : float, default=0.3
            Principal-curve smoothing span.
        space : FittedSpace or str, optional
            Pre-fitted representation, replacing ``columns`` and ``pca``.
        orient_by : str, optional
            Column whose correlation sets coordinate direction.
        nuisance : sequence of str, optional
            Columns checked for suspicious coordinate correlation.
        dimension_gate : float, default=2.5
            Intrinsic-dimension warning threshold.
        name : str, default="gradient"
            Gradient name.
        seed : int, optional
            Random seed.

        Returns
        -------
        Gradient
            Cell-aligned coordinate, loadings, and fit diagnostics.

        Raises
        ------
        ValueError
            If selections conflict or leave too few usable cells.
        """
        from scipy.stats import spearmanr

        from cellpax.gradient import Gradient, fit_principal_curve, twonn_profile

        target = mask or _DEFAULT_MASK
        cell_ids = self._cell_ids(target)
        keep = np.ones(cell_ids.shape[0], dtype=bool)
        if clusters is not None:
            if labels is None:
                raise ValueError("clusters= needs labels= to say what the names mean")
            resolved = self._resolve_labels(labels, mask=target)
            wanted = {str(c) for c in clusters}
            unknown = wanted - {str(n) for n in resolved.names}
            if unknown:
                raise ValueError(
                    f"clusters not in the label set: {sorted(unknown)}; "
                    f"available: {list(resolved.names)}"
                )
            per_cell = resolved.to_names()
            name_for = dict(zip(resolved.cell_ids, per_cell))
            keep = np.array(
                [str(name_for.get(c)) in wanted for c in cell_ids], dtype=bool
            )
        elif labels is not None:
            resolved = self._resolve_labels(labels, mask=target)
            keep = resolved.codes_for(cell_ids) != -1
        if keep.sum() < 10:
            raise ValueError(
                f"parametrize needs at least 10 cells; the selection has "
                f"{int(keep.sum())}"
            )
        cell_ids = cell_ids[keep]

        if space is not None:
            cols = self._validated_space(space, target, columns, cross_mask=True)
            # the space's own frozen scaler, matching cluster()/embed(): the curve
            # has to be fitted in the geometry the clusters were found in, or the
            # loadings describe a rotation nothing else used
            data = space.transform(self.features(target, scaled=False, columns=cols))[
                keep
            ]
        else:
            cols = self._resolve_columns(columns)
            scaled = self.features(target, scaled=True, columns=cols)[keep]
            if pca is False:
                data = scaled
            else:
                fitted = self.space(
                    target,
                    columns=cols,
                    explained_variance=0.95 if pca is True else pca,
                    seed=seed,
                )
                data = fitted.transform_scaled(scaled)

        # the per-scale estimates, not just their minimum: the gate needs one
        # number but the reader needs the shape
        profile = twonn_profile(data)
        dimension = min(level["dimension"] for level in profile)
        if dimension > dimension_gate:
            warnings.warn(
                f"intrinsic dimension estimate {dimension:.2f} exceeds "
                f"{dimension_gate:g}: this does not look like a curve, and a 1-D "
                f"coordinate will compress structure. Check boundary_report / "
                f"consider a higher-dimensional parametrization before naming "
                f"this axis"
            )

        coordinate, _ = fit_principal_curve(data, span=span)

        frame = self._df.filter(self.mask_series(target))
        if orient_by is not None:
            if orient_by not in self._df.columns:
                raise KeyError(f"Unknown column {orient_by!r} for orient_by")
            values = frame[orient_by].cast(pl.Float64).to_numpy()[keep]
            rho = spearmanr(coordinate, values, nan_policy="omit").statistic
            if np.isfinite(rho) and rho < 0:
                coordinate = 1.0 - coordinate

        for column in nuisance or []:
            if column not in self._df.columns:
                raise KeyError(f"Unknown nuisance column {column!r}")
            values = frame[column].cast(pl.Float64).to_numpy()[keep]
            rho = spearmanr(coordinate, values, nan_policy="omit").statistic
            if np.isfinite(rho) and abs(rho) > 0.5:
                warnings.warn(
                    f"the fitted coordinate tracks nuisance column {column!r} "
                    f"(spearman {rho:+.2f}); a gradient that follows a "
                    f"completeness metric is an artifact acquiring a name — "
                    f"check the validity domains before believing this axis"
                )

        loadings_rows = []
        raw = self.features(target, scaled=False, columns=cols)[keep]
        for j, column in enumerate(cols):
            rho = spearmanr(coordinate, raw[:, j], nan_policy="omit").statistic
            loadings_rows.append(
                {
                    "feature": column,
                    "spearman_rho": float(rho) if np.isfinite(rho) else None,
                }
            )
        loadings = (
            pl.DataFrame(loadings_rows)
            .with_columns(pl.col("spearman_rho").abs().alias("abs_rho"))
            .sort("abs_rho", descending=True, nulls_last=True)
            .drop("abs_rho")
        )

        return Gradient(
            cell_ids,
            coordinate,
            name=name,
            mask=target,
            method="principal_curve",
            params={
                "columns": list(cols),
                "clusters": None if clusters is None else [str(c) for c in clusters],
                "pca": pca,
                "span": span,
                "orient_by": orient_by,
                "nuisance": list(nuisance or []),
                "space": None if space is None else space.label,
                "seed": seed,
            },
            loadings=loadings,
            intrinsic_dimension=dimension,
            dimension_profile=profile,
        )

    def to_anndata(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        scaled: bool = False,
    ) -> "AnnData":
        """Export to an AnnData for the scanpy/scvi ecosystem — see :mod:`cellpax.interop`.

        Masks travel as ``mask_*`` obs columns, embeddings as id-aligned
        ``obsm["X_*"]``, and provenance (mask, scaled, transforms, validity,
        seed) under ``uns["cellpax"]`` so ``FeatureTable.from_anndata`` can
        round-trip. Requires the optional ``anndata`` extra. The bridge exists
        so the ecosystem's tools are one call away rather than re-implemented
        here.

        Parameters
        ----------
        mask : str, optional
            Cells to export.
        columns : str, FeatureCollection, sequence of str, or None
            Variables to export.
        scaled : bool, default=False
            Export scaled rather than raw feature values.

        Returns
        -------
        anndata.AnnData
            Converted object with cellpax provenance.

        Raises
        ------
        ImportError
            If the optional ``anndata`` dependency is unavailable.
        """
        from cellpax.interop import to_anndata as _to_anndata

        return _to_anndata(self, mask, columns=columns, scaled=scaled)

    @classmethod
    def from_anndata(
        cls,
        adata: "AnnData",
        *,
        features: Sequence[str] | None = None,
        id_column: str | None = None,
        seed: int = 0,
    ) -> "FeatureTable":
        """Build a FeatureTable from an AnnData — the other side of :meth:`to_anndata`.

        Round-trips cellpax exports (masks, transforms, validity, seed restored
        from ``uns["cellpax"]``) and imports foreign AnnData objects (obs
        becomes metadata, obsm entries become registered embeddings).

        Parameters
        ----------
        adata : anndata.AnnData
            Source object.
        features : sequence of str, optional
            Variables to register as features; by default all variables.
        id_column : str, optional
            Observation column to use as cell identifiers.
        seed : int, default=0
            Table seed.

        Returns
        -------
        FeatureTable
            Imported table.
        """
        from cellpax.interop import from_anndata as _from_anndata

        return _from_anndata(adata, features=features, id_column=id_column, seed=seed)

    @classmethod
    def join_datasets(
        cls,
        tables: "Mapping[str, FeatureTable]",
        *,
        scaler_factory: Any = None,
        align: "Alignment | None" = None,
        symmetric: bool = False,
        reference: str | None = None,
        strata: "str | Mapping[str, str] | None" = None,
        stratum_column: str = "stratum",
        min_cells: int = 50,
        columns: Sequence[str] | None = None,
        fit_mask: "str | Mapping[str, str | None] | None" = None,
        dataset_column: str = "dataset",
        id_column: str = "cell_id",
        source_id_column: str | None = None,
        dataset_masks: bool = True,
        output_scaler_factory: Any = None,
        mask: "str | Mapping[str, str | None] | None" = None,
        units: "Mapping[str, Mapping[str, float]] | None" = None,
        seed: int = 0,
    ) -> "FeatureTable":
        """Join tables from different datasets into one harmonized table.

        The classmethod form of :func:`~cellpax.datasets.join_datasets`; see there for
        how the per-dataset (and per-stratum) mapping onto the reference works.

        Parameters
        ----------
        tables : mapping of str to FeatureTable
            Dataset name → table, at least two.
        scaler_factory : callable, optional
            Zero-argument factory for invertible per-dataset scalers. Give this or
            ``align``.
        align : Alignment, optional
            Alignment over all features together, e.g. :class:`~cellpax.AnchoredCoral`.
        symmetric : bool, default False
            With ``align``: align in every direction and keep a copy of the features in
            each dataset's units.
        reference : str, optional
            Dataset whose units the joined table uses; defaults to the first.
        strata : str or mapping of str to str, optional
            Column naming each cell's stratum, shared or per dataset.
        stratum_column : str, default 'stratum'
            Joined column recording each cell's stratum.
        min_cells : int, default 50
            Fewest fit cells a mapped ``(dataset, stratum)`` may use.
        columns : sequence of str, optional
            Features to join; by default the (identical) full feature set.
        fit_mask : str or mapping of str to str or None, optional
            Mask each scaler is fit on, shared or per dataset.
        dataset_column : str, default 'dataset'
            Joined column recording each cell's dataset.
        id_column : str, default 'cell_id'
            Id column of the joined table, filled with minted ``Int64`` ids.
        source_id_column : str, optional
            Column holding original ids; defaults to ``f"source_{id_column}"``.
        dataset_masks : bool, default True
            Add one mask per dataset.
        output_scaler_factory : callable, optional
            The joined table's own scaler factory; default ``StandardScaler``.
        mask : str or mapping of str to str or None, optional
            Join only these cells, shared or per dataset.
        units : mapping of str to mapping of str to float, optional
            Per dataset, factors to multiply raw features by first.
        seed : int, default 0
            Seed of the joined table.

        Returns
        -------
        FeatureTable
            The joined table.
        """
        from cellpax.datasets import join_datasets as _join_datasets

        return _join_datasets(
            tables,
            scaler_factory=scaler_factory,
            align=align,
            symmetric=symmetric,
            mask=mask,
            units=units,
            reference=reference,
            strata=strata,
            stratum_column=stratum_column,
            min_cells=min_cells,
            columns=columns,
            fit_mask=fit_mask,
            dataset_column=dataset_column,
            id_column=id_column,
            source_id_column=source_id_column,
            dataset_masks=dataset_masks,
            output_scaler_factory=output_scaler_factory,
            seed=seed,
        )

    @_accepts_space_name(None)
    def boundary_report(
        self,
        clustering: "Clustering | str",
        *,
        labels: "LabelSet | None" = None,
        distance_threshold: float | None = None,
        min_cluster_size: int = 1,
        n_neighbors: int = 15,
        space: FittedSpace | str | None = None,
        **thresholds: float,
    ) -> pl.DataFrame:
        """Per-cluster-pair evidence: is each boundary a gap or a cut?

        The table-level wrapper for :func:`cellpax.boundary.boundary_report` —
        see that docstring for the four evidence legs (dip, connectivity,
        density valley, consensus co-clustering profile) and how to read
        them. This wrapper adds the two things the module function can't
        know: it rebuilds the *space the clustering was computed in* from the
        clustering's recorded parameters, so the boundary claim is about the
        geometry that produced the clusters, and it passes the consensus
        matrix along, which is the one leg only the ensemble can provide.

        ``clustering`` is a stored name or a ``Clustering``; ``labels`` (a
        ``LabelSet``) or ``distance_threshold`` chooses the cut whose
        boundaries are examined. Clusterings from before parameters were
        recorded fall back to raw scaled features over the clustering's
        columns, with a warning naming the assumption.

        Parameters
        ----------
        clustering : Clustering or str
            Clustering result or stored name.
        labels : LabelSet, optional
            Explicit cut labels.
        distance_threshold : float, optional
            Cut threshold used when ``labels`` is absent.
        min_cluster_size : int, default=1
            Minimum cluster size for a generated cut.
        n_neighbors : int, default=15
            Neighborhood size for connectivity and density evidence.
        space : FittedSpace or str, optional
            Explicit geometry when it cannot be reconstructed.
        **thresholds : float
            Evidence thresholds forwarded to the boundary classifier.

        Returns
        -------
        polars.DataFrame
            One row per neighboring cluster pair with evidence and verdict.
        """
        if isinstance(clustering, str):
            clustering = self.clustering(clustering)
        codes = clustering._row_codes(labels, distance_threshold, min_cluster_size)
        params = clustering.params or {}
        cols = params.get("columns") or (list(clustering.columns) or None)
        weight_digest = params.get("feature_weights")
        if space is not None:
            # the space's own frozen scaler, so a cross-mask space stays coherent
            data = space.transform(
                self.features(
                    clustering.mask, scaled=False, columns=list(space.columns)
                )
            )
        elif weight_digest is not None:
            # the weights themselves can't ride in params (arrays don't JSON);
            # the fitted weighted space carries them — find it by its digest
            matches = [
                cached
                for key, cached in self._space_cache.items()
                if key[0] == clustering.mask
                and key[1] == tuple(cols or ())
                and key[4] == weight_digest
            ]
            if not matches:
                raise ValueError(
                    "this clustering was computed with feature weights, and the "
                    "weighted space is not in the cache (a reload restores it; "
                    "otherwise rebuild it with ft.space(mask, columns=..., "
                    "feature_weights=w) or pass space=) — reporting boundaries "
                    "in the unweighted space would examine the wrong geometry"
                )
            fitted = matches[0]
            if params.get("alpha") or params.get("eigenvalue_floor"):
                fitted = fitted.with_alpha(
                    params.get("alpha", 0.0),
                    eigenvalue_floor=params.get("eigenvalue_floor", 0.0),
                )
            data = fitted.transform_scaled(
                self.features(clustering.mask, scaled=True, columns=cols)
            )
        else:
            pca = params.get("pca", None)
            if pca is None and clustering.params is None:
                warnings.warn(
                    "this clustering carries no recorded parameters (saved before "
                    "they were recorded, or built by hand); using raw scaled "
                    "features over its columns rather than its original space"
                )
                pca = False
            elif pca is None:
                raise ValueError(
                    "this clustering was computed in an externally supplied space "
                    f"({params.get('space', 'unknown')!r}); pass space= so the "
                    "report examines the geometry that made the clusters"
                )
            if pca is False:
                data = self.features(clustering.mask, scaled=True, columns=cols)
            else:
                fitted = self.space(
                    clustering.mask,
                    columns=cols,
                    explained_variance=0.95 if pca is True else pca,
                    alpha=params.get("alpha", 0.0),
                    eigenvalue_floor=params.get("eigenvalue_floor", 0.0),
                )
                data = fitted.transform_scaled(
                    self.features(clustering.mask, scaled=True, columns=cols)
                )
        names = None
        if labels is not None and hasattr(labels, "ids"):
            names = {int(i): n for i, n in zip(labels.ids, labels.names)}
        from cellpax.boundary import boundary_report as _boundary_report

        return _boundary_report(
            data,
            codes,
            similarity=clustering.similarity_matrix,
            max_value=clustering.max_value,
            names=names,
            n_neighbors=n_neighbors,
            **thresholds,
        )

    def score_cells(
        self,
        mask: str | None = None,
        *,
        scorer: Any = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        name: str = "outlier_score",
        seed: int | None = None,
    ) -> pl.DataFrame:
        """Fit an outlier detector on a mask's scaled features; store per-cell scores.

        The adapter between the table and the existing detector ecosystem:
        ``scorer`` is any estimator with ``fit(X)`` plus a per-sample score
        (``score_samples``, ``decision_function``, or scikit-learn LOF's
        ``negative_outlier_factor_``) — sklearn's detectors work directly and
        PyOD's follow the same shape. ``None`` uses an
        ``IsolationForest`` seeded from the table (see the guide's seeds
        section). Higher scores read as *more normal* under all three
        protocols, so masking the tail is ``pl.col(name) < threshold``.

        Scores land as an ordinary metadata column (null off-mask), so they are
        immediately maskable, plottable via ``embedding_view``, usable as an
        audit label in ``label_purity`` — and persist with the table. Scoring
        never filters: an extreme cell is either a reconstruction problem or
        the most interesting thing in the data, and which one it is deserves a
        look rather than a default. Fits are mask-relative like everything
        else, so a score means "unusual within this mask".

        Comparing scores between the full feature set and a truncation-safe
        collection is itself a validity diagnostic: a cell extreme under the
        full set but ordinary under the safe one is flagged *by its invalid
        features* — truncation talking, not biology.

        Returns the ``[id, score]`` frame for immediate thresholding; the
        column is already on the table either way (``overwrite`` semantics
        follow ``add_column``: re-scoring under the same name replaces it).

        Parameters
        ----------
        mask : str, optional
            Cells used to fit and receive scores.
        scorer : estimator, optional
            Detector implementing ``fit`` and a supported scoring protocol.
        columns : str, FeatureCollection, sequence of str, or None
            Features supplied to the detector.
        name : str, default="outlier_score"
            Stored score-column name.
        seed : int, optional
            Seed for the default detector.

        Returns
        -------
        polars.DataFrame
            Selected cell identifiers and scores, with higher values more normal.

        Raises
        ------
        TypeError
            If ``scorer`` exposes no supported per-sample scoring method.
        """
        cols = self._resolve_columns(columns)
        matrix = self.features(mask, scaled=True, columns=cols)
        if scorer is None:
            from sklearn.ensemble import IsolationForest

            resolved_seed = (
                seed if seed is not None else self._derive_seed("score", mask, name)
            )
            scorer = IsolationForest(random_state=resolved_seed)
        scorer.fit(matrix)
        if hasattr(scorer, "score_samples"):
            values = np.asarray(scorer.score_samples(matrix), dtype=float)
        elif hasattr(scorer, "decision_function"):
            values = np.asarray(scorer.decision_function(matrix), dtype=float)
        elif hasattr(scorer, "negative_outlier_factor_"):
            values = np.asarray(scorer.negative_outlier_factor_, dtype=float)
        else:
            raise TypeError(
                f"{type(scorer).__name__} exposes none of score_samples / "
                f"decision_function / negative_outlier_factor_; wrap it to "
                f"provide a per-sample score"
            )
        if name in self._df.columns and name not in self._features:
            self._df = self._df.drop(name)
        self.add_column(values, name, mask=mask)
        return pl.DataFrame({self._id_column: self._cell_ids(mask), name: values})

    def space(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        explained_variance: float | int = 0.95,
        alpha: float = 0.0,
        eigenvalue_floor: float = 0.0,
        feature_weights: np.ndarray | None = None,
        seed: int | None = None,
    ) -> FittedSpace:
        """The :class:`~cellpax.space.FittedSpace` a mask's cells are compared in.

        Parameters
        ----------
        mask : str, optional
            Which cells the fit is over. ``None`` uses every cell.
        columns : str or FeatureCollection or sequence of str, optional
            Which features the fit is over. ``None`` uses every feature.
        explained_variance : float or int, default 0.95
            A fraction in ``(0, 1]`` keeps the smallest number of components reaching that
            cumulative explained variance, matching scikit-learn's float ``n_components``
            rule; an integer keeps exactly that many. Note ``1`` and ``1.0`` differ — one
            component versus all the variance.
        alpha : float, default 0.0
            Whitening strength applied as a *view* over the cached fit: component *j* is
            scaled by ``λ_j ** (-alpha/2)``. ``0.0`` leaves PCA's own scaling untouched
            (and short-circuits, so it is bitwise the plain projection), ``1.0`` gives
            every retained component unit variance.
        eigenvalue_floor : float, default 0.0
            Added to each eigenvalue before the ``alpha`` scaling. Use
            ``ft.space(mask).noise_floor`` when ``alpha > 0``.
        feature_weights : numpy.ndarray, optional
            Per-feature multipliers applied *before* the PCA, from
            :func:`~cellpax.diagnostics.block_weights`. Unlike ``alpha`` this is part of
            the fit, so it participates in the cache key — and it is frozen into the
            returned space, so ``embed(space=…)`` and ``project`` apply it rather than
            silently skipping it.
        seed : int, optional
            Random state for the PCA fit.

        Returns
        -------
        FittedSpace
            The frozen scaling + PCA. Reusable on new cells via ``transform``, inspectable
            via ``spectrum()`` and ``condition_number``, and persistable — none of which
            the old fit-and-forget ``features_pca`` allowed.

        Notes
        -----
        Cached per ``(mask, columns, explained_variance, seed, feature_weights)`` — the
        weights as a ``blake2b`` digest, since an array cannot be a key and ``hash()`` is
        salted per process, so the key would not survive a save/load. **``alpha`` and
        ``eigenvalue_floor`` are deliberately not part of that key** — they are applied as
        a view over the cached fit, so a sweep across whitening strengths is guaranteed by
        construction to share one PCA rather than refitting it underneath itself. That is
        what makes "only the swept axis differs" true rather than merely intended.

        Cleared alongside the scalers whenever the mask or the preprocessing changes; a
        space fit to features that have since been redefined is worse than no space.
        """
        cols = self._resolve_columns(columns)
        # feature_weights change the fit, so unlike alpha they belong in the key. Digested
        # because an array cannot be a key, and with blake2b rather than hash() because
        # the latter is salted per process — the key has to survive a save/load.
        weight_key = (
            None
            if feature_weights is None
            else hashlib.blake2b(
                np.asarray(feature_weights, dtype=float).tobytes(), digest_size=8
            ).hexdigest()
        )
        # the int/float distinction is meaningful ("1" = one component, "1.0" = all
        # the variance), so the key must carry the type as well as the value
        variance_key = (
            ("n", int(explained_variance))
            if isinstance(explained_variance, (int, np.integer))
            else ("var", float(explained_variance))
        )
        key = (
            mask or _DEFAULT_MASK,
            tuple(cols),
            variance_key,
            seed,
            weight_key,
        )
        if key not in self._space_cache:
            self._space_cache[key] = FittedSpace.fit(
                self.features(mask, scaled=True, columns=cols),
                columns=cols,
                scaler=self._scaler(mask or _DEFAULT_MASK, cols),
                explained_variance=explained_variance,
                feature_weights=feature_weights,
                seed=seed,
                mask=mask or _DEFAULT_MASK,
            )
        fitted = self._space_cache[key]
        if alpha or eigenvalue_floor:
            fitted = fitted.with_alpha(alpha, eigenvalue_floor=eigenvalue_floor)
        return fitted

    def define_space(
        self,
        name: str,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        scaler: Callable[[], Any] | None = None,
        weights: str | np.ndarray | Callable[..., np.ndarray] | None = None,
        boost: Mapping[str, float] | None = None,
        explained_variance: float | int = 0.95,
        alpha: float = 0.0,
        eigenvalue_floor: float = 0.0,
        seed: int | None = None,
    ) -> "FeatureTable":
        """Declare a named space: which cells, which features, and how they're scaled.

        A space is the whole representation cells are compared in — the population
        it's fit on, the columns, the scaling rule, any per-feature weights, and the
        PCA. Declaring it once under a name keeps those choices together, so every
        consumer can take ``space="name"`` instead of a hand-built
        :class:`~cellpax.space.FittedSpace`::

            ft.define_space("joint_z", "embed_qc", columns="zembed",
                            scaler=cpx.identity_scaler_factory())
            ft.define_space("exc_ad", "exc_has_axon", columns="ad_exc",
                            weights="redundancy", explained_variance=1.0)

            ft.cluster(space="joint_z", ...)                       # mask defaults to embed_qc
            ft.propagate_labels(labels, space="exc_ad")            # to= defaults to exc_has_axon

        The fit is lazy and cached. ``scaler`` is a property of the space: ``None``
        uses the table's factory (and follows :meth:`set_scaler_factory` and
        :meth:`using_scaler_factory`), while a factory here scales this space alone,
        so an identity-scaled embedding space and a sigma-clipped feature space can
        sit side by side. Redefining the mask, swapping or overwriting features drops
        the fit, and the next use refits. Redefining a name replaces it.

        ``weights`` are recomputed from the space's own scaled features at each fit,
        so a weighting never has to be sliced to a different column set: a method
        name from :func:`~cellpax.diagnostics.block_weights` (``"mfa"``,
        ``"sqrt_k"``, ``"redundancy"``), a callable ``(scaled, columns) -> weights``,
        or a fixed array in ``columns`` order. ``boost`` multiplies individual
        features' weights afterwards (``{feature: factor}``).

        Parameters
        ----------
        name : str
            Name consumers refer to the space by.
        mask : str, optional
            Population the space is fit on. ``None`` uses every cell.
        columns : str, FeatureCollection, sequence of str, or None
            Features, resolved at each fit so a redefined collection is picked up.
        scaler : callable, optional
            Zero-argument scaler factory for this space; ``None`` uses the table's.
        weights : str, numpy.ndarray, callable, or None
            Per-feature weights applied before the PCA.
        boost : mapping of str to float, optional
            Extra multipliers on named features' weights.
        explained_variance : float or int, default 0.95
            PCA retention, as in :meth:`space`.
        alpha : float, default 0.0
            Whitening strength, as in :meth:`space`.
        eigenvalue_floor : float, default 0.0
            Eigenvalue floor for whitening, as in :meth:`space`.
        seed : int, optional
            Random state for the PCA fit.

        Returns
        -------
        FeatureTable
            This table, with the space declared.
        """
        if not name or "/" in name:
            raise ValueError(f"Invalid space name {name!r}")
        mask = mask or _DEFAULT_MASK
        self.mask_series(mask)  # raises with the available masks if unknown
        cols = self._resolve_columns(columns)
        if scaler is not None:
            scaler = _validate_scaler_factory(scaler)
        if isinstance(weights, str):
            if weights not in ("mfa", "sqrt_k", "redundancy"):
                raise ValueError(
                    f"weights={weights!r}; expected 'mfa', 'sqrt_k' or 'redundancy', "
                    f"a callable, or an array"
                )
        elif weights is not None and not callable(weights):
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (len(cols),):
                raise ValueError(
                    f"weights has shape {weights.shape}; expected ({len(cols)},) to "
                    f"match columns"
                )
        unknown = sorted(set(boost or {}) - set(cols))
        if unknown:
            raise ValueError(f"boost names features not in the space: {unknown}")
        invalid = ~self.fully_valid(mask, columns=cols)
        if invalid.any():
            warnings.warn(
                f"space {name!r}: {int(invalid.sum())} cells of mask {mask!r} fall "
                f"outside the validity domain of its columns",
                stacklevel=2,
            )
        if isinstance(columns, FeatureCollection):
            columns = columns.name
        elif columns is not None and not isinstance(columns, str):
            columns = tuple(columns)
        self._space_specs[name] = _SpaceSpec(
            mask=mask,
            columns=columns,
            scaler=scaler,
            weights=weights,
            boost=dict(boost) if boost else None,
            explained_variance=explained_variance,
            alpha=alpha,
            eigenvalue_floor=eigenvalue_floor,
            seed=seed,
        )
        self._named_space_cache.pop(name, None)
        return self

    def drop_space(self, name: str) -> "FeatureTable":
        """Remove a declared space and its cached fit.

        Parameters
        ----------
        name : str
            Space to remove.

        Returns
        -------
        FeatureTable
            This table without the space.
        """
        self._space_spec(name)
        del self._space_specs[name]
        self._named_space_cache.pop(name, None)
        return self

    def _space_spec(self, name: str) -> _SpaceSpec:
        try:
            return self._space_specs[name]
        except KeyError:
            raise KeyError(
                f"Unknown space {name!r}; defined: {sorted(self._space_specs)}"
            ) from None

    def _space_weights(
        self, spec: _SpaceSpec, scaled: np.ndarray, cols: list[str]
    ) -> np.ndarray | None:
        if spec.weights is None:
            weights = None
        elif isinstance(spec.weights, str):
            from cellpax.diagnostics import block_weights

            weights = block_weights(scaled, cols, method=spec.weights)
        elif callable(spec.weights):
            weights = np.asarray(spec.weights(scaled, cols), dtype=float)
        else:
            weights = spec.weights
        if spec.boost:
            base = np.ones(len(cols)) if weights is None else weights
            weights = base * np.array([spec.boost.get(c, 1.0) for c in cols])
        return weights

    def fitted_space(self, name: str) -> FittedSpace:
        """The fitted :class:`~cellpax.space.FittedSpace` behind a declared space.

        Fits on first use and caches; consumers given ``space="name"`` call this.

        Parameters
        ----------
        name : str
            A space from :meth:`define_space`.

        Returns
        -------
        FittedSpace
            The frozen scaling, weights and PCA.
        """
        spec = self._space_spec(name)
        cols = self._resolve_columns(spec.columns)
        if spec.scaler is None:
            # the table's own rule: route through space() so the fit shares its
            # cache, its invalidation, and using_scaler_factory's swapping
            scaled = self.features(spec.mask, scaled=True, columns=cols)
            return self.space(
                spec.mask,
                columns=cols,
                explained_variance=spec.explained_variance,
                alpha=spec.alpha,
                eigenvalue_floor=spec.eigenvalue_floor,
                feature_weights=self._space_weights(spec, scaled, cols),
                seed=spec.seed,
            )
        cached = self._named_space_cache.get(name)
        if cached is None or cached[0] != tuple(cols):
            raw = self.features(spec.mask, scaled=False, columns=cols)
            transforms = [self._transforms.get(c) for c in cols]
            scaler = FittedScaler(scaler=spec.scaler(), transforms=transforms).fit(raw)
            scaled = scaler.transform(raw)
            fitted = FittedSpace.fit(
                scaled,
                columns=cols,
                scaler=scaler,
                explained_variance=spec.explained_variance,
                feature_weights=self._space_weights(spec, scaled, cols),
                seed=spec.seed,
                mask=spec.mask,
            )
            self._named_space_cache[name] = (tuple(cols), fitted)
        fitted = self._named_space_cache[name][1]
        if spec.alpha or spec.eigenvalue_floor:
            fitted = fitted.with_alpha(
                spec.alpha, eigenvalue_floor=spec.eigenvalue_floor
            )
        return fitted

    @property
    def spaces(self) -> pl.DataFrame:
        """Catalog of declared spaces, one row each.

        Returns
        -------
        polars.DataFrame
            ``name``, ``mask``, ``columns``, ``n_features``, ``scaler``,
            ``weights`` and ``explained_variance``.
        """
        rows = []
        for name, spec in self._space_specs.items():
            if spec.scaler is None:
                scaler = "table default"
            else:
                from cellpax.persist import _scaler_tag

                try:
                    tag = _scaler_tag(spec.scaler)
                except (TypeError, ValueError):
                    tag = "custom"
                if isinstance(tag, str):
                    scaler = tag
                elif tag.get("kind") == "clipped":
                    scaler = f"clipped ({tag['mode']}, {tag['base']})"
                else:
                    scaler = tag.get("kind", "custom")
            if spec.weights is None:
                weights = "none"
            elif isinstance(spec.weights, str):
                weights = spec.weights
            elif callable(spec.weights):
                weights = getattr(spec.weights, "__name__", "callable")
            else:
                weights = "fixed array"
            if spec.boost:
                weights += f" + boost({len(spec.boost)})"
            rows.append(
                {
                    "name": name,
                    "mask": spec.mask,
                    "columns": (
                        spec.columns
                        if isinstance(spec.columns, str)
                        else "all"
                        if spec.columns is None
                        else f"{len(spec.columns)} listed"
                    ),
                    "n_features": len(self._resolve_columns(spec.columns)),
                    "scaler": scaler,
                    "weights": weights,
                    "explained_variance": str(spec.explained_variance),
                }
            )
        schema = {
            "name": pl.String,
            "mask": pl.String,
            "columns": pl.String,
            "n_features": pl.Int64,
            "scaler": pl.String,
            "weights": pl.String,
            "explained_variance": pl.String,
        }
        return pl.DataFrame(rows, schema=schema)

    def features_pca(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        explained_variance: float = 0.95,
        alpha: float = 0.0,
        eigenvalue_floor: float = 0.0,
        seed: int | None = None,
    ) -> np.ndarray:
        """PCA-reduced scaled features, keeping just enough components.

        Parameters
        ----------
        mask : str, optional
            Which cells to project. ``None`` uses every cell.
        columns : str or FeatureCollection or sequence of str, optional
            Which features to project. ``None`` uses every feature.
        explained_variance : float, default 0.95
            Cumulative explained variance to keep.
        alpha : float, default 0.0
            Whitening strength — see :meth:`space`.
        eigenvalue_floor : float, default 0.0
            Eigenvalue offset bounding the ``alpha`` amplification — see :meth:`space`.
        seed : int, optional
            Random state for the PCA fit.

        Returns
        -------
        numpy.ndarray
            An ``(n_cells, k)`` array, ready to feed straight into
            ``fauxnograph_coclustering`` / ``SimilarityMatrix``.

        Notes
        -----
        A thin projection through :meth:`space` — reach for that directly when the fit
        itself is wanted, for the eigenvalue spectrum, or to push new cells into the same
        space.
        """
        fitted = self.space(
            mask,
            columns=columns,
            explained_variance=explained_variance,
            alpha=alpha,
            eigenvalue_floor=eigenvalue_floor,
            seed=seed,
        )
        return fitted.transform_scaled(
            self.features(mask, scaled=True, columns=columns)
        )

    def add_embedding(
        self,
        coords: np.ndarray | pl.DataFrame,
        mask: str | None = None,
        *,
        name: str,
        space: str = "external",
        overwrite: bool = False,
    ) -> pl.DataFrame:
        """Register coordinates computed elsewhere as an embedding of this table.

        Parameters
        ----------
        coords : numpy.ndarray or pl.DataFrame
            An ``(n_cells, k)`` array **in the mask's row order** — the same order
            ``features(mask)`` and ``embedding_view`` use — or a frame carrying the id
            column plus one column per dimension, in which case order does not matter and
            the ids are matched.
        mask : str, optional
            Which cells these cover. ``None`` means every cell.
        name : str
            Key to store under, and the prefix of the coordinate columns
            (``{name}0 … {name}{k-1}``).
        space : str, default 'external'
            A short label recording where the coordinates came from, surfaced by
            :meth:`graph_provenance`. Worth setting to something meaningful
            (``"anatomical"``, ``"pacmap on block-weighted space"``) since nothing else
            records it.
        overwrite : bool, default False
            Replace an existing embedding of the same name.

        Returns
        -------
        pl.DataFrame
            ``cell_id`` plus ``{name}0 … {name}{k-1}``, exactly as :meth:`embed` returns —
            so :meth:`embedding_view`, ``dataframe(embedding=…)`` and the persistence layer
            all treat it identically.

        Notes
        -----
        The obvious use is coordinates from a backend ``embed`` does not wrap, or from a
        representation it cannot build — a space with ``feature_weights`` applied outside
        the table, say. But it is just as useful for coordinates that were never an
        "embedding" at all: **soma position makes a perfectly good one**, which lets an
        anatomical plot reuse the same labels, joins and colour maps as a UMAP.

        >>> xy = ft.dataframe(mask).select(["soma_x_um", "soma_depth_um"]).to_numpy()
        >>> ft.add_embedding(xy, mask, name="soma_xz", space="anatomical")  # doctest: +SKIP
        >>> v = ft.embedding_view(mask, name="soma_xz")                     # doctest: +SKIP

        There is no fitted model behind these, so :meth:`embedding_model` raises and
        :meth:`project` cannot push new cells in — the same position a reloaded embedding
        is in. Coverage is checked here rather than at read time, so a mismatch fails when
        you add it instead of surfacing later as null coordinates.
        """
        resolved = mask or _DEFAULT_MASK
        key = (resolved, name)
        if key in self._embeddings and not overwrite:
            raise ValueError(
                f"embedding {name!r} already exists for mask {resolved!r}; pass "
                f"overwrite=True to replace it"
            )
        cell_ids = self._cell_ids(mask)

        if isinstance(coords, pl.DataFrame):
            if self._id_column not in coords.columns:
                raise ValueError(
                    f"a coordinate frame must carry the id column {self._id_column!r}; "
                    f"got {coords.columns}"
                )
            missing = np.setdiff1d(cell_ids, coords[self._id_column].to_numpy())
            if missing.size:
                raise ValueError(
                    f"coordinates cover {coords.height} cells but mask {resolved!r} has "
                    f"{len(cell_ids)}, and {missing.size} of them are absent — every cell "
                    "in the mask needs coordinates, or plots would silently drop it"
                )
            frame = (
                pl.DataFrame({self._id_column: cell_ids})
                .join(coords, on=self._id_column, how="left")
                .select(
                    [
                        self._id_column,
                        *[c for c in coords.columns if c != self._id_column],
                    ]
                )
            )
            values = frame.drop(self._id_column).to_numpy()
        else:
            values = np.asarray(coords, dtype=float)
            if values.ndim != 2:
                raise ValueError(f"coords must be 2-D, got shape {values.shape}")
            if values.shape[0] != len(cell_ids):
                raise ValueError(
                    f"coords has {values.shape[0]} rows but mask {resolved!r} has "
                    f"{len(cell_ids)} cells; pass a frame with the id column if the "
                    "rows are not in mask order"
                )

        n_components = values.shape[1]
        frame = pl.DataFrame(
            {
                self._id_column: cell_ids,
                **{f"{name}{i}": values[:, i] for i in range(n_components)},
            }
        )
        self._embeddings[key] = frame
        # no fitted model: record what we do know so graph_provenance does not report a
        # null space for coordinates whose origin the caller told us
        self._embedding_models.pop(key, None)
        self._external_embeddings[key] = (space, n_components)
        return frame

    @property
    def embeddings(self) -> list[tuple[str, str]]:
        """Every stored embedding, as ``(mask, name)`` pairs.

        Worth having because ``embed`` derives a name when one is not given — folding in
        the feature collection's name, so ``embed(method="umap", columns="analysis")``
        stores ``"umap_analysis"``. Without this, that name has to be guessed from how
        ``embed`` built it before anything can read the coordinates back.

        Returns
        -------
        list of tuple of (str, str)
            ``(mask, name)`` for each stored embedding, sorted. Lists the *coordinates*,
            which persist, rather than the fitted models, which do not — so a reloaded
            table still reports everything it holds.
        """
        return sorted(self._embeddings)

    def embedding(self, mask: str | None = None, *, name: str = "pca") -> pl.DataFrame:
        """Return a stored embedding's coordinates.

        Parameters
        ----------
        mask : str, optional
            Mask on which the embedding was computed.
        name : str, default="pca"
            Stored embedding name.

        Returns
        -------
        polars.DataFrame
            Cell identifiers and coordinate columns; no copy is made.

        Raises
        ------
        KeyError
            If the embedding is not stored.
        """
        key = (mask or _DEFAULT_MASK, name)
        if key not in self._embeddings:
            raise KeyError(
                f"No embedding {name!r} for mask {mask or _DEFAULT_MASK!r}; "
                f"stored: {list(self._embeddings)}"
            )
        return self._embeddings[key]

    def _resolve_embedding_name(self, mask: str, name: str | None) -> str:
        """The embedding to use for ``mask``, defaulting when there is only one."""
        if name is not None:
            return name
        candidates = sorted(n for m, n in self._embeddings if m == mask)
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            elsewhere = sorted({m for m, _ in self._embeddings})
            hint = f" Masks that do have embeddings: {elsewhere}." if elsewhere else ""
            raise ValueError(
                f"mask {mask!r} has no embeddings, so there is no name to default to; "
                f"run ft.embed({mask!r}, ...) first.{hint}"
            )
        raise ValueError(
            f"mask {mask!r} has {len(candidates)} embeddings ({candidates}); pass "
            f"name= to say which one"
        )

    def embedding_view(
        self,
        mask: str | None = None,
        *,
        name: str | None = None,
        labels: Any = None,
        scaled: bool = False,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> EmbeddingView:
        """A stored embedding's frame and coordinate column names together.

        Parameters
        ----------
        mask : str, optional
            Which cells. ``None`` uses every cell.
        name : str, optional
            Which embedding. ``None`` resolves it when the mask holds exactly one, and
            raises listing the candidates when it holds several — so a defaulted name is
            never a silent guess.
        labels : LabelSet, optional
            Joined onto the frame, so ``hue=labels.name`` works directly.
        scaled : bool, default False
            Whether feature columns in the frame carry scaled values.
        columns : str or FeatureCollection or sequence of str, optional
            Which features ``scaled`` applies to — it selects what gets scaled, not what
            the frame carries, so every feature column is present either way. Never
            affects the coordinates, which were fixed when the embedding was computed.

        Returns
        -------
        EmbeddingView
            Carrying ``frame``, ``coords``, and the ``xy`` / ``pair`` accessors — so the
            embedding's name is written once rather than once per coordinate column plus
            once for the frame.

        Notes
        -----
        The coordinate names come from the stored frame rather than being rebuilt as
        ``f"{name}{i}"``. That frame is the source of truth: it cannot drift from what
        ``embed`` actually wrote, and it survives a reload, where the fitted model does
        not. Delegates to :meth:`dataframe`, so the guard that refuses to emit null
        coordinates for a mask redefined since ``embed`` still applies.
        """
        resolved_mask = mask or _DEFAULT_MASK
        resolved = self._resolve_embedding_name(resolved_mask, name)
        coordinates = self.embedding(resolved_mask, name=resolved)
        coords = tuple(c for c in coordinates.columns if c != self._id_column)
        frame = self.dataframe(
            mask, scaled=scaled, columns=columns, embedding=resolved, labels=labels
        )
        return EmbeddingView(
            name=resolved, mask=resolved_mask, frame=frame, coords=coords
        )

    def embedding_model(
        self, mask: str | None = None, *, name: str = "pca"
    ) -> FittedEmbedding:
        """The :class:`FittedEmbedding` behind a stored embedding's coordinates.

        Use it to push cells into an existing embedding instead of re-fitting one —
        ``project(..., embedding=name)`` is the version that scales for you. Raises
        if the model isn't available, which happens in three ways worth telling
        apart: the embedding was never computed, it was computed but the mask or the
        preprocessing has since been redefined (the model is dropped rather than
        left to project into a space the stored coordinates no longer share), or the
        table came back from ``load``, which restores coordinates but not fits.
        Re-run ``embed`` in the latter two cases.

        Parameters
        ----------
        mask : str, optional
            Mask on which the model was fitted.
        name : str, default="pca"
            Stored embedding name.

        Returns
        -------
        FittedEmbedding
            Session-local fitted model; no copy is made.

        Raises
        ------
        KeyError
            If no live fitted model is available.
        """
        key = (mask or _DEFAULT_MASK, name)
        if key not in self._embedding_models:
            known = "" if key in self._embeddings else " (nor its coordinates)"
            raise KeyError(
                f"No fitted model for embedding {name!r} on mask "
                f"{mask or _DEFAULT_MASK!r}{known}; models are session-only and are "
                f"dropped when the mask or preprocessing changes — re-run embed(). "
                f"Available: {list(self._embedding_models)}"
            )
        return self._embedding_models[key]

    # -- scaling / views -------------------------------------------------------

    def _scaler(self, mask: str, columns: Sequence[str]) -> FittedScaler:
        key = (mask, tuple(columns))
        if key not in self._scaler_cache:
            matrix = self._df.filter(self.mask_series(mask)).select(columns).to_numpy()
            transforms = [self._transforms.get(c) for c in columns]
            fitted = FittedScaler(scaler=self._scaler_factory(), transforms=transforms)
            fitted.fit(matrix)
            self._scaler_cache[key] = fitted
        return self._scaler_cache[key]

    def scaler(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> FittedScaler:
        """The :class:`FittedScaler` for a ``(mask, columns)`` pair, fitting if needed.

        Scaling is mask-relative and lazy, so this is the fit that ``features(mask,
        scaled=True)`` used — the same cached object, not a copy. Reach for it to
        freeze a mask's scaling and apply it elsewhere: ``.transform(matrix)`` runs
        the per-feature transforms then the scaler, and ``.scaler`` is the underlying
        scikit-learn estimator if you want its ``mean_``/``scale_``.

        ``columns`` must name the same feature set that was scaled, since each
        ``(mask, columns)`` pair gets its own fit; ``project`` is the higher-level
        way in and keeps that bookkeeping for you.

        Parameters
        ----------
        mask : str, optional
            Mask defining the fit population.
        columns : str, FeatureCollection, sequence of str, or None
            Features defining the fit.

        Returns
        -------
        FittedScaler
            Cached fitted transform; no copy is made.
        """
        return self._scaler(mask or _DEFAULT_MASK, self._resolve_columns(columns))

    # -- joined datasets -------------------------------------------------------

    def _require_join(self) -> _DatasetJoin:
        if self._join is None:
            raise ValueError(
                "this table was not built by join_datasets, so it has no datasets, "
                "source ids, or per-dataset scalers"
            )
        return self._join

    def _join_columns(self) -> set[str]:
        join = self._require_join()
        columns = {join.column, join.source_id_column}
        if join.stratum_column is not None:
            columns.add(join.stratum_column)
        return columns

    @property
    def dataset_column(self) -> str | None:
        """Column recording each cell's dataset, or ``None`` if the table was not joined."""
        return None if self._join is None else self._join.column

    @property
    def datasets(self) -> list[str]:
        """Joined dataset names in join order; empty if the table was not joined."""
        return [] if self._join is None else self._join.datasets

    @property
    def reference_dataset(self) -> str | None:
        """The dataset whose raw units the joined features are in, or ``None``."""
        return None if self._join is None else self._join.reference

    @property
    def stratum_column(self) -> str | None:
        """Column recording each cell's harmonization stratum, or ``None``.

        ``None`` both for tables that were not joined and for unstratified joins.
        """
        return None if self._join is None else self._join.stratum_column

    @property
    def source_id_column(self) -> str | None:
        """Column holding each cell's id in its source dataset, or ``None``."""
        return None if self._join is None else self._join.source_id_column

    def dataset_scaler(self, dataset: str, stratum: str | None = None) -> FittedScaler:
        """The fitted per-dataset scaler behind a joined table's harmonization.

        Parameters
        ----------
        dataset : str
            Joined dataset name.
        stratum : str, optional
            Stratum name; required for a stratified join, omitted otherwise.

        Returns
        -------
        FittedScaler
            The fit that ``join_datasets`` used; no copy is made.

        Raises
        ------
        ValueError
            If the table was not joined.
        KeyError
            If no scaler exists for that dataset and stratum — including the
            reference's strata that no other dataset was mapped onto.
        """
        join = self._require_join()
        key = (dataset, stratum)
        if key not in join.scalers:
            known = sorted((d, s) for d, s in join.scalers if d == dataset) or sorted(
                join.scalers, key=str
            )
            raise KeyError(
                f"no per-dataset scaler for dataset {dataset!r}, stratum {stratum!r}; "
                f"fitted: {known}"
            )
        return join.scalers[key]

    def harmonize(
        self,
        data: pl.DataFrame | np.ndarray,
        dataset: str,
        *,
        strata: str | Sequence[str] | np.ndarray | pl.Series | None = None,
    ) -> pl.DataFrame | np.ndarray:
        """Bring raw cells from one of the joined datasets into the joined feature units.

        Applies exactly the mapping ``join_datasets`` applied to that dataset's cells:
        its own fitted scaler, then the reference's inverse, per stratum. Cells from the
        reference pass through unchanged. Nothing is re-fit, so this is how cells that
        were not in the join — a later proofreading batch, a held-out set — reach the
        joined space; follow it with :meth:`project` or :meth:`project_labels`. A table
        joined with ``align=`` runs the unit factors and every alignment since instead,
        and returns all of its feature columns. Where the alignment made latent columns,
        the features it started from are returned as the joined table holds them. Every
        cell then needs a finite value in every aligned feature::

            ft.project_labels(ft.harmonize(new_cells, "v1dd"), "subclass")

        Parameters
        ----------
        data : polars.DataFrame or numpy.ndarray
            New raw rows. A frame is matched by feature name and keeps its other
            columns (an id column, say); an array must be in the joined feature order.
        dataset : str
            Dataset the rows come from.
        strata : str, sequence of str, numpy.ndarray, polars.Series, or None
            Each row's stratum, for a stratified join: a column of ``data``, or the
            values themselves. By default the dataset's original strata column is
            used if ``data`` has it, else the joined stratum column.

        Returns
        -------
        polars.DataFrame or numpy.ndarray
            The rows in joined units, in the same form they were passed.

        Raises
        ------
        ValueError
            If the table was not joined, features are missing, strata are needed but
            absent, a stratum was never mapped for that dataset, a cell to be aligned has
            a missing or infinite value, or the table's alignment cannot map new cells (:class:`~cellpax.Precomputed`).
        KeyError
            If ``dataset`` is not one of the joined datasets.
        """
        join = self._require_join()
        if dataset not in join.datasets:
            raise KeyError(f"unknown dataset {dataset!r}; joined: {join.datasets}")
        cols = join.features
        out_cols = [c for _, columns in join.views for c in columns]
        is_frame = isinstance(data, pl.DataFrame)
        if is_frame:
            missing = [c for c in cols if c not in data.columns]
            if missing:
                raise ValueError(f"data is missing feature columns: {missing}")
            matrix = data.select(cols).to_numpy().astype(float)
        else:
            matrix = np.asarray(data, dtype=float)
            if matrix.ndim != 2 or matrix.shape[1] != len(cols):
                raise ValueError(
                    f"data must be (n, {len(cols)}) in the joined feature order "
                    f"{cols}; got shape {matrix.shape} — pass a polars frame to match "
                    f"by name"
                )
        factors = join.units.get(dataset, {})
        if factors:
            matrix = matrix * np.array([factors.get(c, 1.0) for c in cols])
        if dataset == join.reference or not join.scalers:
            out = matrix
        else:
            groups = self._harmonize_strata(join, data, dataset, strata, len(matrix))
            out = np.empty_like(matrix)
            for group in dict.fromkeys(groups.tolist()):
                rows = groups == group
                own = join.scalers.get((dataset, group))
                ref = join.scalers.get((join.reference, group))
                if own is None or ref is None:
                    raise ValueError(
                        f"stratum {group!r} was never mapped for dataset {dataset!r}; "
                        f"mapped strata: "
                        f"{sorted(str(s) for d, s in join.scalers if d == dataset)}"
                    )
                out[rows] = ref.inverse_transform(own.transform(matrix[rows]))
        # features a latent alignment started from, which stay as plain columns
        plain: dict[str, np.ndarray] = {}
        if join.stages:
            values = {c: out[:, j] for j, c in enumerate(cols)}
            if is_frame and join.stages[0][0].latent:
                plain = {
                    c: data[c].cast(pl.Float64).to_numpy() * k
                    for c, k in factors.items()
                    if c not in values and c in data.columns
                }
            for views in join.stages:
                if views[0].latent:
                    plain |= values
                mapped: dict[str, np.ndarray] = {}
                for view in views:
                    mapped |= view.apply(values, dataset)
                values = mapped
            out = np.column_stack([values[c] for c in out_cols])
        if not is_frame:
            return out
        made = plain | {c: out[:, j] for j, c in enumerate(out_cols)}
        return data.with_columns(
            [
                pl.Series(c, column, dtype=pl.Float64, nan_to_null=True)
                for c, column in made.items()
            ]
        )

    def alignment(self, reference: str | None = None) -> "FittedAlignment":
        """The fitted alignment behind a table joined with ``align=``.

        Parameters
        ----------
        reference : str, optional
            Which direction, for a symmetric join. Defaults to the primary one.

        Returns
        -------
        FittedAlignment
            The latest fit: the one :meth:`realign` made, on a realigned table.
        """
        join = self._require_join()
        if not join.stages:
            raise ValueError("this table was joined with scalers, not an alignment")
        for view in join.stages[-1]:
            if view.reference == (reference or join.stages[-1][0].reference):
                return view.fitted
        raise KeyError(
            f"no alignment into {reference!r}; have {[r for r, _ in join.views]}"
        )

    def aligned_columns(
        self,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        *,
        reference: str | None = None,
    ) -> list[str]:
        """The columns holding the features in one dataset's units.

        A symmetric join keeps one copy of every feature per dataset. The primary copy
        has the plain names; this names the others, or picks one copy out of a
        collection that spans them all.

        Parameters
        ----------
        columns : str, FeatureCollection, sequence of str, or None
            Which features. ``None`` is every feature.
        reference : str, optional
            Whose units. Defaults to the primary dataset.

        Returns
        -------
        list of str
            One column per feature.
        """
        views = self._require_join().views
        by_reference = dict(views)
        wanted = views[0][0] if reference is None else reference
        if wanted not in by_reference:
            raise KeyError(f"no copy in {wanted!r} units; have {list(by_reference)}")
        position = {c: j for _, cols in views for j, c in enumerate(cols)}
        chosen = self._resolve_columns(columns)
        outside = [c for c in chosen if c not in position]
        if outside:
            raise ValueError(f"not aligned features: {outside}")
        return [
            by_reference[wanted][j]
            for j in dict.fromkeys(position[c] for c in chosen).keys()
        ]

    def realign(
        self,
        mask: str | None = None,
        *,
        align: "Alignment",
        strata: str | None = None,
        fit_mask: str | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> "FeatureTable":
        """Align again within one group of cells, as a new table.

        An alignment over a whole class fits what its cell types have in common. Within
        one of them the datasets can still differ, and finer correspondences may be
        known. This fits a second alignment on a mask's cells, on top of the joined
        values. On a symmetric join every copy is realigned in its own dataset's units.

        Parameters
        ----------
        mask : str, optional
            Cells the new table holds. ``None`` keeps all of them.
        align : Alignment
            The alignment to fit.
        strata : str, optional
            Column naming the groups the datasets share, null where a cell has none.
        fit_mask : str, optional
            Fit on these cells only; every cell of ``mask`` is mapped.
        columns : str, FeatureCollection, sequence of str, or None
            Features to keep and align; name the primary copy or a whole collection.

        Returns
        -------
        FeatureTable
            The mask's cells under the same ids, with their metadata, masks, labels and
            the collections whose features are all kept. Embeddings, clusterings and
            spaces are not carried.
        """
        from cellpax.datasets import _realign

        return _realign(
            self,
            mask,
            align=align,
            strata=strata,
            fit_mask=fit_mask,
            columns=None if columns is None else self.aligned_columns(columns),
        )

    def add_balanced_mask(
        self,
        name: str,
        *,
        by: str | None = None,
        based_on: str | None = None,
        n_per_group: int | None = None,
        seed: int = 0,
    ) -> "FeatureTable":
        """Define a mask holding an equal random number of cells from every group.

        For fitting a space the datasets contribute to equally: fit it on this mask,
        then pass it to ``cluster`` or ``embed`` for all the cells.

        Parameters
        ----------
        name : str
            New mask name.
        by : str, optional
            Grouping column. Defaults to a joined table's dataset column.
        based_on : str, optional
            Draw from this mask's cells only.
        n_per_group : int, optional
            Cells per group, at most the smallest group's count, which is the default.
        seed : int, default 0
            Seed of the draw.

        Returns
        -------
        FeatureTable
            This table with the mask added.
        """
        by = by or self.dataset_column
        if by is None:
            raise ValueError("by= is needed on a table that was not joined")
        inside = self.mask_series(based_on or _DEFAULT_MASK)
        values = self._df[by]
        pools = [
            np.flatnonzero((inside & (values == g).fill_null(False)).to_numpy())
            for g in values.filter(inside).drop_nulls().unique(maintain_order=True)
        ]
        if not pools:
            raise ValueError(f"no cell of {based_on or _DEFAULT_MASK!r} has a {by!r}")
        n = min(len(p) for p in pools)
        n = min(n, n_per_group) if n_per_group else n
        rng = np.random.default_rng(seed)
        chosen = np.zeros(self._df.height, dtype=bool)
        for pool in pools:
            chosen[rng.choice(pool, size=n, replace=False)] = True
        return self.add_mask(name, chosen)

    @staticmethod
    def _harmonize_strata(
        join: _DatasetJoin,
        data: Any,
        dataset: str,
        strata: Any,
        n_rows: int,
    ) -> np.ndarray:
        """Per-row stratum keys for :meth:`harmonize`."""
        if join.stratum_column is None:
            if strata is not None:
                raise ValueError("this join was unstratified; do not pass strata")
            return np.full(n_rows, None, dtype=object)
        if strata is None:
            entry = next(e for e in join.entries if e["name"] == dataset)
            candidates = [entry.get("strata"), join.stratum_column]
            found = [
                c
                for c in candidates
                if c is not None
                and isinstance(data, pl.DataFrame)
                and c in data.columns
            ]
            if not found:
                raise ValueError(
                    f"this join was stratified, so each row needs a stratum: pass "
                    f"strata=, or include a {candidates[0]!r} or "
                    f"{join.stratum_column!r} column in a polars frame"
                )
            strata = found[0]
        if isinstance(strata, str):
            if not isinstance(data, pl.DataFrame) or strata not in data.columns:
                raise ValueError(f"strata column {strata!r} is not in data")
            values = data[strata].cast(pl.String).to_list()
        else:
            values = [None if v is None else str(v) for v in list(strata)]
        if len(values) != n_rows:
            raise ValueError(f"strata has {len(values)} values for {n_rows} rows")
        if any(v is None for v in values):
            raise ValueError("every row needs a stratum; strata contains nulls")
        return np.asarray(values, dtype=object)

    def source_ids(
        self,
        cell_ids: Sequence[int] | np.ndarray | pl.Series | None = None,
    ) -> pl.DataFrame:
        """Each joined cell's dataset and original id — the lookup back to the sources.

        Parameters
        ----------
        cell_ids : sequence of int, numpy.ndarray, polars.Series, or None
            Joined ids to look up, in the order wanted. ``None`` returns every cell in
            table order.

        Returns
        -------
        polars.DataFrame
            ``[id_column, dataset_column, source_id_column]``, one row per requested id.

        Raises
        ------
        ValueError
            If the table was not joined or an id is not in it.
        """
        join = self._require_join()
        frame = self._df.select(self._id_column, join.column, join.source_id_column)
        if cell_ids is None:
            return frame
        wanted = pl.Series(self._id_column, np.asarray(cell_ids).tolist())
        try:
            wanted = wanted.cast(self._df.schema[self._id_column])
        except Exception as error:  # noqa: BLE001 — polars raises several types
            raise ValueError(
                f"cell_ids cannot be read as table ids: {error}"
            ) from error
        looked_up = pl.DataFrame(wanted).join(
            frame, on=self._id_column, how="left", maintain_order="left"
        )
        unknown = looked_up.filter(pl.col(join.column).is_null())[self._id_column]
        if unknown.len():
            raise ValueError(
                f"{unknown.len()} ids are not in the table, e.g. "
                f"{unknown.head(5).to_list()}"
            )
        return looked_up

    def cell_ids_for(
        self,
        dataset: str,
        source_ids: Sequence[Any] | np.ndarray | pl.Series,
    ) -> np.ndarray:
        """Joined ids for cells given by their id in a source dataset.

        Parameters
        ----------
        dataset : str
            Dataset the ids belong to.
        source_ids : sequence, numpy.ndarray, or polars.Series
            Original ids, in the order wanted.

        Returns
        -------
        numpy.ndarray
            Joined ids aligned to ``source_ids``.

        Raises
        ------
        ValueError
            If the table was not joined, or an id is not a cell of that dataset.
        KeyError
            If ``dataset`` is not one of the joined datasets.
        """
        join = self._require_join()
        if dataset not in join.datasets:
            raise KeyError(f"unknown dataset {dataset!r}; joined: {join.datasets}")
        source = join.source_id_column
        frame = self._df.filter(pl.col(join.column) == dataset).select(
            source, self._id_column
        )
        wanted = pl.Series(source, np.asarray(source_ids).tolist())
        try:
            wanted = wanted.cast(self._df.schema[source])
        except Exception as error:  # noqa: BLE001 — polars raises several types
            raise ValueError(
                f"source_ids cannot be read as {dataset!r} ids: {error}"
            ) from error
        looked_up = pl.DataFrame(wanted).join(
            frame, on=source, how="left", maintain_order="left"
        )
        unknown = looked_up.filter(pl.col(self._id_column).is_null())[source]
        if unknown.len():
            raise ValueError(
                f"{unknown.len()} ids are not cells of dataset {dataset!r}, e.g. "
                f"{unknown.head(5).to_list()}"
            )
        return looked_up[self._id_column].to_numpy()

    def labels_by_dataset(self, labels: "LabelSet | str") -> "dict[str, LabelSet]":
        """Split labels on the joined table into one ``LabelSet`` per source dataset.

        Each part is keyed by the cells' **original** ids, with the same cluster
        identities (ids, names, colors), so writing a joint labelling back to a source
        table is one call: ``v1dd.attach(parts["v1dd"], name="joint_subclass")``.

        Parameters
        ----------
        labels : LabelSet or str
            Labels over joined cells, or the name of an attached label column.

        Returns
        -------
        dict of str to LabelSet
            Dataset name → labels over that dataset's cells, in join order. Datasets the
            labels do not cover are absent.

        Raises
        ------
        ValueError
            If the table was not joined.
        """
        from cellpax.labels import LabelSet

        join = self._require_join()
        resolved = self._resolve_labels(labels)
        lookup = self.source_ids(resolved.cell_ids)
        codes = resolved.codes
        datasets = lookup[join.column].to_numpy()
        sources = lookup[join.source_id_column].to_numpy()
        parts: dict[str, LabelSet] = {}
        for dataset in join.datasets:
            rows = datasets == dataset
            if not rows.any():
                continue
            parts[dataset] = LabelSet(
                sources[rows],
                codes[rows],
                meta=resolved.meta,
                name=resolved.name,
                mask=None,
            )
        return parts

    def dataset_mixing(
        self,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        pca: bool | float = False,
        embedding: str | None = None,
        strata: str | Literal[False] | None = None,
        dataset_column: str | None = None,
        n_neighbors: int = 50,
    ) -> pl.DataFrame:
        """How much more often a cell's neighbours share its dataset than composition predicts.

        The check that a join actually mixed the datasets. See
        :func:`~cellpax.diagnostics.dataset_mixing` for the statistic; this picks the
        representation and the grouping columns from the table.

        Run it in more than one representation. With a few dozen mostly informative
        features, PCA keeps the directions of largest variance — and a covariance
        difference between datasets is exactly such a direction — so the gap in a PCA
        space can be several times the gap in the scaled feature space it came from.

        Parameters
        ----------
        mask : str, optional
            Cells to evaluate.
        columns : str, FeatureCollection, sequence of str, or None
            Features defining the space.
        pca : bool or float, default False
            Evaluate in the mask's PCA space instead of scaled features: ``True`` for
            95% variance, or a variance fraction.
        embedding : str, optional
            Evaluate in a stored embedding's coordinates instead.
        strata : str, False, or None
            Column grouping cells for the composition adjustment. ``None`` uses the
            join's stratum column when there is one; ``False`` disables it.
        dataset_column : str, optional
            Column naming each cell's dataset; defaults to the join's. Lets a table
            that was concatenated without ``join_datasets`` be scored too.
        n_neighbors : int, default 50
            Neighbours per cell.

        Returns
        -------
        polars.DataFrame
            One row per dataset, per ``(dataset, stratum)`` and overall; see
            :func:`~cellpax.diagnostics.dataset_mixing`.

        Raises
        ------
        ValueError
            If no dataset column is known or both ``pca`` and ``embedding`` are given.
        """
        from cellpax.diagnostics import dataset_mixing as _dataset_mixing

        name = mask or _DEFAULT_MASK
        dataset_column = dataset_column or self.dataset_column
        if dataset_column is None:
            raise ValueError(
                "no dataset column: this table was not joined, so pass dataset_column="
            )
        if pca is not False and embedding is not None:
            raise ValueError("pass pca= or embedding=, not both")
        frame = self._df.filter(self.mask_series(name))
        if embedding is not None:
            coords = self.embedding(name, name=embedding)
            frame = frame.join(coords, on=self._id_column, how="inner")
            coord_cols = [c for c in coords.columns if c != self._id_column]
            matrix = frame.select(coord_cols).to_numpy()
        elif pca is not False:
            variance = 0.95 if pca is True else float(pca)
            matrix = self.features_pca(
                name, columns=columns, explained_variance=variance
            )
        else:
            matrix = self.features(name, scaled=True, columns=columns)
        if strata is None:
            strata = self.stratum_column or False
        grouping = None if strata is False else frame[strata].cast(pl.String).to_numpy()
        return _dataset_mixing(
            matrix,
            frame[dataset_column].cast(pl.String).to_numpy(),
            strata=grouping,
            n_neighbors=n_neighbors,
        )

    def cross_dataset_classification(
        self,
        labels: "LabelSet | str",
        *,
        train: str,
        test: str,
        mask: str | None = None,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        classifier: Any = None,
        dataset_column: str | None = None,
        seed: int | None = None,
    ) -> "TransferScore":
        """Train a classifier on one dataset's labelled cells and score it on another's.

        Wraps :func:`~cellpax.validate.cross_dataset_classification` over the mask's
        scaled features. Where a join aligned the datasets, labels transfer; where it
        did not, the confusion concentrates on the types the datasets disagree about.

        Parameters
        ----------
        labels : LabelSet or str
            Labels known in both datasets, or an attached label column.
        train, test : str
            Dataset names to train on and to score.
        mask : str, optional
            Cells to use.
        columns : str, FeatureCollection, sequence of str, or None
            Features to classify on.
        classifier : scikit-learn classifier, optional
            Unfitted estimator, cloned before fitting. Default a random forest.
        dataset_column : str, optional
            Column naming each cell's dataset; defaults to the join's.
        seed : int, optional
            Random state; derived from the table seed when omitted.

        Returns
        -------
        TransferScore
            Per-cell truth and prediction on the test dataset.

        Raises
        ------
        ValueError
            If no dataset column is known.
        """
        from cellpax.validate import cross_dataset_classification as _transfer

        name = mask or _DEFAULT_MASK
        dataset_column = dataset_column or self.dataset_column
        if dataset_column is None:
            raise ValueError(
                "no dataset column: this table was not joined, so pass dataset_column="
            )
        resolved = self._resolve_labels(labels)
        cell_ids = self._cell_ids(name)
        names = resolved.decode(resolved.codes_for(cell_ids))
        frame = self._df.filter(self.mask_series(name))
        if seed is None:
            seed = self._derive_seed(
                "cross_dataset_classification", name, f"{train}->{test}"
            )
        return _transfer(
            self.features(name, scaled=True, columns=columns),
            np.asarray(names, dtype=object),
            frame[dataset_column].cast(pl.String).to_numpy(),
            train=train,
            test=test,
            classifier=classifier,
            seed=seed,
            cell_ids=cell_ids,
        )

    @_accepts_space_name("mask")
    def transfer_bridge(
        self,
        a: str,
        b: str,
        *,
        columns: str | FeatureCollection | Sequence[str],
        mask: str | None = None,
        strata: str | None = None,
        n_neighbors: int = 30,
        mutual: bool = True,
        space: FittedSpace | str | None = None,
        scale: bool | Literal["joint", "per_mask"] = True,
        scaler_factory: Callable[[], Any] | None = None,
        null_columns: str
        | FeatureCollection
        | Sequence[str]
        | Literal[False]
        | None = None,
        refine_columns: str
        | FeatureCollection
        | Sequence[str]
        | Literal[True]
        | None = None,
        refine_alpha: float = 0.5,
        spaces: dict[str, FittedSpace] | None = None,
        min_bridged: float = 0.8,
        seed: int | None = None,
    ) -> "TransferBridge":
        """Freeze kNN votes between two populations in a space where they are aligned.

        For semi-aligned clustering: cluster each dataset in its own features,
        where separation is sharpest, and use ``columns`` — an aligned embedding
        such as a shared autoencoder latent — only to ask whether a partition
        found in one dataset reappears in the other. The returned
        :class:`~cellpax.bridge.TransferBridge` scores label sets
        (``score_labels``) or every stored run of two clusterings
        (``score_runs``) against a within-dataset ceiling and a null; see
        :mod:`cellpax.bridge` for why both are needed.

        ``a`` and ``b`` are masks, one population per dataset — the masks the
        two clusterings were run on, e.g. ``"microns_inh"`` and ``"v1dd_inh"``.
        A joined table has one mask per dataset already, named after it. The
        bridge features are scaled once over both populations together (or
        go through ``space``); the null is drawn in each population's own
        scaling, the one its clustering used. Do not cluster on the bridge
        columns as well — a partition shaped by the bridge carries through it
        trivially.

        Parameters
        ----------
        a, b : str
            Disjoint masks, one per dataset.
        columns : str, FeatureCollection, or sequence of str
            The bridge features.
        mask : str, optional
            Further restricts both populations to this mask's cells. The
            population's other cells are *held out* rather than foreign: a
            clustering of the whole population still aligns, with those cells
            ignored — which is how one spatial half chooses grain and pairing
            while the other half reports the verdicts.
        strata : str, optional
            Column (metadata or attached labels) naming each cell's stratum —
            a subclass, say — for the within-strata readings, which ask whether
            the subdivision *inside* each stratum reproduces. Values are
            compared as strings, so names must agree between datasets.
        n_neighbors : int, default 30
            Votes per cell.
        mutual : bool, default True
            Only mutual neighbour edges vote, so a cell with no counterpart in
            the other dataset abstains instead of being labelled anyway.
        space : FittedSpace or str, optional
            Pre-fitted bridge representation, fit on ``mask`` (every cell by
            default).
        scale : bool or {'joint', 'per_mask'}, default True
            How the bridge columns are scaled before voting. ``True`` (or
            ``'joint'``) fits one scaler over both populations together, so the
            bridge has one geometry. ``'per_mask'`` fits one per population, which
            removes each dataset's own offset and spread in every column -- with a
            rank scaler (``scaler_factory=quantile_scaler_factory()``), any
            monotone difference in its marginals. Use it when the bridge columns are
            measurements both datasets share (A features within an aligned
            subclass) rather than an aligned embedding; it assumes the two
            populations hold broadly the same mix of types. ``False`` votes in the
            raw values, for an embedding whose per-dimension scale is meaningful --
            a VAE latent, whose near-inactive dimensions carry mostly noise and
            which standardizing would weight equally, or a contrastive embedding
            trained for its distances. Only the bridge coordinates change: the null
            and the refinement keep each population's own scaling. Anything but the
            default cannot be combined with ``space``.
        scaler_factory : callable, optional
            Zero-argument factory for the bridge scaler(s), e.g.
            :func:`~cellpax.clustering.quantile_scaler_factory` or
            :func:`~cellpax.clustering.clipped_scaler_factory`. Defaults to the
            table's own. Ignored when ``scale=False``.
        null_columns : str, FeatureCollection, sequence of str, or False, optional
            Each population's own features for the null tessellations. ``None``
            uses every feature not in the bridge; ``False`` disables the null.
        refine_columns : str, FeatureCollection, or sequence of str, optional
            Refine every vote over the receiving population's own kNN graph in
            these features (scaled over that population's mask, as its
            clustering was): the bridge says roughly where a cluster lands, the
            sharper features decide its edges. Applied identically to the
            ceiling and the null; see :meth:`~cellpax.bridge.TransferBridge.build`.
            ``True`` refines in ``spaces`` instead.
        refine_alpha : float, default 0.5
            How far the refined field may drift from the bridge vote. Larger
            values smooth small clusters away and bias the band coarser; see
            :meth:`~cellpax.bridge.TransferBridge.build`.
        spaces : dict of str to FittedSpace, optional
            Each population's own representation, keyed by ``a`` / ``b`` — the
            space its clustering ran in, e.g. a block-weighted
            ``ft.space(mask, feature_weights=…)``. When given, the null is drawn
            in it (``null_columns`` must then be left ``None``, or ``False`` to
            disable the null) and ``refine_columns=True`` refines in it, so the
            null and the refinement see the geometry the clusters were found
            in rather than plain scaled columns. Each must be fit on its
            population's mask.
        min_bridged : float, default 0.8
            Smallest share of each population that must have bridge
            coordinates. Cells missing any bridge value (no embedding) are left
            out of the bridge but stay in the population: they are clustered in
            their own features as usual, and the bridge simply ignores them when
            scoring, so every reading is over the bridged cells. A warning
            reports how many were left out; below this share the readings would
            describe too little of the population to stand for it, so it raises.
        seed : int, optional
            Seeds the null; derived from the table seed when omitted.

        Returns
        -------
        TransferBridge
            The frozen vote matrices, keyed by cell id, named ``(a, b)``.

        Raises
        ------
        ValueError
            If a population is empty, the two overlap, ``strata`` is not a
            column, or less than ``min_bridged`` of a population has bridge
            coordinates.
        """
        from cellpax.bridge import TransferBridge

        for name in (a, b):
            if name not in self.masks:
                raise ValueError(
                    f"no mask {name!r}; a and b are masks, one per dataset "
                    f"(available: {self.masks})"
                )
        rows = {name: self.mask_series(name).to_numpy() for name in (a, b)}
        held_out = {name: np.zeros(r.size, dtype=bool) for name, r in rows.items()}
        if mask is not None:
            within = self.mask_series(mask).to_numpy()
            held_out = {name: r & ~within for name, r in rows.items()}
            rows = {name: r & within for name, r in rows.items()}
        for name, r in rows.items():
            if not r.any():
                raise ValueError(
                    f"mask {name!r} has no cells"
                    + (f" inside {mask!r}" if mask is not None else "")
                )
        if (rows[a] & rows[b]).any():
            raise ValueError(
                f"masks {a!r} and {b!r} share {int((rows[a] & rows[b]).sum())} "
                f"cells; a bridge joins two disjoint populations"
            )
        if strata is not None and strata not in self._df.columns:
            raise ValueError(f"strata={strata!r} is not a column of this table")

        if scale not in (True, False, "joint", "per_mask"):
            raise ValueError(
                f"scale must be True, False, 'joint' or 'per_mask', got {scale!r}"
            )
        if space is not None:
            if scale is not True and scale != "joint":
                raise ValueError(
                    f"scale={scale!r} sets the bridge's own scaling; a space brings its "
                    "own representation, so pass one or the other"
                )
            cols = self._validated_space(space, mask or _DEFAULT_MASK, columns)
        else:
            cols = self._resolve_columns(columns)
        # cells with no bridge coordinates are clustered but cannot be carried
        has_bridge = (
            self._df.select(
                pl.all_horizontal(
                    [
                        (
                            pl.col(c).is_not_null()
                            & pl.col(c).cast(pl.Float64).is_finite()
                        ).fill_null(False)
                        for c in cols
                    ]
                )
            )
            .to_series()
            .to_numpy()
        )
        unbridged = {}
        for name in (a, b):
            left_out = rows[name] & ~has_bridge
            share = 1.0 - left_out.sum() / rows[name].sum()
            if share < min_bridged:
                raise ValueError(
                    f"only {share:.0%} of {name!r} has bridge coordinates "
                    f"(min_bridged={min_bridged:.0%}); readings over so few cells "
                    f"would not stand for the population"
                )
            if left_out.any():
                warnings.warn(
                    f"{int(left_out.sum())} cells of {name!r} ({1 - share:.1%}) have "
                    f"no bridge coordinates; they stay clustered but are left out "
                    f"of the bridge",
                    stacklevel=2,
                )
            # held-out cells are clustered too; like cells without Z, the bridge
            # ignores them when it aligns a clustering, rather than raising
            unbridged[name] = self._df.filter(pl.Series(left_out))[
                self._id_column
            ].to_numpy()
            held_out[name] = self._df.filter(pl.Series(held_out[name]))[
                self._id_column
            ].to_numpy()
            rows[name] = rows[name] & has_bridge

        if null_columns is False:
            null_cols: list[str] = []
        elif null_columns is None:
            null_cols = [c for c in self.feature_columns if c not in cols]
        else:
            null_cols = self._resolve_columns(null_columns)

        frames = {name: self._df.filter(pl.Series(r)) for name, r in rows.items()}
        raw = {name: f.select(cols).to_numpy() for name, f in frames.items()}
        if space is not None:
            coords = {name: space.transform(x) for name, x in raw.items()}
        elif scale is False:
            coords = {name: np.asarray(x, dtype=float) for name, x in raw.items()}
        else:
            factory = scaler_factory or self._scaler_factory
            transforms = [self._transforms.get(c) for c in cols]
            if scale == "per_mask":
                # each population on its own scale: its offsets and spread removed
                coords = {
                    name: FittedScaler(scaler=factory(), transforms=transforms)
                    .fit(x)
                    .transform(x)
                    for name, x in raw.items()
                }
            else:
                # one fit over both populations, so the bridge has one geometry
                joint = FittedScaler(scaler=factory(), transforms=transforms)
                joint.fit(np.vstack([raw[a], raw[b]]))
                coords = {name: joint.transform(x) for name, x in raw.items()}
        if spaces is not None:
            if set(spaces) != {a, b}:
                raise ValueError(f"spaces must be keyed by both masks {a!r} and {b!r}")
            if null_columns not in (None, False):
                raise ValueError(
                    "spaces= supplies the null's features; pass null_columns=None "
                    "(or False to disable the null)"
                )
            for name, own in spaces.items():
                self._validated_space(own, name, None, population=f"mask {name!r}")
            own_features = {
                name: spaces[name].transform(
                    frames[name].select(list(spaces[name].columns)).to_numpy()
                )
                for name in (a, b)
            }
            null_features = {} if null_columns is False else own_features
        else:
            null_features = {
                name: self._scaler(name, null_cols).transform(
                    frames[name].select(null_cols).to_numpy()
                )
                for name in (a, b)
                if null_cols
            }
        if refine_columns is True:
            if spaces is None:
                raise ValueError("refine_columns=True refines in spaces=, so pass them")
            refine_features = own_features
        else:
            refine_cols = (
                self._resolve_columns(refine_columns)
                if refine_columns is not None
                else []
            )
            refine_features = {
                name: self._scaler(name, refine_cols).transform(
                    frames[name].select(refine_cols).to_numpy()
                )
                for name in (a, b)
                if refine_cols
            }
        strata_values = (
            {name: frames[name][strata].cast(pl.String).to_numpy() for name in (a, b)}
            if strata is not None
            else None
        )
        if seed is None:
            seed = self._derive_seed("transfer_bridge", mask, f"{a}<->{b}")
        return TransferBridge.build(
            coords,
            {name: frames[name][self._id_column].to_numpy() for name in (a, b)},
            n_neighbors=n_neighbors,
            mutual=mutual,
            null_features=null_features,
            strata=strata_values,
            refine_features=refine_features,
            refine_alpha=refine_alpha,
            unbridged=unbridged,
            held_out=held_out,
            seed=seed,
        )

    def project(
        self,
        data: pl.DataFrame | np.ndarray,
        mask: str | None = None,
        *,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        embedding: str | None = None,
    ) -> np.ndarray:
        """Push new cells through a mask's existing fits, without re-fitting anything.

        The point of the whole scaler/embedding-model machinery: cells that weren't
        in the table when a space was built still land in *that* space. Nothing is
        re-fit and nothing is stored, so this is safe to call on new data repeatedly.

        ``data`` is a polars frame carrying the feature columns by name (extra
        columns ignored, order irrelevant) or a raw ``(n, len(columns))`` array in
        the resolved column order. Returns the scaled matrix, or the embedding's
        coordinates when ``embedding`` names one — in which case ``columns`` comes
        from the model's own record and passing a conflicting one raises, since the
        model can only accept the space it was fit in.

        Because the fits are mask-relative, the values mean "where these cells sit
        relative to ``mask``" — that's the intended reading for carrying a model or
        an embedding onto new cells, and the reason it isn't the same as adding the
        rows to the table and re-scaling.

        Parameters
        ----------
        data : polars.DataFrame or ndarray
            New raw rows, named or in resolved column order.
        mask : str, optional
            Population defining the frozen fit.
        columns : str, FeatureCollection, sequence of str, or None
            Features to transform.
        embedding : str, optional
            Fitted embedding to apply after scaling.

        Returns
        -------
        ndarray
            Scaled features or embedding coordinates for the new rows.

        Raises
        ------
        ValueError
            If input shape or requested columns conflict with the fit.
        """
        name = mask or _DEFAULT_MASK
        if embedding is not None:
            fitted_embedding = self.embedding_model(name, name=embedding)
            cols = list(fitted_embedding.columns)
            if columns is not None and self._resolve_columns(columns) != cols:
                raise ValueError(
                    f"embedding {embedding!r} was fit on {cols}, so it cannot accept "
                    f"the requested columns; omit columns= to use its own space"
                )
        else:
            fitted_embedding = None
            cols = self._resolve_columns(columns)

        if isinstance(data, pl.DataFrame):
            missing = [c for c in cols if c not in data.columns]
            if missing:
                raise ValueError(f"data is missing feature columns: {missing}")
            matrix = data.select(cols).to_numpy()
        else:
            matrix = np.asarray(data, dtype=float)
            if matrix.ndim != 2:
                raise ValueError(f"data must be 2-dimensional, got {matrix.ndim}d")
            if matrix.shape[1] != len(cols):
                raise ValueError(
                    f"data has {matrix.shape[1]} columns but the fit covers "
                    f"{len(cols)} ({cols}); pass a polars frame to match by name"
                )
        if fitted_embedding is not None and fitted_embedding.fitted_space is not None:
            # the embedding's space applies its own frozen scaler to the raw
            # rows; pre-scaling with this mask's scaler would mix two scalings
            return fitted_embedding.transform(matrix)
        scaled = self._scaler(name, cols).transform(matrix)
        return (
            scaled if fitted_embedding is None else fitted_embedding.transform(scaled)
        )

    def features(
        self,
        mask: str | None = None,
        *,
        scaled: bool = False,
        columns: str | FeatureCollection | Sequence[str] | None = None,
    ) -> np.ndarray:
        """Return the feature matrix for a mask.

        Parameters
        ----------
        mask : str, optional
            Cells defining the output rows and optional scaling fit.
        scaled : bool, default=False
            Apply the mask-relative fitted scaler.
        columns : str, FeatureCollection, sequence of str, or None
            Features defining output columns.

        Returns
        -------
        ndarray
            Matrix with shape ``(n_selected_cells, n_features)``.
        """
        name = mask or _DEFAULT_MASK
        cols = self._resolve_columns(columns)
        matrix = self._df.filter(self.mask_series(name)).select(cols).to_numpy()
        if scaled:
            matrix = self._scaler(name, cols).transform(matrix)
        return matrix

    def dataframe(
        self,
        mask: str | None = None,
        *,
        scaled: bool = False,
        columns: str | FeatureCollection | Sequence[str] | None = None,
        embedding: str | None = None,
        labels: Any = None,
    ) -> pl.DataFrame:
        """Return the masked table with feature columns raw or scaled.

        The primary interactive surface: one row per masked cell, all
        metadata/label columns intact, feature columns raw (``scaled=False``) or
        normalized (``scaled=True``). With ``columns`` only that collection's
        features are scaled; with ``embedding`` a stored embedding's coordinates
        are joined on. Internal ``_mask_*`` columns are dropped.

        ``labels`` joins an unattached ``LabelSet``'s name/id columns onto the
        view (no ``attach`` needed) — handy for one-off plotting. It may also
        be the name of an already-attached label column (see ``labelset``). If
        ``mask`` is omitted, it defaults to ``labels.mask``, the mask the
        LabelSet was computed on, so passing just ``labels`` is enough on its
        own.

        What you pass wins its own name. Previewing a new cut under a name already
        attached to the table is the normal way to work — cut, look, re-cut — and
        the view shows the ``LabelSet`` you handed it, shadowing the attached column
        for this frame only. The table itself is unchanged; ``attach`` still refuses
        to overwrite. The same holds for ``embedding``.

        Parameters
        ----------
        mask : str, optional
            Cells to include.
        scaled : bool, default=False
            Replace selected feature columns with scaled values.
        columns : str, FeatureCollection, sequence of str, or None
            Features affected when ``scaled`` is true.
        embedding : str, optional
            Stored coordinates to join.
        labels : LabelSet or str, optional
            Labels to join or attached label-column name.

        Returns
        -------
        polars.DataFrame
            Independent masked view with requested joins.
        """
        labels = self._resolve_labels(labels, mask=mask)
        name = mask or (labels.mask if labels is not None else None) or _DEFAULT_MASK
        frame = self._df.filter(self.mask_series(name))
        if scaled:
            cols = self._resolve_columns(columns)
            matrix = self._scaler(name, cols).transform(frame.select(cols).to_numpy())
            frame = frame.with_columns(
                [
                    pl.Series(column, matrix[:, index])
                    for index, column in enumerate(cols)
                ]
            )
        drop = [c for c in frame.columns if c.startswith(_MASK_PREFIX)]
        frame = frame.drop(drop)
        if embedding is not None:
            coords = self.embedding(name, name=embedding)
            uncovered = (
                frame.height
                - frame.join(
                    coords.select(self._id_column), on=self._id_column, how="semi"
                ).height
            )
            if uncovered:
                # a left join would give these cells null coordinates, and every
                # plotting path drops null coordinates without saying so — the
                # result is a figure quietly missing most of its cells
                raise ValueError(
                    f"embedding {embedding!r} covers {coords.height} cells but mask "
                    f"{name!r} has {frame.height}, so {uncovered} would get null "
                    f"coordinates. The embedding was computed over a different set of "
                    f"cells than the mask holds now — the mask was redefined, the "
                    f"table gained rows, or the id column changed since. Re-run "
                    f"ft.embed({name!r}, name={embedding!r}, …) to cover it."
                )
            frame = self._join_view(frame, coords)
        if labels is not None:
            frame = self._join_view(frame, labels.to_frame(id_column=self._id_column))
        return frame

    def _join_view(self, frame: pl.DataFrame, incoming: pl.DataFrame) -> pl.DataFrame:
        """Left-join onto a view, letting the incoming columns win a name clash.

        Polars would suffix a colliding column ``_right``, which is the worst of the
        three options here: the caller asked for *these* labels or *this* embedding
        and gets a frame where that name still holds the attached column, silently,
        with the thing they passed hidden one suffix away. Anything reading
        ``labels.name`` — every plotting helper — then draws the attached column and
        drops the cells it doesn't cover. Shadowing is safe because this is a view;
        the table's own columns are untouched.
        """
        clash = [
            column
            for column in incoming.columns
            if column != self._id_column and column in frame.columns
        ]
        if clash:
            frame = frame.drop(clash)
        return frame.join(incoming, on=self._id_column, how="left")

    # -- comparison ------------------------------------------------------------

    def compare(self, a: "LabelSet | str", b: "LabelSet | str") -> "Comparison":
        """Compare two label sets over shared cells (see :mod:`cellpax.compare`).

        ``a``/``b`` may each be a ``LabelSet`` or the name of an (attached)
        label column (see ``labelset``).

        Parameters
        ----------
        a, b : LabelSet or str
            Labels or attached label-column names.

        Returns
        -------
        Comparison
            Pairwise agreement metrics over shared cells.
        """
        from cellpax.compare import compare

        return compare(self._resolve_labels(a), self._resolve_labels(b))

    # -- persistence -----------------------------------------------------------

    def save(self, folio: Any, name: str, *, overwrite: bool = True) -> "FeatureTable":
        """Persist this analysis in a DataFolio.

        Parameters
        ----------
        folio : DataFolio
            Destination store.
        name : str
            Analysis name within the store.
        overwrite : bool, default=True
            Replace an existing analysis of the same name.

        Returns
        -------
        FeatureTable
            This table, unchanged.
        """
        if self._scaler_stack:
            raise RuntimeError(
                "save inside a using_scaler_factory block would record a temporary "
                "scaler factory; save after the block exits"
            )
        from cellpax.persist import save_feature_table

        save_feature_table(self, folio, name, overwrite=overwrite)
        return self

    @classmethod
    def load(cls, folio: Any, name: str) -> "FeatureTable":
        """Load a table from a DataFolio.

        Parameters
        ----------
        folio : DataFolio
            Source store.
        name : str
            Saved analysis name.

        Returns
        -------
        FeatureTable
            Restored analysis.
        """
        from cellpax.persist import load_feature_table

        return load_feature_table(folio, name)

    def __repr__(self) -> str:
        return (
            f"FeatureTable(n_cells={self.n_cells}, n_features={self.n_features}, "
            f"masks={self.masks})"
        )


def _describe_quantile_tag(tag: dict[str, Any]) -> str:
    """A compact display of a ``quantile_scaler_factory`` configuration."""
    clip = tag.get("clip")
    clip_note = f"clip={clip[0]:g}-{clip[1]:g}" if clip else "no clip"
    return f"kind=quantile, {clip_note}, output={tag.get('output_distribution')}"


def _mask_column(name: str) -> str:
    return f"{_MASK_PREFIX}{name}"
