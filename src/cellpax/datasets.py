"""Joining feature tables from separate datasets into one harmonized table.

Two volumes measured with the same feature extraction still disagree about the same
cells: synapse sizes in different units, a detection threshold that enriches one tail,
a spine/shaft classifier that splits differently, sections compressed by a few percent.
Concatenating the rows and scaling once puts every one of those differences into the
geometry, and a clustering then finds the datasets before it finds the cell types.

:func:`join_datasets` removes the difference before the rows meet. Each dataset is
scaled on its own — optionally within each subclass, because a batch effect whose
direction reverses between cell types cannot be removed by any single per-feature map —
and every non-reference dataset is then mapped *through* the reference's inverse::

    x_joined = S_reference,s.inverse_transform(S_dataset,s.transform(x))

so the joined values are in the reference dataset's own raw units, differences *between*
subclasses survive intact, and only the difference between datasets within a subclass is
removed. The reference's cells are untouched.

That matches each feature on its own. ``align=`` takes an :class:`~cellpax.Alignment`
over all features together instead, which also matches how they vary together.

The fits are kept on the joined table, so new cells from any dataset can be brought into
the joined units (:meth:`~cellpax.FeatureTable.harmonize`) and then projected through the
joined table's own fits. Original ids stay first-class: every row keeps its dataset and
its source id, both directions of the lookup are methods, and labels built on the joined
table can be handed back to each source keyed by its own ids.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from cellpax.alignment import Alignment, FittedAlignment
    from cellpax.featuretable import FeatureTable, FittedScaler
    from cellpax.labels import LabelSet


#: Per-feature transforms an alignment can undo on its output, which can be negative.
_IHS = "ihs"


@dataclass
class _View:
    """One copy of the features in one dataset's units, and how it was made."""

    reference: str
    inputs: list[str]
    outputs: list[str]
    ihs: list[bool]
    latent: bool
    fitted: "FittedAlignment"

    def apply(
        self, values: Mapping[str, np.ndarray], dataset: str
    ) -> dict[str, np.ndarray]:
        X = np.column_stack([values[c] for c in self.inputs])
        _require_finite(X, self.inputs, dataset, "leave those cells out")
        out = self.fitted.transform(_forward(X, self.ihs), dataset)
        if not self.latent:
            out = _backward(out, self.ihs)
        return {c: out[:, j] for j, c in enumerate(self.outputs)}


def _require_finite(
    X: np.ndarray, columns: Sequence[str], dataset: str, remedy: str
) -> None:
    bad = ~np.isfinite(X)
    if bad.any():
        worst = [columns[j] for j in np.flatnonzero(bad.any(0))]
        raise ValueError(
            f"dataset {dataset!r} has {int(bad.any(1).sum())} cells with a "
            f"missing or infinite value, in {worst[:8]}"
            f"{' …' if len(worst) > 8 else ''}; an alignment mixes features, so {remedy}"
        )


def _forward(X: np.ndarray, ihs: Sequence[bool]) -> np.ndarray:
    X = np.array(X, dtype=float)
    which = np.flatnonzero(ihs)
    X[:, which] = np.arcsinh(X[:, which])
    return X


def _backward(X: np.ndarray, ihs: Sequence[bool]) -> np.ndarray:
    X = np.array(X, dtype=float)
    which = np.flatnonzero(ihs)
    X[:, which] = np.sinh(np.clip(X[:, which], -700, 700))
    return X


def _copy_name(column: str, reference: str) -> str:
    return f"{column}__in_{reference}"


def _shared_ihs(tables: Mapping[str, "FeatureTable"], cols: list[str]) -> list[bool]:
    """Which features to align on the IHS scale: those any dataset transforms."""
    used = {
        c: {t for t in (table._transforms.get(c) for table in tables.values()) if t}
        for c in cols
    }
    other = {c: sorted(u - {_IHS}) for c, u in used.items() if u - {_IHS}}
    if other:
        raise ValueError(
            f"an alignment supports the 'ihs' transform only, not {other}; use "
            f"preprocess(method='ihs') on those features, or None"
        )
    return [bool(used[c]) for c in cols]


def _fit_views(
    align: "Alignment",
    X: dict[str, dict[str, np.ndarray]],
    fit_rows: dict[str, np.ndarray],
    strata: dict[str, np.ndarray] | None,
    names: dict[str, list[str]],
    ihs: list[bool],
) -> tuple[list[_View], dict[str, np.ndarray]]:
    """Fit ``align`` into each reference and map every cell.

    ``X`` is reference -> dataset -> raw matrix (before the IHS), ``names`` reference ->
    input column names. Returns the views, whose ``outputs`` equal their inputs or are
    the latent columns, and dataset -> the views' outputs side by side.
    """
    for by_dataset in X.values():
        for dataset, x in by_dataset.items():
            _require_finite(
                x,
                next(iter(names.values())),
                dataset,
                "leave those cells out (mask=) or those features (columns=)",
            )
            if fit_rows[dataset].sum() < 2:
                raise ValueError(f"dataset {dataset!r} has fewer than 2 fit cells")
    latent = align.output == "latent"
    if latent and len(X) > 1:
        raise ValueError("a latent alignment has one space, so it cannot be symmetric")
    views, out = [], {d: [] for d in fit_rows}
    for reference, by_dataset in X.items():
        ready = {d: _forward(x, ihs) for d, x in by_dataset.items()}
        fitted = align.fit(
            {d: x[fit_rows[d]] for d, x in ready.items()},
            names[reference],
            reference=reference,
            strata=None
            if strata is None
            else {d: s[fit_rows[d]] for d, s in strata.items()},
        )
        outputs = list(fitted.columns) if latent else names[reference]
        view = _View(reference, names[reference], outputs, list(ihs), latent, fitted)
        for d, x in ready.items():
            mapped = np.asarray(fitted.transform(x, d), dtype=float)
            if mapped.shape != (len(x), len(outputs)):
                raise ValueError(
                    f"the alignment returned shape {mapped.shape} for dataset {d!r}, "
                    f"expected {(len(x), len(outputs))}"
                )
            out[d].append(mapped if latent else _backward(mapped, ihs))
        views.append(view)
    return views, {d: np.hstack(parts) for d, parts in out.items()}


def _align_tag(align: "Alignment") -> str:
    from cellpax.alignment import AnchoredCoral, Coral

    known = isinstance(align, (Coral, AnchoredCoral))
    return repr(align) if known else type(align).__name__


def _narrowed(
    table: "FeatureTable", mask: str | None, units: Mapping[str, float]
) -> "FeatureTable":
    """A view of ``table`` with only ``mask``'s cells and its raw features rescaled."""
    if mask is None and not units:
        return table
    missing = sorted(set(units) - set(table.feature_columns))
    if missing:
        raise ValueError(f"units name unknown feature(s) {missing}")
    out = copy.copy(table)
    out._df = table._df.filter(table.mask_series(mask)).with_columns(
        [pl.col(c).cast(pl.Float64) * float(k) for c, k in units.items()]
    )
    out._scaler_cache, out._space_cache, out._named_space_cache = {}, {}, {}
    return out


def _spread_to_copies(
    joined: "FeatureTable", primary: list[str], copies: list[list[str]]
) -> None:
    """Give every copy its primary feature's transform and validity, and collections all.

    A collection of the primary names comes to span every copy, so clustering on it
    weighs all directions.
    """
    from cellpax.featuretable import FeatureCollection

    if not copies:
        return
    twins = {c: [names[j] for names in copies] for j, c in enumerate(primary)}
    for c in primary:
        for twin in twins[c]:
            if joined._transforms.get(c):
                joined._transforms[twin] = joined._transforms[c]
            if c in joined._validity:
                joined._validity[twin] = joined._validity[c]
    joined._collections = {
        name: FeatureCollection(
            name,
            tuple(coll.columns)
            + tuple(
                twins[c][k]
                for k in range(len(copies))
                for c in coll.columns
                if c in twins
            ),
        )
        for name, coll in joined._collections.items()
    }


def _realign(
    table: "FeatureTable",
    mask: str | None,
    *,
    align: "Alignment",
    strata: str | None,
    fit_mask: str | None,
    columns: list[str] | None,
) -> "FeatureTable":
    """:meth:`FeatureTable.realign`; ``columns`` are primary names."""
    from cellpax.alignment import Precomputed
    from cellpax.clustering import identity_scaler_factory
    from cellpax.featuretable import FeatureTable

    join = table._require_join()
    if isinstance(align, Precomputed):
        raise TypeError("pass Precomputed coordinates to join_datasets, not realign")
    views = join.views
    position = {c: j for j, c in enumerate(views[0][1])}
    keep = [position[c] for c in (columns or views[0][1])]
    names = {reference: [cols[j] for j in keep] for reference, cols in views}
    primary = names[views[0][0]]

    frame = table._df.filter(table.mask_series(mask))
    inside = table.mask_series(mask)
    fit = table.mask_series(fit_mask).filter(inside).to_numpy()
    dataset = frame[join.column].to_numpy()
    rows = {d: dataset == d for d in join.datasets}
    empty = [d for d, r in rows.items() if not r.any()]
    if empty:
        raise ValueError(f"mask {mask!r} has no cells of dataset(s) {empty}")
    labels = None
    if strata is not None:
        if strata not in frame.columns:
            raise ValueError(f"strata column {strata!r} is not in the table")
        values = np.asarray(frame[strata].cast(pl.String).to_list(), dtype=object)
        labels = {d: values[r] for d, r in rows.items()}
    ihs = [table._transforms.get(c) == _IHS for c in primary]
    other = [c for c in primary if table._transforms.get(c) not in (None, _IHS)]
    if other:
        raise ValueError(f"an alignment supports the 'ihs' transform only: {other}")
    X = {
        reference: {
            d: frame.filter(pl.Series(r)).select(cols).to_numpy().astype(float)
            for d, r in rows.items()
        }
        for reference, cols in names.items()
    }
    fitted, mapped = _fit_views(
        align, X, {d: fit[r] for d, r in rows.items()}, labels, names, ihs
    )
    outputs = [c for view in fitted for c in view.outputs]
    latent = align.output == "latent"
    if latent:
        clash = sorted(set(outputs) & set(frame.columns))
        if clash:
            raise ValueError(f"latent column(s) {clash} already exist in the table")
    block = np.empty((frame.height, len(outputs)))
    for d, r in rows.items():
        block[r] = mapped[d]
    if not latent:
        frame = frame.drop([c for c in table.feature_columns if c not in outputs])
    frame = frame.with_columns(
        [pl.Series(c, block[:, j]) for j, c in enumerate(outputs)]
    )

    visible = [c for c in frame.columns if not c.startswith("_mask_")]
    out = FeatureTable(
        frame.select(visible),
        outputs,
        id_column=table.id_column,
        feature_metadata=None
        if latent
        else table._var.filter(pl.col("feature_id").is_in(outputs)),
        scaler_factory=identity_scaler_factory() if latent else table._scaler_factory,
        seed=table.seed,
    )
    out._df = frame  # with the masks
    out._label_meta = copy.deepcopy(table._label_meta)
    if not latent:
        kept = set(outputs)
        out._transforms = {c: t for c, t in table._transforms.items() if c in kept}
        out._validity = {c: m for c, m in table._validity.items() if c in kept}
        out._collections = {
            name: coll
            for name, coll in table._collections.items()
            if set(coll.columns) <= kept
        }
    # stage inputs are looked up by name, so a stage may take fewer than were made
    counts = {d: int(r.sum()) for d, r in rows.items()}
    entries = [
        dict(e, n_cells=counts[e["name"]], factory=_align_tag(align), fit_mask=fit_mask)
        for e in join.entries
    ]
    out._join = replace(join, entries=entries, stages=[*join.stages, fitted])
    return out


def join_datasets(
    tables: Mapping[str, "FeatureTable"],
    *,
    scaler_factory: Callable[[], Any] | None = None,
    align: "Alignment | None" = None,
    symmetric: bool = False,
    reference: str | None = None,
    strata: str | Mapping[str, str] | None = None,
    stratum_column: str = "stratum",
    min_cells: int = 50,
    columns: Sequence[str] | None = None,
    fit_mask: str | Mapping[str, str | None] | None = None,
    dataset_column: str = "dataset",
    id_column: str = "cell_id",
    source_id_column: str | None = None,
    dataset_masks: bool = True,
    output_scaler_factory: Callable[[], Any] | None = None,
    mask: str | Mapping[str, str | None] | None = None,
    units: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 0,
) -> "FeatureTable":
    """Join tables from different datasets into one table in a common feature space.

    Every dataset gets its own scaler — one per ``(dataset, stratum)`` when ``strata``
    is given — and every non-reference dataset's cells are mapped onto the reference
    dataset's distribution for the same stratum: through their own fitted scaler, then
    back out through the reference's ``inverse_transform``. The joined feature values
    are therefore in the **reference dataset's raw units**; the reference's own cells
    are unchanged, and the joined table then scales, clusters and embeds exactly like
    any other table.

    With ``align`` the features are aligned together rather than one at a time. The
    datasets share one list of transformed features: any feature one of them has under
    ``ihs`` is aligned on that scale in all of them, and keeps the transform in the
    joined table, whose values are still in raw units.

    Parameters
    ----------
    tables : mapping of str to FeatureTable
        Dataset name → table, at least two. Names become the values of
        ``dataset_column`` and, with ``dataset_masks``, mask names, so they follow mask
        naming rules. Mapping order fixes row order and id blocks.
    scaler_factory : callable, optional
        Zero-argument factory for the per-dataset scalers; give this or ``align``. The scaler must provide
        ``inverse_transform``: :func:`~cellpax.quantile_scaler_factory` (a percentile
        clip then a rank transform, the choice that aligns nonlinear differences),
        ``StandardScaler``/``RobustScaler`` (location and scale only), or
        :func:`~cellpax.clipped_scaler_factory`.
    align : Alignment, optional
        Alignment over all features together: :class:`~cellpax.Coral`,
        :class:`~cellpax.AnchoredCoral`, :class:`~cellpax.Precomputed`, or your own.
    symmetric : bool, default False
        With ``align``: fit it once into each dataset's units. Which dataset is the
        reference otherwise also decides, through its spreads and correlations, which
        cells count as near. The reference's copy keeps the feature names, the others are
        ``<feature>__in_<dataset>``, and every collection spans all copies, so clustering
        on one weighs the directions equally. See
        :meth:`~cellpax.FeatureTable.aligned_columns`.
    reference : str, optional
        Dataset whose units the joined table uses. Defaults to the first table. With
        scalers, every stratum of every other dataset must exist in it.
    strata : str or mapping of str to str, optional
        Column naming each cell's stratum — a metadata or attached label column, e.g. a
        subclass — shared by name or given per dataset. Values are compared as strings,
        so subclass names must already agree across datasets; lump ambiguous continua
        and reconcile taxonomies into a column before joining. ``None`` treats each
        dataset as a single stratum. With ``align`` these are the groups it is told the
        datasets share, and may be null.
    stratum_column : str, default 'stratum'
        Name of the String column recording each cell's stratum in the joined table.
        Only written when ``strata`` is given.
    min_cells : int, default 50
        Fewest fit cells a mapped ``(dataset, stratum)`` fit may use, on both sides.
        Not used with ``align``.
    columns : sequence of str, optional
        Features to join. By default every table must have the same feature set.
        Features left out are dropped rather than carried unharmonized.
    fit_mask : str or mapping of str to str or None, optional
        Mask whose cells each scaler is fit on — a quality-controlled subset, say. The
        fit is then applied to *every* cell of that dataset. One name for all tables or
        a per-dataset mapping; ``None`` fits on all cells.
    dataset_column : str, default 'dataset'
        Name of the String column recording each cell's dataset.
    id_column : str, default 'cell_id'
        Id column of the joined table, filled with freshly minted unique ``Int64`` ids.
    source_id_column : str, optional
        Column holding each cell's original id. Defaults to ``f"source_{id_column}"``.
    dataset_masks : bool, default True
        Add one mask per dataset, named after it.
    output_scaler_factory : callable, optional
        The joined table's own ``scaler_factory``, used for its lazy per-mask scaling
        after harmonization. Defaults to ``StandardScaler``, or to no scaling when
        ``align`` makes latent columns.
    mask : str or mapping of str to str or None, optional
        Join only this mask's cells, by one name for all tables or per dataset.
    units : mapping of str to mapping of str to float, optional
        Dataset name to ``{feature: factor}``, multiplied into the raw values first. For
        features the datasets hold in different units: a linear map absorbs that, a
        transform such as ``ihs`` does not.
    seed : int, default 0
        Seed of the joined table.

    Returns
    -------
    FeatureTable
        The joined table. Metadata columns are unioned (null where a dataset lacks
        one), masks are unioned (``False`` where a dataset lacks one), collections,
        validity domains and attached labels are carried; embeddings, clusterings and
        fitted spaces are not, since they live in the old per-dataset spaces.

    Raises
    ------
    ValueError
        On mismatched feature sets, reserved or conflicting names, strata that cannot
        be mapped onto the reference, too-small strata, or conflicting metadata.
    TypeError
        If the scaler cannot be inverted.

    Notes
    -----
    Ids are minted in dataset blocks sized by the next power of ten above the largest
    dataset — with every dataset under 10,000 cells, ``10000…`` for the first dataset
    and ``20000…`` for the second — so a joined id never coincides with the ``0…n`` or
    ``1…n`` row ids a source table often uses. Do not parse them; use
    :meth:`~cellpax.FeatureTable.source_ids` and
    :meth:`~cellpax.FeatureTable.cell_ids_for`.

    Aligning marginals, even within subclasses, does not align covariance: two datasets
    whose features correlate differently still separate in neighbour structure. Measure
    what is left with :meth:`~cellpax.FeatureTable.dataset_mixing`, in feature space as
    well as PCA — with few, mostly informative features PCA tends to concentrate the
    residual dataset structure rather than dilute it.
    """
    from cellpax.alignment import Precomputed
    from cellpax.clustering import identity_scaler_factory
    from cellpax.featuretable import (
        _DEFAULT_MASK,
        _MASK_PREFIX,
        FeatureTable,
        FittedScaler,
        _DatasetJoin,
        _validate_scaler_factory,
    )

    if (scaler_factory is None) == (align is None):
        raise ValueError("pass exactly one of scaler_factory= and align=")
    if symmetric and align is None:
        raise ValueError("symmetric=True needs align=")
    tables = dict(tables)
    if len(tables) < 2:
        raise ValueError(f"join_datasets needs at least two tables, got {len(tables)}")
    names = list(tables)
    for name, table in tables.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"dataset names must be non-empty strings, got {name!r}")
        if name == _DEFAULT_MASK or name.startswith(_MASK_PREFIX) or "/" in name:
            raise ValueError(
                f"invalid dataset name {name!r}: dataset names become mask names, so "
                f"they cannot be {_DEFAULT_MASK!r}, start with {_MASK_PREFIX!r}, or "
                f"contain '/'"
            )
        if not isinstance(table, FeatureTable):
            raise TypeError(
                f"dataset {name!r} is a {type(table).__name__}, not a FeatureTable"
            )
    reference = names[0] if reference is None else reference
    if reference not in tables:
        raise ValueError(f"reference {reference!r} is not one of the datasets {names}")
    if min_cells < 2:
        raise ValueError(f"min_cells must be at least 2, got {min_cells}")

    units = {n: dict(factors) for n, factors in (units or {}).items() if factors}
    unknown = sorted(set(units) - set(names))
    if unknown:
        raise ValueError(f"units names unknown datasets {unknown}")
    masks = _per_dataset(mask, names, "mask")
    tables = {n: _narrowed(t, masks[n], units.get(n, {})) for n, t in tables.items()}
    empty = [n for n, t in tables.items() if not t.n_cells]
    if empty:
        raise ValueError(f"mask {mask!r} leaves no cells in dataset(s) {empty}")

    factory = None if align is not None else _validate_scaler_factory(scaler_factory)
    if factory is not None and not hasattr(factory(), "inverse_transform"):
        raise TypeError(
            "the scaler from scaler_factory has no inverse_transform, so datasets "
            "cannot be mapped into the reference's units; use quantile_scaler_factory, "
            "StandardScaler, RobustScaler, or clipped_scaler_factory"
        )

    cols = _resolve_join_columns(tables, reference, columns)
    source_id_column = source_id_column or f"source_{id_column}"
    reserved = [id_column, source_id_column, dataset_column]
    if strata is not None:
        reserved.append(stratum_column)
    if len(set(reserved)) != len(reserved):
        raise ValueError(f"output column names must be distinct, got {reserved}")

    fit_masks = _per_dataset(fit_mask, names, "fit_mask")
    strata_columns = _per_dataset(strata, names, "strata")
    for name, table in tables.items():
        own = set(table.columns) - {table.id_column}
        clash = sorted(own & set(reserved))
        if clash:
            raise ValueError(
                f"dataset {name!r} already has column(s) {clash}, which the joined "
                f"table reserves; rename them or pass different dataset_column / "
                f"id_column / source_id_column / stratum_column names"
            )
        if fit_masks[name] is not None:
            table.mask_series(fit_masks[name])  # raises with the available masks
        column = strata_columns[name]
        if column is not None and column not in table.columns:
            raise ValueError(f"strata column {column!r} is not in dataset {name!r}")

    # -- per-dataset raw matrices, fit rows, and strata ----------------------------
    raw = {
        name: table._df.select(cols).to_numpy().astype(float)
        for name, table in tables.items()
    }
    fit_rows = {
        name: table.mask_series(fit_masks[name]).to_numpy()
        for name, table in tables.items()
    }
    stratum_values = {
        name: (
            np.full(table.n_cells, None, dtype=object)
            if strata_columns[name] is None
            else np.asarray(
                table._df[strata_columns[name]].cast(pl.String).to_list(),
                dtype=object,
            )
        )
        for name, table in tables.items()
    }
    _check_source_ids(tables, source_id_column)
    if align is None:
        _check_transforms(tables, cols)

    # -- fit and map ----------------------------------------------------------------
    scalers: dict[tuple[str, str | None], FittedScaler] = {}

    def fitted(name: str, stratum: str | None) -> FittedScaler:
        key = (name, stratum)
        if key not in scalers:
            rows = fit_rows[name] & _in_stratum(stratum_values[name], stratum)
            n_fit = int(rows.sum())
            if n_fit < min_cells:
                what = (
                    f"dataset {name!r}"
                    if stratum is None
                    else f"stratum {stratum!r} of dataset {name!r}"
                )
                raise ValueError(
                    f"{what} has {n_fit} fit cells, fewer than min_cells={min_cells}; "
                    f"a distribution cannot be estimated from that few — lump it into "
                    f"a neighbouring stratum, drop it, or lower min_cells"
                )
            table = tables[name]
            transforms = [table._transforms.get(c) for c in cols]
            scaler = FittedScaler(scaler=factory(), transforms=transforms)
            scaler.fit(raw[name][rows])
            scalers[key] = scaler
        return scalers[key]

    harmonized = {reference: raw[reference]}
    out_cols, views, latent = cols, [], False
    if align is not None:
        latent = align.output == "latent"
        if isinstance(align, Precomputed):
            if symmetric:
                raise ValueError("Precomputed coordinates cannot be symmetric")
            views, harmonized = _precomputed(align, tables, reference, cols)
        else:
            into = [reference]
            into += [n for n in names if symmetric and n != reference]
            views, harmonized = _fit_views(
                align,
                {r: raw for r in into},
                fit_rows,
                None if strata is None else stratum_values,
                {r: cols for r in into},
                _shared_ihs(tables, cols),
            )
            for view in views[1:]:
                view.outputs = [_copy_name(c, view.reference) for c in cols]
        out_cols = [c for view in views for c in view.outputs]
        made = set(out_cols) if latent else set(out_cols) - set(cols)
        taken = {c for t in tables.values() for c in t.columns} | set(reserved)
        clash = sorted(made & taken)
        if clash:
            raise ValueError(
                f"the aligned column(s) {clash[:8]} already exist or are reserved for "
                f"the joined table"
            )
    for name in names if align is None else []:
        if name == reference:
            continue
        values = stratum_values[name]
        if strata is None:
            groups: list[str | None] = [None]
        else:
            if any(v is None for v in values):
                n_null = sum(v is None for v in values)
                raise ValueError(
                    f"{n_null} cells of dataset {name!r} have no "
                    f"{strata_columns[name]!r} value; every cell of a non-reference "
                    f"dataset needs a stratum to be mapped — label or drop them first"
                )
            groups = sorted(set(values))
            ref_groups = set(stratum_values[reference]) - {None}
            missing = [g for g in groups if g not in ref_groups]
            if missing:
                raise ValueError(
                    f"strata {missing} of dataset {name!r} do not exist in the "
                    f"reference {reference!r}, so there is no distribution to map them "
                    f"onto; reconcile the subclass names or drop those cells"
                )
        out = np.empty_like(raw[name])
        for group in groups:
            rows = _in_stratum(values, group)
            own, ref = fitted(name, group), fitted(reference, group)
            try:
                out[rows] = ref.inverse_transform(own.transform(raw[name][rows]))
            except ValueError as error:
                where = "" if group is None else f", stratum {group!r}"
                raise ValueError(
                    f"harmonizing dataset {name!r}{where} failed: {error}"
                ) from error
        harmonized[name] = out

    _warn_unrecordable(scalers)

    # -- rows -------------------------------------------------------------------------
    block = 10 ** len(str(max(t.n_cells for t in tables.values())))
    label_columns = _label_columns(tables)
    frames = []
    for position, (name, table) in enumerate(tables.items()):
        drop = [c for c in table._df.columns if c.startswith(_MASK_PREFIX)]
        drop += [
            c
            for label in label_columns
            if label in table.labels
            for c in (label, f"{label}_id", f"{label}_confidence")
            if c in table._df.columns
        ]
        drop += [c for c in table.feature_columns if c not in cols and not latent]
        frame = table._df.drop(drop).with_columns(
            [
                pl.Series(c, harmonized[name][:, j], dtype=pl.Float64, nan_to_null=True)
                for j, c in enumerate(out_cols)
            ]
        )
        frame = frame.rename({table.id_column: source_id_column}).with_columns(
            pl.Series(
                id_column,
                (position + 1) * block + np.arange(table.n_cells),
                dtype=pl.Int64,
            ),
            pl.lit(name, dtype=pl.String).alias(dataset_column),
        )
        if strata is not None:
            frame = frame.with_columns(
                pl.Series(
                    stratum_column, stratum_values[name].tolist(), dtype=pl.String
                )
            )
        lead = [id_column, dataset_column, source_id_column]
        if strata is not None:
            lead.append(stratum_column)
        frames.append(frame.select(lead + [c for c in frame.columns if c not in lead]))
    _check_concat_dtypes(frames, names)
    rows = pl.concat(frames, how="diagonal_relaxed")

    var = None if latent else _merge_var(tables, cols)
    if var is not None and len(views) > 1:
        order = {c: j for j, c in enumerate(cols)}
        var = pl.concat(
            [
                var.with_columns(
                    pl.col("feature_id").map_elements(
                        lambda c, v=view: v.outputs[order[c]], return_dtype=pl.String
                    )
                )
                for view in views
            ]
        )
    if latent and output_scaler_factory is None:
        output_scaler_factory = identity_scaler_factory()
    joined = FeatureTable(
        rows,
        out_cols,
        id_column=id_column,
        feature_metadata=var,
        scaler_factory=output_scaler_factory,
        seed=seed,
    )
    if align is None:
        joined._transforms = {
            c: t
            for c, t in tables[reference]._transforms.items()
            if c in cols and t is not None
        }
    elif not latent:
        joined._transforms = {c: _IHS for c, on in zip(cols, views[0].ihs) if on}
    offsets = np.cumsum([0] + [t.n_cells for t in tables.values()])

    _carry_masks(joined, tables, offsets, dataset_masks, dataset_column)
    if not latent:
        _carry_collections(joined, tables, cols)
        _carry_validity(joined, tables, cols)
        _spread_to_copies(joined, cols, [view.outputs for view in views[1:]])
    _carry_labels(joined, tables, label_columns, block, id_column, dataset_masks, names)

    from cellpax.persist import _scaler_tag

    try:
        factory_tag: Any = _scaler_tag(factory) if align is None else _align_tag(align)
    except TypeError:
        # provenance only — the fitted scalers themselves are what get saved
        factory_tag = getattr(factory, "__name__", type(factory).__name__)
    joined._join = _DatasetJoin(
        column=dataset_column,
        source_id_column=source_id_column,
        stratum_column=stratum_column if strata is not None else None,
        reference=reference,
        features=list(cols),
        entries=[
            {
                "name": name,
                "id_column": table.id_column,
                "fit_mask": fit_masks[name],
                "strata": strata_columns[name],
                "n_cells": table.n_cells,
                "id_offset": (position + 1) * block,
                "factory": factory_tag,
            }
            for position, (name, table) in enumerate(tables.items())
        ],
        scalers=scalers,
        units=units,
        stages=[views] if views else [],
    )
    return joined


def _precomputed(
    align: Any, tables: dict[str, "FeatureTable"], reference: str, cols: list[str]
) -> tuple[list[_View], dict[str, np.ndarray]]:
    """The view and matrices of coordinates looked up by cell id."""
    from cellpax.alignment import _Unavailable

    found = {
        name: align._lookup(name, table.id_column, table._df[table.id_column])
        for name, table in tables.items()
    }
    columns = found[reference].columns
    for name, frame in found.items():
        if set(frame.columns) != set(columns):
            raise ValueError(
                f"the frame for {name!r} has different coordinate columns from "
                f"{reference!r}: {sorted(set(frame.columns) ^ set(columns))}"
            )
    fitted = _Unavailable(columns, "its coordinates were computed outside cellpax")
    view = _View(reference, cols, columns, [False] * len(cols), True, fitted)
    return [view], {n: f.select(columns).to_numpy() for n, f in found.items()}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _per_dataset(value: Any, names: list[str], parameter: str) -> dict[str, str | None]:
    """Expand a shared value or a per-dataset mapping to one entry per dataset."""
    if value is None or isinstance(value, str):
        return {name: value for name in names}
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - set(names))
        if unknown:
            raise ValueError(f"{parameter} names unknown datasets {unknown}")
        if parameter == "strata":
            missing = [name for name in names if value.get(name) is None]
            if missing:
                raise ValueError(
                    f"strata must name a column for every dataset; missing for "
                    f"{missing}"
                )
        return {name: value.get(name) for name in names}
    raise TypeError(
        f"{parameter} must be a string or a mapping of dataset name to string, got "
        f"{type(value).__name__}"
    )


def _in_stratum(values: np.ndarray, stratum: str | None) -> np.ndarray:
    """Boolean row selector for a stratum; every row when the join is unstratified."""
    if stratum is None:
        return np.ones(values.shape[0], dtype=bool)
    return values == stratum


def _resolve_join_columns(
    tables: dict[str, "FeatureTable"], reference: str, columns: Sequence[str] | None
) -> list[str]:
    """The joined feature list, in the reference's order unless given explicitly."""
    if columns is not None:
        if isinstance(columns, str):
            raise TypeError("columns must be a sequence of feature names, not a string")
        cols = list(columns)
        if not cols:
            raise ValueError("columns cannot be empty")
        for name, table in tables.items():
            missing = [c for c in cols if c not in table.feature_columns]
            if missing:
                raise ValueError(f"dataset {name!r} has no feature(s) {missing}")
        return cols
    cols = tables[reference].feature_columns
    expected = set(cols)
    for name, table in tables.items():
        present = set(table.feature_columns)
        if present != expected:
            only_here = sorted(present - expected)
            only_ref = sorted(expected - present)
            raise ValueError(
                f"dataset {name!r} has a different feature set from {reference!r} "
                f"(only in {name!r}: {only_here}; only in {reference!r}: {only_ref}); "
                f"pass columns= to join on a shared subset"
            )
    return cols


def _check_transforms(tables: dict[str, "FeatureTable"], cols: list[str]) -> None:
    """Warn when datasets were preprocessed with different per-feature transforms."""
    differing = [
        c
        for c in cols
        if len({table._transforms.get(c) for table in tables.values()}) > 1
    ]
    if differing:
        warnings.warn(
            f"datasets disagree on the preprocess transform of {differing}; each "
            f"dataset's scaler applies its own, which a rank-based scaler absorbs but "
            f"a linear one does not",
            stacklevel=3,
        )


def _warn_unrecordable(scalers: dict[tuple[str, str | None], Any]) -> None:
    """Say at join time, not after hours of clustering, that ``save`` will refuse."""
    from cellpax.space import _scaler_records

    for fitted in scalers.values():
        try:
            _scaler_records(fitted)
        except TypeError as error:
            warnings.warn(
                f"the per-dataset scalers cannot be recorded ({error}); the joined "
                f"table works in this session, but saving it will raise",
                stacklevel=3,
            )
            return


def _label_columns(tables: dict[str, "FeatureTable"]) -> list[str]:
    """Attached label columns across datasets, refusing label/plain-column clashes."""
    labels: list[str] = []
    for table in tables.values():
        labels += [c for c in table.labels if c not in labels]
    for label in labels:
        plain = [
            name
            for name, table in tables.items()
            if label not in table.labels
            and any(
                c in table.columns
                for c in (label, f"{label}_id", f"{label}_confidence")
            )
        ]
        if plain:
            raise ValueError(
                f"{label!r} is an attached label in some datasets but a plain column "
                f"in {plain}; attach it everywhere or rename it before joining"
            )
    return labels


def _check_source_ids(tables: dict[str, "FeatureTable"], column: str) -> None:
    """Refuse to widen integer ids to strings by mixing id types across datasets."""
    dtypes = {name: table._df.schema[table.id_column] for name, table in tables.items()}
    integer = {name for name, dtype in dtypes.items() if dtype.is_integer()}
    if integer and len(integer) != len(dtypes):
        raise ValueError(
            f"source ids have mixed types ({ {n: str(d) for n, d in dtypes.items()} }); "
            f"{column!r} would silently turn them all into strings — cast them to one "
            f"type first"
        )
    if not integer and len({str(d) for d in dtypes.values()}) > 1:
        raise ValueError(
            f"source ids have mixed types ({ {n: str(d) for n, d in dtypes.items()} }); "
            f"cast them to one type first"
        )


def _check_concat_dtypes(frames: list[pl.DataFrame], names: list[str]) -> None:
    """Name the metadata columns whose types cannot be unified, before polars fails."""
    seen: dict[str, dict[str, pl.DataType]] = {}
    for name, frame in zip(names, frames):
        for column, dtype in frame.schema.items():
            seen.setdefault(column, {})[name] = dtype
    bad = {
        column: {n: str(d) for n, d in by.items()}
        for column, by in seen.items()
        if len({str(d) for d in by.values()}) > 1
        and not all(d.is_numeric() for d in by.values())
    }
    if bad:
        raise ValueError(
            f"metadata columns have incompatible types across datasets: {bad}; cast "
            f"or rename them before joining"
        )


def _merge_var(
    tables: dict[str, "FeatureTable"], cols: list[str]
) -> pl.DataFrame | None:
    """One feature-metadata frame, refusing features the datasets annotate differently."""
    parts = [
        table._var.filter(pl.col("feature_id").is_in(cols)) for table in tables.values()
    ]
    try:
        var = pl.concat(parts, how="diagonal_relaxed")
    except Exception as error:  # noqa: BLE001 — polars raises several types here
        raise ValueError(
            f"feature metadata cannot be combined across datasets: {error}"
        ) from error
    attributes = [c for c in var.columns if c != "feature_id"]
    if not attributes:
        return None
    grouped = var.group_by("feature_id", maintain_order=True)
    counts = grouped.agg([pl.col(c).drop_nulls().n_unique() for c in attributes])
    conflicts = [
        f"{row['feature_id']}.{c}"
        for row in counts.iter_rows(named=True)
        for c in attributes
        if row[c] > 1
    ]
    if conflicts:
        raise ValueError(
            f"datasets annotate features differently: {conflicts[:10]}"
            f"{' …' if len(conflicts) > 10 else ''}; align the feature metadata first"
        )
    return grouped.agg([pl.col(c).drop_nulls().first() for c in attributes])


def _carry_masks(
    joined: "FeatureTable",
    tables: dict[str, "FeatureTable"],
    offsets: np.ndarray,
    dataset_masks: bool,
    dataset_column: str,
) -> None:
    from cellpax.featuretable import _DEFAULT_MASK

    masks: list[str] = []
    for table in tables.values():
        masks += [m for m in table.masks if m != _DEFAULT_MASK and m not in masks]
    if dataset_masks:
        clash = sorted(set(masks) & set(tables))
        if clash:
            raise ValueError(
                f"mask(s) {clash} share a name with a dataset, which dataset_masks "
                f"would overwrite; rename the masks or pass dataset_masks=False"
            )
    partial: list[str] = []
    for mask in masks:
        membership = np.zeros(joined.n_cells, dtype=bool)
        for position, table in enumerate(tables.values()):
            if mask in table.masks:
                start, stop = offsets[position], offsets[position + 1]
                membership[start:stop] = table.mask_series(mask).to_numpy()
            else:
                partial.append(mask)
        joined.add_mask(mask, pl.Series(mask, membership))
    if partial:
        warnings.warn(
            f"mask(s) {sorted(set(partial))} are missing from some datasets; those "
            f"datasets' cells are outside them in the joined table",
            stacklevel=3,
        )
    if dataset_masks:
        for name in tables:
            joined.add_mask(name, pl.col(dataset_column) == name)


def _carry_collections(
    joined: "FeatureTable", tables: dict[str, "FeatureTable"], cols: list[str]
) -> None:
    from cellpax.featuretable import FeatureCollection

    merged: dict[str, tuple[str, ...]] = {}
    for name, table in tables.items():
        for cname, collection in table._collections.items():
            columns = tuple(collection.columns)
            if cname in merged and merged[cname] != columns:
                raise ValueError(
                    f"collection {cname!r} has different columns in dataset {name!r}; "
                    f"rename one of them before joining"
                )
            merged[cname] = columns
    dropped = [c for c, columns in merged.items() if not set(columns) <= set(cols)]
    if dropped:
        warnings.warn(
            f"collection(s) {dropped} use features outside the joined columns and "
            f"were not carried",
            stacklevel=3,
        )
    joined._collections = {
        cname: FeatureCollection(cname, columns)
        for cname, columns in merged.items()
        if cname not in dropped
    }


def _carry_validity(
    joined: "FeatureTable", tables: dict[str, "FeatureTable"], cols: list[str]
) -> None:
    restricted = {
        feature
        for table in tables.values()
        for feature in table._validity
        if feature in cols
    }
    for feature in sorted(restricted):
        domains = {name: table._validity.get(feature) for name, table in tables.items()}
        if len(set(domains.values())) > 1:
            raise ValueError(
                f"feature {feature!r} has different validity domains across datasets "
                f"({domains}); a domain filled with False for one dataset would "
                f"misstate it — give every dataset the same domain mask "
                f"(add_mask + set_validity) before joining"
            )
        joined.set_validity([feature], where=next(iter(domains.values())))


def _carry_labels(
    joined: "FeatureTable",
    tables: dict[str, "FeatureTable"],
    label_columns: list[str],
    block: int,
    id_column: str,
    dataset_masks: bool,
    names: list[str],
) -> None:
    from cellpax.featuretable import _DEFAULT_MASK
    from cellpax.labels import LabelSet

    for label in label_columns:
        parts: list[LabelSet] = []
        confidences: list[pl.DataFrame] = []
        for position, (name, table) in enumerate(tables.items()):
            if label not in table.labels:
                continue
            source = table.labelset(label)
            new_ids = _new_ids_for(table, source.cell_ids, (position + 1) * block)
            mask = source.mask
            if mask in (None, _DEFAULT_MASK):
                mask = name if dataset_masks else None
            parts.append(
                LabelSet(new_ids, source.codes, meta=source.meta, name=label, mask=mask)
            )
            confidence = f"{label}_confidence"
            if confidence in table._df.columns:
                confidences.append(
                    pl.DataFrame(
                        {
                            id_column: _new_ids_for(
                                table,
                                table._df[table.id_column].to_numpy(),
                                (position + 1) * block,
                            ),
                            confidence: table._df[confidence].cast(pl.Float64),
                        },
                        schema={id_column: pl.Int64, confidence: pl.Float64},
                    )
                )
        combined = parts[0].combine(*parts[1:], mode="priority", name=label)
        joined.attach(combined)
        if confidences:
            joined._df = joined._df.join(
                pl.concat(confidences), on=id_column, how="left"
            )


def _new_ids_for(
    table: "FeatureTable", source_ids: np.ndarray, offset: int
) -> np.ndarray:
    """Joined ids for a source table's cells: ``offset`` plus each cell's row position."""
    position = {
        cell: row for row, cell in enumerate(table._df[table.id_column].to_list())
    }
    return np.asarray(
        [offset + position[cell] for cell in np.asarray(source_ids).tolist()],
        dtype=np.int64,
    )
