"""Alignments over all features together, and clustering what they join."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import cellpax as cpx
from cellpax.clustering import _apply_prior, kneighbor_graph

P = 6
FEATURES = [f"f{i}" for i in range(P)]
CENTERS = np.random.default_rng(7).normal(size=(4, P)) * 5
MIX = np.linalg.qr(np.random.default_rng(3).normal(size=(P, P)))[0]


def _values(n: tuple[int, ...], seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shape = np.random.default_rng(5).normal(size=(P, P)) * 0.4 + np.eye(P)
    x = np.vstack(
        [CENTERS[g] + rng.normal(size=(k, P)) @ shape for g, k in enumerate(n)]
    )
    return x, np.repeat([f"T{g}" for g in range(len(n))], n)


def _warp(x: np.ndarray) -> np.ndarray:
    """A measurement difference that a per-feature map cannot undo."""
    turn = np.eye(P) + 0.35 * MIX
    return x @ turn * np.linspace(0.5, 3, P) + np.arange(P)


def _table(x: np.ndarray, types: np.ndarray, first: int) -> cpx.FeatureTable:
    df = pl.DataFrame({"root_id": np.arange(first, first + len(x)), "type": types})
    df = df.with_columns([pl.Series(f, x[:, j]) for j, f in enumerate(FEATURES)])
    ft = cpx.FeatureTable(df, FEATURES, id_column="root_id")
    ft.define_features("main", columns=FEATURES[:4])
    ft.add_mask("odd", pl.col("root_id") % 2 == 1)
    return ft


def _pair(n_a=(150, 150, 150, 150), n_b=(60, 240, 90, 200)):
    xa, ta = _values(n_a, 0)
    xb, tb = _values(n_b, 1)
    return {"a": _table(xa, ta, 1), "b": _table(_warp(xb), tb, 1)}


def _gap(ft: cpx.FeatureTable, columns=FEATURES) -> float:
    """Mean over types of the distance between the datasets' type centres."""
    df = ft.dataframe()
    gaps = []
    for t in df["type"].unique():
        m = [
            df.filter((pl.col("type") == t) & (pl.col("dataset") == d))
            .select(columns)
            .to_numpy()
            .mean(0)
            for d in ("a", "b")
        ]
        gaps.append(np.linalg.norm(m[0] - m[1]))
    return float(np.mean(gaps))


# --------------------------------------------------------------------------- #
# the maps
# --------------------------------------------------------------------------- #


def test_coral_gives_the_references_mean_and_covariance() -> None:
    a, b = _values((300, 300), 0)[0], _warp(_values((300, 300), 1)[0])
    fit = cpx.Coral(eps=0, clip=0).fit({"a": a, "b": b}, FEATURES, reference="a")
    out = fit.transform(b, "b")
    np.testing.assert_allclose(out.mean(0), a.mean(0), atol=1e-8)
    np.testing.assert_allclose(np.cov(out.T), np.cov(a.T), rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(fit.transform(a, "a"), a)


def test_anchors_survive_a_difference_in_composition() -> None:
    tables = _pair()
    plain = cpx.join_datasets(tables, align=cpx.Coral())
    anchored = cpx.join_datasets(tables, align=cpx.AnchoredCoral(), strata="type")
    assert _gap(anchored) < 0.35 * _gap(plain)
    table = anchored.alignment().table()
    assert table["group"].to_list() == ["T0", "T1", "T2", "T3"]
    assert table["n_b"].to_list() == [60, 240, 90, 200]


def test_anchored_coral_needs_groups_every_dataset_has() -> None:
    tables = _pair()
    with pytest.raises(ValueError, match="needs strata"):
        cpx.join_datasets(tables, align=cpx.AnchoredCoral())
    with pytest.raises(ValueError, match="no group has min_cells"):
        cpx.join_datasets(tables, align=cpx.AnchoredCoral(min_cells=500), strata="type")


def test_trim_keeps_mislabelled_cells_from_steering() -> None:
    tables = _pair()
    wrong = tables["b"].dataframe()["type"].to_numpy().copy()
    wrong[np.flatnonzero(wrong == "T1")[:12]] = "T0"
    truth = tables["b"].dataframe()["type"].to_numpy()
    tables["b"].add_column(wrong.tolist(), "noisy")
    tables["a"].add_column(tables["a"].dataframe()["type"].to_list(), "noisy")
    assert (wrong != truth).sum() == 12

    def gap(trim):
        align = cpx.AnchoredCoral(trim=trim)
        return _gap(cpx.join_datasets(tables, align=align, strata="noisy"))

    assert gap(2.0) < gap(None)


@pytest.mark.parametrize("align", [cpx.Coral(), cpx.AnchoredCoral()])
@pytest.mark.parametrize("scales", [np.logspace(-6, 9, P), np.full(P, 1e-9)])
def test_units_do_not_change_an_alignment(align, scales) -> None:
    (a, ta), (b, tb) = _values((150,) * 4, 0), _values((60, 240, 90, 200), 1)
    b, strata = _warp(b), {"a": ta, "b": tb}
    kw = dict(columns=FEATURES, reference="a", strata=strata)
    want = align.fit({"a": a, "b": b}, **kw).transform(b, "b")
    both = align.fit({"a": a * scales, "b": b * scales}, **kw)
    np.testing.assert_allclose(
        both.transform(b * scales, "b") / scales, want, rtol=1e-5
    )
    # a unit mismatch in one dataset is absorbed too
    one = align.fit({"a": a, "b": b * scales}, **kw)
    np.testing.assert_allclose(one.transform(b * scales, "b"), want, rtol=1e-5)


@pytest.mark.parametrize("align", [cpx.Coral(), cpx.AnchoredCoral()])
@pytest.mark.parametrize("flat_in", ["a", "b", "ab"])
def test_a_feature_constant_in_the_fit_cells_is_not_blown_up(align, flat_in) -> None:
    rng = np.random.default_rng(0)
    X = {d: rng.normal(size=(300, P)) for d in "ab"}
    for d in flat_in:
        X[d][:, 2] = 0.1
    strata = {d: np.repeat(["g0", "g1"], 150) for d in "ab"}
    fit = align.fit(X, FEATURES, reference="a", strata=strata)
    new = rng.normal(size=(500, P))
    out = fit.transform(new, "b")
    assert np.abs(out).max() < 10
    # its spread is kept, not stretched or flattened
    assert 0.5 < out[:, 2].std() / new[:, 2].std() < 2


@pytest.mark.parametrize("align", [cpx.Coral(), cpx.AnchoredCoral()])
def test_clipping_is_for_the_fit_and_leaves_cells_alone(align) -> None:
    tables = _pair()
    for t in tables.values():
        x = t.dataframe()["f0"].to_numpy().copy()
        x[:2] += 500  # rarer than the clip
        x[t.dataframe()["type"].to_numpy() == "T3"] += 100  # outside the fit mask
        t.add_column(x.tolist(), "f0", overwrite=True)
        t.add_mask("fit", pl.col("type") != "T3")
    ft = cpx.join_datasets(tables, align=align, strata="type", fit_mask="fit")
    df = ft.dataframe()
    np.testing.assert_array_equal(
        df.filter(pl.col("dataset") == "a").select(FEATURES).to_numpy(),
        tables["a"].features(),
    )
    far = df.filter((pl.col("type") == "T3") & (pl.col("dataset") == "b"))
    assert far.select(FEATURES).to_numpy().std(0).min() > 0.1
    b = df.filter(pl.col("dataset") == "b")["f0"]
    assert b[:2].min() > b[2:].filter(b[2:] < 50).max() + 20


def test_many_anchors_carry_over_to_a_type_left_out() -> None:
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(20, P)) * 3
    types = np.repeat([f"T{g}" for g in range(20)], 100).astype(object)
    a, b = (np.repeat(centers, 100, 0) + rng.normal(size=(2000, P)) for _ in "ab")
    b = _warp(b)
    gaps = []
    for g in range(5):
        out = types == f"T{g}"
        known = np.where(out, None, types)
        fit = cpx.AnchoredCoral().fit(
            {"a": a, "b": b}, FEATURES, reference="a", strata={"a": known, "b": known}
        )
        assert f"T{g}" not in fit.table()["group"].to_list()
        gaps.append(
            [
                np.linalg.norm(a[out].mean(0) - x[out].mean(0))
                for x in (fit.transform(b, "b"), b)
            ]
        )
    held, raw = np.mean(gaps, axis=0)
    assert held < 0.2 * raw


# --------------------------------------------------------------------------- #
# joining
# --------------------------------------------------------------------------- #


def test_symmetric_join_holds_one_copy_per_dataset() -> None:
    tables = _pair()
    ft = cpx.join_datasets(
        tables, align=cpx.AnchoredCoral(clip=0), strata="type", symmetric=True
    )
    other = [f"{f}__in_b" for f in FEATURES]
    assert ft.feature_columns == FEATURES + other
    assert ft.aligned_columns() == FEATURES
    assert ft.aligned_columns(reference="b") == other
    # every collection spans both, and either copy can be picked out of it
    assert len(ft.collections["main"].columns) == 8
    assert ft.aligned_columns("main") == FEATURES[:4]
    assert ft.aligned_columns("main", reference="b") == other[:4]
    # each dataset is untouched in its own copy
    df = ft.dataframe()
    for name, cols in (("a", FEATURES), ("b", other)):
        np.testing.assert_allclose(
            df.filter(pl.col("dataset") == name).select(cols).to_numpy(),
            tables[name].features(),
        )
    one = cpx.join_datasets(tables, align=cpx.AnchoredCoral(clip=0), strata="type")
    np.testing.assert_array_equal(one.features(), ft.features(columns=FEATURES))


@pytest.mark.parametrize("symmetric", [False, True])
def test_harmonize_reproduces_the_join_and_the_realignment(symmetric) -> None:
    tables = _pair()
    units = {"b": {"f1": 1000.0}}
    ft = cpx.join_datasets(
        tables,
        align=cpx.AnchoredCoral(),
        strata="type",
        symmetric=symmetric,
        units=units,
    )
    ft.add_mask("sub", pl.col("type").is_in(["T0", "T1"]))
    kept = ["f0", "f2", "f3", "f5"]
    sub = ft.realign("sub", align=cpx.Coral(), columns=kept)
    again = sub.realign(align=cpx.AnchoredCoral(), strata="type")
    for joined in (ft, sub, again):
        for name in ("a", "b"):
            mine = joined.dataframe().filter(pl.col("dataset") == name)
            raw = tables[name].dataframe()
            raw = pl.DataFrame({"root_id": mine["source_cell_id"]}).join(
                raw, on="root_id", how="left", maintain_order="left"
            )
            got = joined.harmonize(raw, name).select(joined.feature_columns)
            np.testing.assert_allclose(
                got.to_numpy(), mine.select(joined.feature_columns).to_numpy()
            )
    assert sub.aligned_columns() == kept


def test_one_transform_list_and_unit_factors_reach_the_alignment() -> None:
    rng = np.random.default_rng(0)
    tables = {}
    for name, scale in (("a", 1.0), ("b", 1e3)):
        x, types = _values((200, 200), 1)
        x[:, 0] = np.exp(rng.normal(2, 1, len(x)))
        x[:, 0] *= scale
        tables[name] = _table(x, types, 1)
    tables["a"].preprocess(skew_screen=False, method="ihs", columns=["f0"])
    ft = cpx.join_datasets(
        tables,
        align=cpx.Coral(clip=0, eps=0),
        units={"b": {"f0": 1e-3}},
        symmetric=True,
    )
    assert ft.transforms["f0"] == ft.transforms["f0__in_b"] == "ihs"
    assert not ft.transforms.get("f1")
    df = ft.dataframe()
    # matched on the transformed scale, stored in raw units
    on_scale = [
        np.arcsinh(df.filter(pl.col("dataset") == d)["f0"].to_numpy()) for d in "ab"
    ]
    assert np.isclose(on_scale[0].mean(), on_scale[1].mean())
    assert np.isclose(on_scale[0].std(), on_scale[1].std())
    raw = tables["a"].dataframe()["f0"].to_numpy()
    np.testing.assert_allclose(df.filter(pl.col("dataset") == "a")["f0"], raw)

    tables["b"].preprocess(skew_screen=False, method="sqrt", columns=["f0"])
    with pytest.raises(ValueError, match="'ihs' transform only"):
        cpx.join_datasets(tables, align=cpx.Coral())


def test_masks_fit_cells_and_null_strata() -> None:
    tables = _pair()
    for t in tables.values():
        t.add_column(
            [None if v == "T3" else v for v in t.dataframe()["type"]], "anchor"
        )
        t.add_mask("fit", pl.col("type") != "T2")
    ft = cpx.join_datasets(
        tables,
        align=cpx.AnchoredCoral(),
        strata="anchor",
        mask="odd",
        fit_mask="fit",
    )
    assert ft.n_cells == sum(t.mask_series("odd").sum() for t in tables.values())
    assert ft.alignment().table()["group"].to_list() == ["T0", "T1"]
    assert set(ft.dataframe()["type"]) == {"T0", "T1", "T2", "T3"}


def test_argument_errors() -> None:
    tables = _pair()
    with pytest.raises(ValueError, match="exactly one"):
        cpx.join_datasets(tables)
    with pytest.raises(ValueError, match="exactly one"):
        cpx.join_datasets(
            tables, align=cpx.Coral(), scaler_factory=cpx.identity_scaler_factory()
        )
    with pytest.raises(ValueError, match="symmetric=True needs"):
        cpx.join_datasets(
            tables, scaler_factory=cpx.quantile_scaler_factory(), symmetric=True
        )
    with pytest.raises(ValueError, match="unknown feature"):
        cpx.join_datasets(tables, align=cpx.Coral(), units={"b": {"nope": 2.0}})
    with pytest.raises(ValueError, match="unknown datasets"):
        cpx.join_datasets(tables, align=cpx.Coral(), units={"c": {"f0": 2.0}})
    bad = tables["b"].dataframe()["f2"].to_numpy().copy()
    bad[3] = np.nan
    tables["b"].add_column(bad.tolist(), "f2", overwrite=True)
    with pytest.raises(ValueError, match="1 cells with a missing.*'f2'"):
        cpx.join_datasets(tables, align=cpx.Coral())


@pytest.mark.parametrize("symmetric", [False, True])
def test_aligned_table_round_trips(tmp_path: Path, symmetric) -> None:
    tables = _pair()
    ft = cpx.join_datasets(
        tables,
        align=cpx.AnchoredCoral(),
        strata="type",
        symmetric=symmetric,
        units={"b": {"f1": 2.0}},
    ).realign(align=cpx.Coral())
    ft.save(tmp_path / "folio", "joined")
    back = cpx.FeatureTable.load(tmp_path / "folio", "joined")
    raw = tables["b"].dataframe()
    np.testing.assert_allclose(
        back.harmonize(raw, "b").select(back.feature_columns).to_numpy(),
        ft.harmonize(raw, "b").select(ft.feature_columns).to_numpy(),
    )
    assert back.aligned_columns() == ft.aligned_columns()
    assert "Coral(" in back.describe()


def test_realigning_a_scaler_join() -> None:
    tables = _pair()
    ft = cpx.join_datasets(tables, scaler_factory=StandardScaler)
    with pytest.raises(ValueError, match="not an alignment"):
        ft.alignment()
    out = ft.realign(align=cpx.AnchoredCoral(), strata="type")
    assert _gap(out) < _gap(ft)
    got = out.harmonize(tables["b"].dataframe(), "b").select(FEATURES).to_numpy()
    mine = out.dataframe().filter(pl.col("dataset") == "b").select(FEATURES)
    np.testing.assert_allclose(got, mine.to_numpy())


# --------------------------------------------------------------------------- #
# aligners from outside
# --------------------------------------------------------------------------- #


class _FittedEncoder(cpx.FittedAlignment):
    """Stands in for a trained encoder/decoder: a latent axis per kept component."""

    kind = "test-encoder"

    def __init__(self, columns, linear, weights, decode_as=None):
        self.columns, self.linear = columns, linear
        self.weights, self.decode_as = weights, decode_as

    def transform(self, X, dataset):
        latent = self.linear.transform(X, dataset) @ self.weights
        return latent if self.decode_as is None else latent @ self.weights.T

    def to_state(self):
        meta, arrays = self.linear.to_state()
        meta = {"linear": meta, "columns": self.columns, "decode_as": self.decode_as}
        return meta, arrays | {"weights": self.weights}

    @classmethod
    def from_state(cls, meta, arrays):
        linear = cpx.LinearAlignment.from_state(meta["linear"], arrays)
        return cls(meta["columns"], linear, arrays["weights"], meta["decode_as"])


class _Encoder(cpx.Alignment):
    output = "latent"

    def fit(self, X, columns, *, reference, strata=None):
        linear = cpx.Coral().fit(X, columns, reference=reference)
        w = np.linalg.svd(X[reference] - X[reference].mean(0))[2][:3].T
        return _FittedEncoder(["z0", "z1", "z2"], linear, w)


class _Decoder(cpx.Alignment):
    def fit(self, X, columns, *, reference, strata=None):
        linear = cpx.Coral().fit(X, columns, reference=reference)
        w = np.linalg.svd(X[reference] - X[reference].mean(0))[2].T
        return _FittedEncoder(list(columns), linear, w, decode_as=reference)


def test_a_latent_alignment_becomes_the_features(tmp_path: Path) -> None:
    tables = _pair()
    ft = cpx.join_datasets(tables, align=_Encoder())
    assert ft.feature_columns == ["z0", "z1", "z2"]
    # originals stay to plot and name from; latent axes keep their own scale
    assert set(FEATURES) <= set(ft.columns)
    np.testing.assert_array_equal(ft.features(scaled=True), ft.features())
    with pytest.raises(ValueError, match="one space"):
        cpx.join_datasets(tables, align=_Encoder(), symmetric=True)

    ft.save(tmp_path / "folio", "latent")
    back = cpx.FeatureTable.load(tmp_path / "folio", "latent")
    got = back.harmonize(tables["b"].dataframe(), "b").select("z0", "z1", "z2")
    mine = ft.dataframe().filter(pl.col("dataset") == "b").select("z0", "z1", "z2")
    np.testing.assert_allclose(got.to_numpy(), mine.to_numpy())


def test_a_decoder_can_be_symmetric() -> None:
    ft = cpx.join_datasets(_pair(), align=_Decoder(), symmetric=True)
    assert len(ft.feature_columns) == 2 * P
    assert ft.alignment("b").decode_as == "b"
    with pytest.raises(KeyError):
        ft.alignment("c")


def test_an_aligner_that_cannot_be_saved_still_saves_the_table(tmp_path) -> None:
    class Fitted(cpx.FittedAlignment):
        columns = FEATURES

        def transform(self, X, dataset):
            return X

    class Plain(cpx.Alignment):
        def fit(self, X, columns, *, reference, strata=None):
            return Fitted()

    tables = _pair()
    ft = cpx.join_datasets(tables, align=Plain())
    with pytest.warns(UserWarning, match="cannot bring new cells"):
        ft.save(tmp_path / "folio", "t")
    back = cpx.FeatureTable.load(tmp_path / "folio", "t")
    np.testing.assert_array_equal(back.features(), ft.features())
    with pytest.raises(ValueError, match="new cells cannot be mapped"):
        back.harmonize(tables["b"].dataframe(), "b")


class _FittedShapes(cpx.FittedAlignment):
    kind = "test-shapes"
    columns = ["z0"]

    def __init__(self, arrays):
        self.arrays = arrays

    def transform(self, X, dataset):
        return X[:, :1] * self.arrays["scale"]

    def to_state(self):
        return {}, self.arrays

    @classmethod
    def from_state(cls, meta, arrays):
        return cls(arrays)


class _Shapes(cpx.Alignment):
    output = "latent"

    def fit(self, X, columns, *, reference, strata=None):
        arrays = {
            "scale": np.array(2.0),
            "bias": np.arange(3.0),
            "kernel": np.arange(24.0).reshape(2, 3, 4),
            "empty": np.empty((0, 4)),
        }
        return _FittedShapes(arrays)


def test_weights_of_any_shape_survive_saving_without_their_class(
    tmp_path, monkeypatch
) -> None:
    from cellpax.alignment import _FITTED_KINDS

    tables = _pair()
    ft = cpx.join_datasets(tables, align=_Shapes())
    ft.save(tmp_path / "folio", "t")
    raw = tables["b"].dataframe()
    with monkeypatch.context() as m:
        m.delitem(_FITTED_KINDS, "test-shapes")
        lost = cpx.FeatureTable.load(tmp_path / "folio", "t")
        with pytest.raises(ValueError, match="import the module"):
            lost.harmonize(raw, "b")
        lost.save(tmp_path / "folio", "t")  # over the original
    back = cpx.FeatureTable.load(tmp_path / "folio", "t")
    want = ft.alignment().arrays
    got = back.alignment().arrays
    assert got.keys() == want.keys()
    for name, value in want.items():
        assert got[name].shape == value.shape
        np.testing.assert_array_equal(got[name], value)
    assert back.harmonize(raw, "b").equals(ft.harmonize(raw, "b"))


def test_an_inherited_kind_is_not_saved_as_its_parent(tmp_path) -> None:
    class Shifted(cpx.LinearAlignment):
        def transform(self, X, dataset):
            return super().transform(X, dataset) + 1

    class Shift(cpx.Alignment):
        def fit(self, X, columns, *, reference, strata=None):
            fit = cpx.Coral().fit(X, columns, reference=reference)
            return Shifted(fit.columns, fit.reference, fit.maps)

    tables = _pair()
    ft = cpx.join_datasets(tables, align=Shift())
    with pytest.warns(UserWarning, match="inherits its kind"):
        ft.save(tmp_path / "folio", "t")
    back = cpx.FeatureTable.load(tmp_path / "folio", "t")
    with pytest.raises(ValueError, match="new cells cannot be mapped"):
        back.harmonize(tables["b"].dataframe(), "b")


def test_harmonize_refuses_missing_values() -> None:
    tables = _pair()
    ft = cpx.join_datasets(tables, align=cpx.Coral())
    raw = tables["b"].dataframe()
    raw = raw.with_columns(f2=pl.when(pl.col("root_id") > 1).then("f2"))
    with pytest.raises(ValueError, match="1 cells with a missing.*'f2'"):
        ft.harmonize(raw, "b")


def test_harmonize_returns_a_latent_tables_plain_features_too() -> None:
    tables = _pair()
    units = {"b": {"f0": 1000.0, "f5": 10.0}}
    ft = cpx.join_datasets(tables, align=_Encoder(), units=units, columns=FEATURES[:5])
    raw = tables["b"].dataframe()
    # a latent alignment on top of another keeps what it started from as well
    base = cpx.join_datasets(tables, align=cpx.Coral(), units=units)
    for joined in (ft, base.realign(align=_Encoder())):
        mine = joined.dataframe().filter(pl.col("dataset") == "b")
        cols = [*FEATURES, *joined.feature_columns]
        got = joined.harmonize(raw, "b").select(cols).to_numpy()
        np.testing.assert_allclose(got, mine.select(cols).to_numpy())


@pytest.mark.parametrize("name", ["cell_id", "dataset", "source_cell_id"])
def test_coordinates_cannot_take_a_reserved_name(name) -> None:
    tables = _pair()
    frames = {
        d: t.dataframe().select("root_id", pl.col("f0").alias(name))
        for d, t in tables.items()
    }
    with pytest.raises(ValueError, match="reserved"):
        cpx.join_datasets(tables, align=cpx.Precomputed(frames))


def test_precomputed_coordinates_are_matched_by_id() -> None:
    tables = _pair()
    rng = np.random.default_rng(0)
    frames = {}
    for name, t in tables.items():
        z = rng.normal(size=(t.n_cells, 2))
        ids = t.dataframe()["root_id"]
        frames[name] = pl.DataFrame({"root_id": ids, "z0": z[:, 0], "z1": z[:, 1]})
    shuffled = {
        n: f.sample(fraction=1, shuffle=True, seed=1) for n, f in frames.items()
    }
    ft = cpx.join_datasets(tables, align=cpx.Precomputed(shuffled))
    want = np.vstack([f.select("z0", "z1").to_numpy() for f in frames.values()])
    np.testing.assert_array_equal(ft.features(), want)
    with pytest.raises(ValueError, match="new cells cannot be mapped"):
        ft.harmonize(tables["b"].dataframe(), "b")
    short = frames | {"b": frames["b"].head(10)}
    with pytest.raises(ValueError, match="no finite coordinates"):
        cpx.join_datasets(tables, align=cpx.Precomputed(short))


# --------------------------------------------------------------------------- #
# clustering a joined table
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("graph_type", ["knn", "snn_jaccard", "umap_fuzzy"])
def test_balanced_graph_takes_equal_shares(graph_type) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    groups = np.repeat(["a", "b"], [250, 50])
    x[250:] += 3
    g = kneighbor_graph(x, 10, graph_type=graph_type, groups=groups)
    edges = np.asarray(g.get_edgelist())
    cross = (groups[edges[:, 0]] != groups[edges[:, 1]]).sum()
    plain = kneighbor_graph(x, 10, graph_type=graph_type)
    edges = np.asarray(plain.get_edgelist())
    assert cross > 3 * (groups[edges[:, 0]] != groups[edges[:, 1]]).sum()
    with pytest.raises(ValueError, match="too few"):
        few = np.array(["a"] * 296 + ["b"] * 4)
        kneighbor_graph(x, 10, graph_type=graph_type, groups=few)


def test_balance_absorbs_an_offset_between_datasets() -> None:
    xa, ta = _values((150, 150), 0)
    xb, tb = _values((150, 150), 1)
    # one shift for every cell: small next to the types, large next to neighbours
    tables = {"a": _table(xa, ta, 1), "b": _table(xb + 1.2, tb, 1)}
    ft = cpx.join_datasets(tables, scaler_factory=cpx.identity_scaler_factory())
    kw = dict(resolution=0.1, n_neighbors=20, graph_type="snn_jaccard", seed=0)
    types = ft.dataframe()["type"].to_list()
    balanced = ft.cluster(balance="dataset", **kw)
    assert balanced.params["balance"] == "dataset"
    assert "balance" not in ft.cluster(**kw).params
    got = balanced.label(distance_threshold=0.5).codes
    assert adjusted_rand_score(types, got) > 0.95
    with pytest.raises(KeyError):
        ft.cluster(balance="nope", **kw)


def test_prior_reweights_only_edges_between_labelled_cells() -> None:
    x = np.random.default_rng(0).normal(size=(60, 2))
    g = kneighbor_graph(x, 5, graph_type="snn_jaccard")
    before = np.array(g.es["weight"])
    codes = np.repeat([0, 1, -1], 20)
    after = np.array(_apply_prior(g, codes, 1.0).es["weight"])
    a, b = codes[np.asarray(g.get_edgelist())].T
    ratio = after / before
    np.testing.assert_allclose(ratio[(a == b) & (a >= 0)], 2)
    np.testing.assert_allclose(ratio[(a != b) & (a >= 0) & (b >= 0)], 0.5)
    np.testing.assert_allclose(ratio[(a < 0) | (b < 0)], 1)


def test_cluster_prior_pulls_towards_the_labels() -> None:
    x = np.random.default_rng(0).normal(size=(400, P))
    half = np.where(x[:, 0] > 0, "hi", "lo")
    ft = _table(x, half, 1)
    ft.add_column([None if i % 5 == 0 else v for i, v in enumerate(half)], "hint")
    kw = dict(resolution=0.4, n_neighbors=15, graph_type="snn_jaccard", seed=0)

    def score(**prior):
        codes = ft.cluster(**kw, **prior).label(distance_threshold=0.5).codes
        return adjusted_rand_score(half, codes)

    assert score(prior="hint", prior_strength=4.0) > score() + 0.2
    assert score(prior="hint", prior_strength=0.0) == score()
    with pytest.raises(ValueError, match="prior_strength"):
        ft.cluster(prior="hint", prior_strength=-1, **kw)


def test_balanced_mask_draws_equally_within_a_mask() -> None:
    ft = cpx.join_datasets(_pair(), align=cpx.Coral())
    ft.add_balanced_mask("even", based_on="odd")
    counts = ft.dataframe("even")["dataset"].value_counts()["count"].to_list()
    assert (
        counts[0]
        == counts[1]
        == min(ft.dataframe("odd")["dataset"].value_counts()["count"])
    )
    assert (
        ft.dataframe("even")["source_cell_id"]
        .is_in(ft.dataframe("odd")["source_cell_id"].implode())
        .all()
    )
    ft.add_balanced_mask("few", n_per_group=10, seed=1)
    assert ft.dataframe("few").height == 20
    space = ft.space("few")
    assert ft.cluster(space=space, n_neighbors=10, seed=0).shape[0] == ft.n_cells
    with pytest.raises(ValueError, match="by= is needed"):
        _pair()["a"].add_balanced_mask("x")
