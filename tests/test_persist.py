"""Step 6: first-class DataFolio save/load (many-per-folio, namespaced)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cellpax.clustering import make_clipped_scaler
from cellpax.featuretable import FeatureTable
from cellpax.persist import list_analyses


def _built_table(n: int = 60) -> FeatureTable:
    rng = np.random.default_rng(0)
    coords = np.vstack(
        [rng.normal(0, 0.3, (n // 2, 4)), rng.normal(8, 0.3, (n // 2, 4))]
    )
    meta = pl.DataFrame(
        {
            "feature_id": [f"m{i}" for i in range(4)],
            "family": ["axon", "axon", "dend", "dend"],
        }
    )
    df = pl.DataFrame(
        {
            "cell_id": pl.Series(range(1, n + 1), dtype=pl.Int64),
            **{f"m{i}": coords[:, i] for i in range(4)},
            "region": ["L"] * (n // 2) + ["R"] * (n - n // 2),
        }
    )
    ft = FeatureTable(df, features=[f"m{i}" for i in range(4)], feature_metadata=meta)
    ft.add_mask("left", pl.col("region") == "L")
    ft.define_features("axon", family="axon")
    ft.preprocess()
    ft.embed(method="pca", n_components=2)
    ft.cluster(n_neighbors=15, n_times=3, seed=0, n_jobs=1, name="run")
    labels = ft.label("run", distance_threshold=0.5, name="subclass")
    labels.rename([f"C{i}" for i in labels.ids])
    labels.set_colors({labels.names[0]: "#1f77b4"})
    labels.set_descriptions({labels.names[0]: "the shallow one"})
    ft.attach(labels)
    return ft


def _assert_round_trip(a: FeatureTable, b: FeatureTable) -> None:
    assert b.feature_columns == a.feature_columns
    assert b.id_column == a.id_column
    assert set(b.masks) == set(a.masks)
    assert b.transforms == a.transforms
    assert set(b.collections) == set(a.collections)
    assert b.collections["axon"].columns == a.collections["axon"].columns
    # full table (features, metadata, masks, attached labels) preserved
    assert b.dataframe().sort("cell_id").equals(a.dataframe().sort("cell_id"))
    # scaled features reproduce (transforms + scaler restored)
    assert np.allclose(b.features(scaled=True), a.features(scaled=True))
    # embedding + clustering restored
    assert b.embedding(name="pca").equals(a.embedding(name="pca"))
    la = a.label("run", distance_threshold=0.5, name="subclass")
    lb = b.label("run", distance_threshold=0.5, name="subclass")
    assert np.array_equal(
        np.sort(lb.to_frame()["subclass_id"].to_numpy()),
        np.sort(la.to_frame()["subclass_id"].to_numpy()),
    )
    # attached label identities a column can't hold: colors, descriptions, mask
    before, after = a.labelset("subclass"), b.labelset("subclass")
    assert after.catalog().equals(before.catalog())
    assert after.color_map() == before.color_map() != {}
    assert after.mask == before.mask


def test_save_load_round_trip(tmp_path: Path) -> None:
    ft = _built_table()
    folio = tmp_path / "study_folio"
    ft.save(folio, "l23it")
    reloaded = FeatureTable.load(folio, "l23it")
    _assert_round_trip(ft, reloaded)


def test_many_analyses_and_user_content_coexist(tmp_path: Path) -> None:
    from datafolio import DataFolio

    folio = DataFolio(tmp_path / "shared")
    # user-added content in its own namespace
    folio.add("notes/readme", {"author": "casey", "note": "L2/3 IT analysis"})

    _built_table().save(folio, "analysis_a")
    _built_table(40).save(folio, "analysis_b")

    assert list_analyses(folio) == ["analysis_a", "analysis_b"]
    # user content is untouched and not mistaken for an analysis
    assert folio.get("notes/readme")["author"] == "casey"

    a = FeatureTable.load(folio, "analysis_a")
    b = FeatureTable.load(folio, "analysis_b")
    assert a.n_cells == 60 and b.n_cells == 40


def test_save_writes_item_descriptions(tmp_path: Path) -> None:
    from datafolio import DataFolio

    ft = _built_table()
    folio_path = tmp_path / "described"
    ft.save(folio_path, "l23it")

    folio = DataFolio(folio_path, allow_existing=True)
    table_desc = folio.data["l23it/table"].description
    assert "60 cells" in table_desc and "4 features" in table_desc

    embedding_desc = folio.data["l23it/embedding/all__pca"].description
    assert "pca" in embedding_desc and "2D" in embedding_desc

    # a clustering with runs stores the runs, not the matrix they imply
    partitions_desc = folio.data["l23it/partitions/run"].description
    assert "60 cells" in partitions_desc and "Leiden runs" in partitions_desc

    settings_desc = folio.data["l23it/settings/run"].description
    assert "resolution" in settings_desc

    manifest_desc = folio.data["l23it/manifest"].description
    assert "manifest" in manifest_desc.lower()


def test_clipped_scaler_tag_round_trips(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    df = pl.DataFrame(
        {
            "cell_id": pl.Series(range(1, 31), dtype=pl.Int64),
            "x": rng.normal(size=30),
            "y": rng.normal(size=30),
        }
    )
    ft = FeatureTable(df, features=["x", "y"], scaler_factory=make_clipped_scaler)
    ft.save(tmp_path / "f", "clip")
    reloaded = FeatureTable.load(tmp_path / "f", "clip")
    assert np.allclose(reloaded.features(scaled=True), ft.features(scaled=True))


# -- storing the runs rather than the matrix they imply -------------------------


def _run_table(n: int = 60, dim: int = 8) -> FeatureTable:
    rng = np.random.default_rng(0)
    coords = rng.normal(0, 1.0, (n, dim))
    coords[n // 2 :, :3] += 8.0
    df = pl.DataFrame(
        {
            "cell_id": pl.Series(range(1, n + 1), dtype=pl.Int64),
            **{f"m{i}": coords[:, i] for i in range(dim)},
        }
    )
    return FeatureTable(df, features=[f"m{i}" for i in range(dim)])


def test_partitions_are_stored_and_the_consensus_derived_on_load(tmp_path) -> None:
    from cellpax import load_feature_table, save_feature_table

    ft = _run_table()
    original = ft.cluster(
        graph_type=["knn", "umap_fuzzy"],
        n_neighbors=15,
        resolution=[0.3, 1.0],
        n_times=2,
        seed=0,
        n_jobs=1,
        name="run",
    )
    path = tmp_path / "f.zarr"
    save_feature_table(ft, path, name="t")

    restored = load_feature_table(path, name="t").clustering("run")
    np.testing.assert_array_equal(
        restored.partitions.labels, original.partitions.labels
    )
    np.testing.assert_array_equal(
        restored.partitions.graph_type, original.partitions.graph_type
    )
    np.testing.assert_allclose(
        restored.similarity_matrix.toarray(),
        original.similarity_matrix.toarray(),
        atol=1e-6,
    )


def test_the_stored_runs_are_far_smaller_than_the_triplet_form(tmp_path) -> None:
    """The reason for the change: a triplet table can exceed the eager-load limit.

    Triplets grow with the number of nonzero cell *pairs*, so they scale as n^2 while the
    runs scale as n x n_runs. The gap is what made a saved analysis unloadable.
    """
    from scipy.sparse import coo_matrix

    ft = _run_table()
    clus = ft.cluster(
        n_neighbors=15, resolution=[0.3, 1.0], n_times=4, seed=0, n_jobs=1
    )
    triplet_bytes = coo_matrix(clus.similarity_matrix).nnz * (8 + 8 + 4)
    partition_bytes = clus.partitions.n_cells * clus.partitions.n_runs * 4
    assert partition_bytes < triplet_bytes / 3


def test_a_version_one_triplet_clustering_still_loads(tmp_path) -> None:
    """Older folios must keep working, and come back without partitions as before."""
    from datafolio import DataFolio
    from scipy.sparse import coo_matrix

    from cellpax import load_feature_table, save_feature_table

    ft = _run_table()
    clus = ft.cluster(n_neighbors=15, n_times=2, seed=0, n_jobs=1, name="run")
    path = tmp_path / "f.zarr"
    save_feature_table(ft, path, name="t")

    # rewrite the folio in the v1 shape: triplets, no storage marker, no spaces
    folio = DataFolio(path, allow_existing=True)
    cx = coo_matrix(clus.similarity_matrix)
    folio.add(
        "t/clustering/run",
        pl.DataFrame(
            {
                "row": cx.row.astype(np.int64),
                "col": cx.col.astype(np.int64),
                "value": cx.data.astype(np.float64),
            }
        ),
        description="v1 triplets",
        overwrite=True,
    )
    manifest = folio.get("t/manifest")
    manifest["version"] = "1"
    manifest.pop("spaces", None)
    manifest["clusterings"]["run"].pop("storage", None)
    folio.add("t/manifest", manifest, overwrite=True)

    restored = load_feature_table(path, name="t").clustering("run")
    assert restored.partitions is None
    np.testing.assert_allclose(
        restored.similarity_matrix.toarray(),
        clus.similarity_matrix.toarray(),
        atol=1e-6,
    )


def test_a_clustering_without_runs_falls_back_to_the_matrix(tmp_path) -> None:
    """A reloaded v1 clustering, re-saved, has no runs to store."""
    from cellpax import load_feature_table, save_feature_table
    from cellpax.clustering import Clustering

    ft = _run_table()
    matrix = ft.cluster(n_neighbors=15, n_times=2, seed=0, n_jobs=1).similarity_matrix
    ft._clusterings["bare"] = Clustering(
        matrix, cell_ids=ft._cell_ids("all"), mask="all", normalized=True
    )
    path = tmp_path / "f.zarr"
    save_feature_table(ft, path, name="t")

    restored = load_feature_table(path, name="t").clustering("bare")
    assert restored.partitions is None
    np.testing.assert_allclose(
        restored.similarity_matrix.toarray(), matrix.toarray(), atol=1e-6
    )


# -- frozen spaces --------------------------------------------------------------


def test_a_fitted_space_is_reloaded_rather_than_refit(tmp_path) -> None:
    """The point of freezing: reapplying to a future dataset must not refit anything."""
    from cellpax import load_feature_table, save_feature_table

    ft = _run_table()
    ft.cluster(n_neighbors=15, n_times=2, seed=0, n_jobs=1, alpha=0.5, name="run")
    original = ft.space()

    path = tmp_path / "f.zarr"
    save_feature_table(ft, path, name="t")
    restored = load_feature_table(path, name="t").space()

    np.testing.assert_array_equal(restored.components_, original.components_)
    np.testing.assert_array_equal(restored.eigenvalues_, original.eigenvalues_)
    assert restored.n_components == original.n_components
    raw = ft.features()[:5]
    np.testing.assert_allclose(restored.transform(raw), original.transform(raw))


# -- the scaler tag cannot silently change preprocessing ------------------------


def test_a_configured_clipped_factory_round_trips_its_bounds(tmp_path) -> None:
    from cellpax import load_feature_table, save_feature_table
    from cellpax.clustering import clipped_scaler_factory

    for key, factory in (
        ("sigma4", clipped_scaler_factory(mode="sigma", n_sigma=4.0)),
        ("pct1", clipped_scaler_factory(1.0, 99.0)),
        ("std3", clipped_scaler_factory(mode="sigma", n_sigma=3.0, base="standard")),
    ):
        rng = np.random.default_rng(0)
        df = pl.DataFrame(
            {
                "cell_id": pl.Series(range(1, 41), dtype=pl.Int64),
                **{f"m{i}": rng.normal(size=40) for i in range(4)},
            }
        )
        ft = FeatureTable(
            df, features=[f"m{i}" for i in range(4)], scaler_factory=factory
        )
        before = ft.features(scaled=True)
        path = tmp_path / f"{key}.zarr"
        save_feature_table(ft, path, name=key)
        back = load_feature_table(path, name=key)
        np.testing.assert_allclose(before, back.features(scaled=True))


def test_identity_scaler_leaves_features_unscaled_and_round_trips(tmp_path) -> None:
    from cellpax import identity_scaler_factory, load_feature_table, save_feature_table

    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "cell_id": pl.Series(range(1, 41), dtype=pl.Int64),
            **{f"m{i}": rng.normal(3.0, 5.0, size=40) for i in range(4)},
        }
    )
    cols = [f"m{i}" for i in range(4)]
    ft = FeatureTable(df, features=cols, scaler_factory=identity_scaler_factory())
    raw = ft.features(scaled=False)
    np.testing.assert_allclose(ft.features(scaled=True), raw)
    path = tmp_path / "identity.zarr"
    save_feature_table(ft, path, name="identity")
    back = load_feature_table(path, name="identity")
    assert back._scaler_factory._cellpax_scaler_params == {"kind": "identity"}
    np.testing.assert_allclose(back.features(scaled=True), raw)


def test_an_unrecognised_scaler_factory_refuses_to_save(tmp_path) -> None:
    """It used to be recorded as "custom" and reload as plain standardisation."""
    from sklearn.preprocessing import MinMaxScaler

    from cellpax import save_feature_table

    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "cell_id": pl.Series(range(1, 21), dtype=pl.Int64),
            **{f"m{i}": rng.normal(size=20) for i in range(3)},
        }
    )
    ft = FeatureTable(
        df, features=[f"m{i}" for i in range(3)], scaler_factory=MinMaxScaler
    )
    with pytest.raises(TypeError, match="silently changing every scaled value"):
        save_feature_table(ft, tmp_path / "f.zarr", name="t")


def test_an_unknown_scaler_tag_refuses_to_load(tmp_path) -> None:
    from datafolio import DataFolio

    from cellpax import load_feature_table, save_feature_table

    ft = _run_table()
    path = tmp_path / "f.zarr"
    save_feature_table(ft, path, name="t")

    folio = DataFolio(path, allow_existing=True)
    manifest = folio.get("t/manifest")
    manifest["scaler"] = "quantile"
    folio.add("t/manifest", manifest, overwrite=True)

    with pytest.raises(ValueError, match="unknown scaler tag"):
        load_feature_table(path, name="t")


# -- swapping the scaler rule on an existing table ---------------------------------


def _outlier_table(n: int = 60) -> FeatureTable:
    """A cohort small enough for the percentile clip's breakdown, with one outlier."""
    rng = np.random.default_rng(0)
    values = rng.normal(0, 1, n)
    values[0] = 60.0
    df = pl.DataFrame(
        {
            "cell_id": pl.Series(range(1, n + 1), dtype=pl.Int64),
            "m0": values,
            "m1": rng.normal(0, 1, n),
        }
    )
    from cellpax.clustering import make_clipped_scaler

    return FeatureTable(df, features=["m0", "m1"], scaler_factory=make_clipped_scaler)


def test_set_scaler_factory_changes_the_scaled_values() -> None:
    from cellpax.clustering import clipped_scaler_factory

    ft = _outlier_table()
    percentile = ft.features(scaled=True)
    ft.set_scaler_factory(clipped_scaler_factory(mode="sigma", n_sigma=4.0))
    sigma = ft.features(scaled=True)

    # the outlier's scaled value differs between rules: percentile lets the
    # outlier stretch its own bound on a small cohort, sigma does not
    assert not np.isclose(percentile[0, 0], sigma[0, 0])
    assert abs(sigma[0, 0]) <= 4.0 + 1e-9  # clipped at the sigma bound exactly


def test_set_scaler_factory_drops_results_computed_under_the_old_rule() -> None:
    from cellpax.clustering import clipped_scaler_factory

    ft = _outlier_table()
    ft.embed(method="pca", n_components=2, name="p")
    ft.cluster(n_neighbors=10, n_times=2, n_jobs=1, name="run")

    with pytest.warns(UserWarning, match="scaler factory was swapped"):
        ft.set_scaler_factory(clipped_scaler_factory(mode="sigma", n_sigma=4.0))
    assert not ft._embeddings and not ft._clusterings and not ft._scaler_cache

    # swapping to the factory already in place is a silent no-op
    factory = ft._scaler_factory
    ft.embed(method="pca", n_components=2, name="p")
    ft.set_scaler_factory(factory)
    assert ("all", "p") in ft._embeddings


def test_using_scaler_factory_scales_temporarily_and_restores_the_outer_fits() -> None:
    from cellpax.clustering import identity_scaler_factory

    ft = _outlier_table()
    outer = ft.features(scaled=True)
    outer_scaler = ft.scaler()
    ft.embed(method="pca", n_components=2, name="p")

    with ft.using_scaler_factory(identity_scaler_factory()):
        np.testing.assert_allclose(ft.features(scaled=True), ft.features(scaled=False))
        ft.cluster(n_neighbors=10, n_times=2, n_jobs=1, name="inner")

    # the outer rule comes back with its cached fit, not a refit
    assert ft.scaler() is outer_scaler
    np.testing.assert_allclose(ft.features(scaled=True), outer)
    # results from either side of the block are left alone
    assert ("all", "p") in ft._embeddings
    assert "inner" in ft._clusterings


def test_using_scaler_factory_restores_after_an_error() -> None:
    from cellpax.clustering import identity_scaler_factory

    ft = _outlier_table()
    factory = ft._scaler_factory
    with pytest.raises(ZeroDivisionError):
        with ft.using_scaler_factory(identity_scaler_factory()):
            1 / 0
    assert ft._scaler_factory is factory and not ft._scaler_stack


def test_using_scaler_factory_refuses_save_and_swap(tmp_path) -> None:
    from cellpax.clustering import clipped_scaler_factory, identity_scaler_factory

    ft = _outlier_table()
    with ft.using_scaler_factory(identity_scaler_factory()):
        with pytest.raises(RuntimeError, match="save after the block"):
            ft.save(tmp_path / "folio", "a")
        with pytest.raises(RuntimeError, match="swap after it"):
            ft.set_scaler_factory(clipped_scaler_factory(mode="sigma"))
    ft.save(tmp_path / "folio", "a")


def test_mask_redefined_inside_using_scaler_factory_is_stale_outside() -> None:
    from cellpax.clustering import identity_scaler_factory

    ft = _outlier_table()
    ft.add_mask("sub", pl.col("cell_id") > 10)
    before = ft.scaler("sub")
    with ft.using_scaler_factory(identity_scaler_factory()):
        ft.add_mask("sub", pl.col("cell_id") > 30)
    # the set-aside fit was for the old membership, so it must not come back
    assert ft.scaler("sub") is not before
    assert ft.features("sub", scaled=True).shape[0] == 30


def test_load_with_a_scaler_override_reuses_an_existing_analysis(tmp_path) -> None:
    from cellpax.clustering import clipped_scaler_factory
    from cellpax.persist import load_feature_table

    ft = _outlier_table()
    ft.cluster(n_neighbors=10, n_times=2, n_jobs=1, name="run")
    ft.save(tmp_path / "folio", "a")

    with pytest.warns(UserWarning, match="scaler factory was swapped"):
        swapped = load_feature_table(
            tmp_path / "folio",
            "a",
            scaler_factory=clipped_scaler_factory(mode="sigma", n_sigma=4.0),
        )
    # old-scaling results dropped on the loaded table, folio untouched
    assert not swapped._clusterings
    untouched = load_feature_table(tmp_path / "folio", "a")
    assert "run" in untouched._clusterings

    # saving the swapped table persists the sigma configuration faithfully
    swapped.save(tmp_path / "folio", "b")
    back = load_feature_table(tmp_path / "folio", "b")
    assert np.allclose(back.features(scaled=True), swapped.features(scaled=True))


def test_load_defers_consensus_derivation_until_first_use(tmp_path) -> None:
    """The n×n matrix is minutes of work at scale; a load should not pay it."""
    from cellpax.persist import load_feature_table

    ft = _built_table()
    expected = ft.clustering("run").cluster_labels(0.5)
    ft.save(tmp_path / "folio", "a")

    back = load_feature_table(tmp_path / "folio", "a")
    restored = back.clustering("run")
    assert restored._matrix is None  # nothing derived at load
    assert restored.shape == ft.clustering("run").shape  # shape known without it
    back.describe()  # overview doesn't materialize
    assert restored._matrix is None

    labels = restored.cluster_labels(0.5)  # first real use derives it
    assert restored._matrix is not None
    np.testing.assert_array_equal(labels, expected)


def test_a_deferred_unnormalized_matrix_recovers_its_max_value(tmp_path) -> None:
    from cellpax.persist import load_feature_table

    ft = _built_table()
    raw = ft.cluster(
        n_neighbors=15, n_times=3, seed=0, n_jobs=1, normalize=False, name="raw"
    )
    expected_max = raw.max_value
    ft.save(tmp_path / "folio", "a")

    restored = load_feature_table(tmp_path / "folio", "a").clustering("raw")
    assert restored._matrix is None
    assert restored.max_value == expected_max  # read off the runs
    assert restored._matrix is None
    assert float(restored.similarity_matrix.max()) == expected_max


def test_persistence_batches_reads_under_a_single_pin(tmp_path, monkeypatch) -> None:
    """One staleness check per save/load, not one per item, when pinned() exists."""
    from datafolio import DataFolio

    from cellpax.persist import load_feature_table

    ft = _built_table()
    entries = {"n": 0}
    if hasattr(DataFolio, "pinned"):
        original = DataFolio.pinned

        def counting(self):
            entries["n"] += 1
            return original(self)

        monkeypatch.setattr(DataFolio, "pinned", counting)
        ft.save(tmp_path / "folio", "a")
        saves = entries["n"]
        load_feature_table(tmp_path / "folio", "a")
        loads = entries["n"] - saves
        assert saves == 1  # one pin for the whole save batch
        # one outer pin for the load, plus get_many's re-entrant join when present
        assert loads == (2 if hasattr(DataFolio, "get_many") else 1)
    else:  # older datafolio: the guard degrades to a no-op rather than an error
        ft.save(tmp_path / "folio", "a")
        assert load_feature_table(tmp_path / "folio", "a") is not None


def test_the_pin_guard_tolerates_a_folio_without_pinned() -> None:
    from contextlib import AbstractContextManager

    from cellpax.persist import _pinned

    class _Bare:
        pass

    assert isinstance(_pinned(_Bare()), AbstractContextManager)


def test_load_is_identical_with_and_without_get_many(tmp_path, monkeypatch) -> None:
    """The batch path is an optimization, never a behavior change."""
    from datafolio import DataFolio

    from cellpax.persist import load_feature_table

    ft = _built_table()
    ft.save(tmp_path / "folio", "a")

    batched = load_feature_table(tmp_path / "folio", "a")
    if hasattr(DataFolio, "get_many"):
        monkeypatch.delattr(DataFolio, "get_many")
    sequential = load_feature_table(tmp_path / "folio", "a")

    assert np.allclose(batched.features(scaled=True), sequential.features(scaled=True))
    assert batched.describe() == sequential.describe()
    np.testing.assert_array_equal(
        batched.clustering("run").cluster_labels(0.5),
        sequential.clustering("run").cluster_labels(0.5),
    )
