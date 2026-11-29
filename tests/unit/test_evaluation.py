"""Tests de evaluacion temporal y metricas (P2). Metricas verificadas con calculo manual."""
import numpy as np
import pandas as pd
import pytest

from transport_ai.forecasting import evaluation as E
from transport_ai.forecasting import losses as L
from transport_ai.forecasting import rolling_origin as R
from transport_ai.forecasting.mock import generate_mock_series, mock_eval_frame


def linear_series(n=60, route="A", slope=1.0):
    d = pd.date_range("2025-01-01", periods=n)
    return pd.DataFrame({"date": d, "route_id": route, "y": slope * np.arange(1, n + 1, dtype=float)})


def frame(series, origin, model="m", err=2.0, q90_add=5.0, h=30):
    o = pd.Timestamp(origin)
    s = series.set_index("date")["y"]
    rows = []
    for k in range(1, h + 1):
        d = o + pd.Timedelta(days=k)
        y = s.get(d, np.nan)
        rows.append(dict(origin_date=o, date=d, horizon=k, route_id="A", model=model,
                         y_true=y, point=y + err if np.isfinite(y) else 0.0,
                         upper_q90=(y + err + q90_add) if np.isfinite(y) else 0.0))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- perdidas
def test_pinball_by_hand():
    assert L.pinball_loss(10, 8, 0.9) == pytest.approx(0.9 * 2)     # subestima: tau*(y-q)
    assert L.pinball_loss(8, 10, 0.9) == pytest.approx(0.1 * 2)     # sobreestima: (1-tau)*(q-y)
    assert L.pinball_loss(5, 5, 0.9) == 0
    with pytest.raises(ValueError):
        L.pinball_loss(1, 1, 1.0)


def test_pinball_minimizer_is_the_quantile():
    rng = np.random.default_rng(0)
    y = rng.exponential(10, 20000)
    grid = np.linspace(0, 60, 601)
    best = grid[np.argmin([L.pinball_loss(y, q, 0.9).mean() for q in grid])]
    assert best == pytest.approx(np.quantile(y, 0.9), abs=0.4)


def test_poisson_nll_by_hand_and_negbin_limit():
    y, lam = 3, 2.0
    assert L.poisson_nll(y, lam) == pytest.approx(2.0 - 3 * np.log(2.0) + np.log(6.0))
    # NB2 -> Poisson cuando alpha -> 0
    assert L.negbin_nll(3, 2.0, 1e-8) == pytest.approx(L.poisson_nll(3, 2.0), abs=1e-5)
    # y la varianza NB2 excede la media: dispersion > 1
    with pytest.raises(ValueError):
        L.negbin_nll(3, 2.0, 0.0)


def test_dispersion_index_poisson_vs_overdispersed():
    rng = np.random.default_rng(1)
    d = pd.date_range("2025-01-01", periods=730)
    pois = pd.DataFrame({"date": d, "route_id": "P", "y": rng.poisson(100, len(d)).astype(float)})
    nb = pd.DataFrame({"date": d, "route_id": "N", "y": rng.negative_binomial(5, 5 / 105, len(d)).astype(float)})
    di = L.dispersion_index(pd.concat([pois, nb])).groupby("route_id")["dispersion_index"].mean()
    assert 0.6 < di["P"] < 1.6 and di["N"] > 5


# ----------------------------------------------------------------- MASE
def test_mase_scale_linear_series_is_seven():
    s = linear_series()
    sc = E.compute_mase_scales(s, [pd.Timestamp("2025-02-10")], m=7)
    assert sc["mase_scale"].iloc[0] == pytest.approx(7.0)           # |y_t - y_{t-7}| = 7


def test_mase_value_by_hand():
    s = linear_series(80)
    f = frame(s, "2025-02-10", err=2.0)
    sc = E.compute_mase_scales(s, f["origin_date"].unique(), m=7)
    df = E.prepare_eval_frame(f, sc)
    t = E.compute_metrics_table(df)
    r = t[(t.route_id == "A") & (t.scope == "all") & (t.horizon_bucket == "all")].iloc[0]
    assert r.mae == pytest.approx(2.0) and r.rmse == pytest.approx(2.0)
    assert r.mase == pytest.approx(2.0 / 7.0)
    assert r.bias == pytest.approx(2.0)


def test_mase_uses_only_history_up_to_origin():
    s = linear_series(80)
    s2 = s.copy()
    s2.loc[s2["date"] > pd.Timestamp("2025-02-10"), "y"] = 1e6      # futuro "contaminado"
    o = [pd.Timestamp("2025-02-10")]
    assert E.compute_mase_scales(s, o)["mase_scale"].iloc[0] == pytest.approx(
        E.compute_mase_scales(s2, o)["mase_scale"].iloc[0])


def test_mase_constant_series_is_nan_not_inf():
    d = pd.date_range("2025-01-01", periods=60)
    s = pd.DataFrame({"date": d, "route_id": "A", "y": 10.0})
    f = frame(s, "2025-01-31", err=1.0)
    sc = E.compute_mase_scales(s, f["origin_date"].unique())
    assert np.isnan(sc["mase_scale"].iloc[0])
    t = E.compute_metrics_table(E.prepare_eval_frame(f, sc))
    r = t[(t.route_id == "A") & (t.scope == "all") & (t.horizon_bucket == "all")].iloc[0]
    assert np.isnan(r.mase) and r.n_mase_undefined == r.n and r.mae == pytest.approx(1.0)


def test_mase_scale_ignores_missing_days():
    s = linear_series(60)
    s.loc[10:12, "y"] = np.nan
    sc = E.compute_mase_scales(s, [pd.Timestamp("2025-02-20")])
    assert sc["mase_scale"].iloc[0] == pytest.approx(7.0)


def test_duplicate_series_rows_rejected():
    s = pd.concat([linear_series(), linear_series()])
    with pytest.raises(ValueError, match="duplicados"):
        E.compute_mase_scales(s, [pd.Timestamp("2025-02-10")])


# ----------------------------------------------------------------- cobertura / cruces
def test_coverage_by_hand():
    s = linear_series(80)
    f = frame(s, "2025-02-10", err=0.0, q90_add=0.0)               # q90 == y  => y <= q90 siempre
    sc = E.compute_mase_scales(s, f["origin_date"].unique())
    assert E.prepare_eval_frame(f, sc)["cov"].mean() == 1.0
    f2 = f.assign(upper_q90=f["y_true"] - 1)                        # q90 por debajo => cobertura 0
    f2["point"] = f2["upper_q90"]
    assert E.prepare_eval_frame(f2, sc)["cov"].mean() == 0.0


def test_pinball_in_table_matches_manual():
    s = linear_series(80)
    f = frame(s, "2025-02-10", err=0.0, q90_add=-3.0)               # q = y - 3 => pinball = 0.9*3
    f["point"] = f["y_true"] - 3.0
    sc = E.compute_mase_scales(s, f["origin_date"].unique())
    assert E.prepare_eval_frame(f, sc)["pin"].mean() == pytest.approx(0.9 * 3.0)


def test_quantile_crossing_detect_and_fix():
    s = linear_series(80)
    f = frame(s, "2025-02-10")
    f.loc[f.index[:4], "upper_q90"] = f.loc[f.index[:4], "point"] - 1
    assert int(E.quantile_crossing_report(f)["n_crossings"].iloc[0]) == 4
    g, n = E.fix_quantile_crossing(f)
    assert n == 4 and (g["upper_q90"] >= g["point"]).all()


def test_rows_without_truth_are_dropped_and_counted():
    s = linear_series(80)
    f = frame(s, "2025-02-10")
    f.loc[f.index[:3], "y_true"] = np.nan
    sc = E.compute_mase_scales(s, f["origin_date"].unique())
    df = E.prepare_eval_frame(f, sc)
    assert len(df) == 27 and df.attrs["rows_dropped_no_truth"] == 3


# ----------------------------------------------------------------- desgloses
def test_horizon_buckets():
    b = E.horizon_bucket([1, 7, 8, 14, 15, 30])
    assert list(b) == ["1-7", "1-7", "8-14", "8-14", "15-30", "15-30"]


def test_high_season_flag_recurring_wraps_year():
    d = pd.to_datetime(["2025-12-14", "2025-12-15", "2026-01-10", "2026-01-11", "2025-07-01"])
    f = E.flag_high_season(d, recurring=[{"start_md": "12-15", "end_md": "01-10"}])
    assert list(f) == [False, True, True, False, False]
    f2 = E.flag_high_season(d, windows=[{"start": "2025-06-30", "end": "2025-07-02"}])
    assert list(f2) == [False, False, False, False, True]


def test_same_examples_enforced():
    s = linear_series(80)
    a, b = frame(s, "2025-02-10", model="a"), frame(s, "2025-02-10", model="b")
    sc = E.compute_mase_scales(s, a["origin_date"].unique())
    ok = E.prepare_eval_frame(pd.concat([a, b]), sc)
    assert E.assert_same_examples(ok) == 30
    bad = E.prepare_eval_frame(pd.concat([a, b.iloc[:-1]]), sc)
    with pytest.raises(AssertionError):
        E.assert_same_examples(bad)


def test_metrics_table_has_all_required_cuts():
    series = generate_mock_series(end="2025-03-31", seed=1)
    origins = R.make_origins("2025-01-01", "2025-03-31", 10, 30)
    ev = mock_eval_frame(series, origins)
    res = E.evaluate(ev, series, high_season_recurring=[{"start_md": "01-01", "end_md": "01-20"}])
    t = res["metrics"]
    assert set(t["horizon_bucket"]) == {"all", "1-7", "8-14", "15-30"}
    assert set(t["scope"]) == {"all", "high_season"}
    assert {"ALL_POOLED", "ALL_MACRO"} <= set(t["route_id"])
    assert set(t["mase_weighting"]) == {"filas_iguales", "filas_agrupadas", "rutas_iguales"}
    assert set(res["horizon_curve"]["horizon"]) == set(range(1, 31))
    assert res["n_examples_per_model"] > 0


# ----------------------------------------------------------------- origen rodante
def test_make_origins_respects_test_end():
    o = R.make_origins("2024-12-31", "2025-12-31", 10, 30)
    assert o[0] == pd.Timestamp("2024-12-31")
    assert (o[-1] + pd.Timedelta(days=30)) <= pd.Timestamp("2025-12-31")
    assert (o[1] - o[0]).days == 10


def test_split_config_validates_order():
    with pytest.raises(ValueError):
        R.SplitConfig("2024-01-01", "2023-01-01", "2025-01-01")


def test_non_overlapping_origins():
    o = R.make_origins("2025-01-01", "2025-12-31", 10, 30)
    n = R.non_overlapping_origins(o, 30)
    assert all((b - a).days >= 30 for a, b in zip(n[:-1], n[1:]))
    assert (n[1] - n[0]).days == 30            # step 10 divide 30 => sin huecos


def test_harness_never_passes_future_history():
    series = generate_mock_series(end="2025-03-31", seed=2)
    seen = []

    def spy(history, ctx):
        seen.append((history["date"].max(), ctx.origin_date))
        rows = [(r, ctx.origin_date + pd.Timedelta(days=h), 1.0, 2.0)
                for r in history["route_id"].unique() for h in range(1, ctx.horizon + 1)]
        return pd.DataFrame(rows, columns=["route_id", "date", "point", "upper_q90"])

    R.rolling_origin_forecast(series, spy, R.make_origins("2025-01-01", "2025-03-31", 10, 30), 30, "spy")
    assert seen and all(hmax <= o for hmax, o in seen)


def test_harness_rejects_wrong_dates_and_wrong_count():
    series = generate_mock_series(end="2025-03-31", seed=3)
    origins = R.make_origins("2025-01-01", "2025-03-31", 10, 30)[:1]

    def shifted(history, ctx):      # empieza en el propio origen: fuga de un dia / desfase
        rows = [(r, ctx.origin_date + pd.Timedelta(days=h), 1.0, 2.0)
                for r in history["route_id"].unique() for h in range(0, ctx.horizon)]
        return pd.DataFrame(rows, columns=["route_id", "date", "point", "upper_q90"])

    def short(history, ctx):
        rows = [(r, ctx.origin_date + pd.Timedelta(days=h), 1.0, 2.0)
                for r in history["route_id"].unique() for h in range(1, ctx.horizon)]
        return pd.DataFrame(rows, columns=["route_id", "date", "point", "upper_q90"])

    with pytest.raises(ValueError, match="fuera de"):
        R.rolling_origin_forecast(series, shifted, origins, 30, "x")
    with pytest.raises(ValueError, match="exactamente"):
        R.rolling_origin_forecast(series, short, origins, 30, "x")


def test_changing_the_future_does_not_change_forecasts():
    """Prueba 'ventana futura oculta': alterar y_t para t > origen no debe cambiar el pronostico."""
    series = generate_mock_series(end="2025-03-31", seed=4)
    origins = R.make_origins("2025-01-01", "2025-03-31", 10, 30)[:1]
    a = mock_eval_frame(series, origins, models=("mock_good",))
    s2 = series.copy()
    s2.loc[s2["date"] > origins[0], "y"] *= 100
    b = mock_eval_frame(s2, origins, models=("mock_good",))
    assert np.allclose(a["point"], b["point"]) and np.allclose(a["upper_q90"], b["upper_q90"])


def test_high_season_must_be_in_test():
    o = R.make_origins("2025-02-01", "2025-04-30", 10, 30)
    with pytest.raises(ValueError, match="temporada alta"):
        R.assert_high_season_in_test(o, 30, lambda d: E.flag_high_season(d, recurring=[{"start_md": "12-15", "end_md": "12-31"}]))
    assert R.assert_high_season_in_test(
        o, 30, lambda d: E.flag_high_season(d, recurring=[{"start_md": "03-01", "end_md": "03-05"}])) > 0
