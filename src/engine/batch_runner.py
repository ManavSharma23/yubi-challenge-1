"""Portfolio batch execution, warmup, and p50/p95/p99 latency telemetry."""

from __future__ import annotations

import os
import platform
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.curves.interpolator import YieldCurve, build_curve
from src.elasticity.demand import evaluate_elasticity
from src.models.errors import BondEngineError
from src.models.market import ElasticityParams, MarketSnapshot
from src.models.term_sheet import BondTermSheet
from src.pricing.pricer import (
    compute_accrued_interest,
    extract_future_cash_flows,
    price_batch_vectorized,
    price_cash_flows,
)
from src.pricing.risk import compute_risk_metrics
from src.pricing.solvers import solve_ytm, solve_z_spread
from src.schedules.generator import generate_schedule


def valuate_single_bond(
    term_sheet: BondTermSheet,
    market: MarketSnapshot,
    elasticity: ElasticityParams,
    curve: Optional[YieldCurve] = None,
    include_z_spread: bool = True,
) -> Dict[str, Any]:
    """Run the full 5-stage deterministic valuation pipeline for one bond."""
    yc = curve if curve is not None else build_curve(market)
    schedule = generate_schedule(term_sheet, reference_rate=market.reference_rate)
    cfs, times = extract_future_cash_flows(term_sheet, schedule, market.valuation_date)
    if not np.any(cfs > 0.0):
        return {
            "bond_id": term_sheet.bond_id,
            "status": "MATURED",
            "dirty_price": 0.0,
            "accrued_interest": 0.0,
            "clean_price": 0.0,
            "ytm": 0.0,
            "z_spread": 0.0,
            "macaulay_duration": 0.0,
            "modified_duration": 0.0,
            "convexity": 0.0,
            "dv01": 0.0,
            "demanded_quantity": 0.0,
            "clearing_price": 0.0,
            "yield_elasticity": 0.0,
        }
    dfs = yc.discount_factors(times)
    accrued = compute_accrued_interest(term_sheet, schedule, market.valuation_date)
    prices = price_cash_flows(cfs, dfs, accrued, face_value=term_sheet.face_value)

    ytm = solve_ytm(
        cfs,
        times,
        prices["dirty_price"],
        freq=term_sheet.coupon_frequency,
        face_value=term_sheet.face_value,
    )
    z_spread = (
        solve_z_spread(
            cfs,
            times,
            yc,
            prices["dirty_price"],
            face_value=term_sheet.face_value,
        )
        if include_z_spread
        else 0.0
    )
    risk = compute_risk_metrics(
        cfs,
        times,
        prices["dirty_price"],
        ytm=ytm,
        freq=term_sheet.coupon_frequency,
        face_value=term_sheet.face_value,
    )
    elast = evaluate_elasticity(
        clean_price=prices["clean_price"],
        params=elasticity,
        modified_duration=risk["modified_duration"],
        ytm=ytm,
    )

    return {
        "bond_id": term_sheet.bond_id,
        "dirty_price": round(prices["dirty_price"], 8),
        "accrued_interest": round(prices["accrued_interest"], 8),
        "clean_price": round(prices["clean_price"], 8),
        "ytm": round(ytm, 10),
        "z_spread": round(z_spread, 10),
        "macaulay_duration": round(risk["macaulay_duration"], 8),
        "modified_duration": round(risk["modified_duration"], 8),
        "convexity": round(risk["convexity"], 8),
        "dv01": round(risk["dv01"], 8),
        "demanded_quantity": round(elast["demanded_quantity"], 6),
        "clearing_price": round(elast["clearing_price"], 8),
        "yield_elasticity": round(elast["yield_elasticity"], 8),
    }


def _prepare_padded_batch(
    bonds: Sequence[BondTermSheet],
    market: MarketSnapshot,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare padded (N, M) NumPy matrices for vectorized batch pricing."""
    n = len(bonds)
    schedules = [generate_schedule(b, reference_rate=market.reference_rate) for b in bonds]
    extracted = [
        extract_future_cash_flows(b, sched, market.valuation_date)
        for b, sched in zip(bonds, schedules)
    ]
    max_len = max((cfs.size for cfs, _ in extracted), default=1)

    cf_mat = np.zeros((n, max_len), dtype=np.float64)
    time_mat = np.zeros((n, max_len), dtype=np.float64)
    accrued_arr = np.zeros(n, dtype=np.float64)
    face_arr = np.zeros(n, dtype=np.float64)

    for i, (b, sched, (cfs, times)) in enumerate(zip(bonds, schedules, extracted)):
        m = cfs.size
        if m > 0:
            cf_mat[i, :m] = cfs
            time_mat[i, :m] = times
        accrued_arr[i] = compute_accrued_interest(b, sched, market.valuation_date)
        face_arr[i] = b.face_value

    return cf_mat, time_mat, accrued_arr, face_arr


def run_batch(
    bonds: Sequence[BondTermSheet],
    market: MarketSnapshot,
    elasticity: ElasticityParams,
    warmup_runs: int = 1,
    stress_n: int = 0,
) -> Dict[str, Any]:
    """Execute portfolio valuation and optional vectorized batch stress benchmark."""
    curve = build_curve(market)

    # Warmup
    for _ in range(warmup_runs):
        for b in bonds:
            try:
                valuate_single_bond(b, market, elasticity, curve=curve)
            except BondEngineError:
                # Warmup failures are reported for that bond in the timed pass below.
                continue

    # Timed per-bond full valuation
    latencies_ms: List[float] = []
    results: List[Dict[str, Any]] = []
    t_total_start = time.perf_counter()
    for b in bonds:
        t0 = time.perf_counter()
        try:
            res = valuate_single_bond(b, market, elasticity, curve=curve)
        except BondEngineError as exc:
            res = {"bond_id": b.bond_id, "status": "ERROR", "error": str(exc)}
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        results.append(res)
    t_total_end = time.perf_counter()

    total_ms = (t_total_end - t_total_start) * 1000.0
    lat_arr = np.array(latencies_ms, dtype=np.float64) if latencies_ms else np.array([0.0])

    telemetry: Dict[str, Any] = {
        "portfolio_size": len(bonds),
        "total_time_ms": round(total_ms, 4),
        "throughput_bonds_per_sec": round(len(bonds) / max(total_ms / 1000.0, 1e-9), 2),
        "p50_latency_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "p99_latency_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "environment": {
            "python_version": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
    }

    if stress_n > 0 and bonds:
        stress_bonds = [bonds[i % len(bonds)] for i in range(stress_n)]
        cf_mat, time_mat, accrued_arr, face_arr = _prepare_padded_batch(stress_bonds, market)
        # Warmup vectorized kernel
        price_batch_vectorized(cf_mat, time_mat, accrued_arr, face_arr, curve)

        t_vec_start = time.perf_counter()
        price_batch_vectorized(cf_mat, time_mat, accrued_arr, face_arr, curve)
        t_vec_end = time.perf_counter()
        vec_ms = (t_vec_end - t_vec_start) * 1000.0
        telemetry["vectorized_stress"] = {
            "stress_n": stress_n,
            "vectorized_batch_ms": round(vec_ms, 4),
            "vectorized_throughput_bonds_per_sec": round(
                stress_n / max(vec_ms / 1000.0, 1e-9), 2
            ),
        }

    return {
        "valuation_date": market.valuation_date.isoformat(),
        "telemetry": telemetry,
        "valuations": results,
    }
