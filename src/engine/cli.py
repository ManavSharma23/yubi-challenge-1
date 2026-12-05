"""Single-command CLI entrypoint for bond portfolio valuation and benchmarking."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
from typing import List, Tuple

from pydantic import BaseModel, ConfigDict, Field

from src.engine.batch_runner import run_batch
from src.models.market import (
    CompoundingConvention,
    CurveNode,
    ElasticityParams,
    InterpolationMethod,
    MarketSnapshot,
)
from src.models.term_sheet import (
    BondTermSheet,
    CouponType,
    DayCount,
    RollRule,
    StubType,
)


class CurveNodeSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenor_years: float
    zero_rate: float


class MarketSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valuation_date: date
    curve_nodes: List[CurveNodeSchema]
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF
    reference_rate: float = 0.04


class ElasticitySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    p0: float = 100.0
    q0: float = 1000.0
    target_qty: float = 1000.0
    epsilon: float = 1.5


class BondSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bond_id: str
    issue_date: date
    maturity_date: date
    face_value: float = 100.0
    coupon_rate: float = 0.0
    coupon_frequency: int = 2
    day_count: DayCount = DayCount.ACT_365F
    roll_rule: RollRule = RollRule.MODIFIED_FOLLOWING
    coupon_type: CouponType = CouponType.FIXED
    stub_type: StubType = StubType.SHORT_FRONT
    calendar_name: str = "DEFAULT"
    amortization_pct: float = 0.0
    spread: float = 0.0
    step_up_schedule: List[Tuple[date, float]] = Field(default_factory=list)


class PortfolioInputSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    market: MarketSchema
    elasticity: ElasticitySchema = Field(default_factory=ElasticitySchema)
    bonds: List[BondSchema]


def load_portfolio(path: Path) -> Tuple[List[BondTermSheet], MarketSnapshot, ElasticityParams]:
    """Parse and strictly validate portfolio JSON via Pydantic v2."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    parsed = PortfolioInputSchema.model_validate(raw)

    market = MarketSnapshot(
        valuation_date=parsed.market.valuation_date,
        curve_nodes=tuple(
            CurveNode(tenor_years=n.tenor_years, zero_rate=n.zero_rate)
            for n in parsed.market.curve_nodes
        ),
        compounding=parsed.market.compounding,
        interpolation=parsed.market.interpolation,
        reference_rate=parsed.market.reference_rate,
    )
    elasticity = ElasticityParams(
        p0=parsed.elasticity.p0,
        q0=parsed.elasticity.q0,
        target_qty=parsed.elasticity.target_qty,
        epsilon=parsed.elasticity.epsilon,
    )
    bonds = [
        BondTermSheet(
            bond_id=b.bond_id,
            issue_date=b.issue_date,
            maturity_date=b.maturity_date,
            face_value=b.face_value,
            coupon_rate=b.coupon_rate,
            coupon_frequency=b.coupon_frequency,
            day_count=b.day_count,
            roll_rule=b.roll_rule,
            coupon_type=b.coupon_type,
            stub_type=b.stub_type,
            calendar_name=b.calendar_name,
            amortization_pct=b.amortization_pct,
            spread=b.spread,
            step_up_schedule=tuple(b.step_up_schedule),
        )
        for b in parsed.bonds
    ]
    return bonds, market, elasticity


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Yubi Problem 1: High-Precision Bond Pricing & Elasticity Engine"
    )
    parser.add_argument("--input", required=True, type=Path, help="Input portfolio JSON path")
    parser.add_argument("--output", required=True, type=Path, help="Output report JSON path")
    parser.add_argument("--benchmark", action="store_true", help="Print latency telemetry")
    parser.add_argument(
        "--stress-n",
        type=int,
        default=0,
        help="Optional vectorized batch stress test size (e.g., 10000)",
    )
    parser.add_argument(
        "--full-bench",
        action="store_true",
        help="Run full-pipeline benchmark matrix across N=100, 1000, 10000 bonds",
    )
    args = parser.parse_args(argv)

    bonds, market, elasticity = load_portfolio(args.input)
    report = run_batch(
        bonds=bonds,
        market=market,
        elasticity=elasticity,
        warmup_runs=1,
        stress_n=args.stress_n,
    )

    if args.full_bench and bonds:
        from dataclasses import replace
        from datetime import timedelta
        matrix = {}
        for n in (100, 1000, 10000):
            batch = [
                replace(
                    bonds[i % len(bonds)],
                    bond_id=f"{bonds[i % len(bonds)].bond_id}-{i}",
                    coupon_rate=round(0.02 + (i % 80) * 0.001, 4),
                    maturity_date=bonds[i % len(bonds)].maturity_date + timedelta(days=(i % 365)),
                )
                for i in range(n)
            ]
            matrix[str(n)] = run_batch(batch, market, elasticity, warmup_runs=1)["telemetry"]
        report["telemetry"]["full_pipeline_matrix"] = matrix

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.benchmark:
        print(json.dumps(report["telemetry"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
