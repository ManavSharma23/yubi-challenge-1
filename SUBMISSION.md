Submission Header: Problem 1 — High-Precision Bond Pricing Engine
Candidate Name: Manav Sharma
Institution & Roll Identifier: VIT Bhopal | 23BCE11002
GitHub Repository Link: https://github.com/ManavSharma23/yubi-challenge-1.git
Target Commit Hash: [Exact 7-to-40 Character Git Commit SHA]

## 1. Problem Definition
Construct a deterministic, stateless, high-throughput bond pricing engine capable of parsing complex term-sheet conventions, holiday calendars, day-count fractions, multi-period cash-flow schedules, yield/discount curves, and price elasticity of demand without sacrificing numerical accuracy or reproducibility under unseen stress workloads.

## 2. Solution Approach with Use Case
**User Flow:** (1) Submit a portfolio JSON (`BondTermSheet`, `MarketSnapshot`, `ElasticityParams`) via `make run` or `python -m src.engine.cli`; (2) Validate domain invariants with Pydantic v2 and typed exceptions; (3) Generate business-day-adjusted schedules and exact day-count fractions; (4) Compute dirty/clean prices, accrued interest, YTM, Z-spread, duration/convexity, and elasticity-adjusted clearing prices; (5) Emit structured JSON valuations and p50/p95/p99 latency telemetry.

**Trade-Off & Rationale:** Baseline convention-driven valuation is strictly isolated from the analytical price-elasticity layer so core instrument pricing remains 100% deterministic and auditable while still surfacing market-clearing sensitivity.

## 3. User Interface Design
The engine exposes a single-command CLI (`python -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark --stress-n 10000`). Inputs are validated against strict Pydantic v2 schemas (`PortfolioInputSchema`), and outputs emit per-bond valuation records (`dirty_price`, `accrued_interest`, `clean_price`, `ytm`, `z_spread`, `macaulay_duration`, `modified_duration`, `convexity`, `dv01`, `demanded_quantity`, `clearing_price`, `yield_elasticity`) alongside environment and latency telemetry.

## 4. System Architecture & Technical Approach
- **Formulation:** Exact `datetime.date` year fractions ($\tau$), piecewise log-linear discount-factor interpolation ($DF(t) > 0$, flat zero-rate extrapolation beyond the last tenor), present-value discounting ($P_{\text{dirty}} = \sum CF_i \cdot DF(t_i)$), clean/accrued decomposition ($P_{\text{clean}} = P_{\text{dirty}} - AI$), bracketed Brent root-finding (`scipy.optimize.brentq` on $[-0.50, 2.00]$, residual $< 10^{-8}$) for YTM/Z-spread, flat-reference-rate FRN coupons, and constant-elasticity demand $Q(P) = Q_0 (P/P_0)^{-\varepsilon}$ ($\varepsilon > 0$) with clearing price $P_{\text{clear}} = P_0 (Q_{\text{target}}/Q_0)^{-1/\varepsilon}$ and first-order duration-approximated yield elasticity $\eta_y \approx +\varepsilon D_{\text{mod}} y$.
- **Primitives:** Frozen `@dataclass(frozen=True)` models for thread-safe immutability, `@lru_cache` memoization for schedules and curves, and vectorized NumPy `einsum` batch discounting.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** `Dirty == Clean + Accrued` within $10^{-12}$; zero accrued interest on coupon payment dates; ACT/365F par bonds price within $0.01$ of $100$; strict price-yield monotonicity for positive cash flows; $DF(t) \in (0, 1]$ for non-negative rates; byte-identical deterministic replayability; per-bond valuation errors are reported without aborting the batch; zero shared mutable state.
- **Edge Cases Tested:** Leap years (Feb 29), month-end clamping (Jan 31 $\to$ Feb 28/29), `Modified Following` month-boundary reversals, short/long stubs, zero-coupon/amortizing/step-up/floating bonds, and 10,000-bond batch parity.

## 6. Empirical Benchmarks & Performance Metrics
Measured via `make bench` on macOS (`Darwin 25.6.0`, `Apple M1`, 8-core, `8.0 GB RAM`), Python `3.11.9`, `numpy==1.26.4`, `scipy==1.13.1`, after 1 warmup iteration across `N = 100 / 1,000 / 10,000` distinct generated bond term sheets (varying coupon rate and maturity):
- **Full Pipeline (`N = 100`):** `19.63 ms` (`5,095.03 bonds/sec`, `p50 = 0.1941 ms`, `p95 = 0.2096 ms`, `p99 = 0.2656 ms`).
- **Full Pipeline (`N = 1,000`):** `198.07 ms` (`5,048.69 bonds/sec`, `p50 = 0.1950 ms`, `p95 = 0.2163 ms`, `p99 = 0.2695 ms`).
- **Full Pipeline (`N = 10,000`):** `2,915.74 ms` (`3,429.66 bonds/sec`, `p50 = 0.2891 ms`, `p95 = 0.3576 ms`, `p99 = 0.4465 ms`).
- **Vectorized NumPy Batch (`N = 10,000`):** `1.5270 ms` (`6,548,788.29 bonds/sec`) with $< 10^{-10}$ parity against the scalar pricer.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** LRU-caching immutable schedules/curves trades bounded memory for microsecond lookup speed; Python + NumPy prioritizes auditability and rapid live-defense adaptability over C++/Rust binary ceilings.
- **10x Scale Bottlenecks & Remediation:** At 10x unique instrument count or curve ticks, Python JSON deserialization, GIL single-process execution, and LRU cache misses/eviction thrashing once unique term sheets exceed `maxsize=4096` dominate. Remediate via `ProcessPoolExecutor` sharding across cores, larger/tiered schedule caches, and columnar Apache Arrow/Parquet batch ingestion.

## 8. AI Assistance Audit Log (Mandatory)
- **AI Tools Used:** Antigravity (Gemini), Claude (review).
- **Bug Diagnosis & Fix:** In `src/curves/interpolator.py`, `np.interp` on `log_dfs` clamped the final discount factor flat for maturities beyond `tenors[-1]`, causing a 30-year 5% bond on a 10-year 5% curve to price at `160.16` instead of `~99` (identified during Claude's review). Fixed by holding `rates[-1]` flat for `t > tenors[-1]` and verified with `test_curve_extrapolation_beyond_last_tenor`.
