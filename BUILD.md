# Intrinsic Ticket Theory — Mathlib Build Instructions

## Prerequisites
- [elan](https://github.com/leanprover/elan) (Lean version manager)
- ~8GB free disk space (for Mathlib cache)
- Internet connection (for downloading Mathlib)

## Build Steps

```bash
# 1. Navigate to the project directory
cd ITT_Mathlib_Proofs

# 2. Fetch all dependencies (Mathlib + transitive deps)
lake update

# 3. Download precompiled Mathlib cache (CRITICAL — avoids hours of building)
lake exe cache get

# 4. Build the project
lake build
```

## Expected Build Time
- `lake exe cache get`: 5-15 minutes (downloads ~5GB of precompiled oleans)
- `lake build`: 1-5 minutes (only builds our 4 files against cached Mathlib)

## File Structure
```
ITTMathlib/
  Defs.lean              — Core types: Layer, TwoLayerNet, maskMatrix, IsWinningTicket, IntrinsicDimBound
  ReLU.lean              — ReLU properties: monotonicity, 1-Lipschitz (via LipschitzWith), bounds
  ErrorPropagation.lean  — Crown jewels: two-layer error composition, Lipschitz approximation
  WinningTicket.lean     — Existence, sparsity-error tradeoffs, Pareto optimality
ITTMathlib.lean          — Root import file
lakefile.lean            — Project config (depends on Mathlib)
lean-toolchain           — Lean 4.29.0-rc8
```

## Key Mathlib Dependencies Used
- `Mathlib.Analysis.NormedSpace.Basic` — ℝ, ‖·‖, normed spaces
- `Mathlib.Topology.MetricSpace.Lipschitz` — `LipschitzWith K f`
- `Mathlib.Data.Matrix.Basic` — `Matrix`, `Matrix.mulVec`
- `Mathlib.Data.Finset.Card` — `Finset.card`, counting
- `Mathlib.Order.Filter.Basic` — limits, filters

## Fixing Sorrys
Some proofs have `sorry` placeholders where the exact Mathlib API call was uncertain.
Each sorry has a comment explaining what's needed. Common patterns:
- Pi norm Lipschitz: use `Pi.lipschitzWith_iff` or `LipschitzWith.piLp`
- Finset cardinality: use `Finset.card_filter_le`, `Fintype.card_fin`
- Matrix norm bounds: use `Matrix.norm_mulVec_le` or manual Cauchy-Schwarz

## Toolchain
This project uses Lean 4.29.0-rc8 with the latest Mathlib4 from `leanprover-community/mathlib4.git`.
