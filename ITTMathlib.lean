-- Intrinsic Ticket Theory: A Formal Verification of the Lottery Ticket Hypothesis
-- Built on Lean 4 + Mathlib with real analysis (ℝ, NormedSpace, LipschitzWith)
--
-- This formalizes the Lottery Ticket Hypothesis (Frankle & Carlin 2018) and extends it
-- via intrinsic dimensionality theory (Aghajanyan et al. 2020) with machine-checked proofs.
--
-- Key results:
--   • ReLU is 1-Lipschitz (using Mathlib's LipschitzWith framework)
--   • Two-layer error composition: total_error ≤ L₂ * ε₁ + ε₂
--   • Identity mask produces zero error (trivial winning ticket)
--   • Intrinsic dimension bounds are bimonotone in (ε, d)
--   • Pareto-optimal winning tickets exist at tight dimension bounds
--   • Weight perturbation bounds connect pruning magnitude to error

import ITTMathlib.Defs
import ITTMathlib.ReLU
import ITTMathlib.ErrorPropagation
import ITTMathlib.WinningTicket
