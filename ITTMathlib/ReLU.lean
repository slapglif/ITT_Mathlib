-- ReLU Activation Function Properties
-- Proves that ReLU is 1-Lipschitz using Mathlib's real analysis framework

import ITTMathlib.Defs

namespace ITTMathlib

-- ============================================================================
-- Section 1: Basic ReLU Properties
-- ============================================================================

theorem relu_nonneg (x : ℝ) : 0 ≤ relu x := by
  unfold relu
  exact le_max_right x 0

theorem relu_of_nonneg {x : ℝ} (h : 0 ≤ x) : relu x = x := by
  unfold relu
  exact max_eq_left h

theorem relu_of_neg {x : ℝ} (h : x < 0) : relu x = 0 := by
  unfold relu
  exact max_eq_right (le_of_lt h)

theorem relu_idempotent (x : ℝ) : relu (relu x) = relu x := by
  unfold relu
  rw [max_assoc, max_self]
-- ============================================================================
-- Section 2: ReLU Monotonicity
-- ============================================================================

theorem relu_monotone : Monotone relu := by
  intro a b hab
  unfold relu
  exact max_le_max_right 0 hab

theorem relu_le_relu {x y : ℝ} (h : x ≤ y) : relu x ≤ relu y := relu_monotone h

-- ============================================================================
-- Section 3: ReLU Absolute Value Bound
-- ============================================================================

theorem relu_abs_le (x : ℝ) : |relu x| ≤ |x| := by
  unfold relu
  by_cases h : 0 ≤ x
  · rw [max_eq_left h, abs_of_nonneg h]
  · push_neg at h
    rw [max_eq_right (le_of_lt h)]
    simp
-- ============================================================================
-- Section 4: ReLU is 1-Lipschitz (Key Result)
-- ============================================================================

-- Core lemma: |max a c - max b c| ≤ |a - b|
lemma abs_max_sub_max_le_abs (a b c : ℝ) : |max a c - max b c| ≤ |a - b| := by
  by_cases ha : c ≤ a
  · by_cases hb : c ≤ b
    · simp [max_eq_left ha, max_eq_left hb]
    · push_neg at hb
      rw [max_eq_left ha, max_eq_right (le_of_lt hb)]
      rw [abs_of_nonneg (by linarith : 0 ≤ a - c)]
      rw [abs_of_nonneg (by linarith : 0 ≤ a - b)]
      linarith
  · push_neg at ha
    by_cases hb : c ≤ b
    · rw [max_eq_right (le_of_lt ha), max_eq_left hb]
      rw [abs_of_nonpos (by linarith : c - b ≤ 0)]
      rw [abs_of_nonpos (by linarith : a - b ≤ 0)]
      linarith
    · push_neg at hb
      simp [max_eq_right (le_of_lt ha), max_eq_right (le_of_lt hb)]
-- ReLU Lipschitz using dist directly
theorem relu_lipschitz_dist : ∀ x y : ℝ, dist (relu x) (relu y) ≤ dist x y := by
  intro x y
  simp [Real.dist_eq]
  unfold relu
  exact abs_max_sub_max_le_abs x y 0

-- Standard form: dist (relu x) (relu y) ≤ 1 * dist x y
theorem relu_one_lipschitz : ∀ x y : ℝ, dist (relu x) (relu y) ≤ 1 * dist x y := by
  intro x y
  simp
  exact relu_lipschitz_dist x y

-- ============================================================================
-- Section 5: ReLU on Vectors (Pi types)
-- ============================================================================

noncomputable def reluVec {n : ℕ} (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => relu (v i)

theorem reluVec_component_lipschitz {n : ℕ} (u v : Fin n → ℝ) (i : Fin n) :
    |reluVec u i - reluVec v i| ≤ |u i - v i| := by
  unfold reluVec
  exact abs_max_sub_max_le_abs (u i) (v i) 0
-- ============================================================================
-- Section 6: ReLU Error Bounds
-- ============================================================================

theorem relu_error_bound {x y : ℝ} (ε : ℝ) (h : |x - y| ≤ ε) :
    |relu x - relu y| ≤ ε := by
  calc |relu x - relu y|
    ≤ |x - y| := abs_max_sub_max_le_abs x y 0
    _ ≤ ε := h

-- ReLU satisfies contraction in output (relative to input)
lemma relu_contraction (x y : ℝ) : |relu x - relu y| ≤ |x - y| :=
  abs_max_sub_max_le_abs x y 0

end ITTMathlib