-- Error Propagation Through Neural Network Layers
-- Proves that errors compose predictably through network layers

import ITTMathlib.Defs
import ITTMathlib.ReLU
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Analysis.Normed.Lp.PiLp

namespace ITTMathlib

open scoped NNReal

-- ============================================================================
-- Section 1: Mask and Identity Properties
-- ============================================================================

def NetMask.allTrue (inp hid out : Nat) : NetMask inp hid out :=
  ⟨fun _ _ => true, fun _ _ => true⟩

theorem maskMatrix_allTrue (W : WeightMatrix out inp) :
    maskMatrix (fun _ _ => true) W = W := by
  ext i j
  simp [maskMatrix, Matrix.of_apply]

theorem maskedNetForward_allTrue (net : TwoLayerNet inp hid out) (v : Vector inp) :
    maskedNetForward net (NetMask.allTrue inp hid out) v = netForward net v := by
  unfold maskedNetForward netForward NetMask.allTrue
  simp [maskMatrix_allTrue]

-- ============================================================================
-- Section 2: Identity Mask Zero Error
-- ============================================================================

theorem identity_mask_zero_error (net : TwoLayerNet inp hid out) :
    IsWinningTicket net (NetMask.allTrue inp hid out) 0 := by
  intro v
  simp [maskedNetForward_allTrue, sub_self, norm_zero]

-- ============================================================================
-- Section 3: Winning Ticket Monotonicity in Error
-- ============================================================================

theorem winning_ticket_mono_epsilon {net : TwoLayerNet inp hid out} {nm : NetMask inp hid out}
    {ε ε' : ℝ} (h : IsWinningTicket net nm ε) (hle : ε ≤ ε') :
    IsWinningTicket net nm ε' := by
  intro v
  exact le_trans (h v) hle

-- ============================================================================
-- Section 4: Lipschitz Composition Theorems
-- ============================================================================

theorem lipschitz_approximation_compose {α β γ : Type*} [PseudoMetricSpace α]
    [PseudoMetricSpace β] [PseudoMetricSpace γ]
    (f : β → γ) (g h : α → β) (K : ℝ≥0) (ε : ℝ)
    (hf : LipschitzWith K f)
    (hgh : ∀ x, dist (g x) (h x) ≤ ε) :
    ∀ x, dist (f (g x)) (f (h x)) ≤ K * ε := by
  intro x
  calc dist (f (g x)) (f (h x))
    ≤ K * dist (g x) (h x) := hf.dist_le_mul (g x) (h x)
    _ ≤ K * ε := mul_le_mul_of_nonneg_left (hgh x) (NNReal.coe_nonneg K)

-- ============================================================================
-- Section 5: Two-Layer Error Composition (MAIN THEOREM)
-- ============================================================================

theorem two_layer_error_bound {α β γ : Type*} [PseudoMetricSpace α]
    [PseudoMetricSpace β] [PseudoMetricSpace γ]
    (f₁ f₁' : α → β) (f₂ f₂' : β → γ)
    (K₂ : ℝ≥0) (ε₁ ε₂ : ℝ)
    (hK₂ : LipschitzWith K₂ f₂)
    (h₁ : ∀ x, dist (f₁' x) (f₁ x) ≤ ε₁)
    (h₂ : ∀ y, dist (f₂' y) (f₂ y) ≤ ε₂) :
    ∀ x, dist (f₂' (f₁' x)) (f₂ (f₁ x)) ≤ K₂ * ε₁ + ε₂ := by
  intro x
  calc dist (f₂' (f₁' x)) (f₂ (f₁ x))
    ≤ dist (f₂' (f₁' x)) (f₂ (f₁' x)) + dist (f₂ (f₁' x)) (f₂ (f₁ x)) :=
      dist_triangle _ _ _
    _ ≤ ε₂ + K₂ * ε₁ := by
      apply add_le_add
      · exact h₂ (f₁' x)
      · calc dist (f₂ (f₁' x)) (f₂ (f₁ x))
          ≤ K₂ * dist (f₁' x) (f₁ x) := hK₂.dist_le_mul _ _
          _ ≤ K₂ * ε₁ := mul_le_mul_of_nonneg_left (h₁ x) (NNReal.coe_nonneg K₂)
    _ = K₂ * ε₁ + ε₂ := by ring

-- ============================================================================
-- Section 6: Lipschitz Composition
-- ============================================================================

theorem lipschitz_comp {α β γ : Type*} [PseudoMetricSpace α] [PseudoMetricSpace β]
    [PseudoMetricSpace γ]
    {K₁ K₂ : ℝ≥0} {f : β → γ} {g : α → β}
    (hf : LipschitzWith K₂ f) (hg : LipschitzWith K₁ g) :
    LipschitzWith (K₂ * K₁) (f ∘ g) :=
  hf.comp hg

-- ============================================================================
-- Section 7: ReLU Error Propagation
-- ============================================================================

theorem relu_error_propagation {ε : ℝ} (x y : ℝ) (h : dist x y ≤ ε) :
    dist (relu x) (relu y) ≤ ε := by
  calc dist (relu x) (relu y)
    ≤ dist x y := relu_lipschitz_dist x y
    _ ≤ ε := h

-- ============================================================================
-- Section 8: Trivial Intrinsic Dimension Bound
-- ============================================================================

theorem trivial_intrinsic_dim (net : TwoLayerNet inp hid out) (ε : ℝ) (hε : 0 ≤ ε) :
    IntrinsicDimBound net ε (totalParams inp hid out) := by
  refine ⟨NetMask.allTrue inp hid out, ?_, ?_⟩
  · -- activeParams ≤ totalParams
    unfold activeParams countActiveMatrix NetMask.allTrue totalParams
    simp [Finset.card_univ]
  · intro v
    rw [maskedNetForward_allTrue]
    simp [sub_self, norm_zero]
    exact hε

-- ============================================================================
-- Section 9: Intrinsic Dimension Monotonicity in Error
-- ============================================================================

theorem intrinsic_dim_mono_epsilon {net : TwoLayerNet inp hid out} {ε ε' : ℝ} {d : Nat}
    (h : IntrinsicDimBound net ε d) (hle : ε ≤ ε') :
    IntrinsicDimBound net ε' d := by
  obtain ⟨nm, hd, hw⟩ := h
  exact ⟨nm, hd, winning_ticket_mono_epsilon hw hle⟩

-- ============================================================================
-- Section 10: Winning Ticket Transitive Property
-- ============================================================================

theorem winning_ticket_transitive {net : TwoLayerNet inp hid out} {nm₁ nm₂ : NetMask inp hid out}
    {ε₁ ε₂ : ℝ} (h₁ : IsWinningTicket net nm₁ ε₁) (h₂ : IsWinningTicket net nm₂ ε₂) :
    ∀ v, ‖maskedNetForward net nm₁ v - maskedNetForward net nm₂ v‖ ≤ ε₁ + ε₂ := by
  intro v
  have key : ‖maskedNetForward net nm₁ v - maskedNetForward net nm₂ v‖ =
    dist (maskedNetForward net nm₁ v) (maskedNetForward net nm₂ v) := by
    simp [dist_eq_norm]
  rw [key]
  calc dist (maskedNetForward net nm₁ v) (maskedNetForward net nm₂ v)
    ≤ dist (maskedNetForward net nm₁ v) (netForward net v) +
      dist (netForward net v) (maskedNetForward net nm₂ v) :=
      dist_triangle _ _ _
    _ ≤ ε₁ + ε₂ := by
      apply add_le_add
      · rw [dist_eq_norm]; exact h₁ v
      · rw [dist_comm, dist_eq_norm]; exact h₂ v

-- ============================================================================
-- Section 11: Zero Error Characterization
-- ============================================================================

theorem zero_winning_ticket_iff_identical (net : TwoLayerNet inp hid out) (nm : NetMask inp hid out) :
    IsWinningTicket net nm 0 ↔ ∀ v, maskedNetForward net nm v = netForward net v := by
  constructor
  · intro h v
    have h' := h v
    have hnn := norm_nonneg (maskedNetForward net nm v - netForward net v)
    have heq := le_antisymm h' hnn
    rwa [norm_eq_zero, sub_eq_zero] at heq
  · intro h v
    simp [h v, sub_self, norm_zero]

end ITTMathlib