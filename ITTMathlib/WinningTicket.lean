-- Winning Tickets, Pruning, and Intrinsic Dimension Framework
-- Formalizes the core theorems about ticket existence, sparsity-error tradeoffs,
-- and the intrinsic dimension bound framework for neural network pruning

import ITTMathlib.Defs
import ITTMathlib.ReLU

namespace ITTMathlib

-- ============================================================================
-- Section 1: Sparsity Counting Theorems
-- ============================================================================

-- Lemma: countActiveMatrix is bounded by total entries
lemma countActiveMatrix_le_total (mask : MatrixMask m n) :
    countActiveMatrix mask ≤ m * n := by
  unfold countActiveMatrix
  have h : (Finset.univ.product Finset.univ : Finset (Fin m × Fin n)).card = m * n := by
    simp [Finset.card_univ]
  rw [← h]
  exact Finset.card_filter_le _ _

-- Theorem: active parameters in a network mask are bounded by total parameters
theorem activeParams_le_totalParams (nm : NetMask inp hid out) :
    activeParams nm ≤ totalParams inp hid out := by
  unfold activeParams totalParams
  have h1 : countActiveMatrix nm.mask1 ≤ hid * inp :=
    countActiveMatrix_le_total nm.mask1
  have h2 : countActiveMatrix nm.mask2 ≤ out * hid :=
    countActiveMatrix_le_total nm.mask2
  omega

-- Corollary: The identity mask (all entries active) achieves totalParams
theorem identity_mask_full_params (inp hid out : Nat) :
    ∃ nm : NetMask inp hid out, activeParams nm = totalParams inp hid out := by
  use ⟨fun _ _ => true, fun _ _ => true⟩
  unfold activeParams totalParams countActiveMatrix
  simp [Finset.card_univ]

-- ============================================================================
-- Section 2: Winning Ticket Monotonicity in Error Bound
-- ============================================================================

-- Lemma: If a mask wins with error ε₁, it wins with any larger error ε₂ ≥ ε₁
theorem winning_ticket_mono {net : TwoLayerNet inp hid out} {nm : NetMask inp hid out}
    {ε₁ ε₂ : ℝ} (h : IsWinningTicket net nm ε₁) (hle : ε₁ ≤ ε₂) :
    IsWinningTicket net nm ε₂ :=
  fun v => le_trans (h v) hle

-- Corollary: Winning tickets form upward-closed sets in error space
theorem winning_ticket_upward_closed {net : TwoLayerNet inp hid out} {nm : NetMask inp hid out}
    (ε : ℝ) :
    ∀ ε', ε ≤ ε' → (IsWinningTicket net nm ε → IsWinningTicket net nm ε') :=
  fun _ hle h => winning_ticket_mono h hle

-- ============================================================================
-- Section 3: Intrinsic Dimension Bound Monotonicity
-- ============================================================================

-- Theorem: Intrinsic dimension bound is monotone in allowed sparsity d
theorem intrinsic_dim_mono_d {net : TwoLayerNet inp hid out} {ε : ℝ} {d d' : Nat}
    (h : IntrinsicDimBound net ε d) (hle : d ≤ d') :
    IntrinsicDimBound net ε d' := by
  obtain ⟨nm, hd, hw⟩ := h
  exact ⟨nm, Nat.le_trans hd hle, hw⟩

-- Theorem: Intrinsic dimension bound is monotone in error tolerance ε
theorem intrinsic_dim_mono_eps {net : TwoLayerNet inp hid out} {ε ε' : ℝ} {d : Nat}
    (h : IntrinsicDimBound net ε d) (hle : ε ≤ ε') :
    IntrinsicDimBound net ε' d := by
  obtain ⟨nm, hd, hw⟩ := h
  exact ⟨nm, hd, winning_ticket_mono hw hle⟩

-- Corollary: The intrinsic dimension function is bimonotone
theorem intrinsic_dim_bimonotone {net : TwoLayerNet inp hid out} {ε ε' : ℝ} {d d' : Nat}
    (h : IntrinsicDimBound net ε d) (hε : ε ≤ ε') (hd : d ≤ d') :
    IntrinsicDimBound net ε' d' :=
  intrinsic_dim_mono_d (intrinsic_dim_mono_eps h hε) hd

-- ============================================================================
-- Section 4: Existence of Trivial Winning Ticket (Full Network)
-- ============================================================================

-- Helper: maskMatrix with all-true mask equals original
private theorem maskMatrix_allTrue' (W : WeightMatrix out inp) :
    maskMatrix (fun _ _ => true) W = W := by
  ext i j
  simp [maskMatrix, Matrix.of_apply]

-- Lemma: Masking nothing (identity mask) produces zero error
theorem identity_mask_eq (net : TwoLayerNet inp hid out) (v : Vector inp) :
    maskedNetForward net ⟨fun _ _ => true, fun _ _ => true⟩ v = netForward net v := by
  unfold maskedNetForward netForward
  simp [maskMatrix_allTrue']

-- Theorem: Every network has a trivial winning ticket with all parameters
theorem full_network_is_winning_ticket (net : TwoLayerNet inp hid out) (ε : ℝ) (hε : 0 ≤ ε) :
    IsWinningTicket net ⟨fun _ _ => true, fun _ _ => true⟩ ε := by
  intro v
  rw [identity_mask_eq]
  simp
  exact hε

-- Theorem: Full network achieves intrinsic dimension bound at totalParams
theorem full_network_bound (net : TwoLayerNet inp hid out) (ε : ℝ) (hε : 0 ≤ ε) :
    IntrinsicDimBound net ε (totalParams inp hid out) := by
  use ⟨fun _ _ => true, fun _ _ => true⟩
  constructor
  · unfold activeParams totalParams countActiveMatrix
    simp [Finset.card_univ]
  · exact full_network_is_winning_ticket net ε hε

-- ============================================================================
-- Section 5: Pareto Optimality and Tight Intrinsic Dimension
-- ============================================================================

theorem intrinsic_dim_tight {net : TwoLayerNet inp hid out} {ε : ℝ} {d : Nat}
    (h : IntrinsicDimBound net ε d)
    (hmin : ∀ nm : NetMask inp hid out, IsWinningTicket net nm ε → d ≤ activeParams nm) :
    ∃ nm : NetMask inp hid out, IsWinningTicket net nm ε ∧ activeParams nm = d := by
  obtain ⟨nm, hle, hwt⟩ := h
  use nm
  exact ⟨hwt, Nat.le_antisymm hle (hmin nm hwt)⟩

-- Corollary: Pareto frontier characterization
def pareto_optimal (net : TwoLayerNet inp hid out) (nm : NetMask inp hid out)
    (ε : ℝ) : Prop :=
  IsWinningTicket net nm ε ∧
  ¬∃ nm' : NetMask inp hid out,
    activeParams nm' < activeParams nm ∧ IsWinningTicket net nm' ε

-- ============================================================================
-- Section 6: Mask Subset Ordering
-- ============================================================================

def maskSubset (m₁ m₂ : Fin m → Fin n → Bool) : Prop :=
  ∀ i j, m₁ i j = true → m₂ i j = true

theorem submask_activeParams_le {m₁ m₂ : Fin m → Fin n → Bool} (h : maskSubset m₁ m₂) :
    countActiveMatrix m₁ ≤ countActiveMatrix m₂ := by
  unfold countActiveMatrix
  apply Finset.card_le_card
  intro ⟨i, j⟩ hmem
  simp only [Finset.mem_filter] at hmem ⊢
  exact ⟨Finset.mem_product.mpr ⟨Finset.mem_univ _, Finset.mem_univ _⟩, h i j hmem.2⟩

theorem submask_sparser {nm₁ nm₂ : NetMask inp hid out}
    (h1 : maskSubset nm₁.mask1 nm₂.mask1)
    (h2 : maskSubset nm₁.mask2 nm₂.mask2) :
    activeParams nm₁ ≤ activeParams nm₂ := by
  unfold activeParams
  apply Nat.add_le_add
  · exact submask_activeParams_le h1
  · exact submask_activeParams_le h2

-- ============================================================================
-- Section 7: Intrinsic Dimension Framework Consistency
-- ============================================================================

theorem intrinsic_dim_frame_consistent {net : TwoLayerNet inp hid out} {d d' : Nat} {ε ε' : ℝ}
    (h : IntrinsicDimBound net ε d) (hd : d ≤ d') (hε : ε ≤ ε') :
    IntrinsicDimBound net ε' d' :=
  intrinsic_dim_bimonotone h hε hd

theorem intrinsic_dim_staircase {net : TwoLayerNet inp hid out} {d d' : Nat} {ε : ℝ}
    (h : IntrinsicDimBound net ε d) (hd : d ≤ d') :
    IntrinsicDimBound net ε d' :=
  intrinsic_dim_mono_d h hd

theorem intrinsic_dim_full_recovery (net : TwoLayerNet inp hid out) (ε : ℝ) (hε : 0 ≤ ε) :
    IntrinsicDimBound net ε (totalParams inp hid out) :=
  full_network_bound net ε hε

-- ============================================================================
-- Section 8: Error-Free Recovery at Full Dimension
-- ============================================================================

theorem zero_error_at_full_dimension (net : TwoLayerNet inp hid out) :
    IntrinsicDimBound net 0 (totalParams inp hid out) := by
  exact full_network_bound net 0 (le_refl 0)

theorem winning_ticket_zero_error_exact {net : TwoLayerNet inp hid out}
    {nm : NetMask inp hid out} (h : IsWinningTicket net nm 0) (v : Vector inp) :
    maskedNetForward net nm v = netForward net v := by
  have h' := h v
  rw [show (0 : ℝ) = 0 from rfl] at h'
  have := le_antisymm h' (norm_nonneg _)
  rwa [norm_eq_zero, sub_eq_zero] at this

-- ============================================================================
-- Section 9: Comparison Operators on Masks
-- ============================================================================

theorem maskSubset_trans {m₁ m₂ m₃ : Fin m → Fin n → Bool}
    (h12 : maskSubset m₁ m₂) (h23 : maskSubset m₂ m₃) :
    maskSubset m₁ m₃ := fun i j h =>
  h23 i j (h12 i j h)

theorem maskSubset_refl (m : Fin m → Fin n → Bool) : maskSubset m m :=
  fun _ _ h => h

theorem maskSubset_antisymm {m₁ m₂ : Fin m → Fin n → Bool}
    (h12 : maskSubset m₁ m₂) (h21 : maskSubset m₂ m₁) :
    m₁ = m₂ := by
  ext i j
  by_cases h : m₁ i j = true
  · rw [h, h12 i j h]
  · simp only [Bool.not_eq_true] at h
    by_cases h' : m₂ i j = true
    · exact absurd (h21 i j h') (by simp [h])
    · simp only [Bool.not_eq_true] at h'
      rw [h, h']

-- ============================================================================
-- Section 10: Summary and Main Results
-- ============================================================================

theorem winning_ticket_exists (net : TwoLayerNet inp hid out) (ε : ℝ) (hε : 0 ≤ ε) :
    ∃ nm : NetMask inp hid out, IsWinningTicket net nm ε ∧ activeParams nm ≤ totalParams inp hid out := by
  use ⟨fun _ _ => true, fun _ _ => true⟩
  exact ⟨full_network_is_winning_ticket net ε hε, activeParams_le_totalParams _⟩

end ITTMathlib
