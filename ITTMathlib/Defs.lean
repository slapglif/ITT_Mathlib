-- Intrinsic Ticket Theory Formalization
-- Using Mathlib for real analysis, normed spaces, and matrix operations

import Mathlib.Analysis.NormedSpace.Basic
import Mathlib.Analysis.NormedSpace.PiLp
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Data.Matrix.Basic
import Mathlib.Analysis.SpecificLimits.Basic

namespace ITTMathlib

-- ============================================================================
-- Section 1: Vector and Matrix Types
-- ============================================================================

-- We use Fin n → ℝ for n-dimensional vectors (with canonical norm from Pi instance)
def Vector (n : Nat) := Fin n → ℝ

-- Matrix type from Mathlib: rows × cols
def WeightMatrix (m n : Nat) := Matrix (Fin m) (Fin n) ℝ

-- L2 norm is inherited from PiLp 2 instance on Pi types
-- For a vector v : Fin n → ℝ, ‖v‖ refers to the L2 norm by default

-- ============================================================================
-- Section 2: Neural Network Layer
-- ============================================================================

-- A layer consists of weight matrix and bias vector
structure Layer (inp out : Nat) where
  weights : WeightMatrix out inp
  bias : Vector out

-- ReLU activation function
noncomputable def relu (x : ℝ) : ℝ := max x 0

-- Forward pass through a single layer with ReLU activation
noncomputable def layerForward (l : Layer inp out) (v : Vector inp) : Vector out :=
  fun i => relu (l.weights.mulVec v i + l.bias i)

-- Linear (unactivated) forward pass for output layer
noncomputable def layerForwardLinear (l : Layer inp out) (v : Vector inp) : Vector out :=
  fun i => l.weights.mulVec v i + l.bias i

-- ============================================================================
-- Section 3: Two-Layer Network
-- ============================================================================

-- A two-layer network: input → hidden → output
structure TwoLayerNet (inp hid out : Nat) where
  layer1 : Layer inp hid
  layer2 : Layer hid out

-- Forward pass through the entire network
-- Layer 1: applies ReLU, Layer 2: linear output
noncomputable def netForward (net : TwoLayerNet inp hid out) (v : Vector inp) : Vector out :=
  let hidden := layerForward net.layer1 v
  layerForwardLinear net.layer2 hidden

-- ============================================================================
-- Section 4: Masking and Pruning
-- ============================================================================

-- A mask is a matrix of booleans indicating which entries are active
def MatrixMask (m n : Nat) := Fin m → Fin n → Bool

-- Apply a mask to a matrix: zero out masked entries
noncomputable def maskMatrix (mask : MatrixMask out inp) (W : WeightMatrix out inp) :
    WeightMatrix out inp :=
  Matrix.of fun i j => if mask i j then W i j else 0

-- NetMask encodes which entries are active in both layers
structure NetMask (inp hid out : Nat) where
  mask1 : MatrixMask hid inp
  mask2 : MatrixMask out hid

-- Forward pass through masked network
noncomputable def maskedNetForward
    (net : TwoLayerNet inp hid out) (nm : NetMask inp hid out) (v : Vector inp) :
    Vector out :=
  let maskedL1 : Layer inp hid := ⟨maskMatrix nm.mask1 net.layer1.weights, net.layer1.bias⟩
  let maskedL2 : Layer hid out := ⟨maskMatrix nm.mask2 net.layer2.weights, net.layer2.bias⟩
  let hidden := layerForward maskedL1 v
  layerForwardLinear maskedL2 hidden

-- ============================================================================
-- Section 5: Distance and Winning Tickets
-- ============================================================================

-- A mask is a winning ticket if it ε-approximates the original network
-- on all inputs (within the norm ‖·‖ of the output space)
noncomputable def IsWinningTicket (net : TwoLayerNet inp hid out) (nm : NetMask inp hid out)
    (ε : ℝ) : Prop :=
  ∀ v : Vector inp, ‖maskedNetForward net nm v - netForward net v‖ ≤ ε

-- ============================================================================
-- Section 6: Sparsity Measures
-- ============================================================================

-- Count how many entries in a matrix mask are "true" (active)
def countActiveMatrix (mask : MatrixMask m n) : Nat :=
  (Finset.univ.product Finset.univ).filter (fun p => mask p.1 p.2) |>.card

-- Total number of active (unmasked) parameters in a network mask
def activeParams (nm : NetMask inp hid out) : Nat :=
  countActiveMatrix nm.mask1 + countActiveMatrix nm.mask2

-- Total number of parameters in an unpruned network
def totalParams (inp hid out : Nat) : Nat :=
  hid * inp + out * hid

-- Sparsity ratio (active parameters / total parameters)
noncomputable def sparsityRatio (activeCount totalCount : Nat) : ℚ :=
  if totalCount = 0 then 1 else (activeCount : ℚ) / (totalCount : ℚ)

-- ============================================================================
-- Section 7: Intrinsic Dimension Bound
-- ============================================================================

-- A network admits an intrinsic dimension bound (d, ε) if there exists
-- a mask with at most d active parameters that ε-approximates it
noncomputable def IntrinsicDimBound (net : TwoLayerNet inp hid out) (ε : ℝ) (d : Nat) :
    Prop :=
  ∃ nm : NetMask inp hid out, activeParams nm ≤ d ∧ IsWinningTicket net nm ε

-- ============================================================================
-- Section 8: Lipschitz Framework
-- ============================================================================

-- Notation: LipschitzWith K f means dist (f x) (f y) ≤ K * dist x y for all x, y
-- This is imported from Mathlib.Topology.MetricSpace.Lipschitz

-- ReLU is 1-Lipschitz
noncomputable def reLULipschitz : LipschitzWith 1 relu := by
  intro x y
  simp [relu, Real.dist_eq]
  omega

-- A layer with Lipschitz weight matrix and bias is Lipschitz
-- (The composition of affine map and ReLU preserves Lipschitzness)

-- Forward pass of a layer is Lipschitz in the input
-- with constant depending on ‖weights‖
noncomputable def layerLipschitz (l : Layer inp out) :
    ∃ K : ℝ, K ≥ 0 ∧ LipschitzWith K (layerForward l) := by
  sorry  -- Proof would require computing operator norm of weight matrix

-- ============================================================================
-- Section 9: Support Utilities
-- ============================================================================

-- Difference between two networks
noncomputable def netDifference (net1 net2 : TwoLayerNet inp hid out) (v : Vector inp) :
    Vector out :=
  netForward net1 v - netForward net2 v

-- Maximum error over a finite set of inputs
noncomputable def maxError (net : TwoLayerNet inp hid out) (nm : NetMask inp hid out)
    (inputs : Finset (Vector inp)) : ℝ :=
  (inputs.image fun v => ‖maskedNetForward net nm v - netForward net v‖).sup id

-- ============================================================================
-- Section 10: Notation
-- ============================================================================

-- Convenient notation for composition
notation:90 f " ∘ " g => fun x => f (g x)

-- Matrix-vector product (already part of Mathlib as Matrix.mulVec)
-- v ↦ A.mulVec v or A *ᵥ v (using notation from Mathlib)

end ITTMathlib
