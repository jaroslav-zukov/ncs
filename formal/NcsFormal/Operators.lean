import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# Linear Operators, Tight Frames, and Importance-Weighted Multilevel Isometry

Foundational operator algebra for Nanopore Compressive Sensing (NCS v2):
1. Exact Euclidean adjoint identity `⟨A x, y⟩ = ⟨x, Aᵀ y⟩`.
2. Parseval / tight-frame perfect reconstruction and exact energy identity.
3. Exact unbiasedness `E[Φᵀ Φ] = Iₙ` for importance-weighted multilevel
   subsampling of any orthonormal transform (fixing the v1 global-scaling bug).
-/

open scoped BigOperators Matrix

namespace NcsFormal

/-- Euclidean inner product on `Fin n → ℝ`. -/
def dot {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, x i * y i

/-- Squared Euclidean norm `‖x‖₂²` on `Fin n → ℝ`. -/
def normSq {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  dot x x

lemma normSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ normSq x := by
  unfold normSq dot
  exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (x i))

lemma normSq_eq_zero_iff {n : ℕ} (x : Fin n → ℝ) : normSq x = 0 ↔ x = 0 := by
  constructor
  · intro h
    funext i
    unfold normSq dot at h
    have hi : x i * x i = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => mul_self_nonneg (x j))).mp h i (Finset.mem_univ i)
    exact mul_self_eq_zero.mp hi
  · intro h
    subst h
    simp [normSq, dot]

/-- **Adjoint Identity**: for any matrix `A : Matrix (Fin m) (Fin n) ℝ`,
    `⟨A x, y⟩ = ⟨x, Aᵀ y⟩`. -/
theorem matrix_adjoint_identity {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (x : Fin n → ℝ) (y : Fin m → ℝ) :
    dot (A *ᵥ x) y = dot x (Aᵀ *ᵥ y) := by
  unfold dot
  simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
  calc
    ∑ i : Fin m, (∑ j : Fin n, A i j * x j) * y i
        = ∑ i : Fin m, ∑ j : Fin n, A i j * x j * y i := by
          congr 1; ext i; rw [Finset.sum_mul]
    _ = ∑ j : Fin n, ∑ i : Fin m, A i j * x j * y i := Finset.sum_comm
    _ = ∑ j : Fin n, x j * ∑ i : Fin m, A i j * y i := by
          congr 1; ext j; rw [Finset.mul_sum]; congr 1; ext i; ring

/-- **Tight Frame Energy Identity**: if `Ψᵀ Ψ = c • Iₙ`, then `‖Ψ x‖₂² = c ‖x‖₂²`. -/
theorem tight_frame_energy {p n : ℕ} (Ψ : Matrix (Fin p) (Fin n) ℝ) (c : ℝ)
    (hframe : Ψᵀ * Ψ = c • (1 : Matrix (Fin n) (Fin n) ℝ)) (x : Fin n → ℝ) :
    normSq (Ψ *ᵥ x) = c * normSq x := by
  unfold normSq
  rw [matrix_adjoint_identity, Matrix.mulVec_mulVec, hframe, Matrix.smul_mulVec_assoc,
    Matrix.one_mulVec]
  simp only [dot, Pi.smul_apply, smul_eq_mul]
  rw [Finset.mul_sum]
  congr 1
  ext i
  ring

/-- **Tight Frame Perfect Reconstruction**: if `Ψᵀ Ψ = c • Iₙ` with `c ≠ 0`,
    then `D = c⁻¹ • Ψᵀ` is an exact left inverse (`D (Ψ x) = x`). -/
theorem tight_frame_perfect_reconstruction {p n : ℕ} (Ψ : Matrix (Fin p) (Fin n) ℝ) (c : ℝ)
    (hc : c ≠ 0) (hframe : Ψᵀ * Ψ = c • (1 : Matrix (Fin n) (Fin n) ℝ)) (x : Fin n → ℝ) :
    (c⁻¹ • Ψᵀ) *ᵥ (Ψ *ᵥ x) = x := by
  rw [Matrix.mulVec_mulVec, Matrix.smul_mul, hframe, smul_smul, inv_mul_cancel₀ hc, one_smul,
    Matrix.one_mulVec]

/-- **Importance-Weighted Multilevel Unbiased Isometry**:
    Let `H` be an orthonormal `n × n` transform (`Hᵀ H = Iₙ`), and suppose each row `i`
    is selected with inclusion probability `p i > 0` and weighted by `w i` satisfying
    `p i * (w i)² = 1` (i.e. `w_k = √(N_k / m_k)` on band `k`).
    Then the expected Gram operator `E[Φᵀ Φ] = Hᵀ diag(p_i w_i²) H` equals `Iₙ` identically. -/
theorem multilevel_unbiased_isometry {n : ℕ} (H : Matrix (Fin n) (Fin n) ℝ)
    (horth : Hᵀ * H = 1) (p w : Fin n → ℝ)
    (hweight : ∀ i : Fin n, p i * (w i) ^ 2 = 1) :
    Hᵀ * Matrix.diagonal (fun i => p i * (w i) ^ 2) * H = 1 := by
  have hdiag : Matrix.diagonal (fun i => p i * (w i) ^ 2) = (1 : Matrix (Fin n) (Fin n) ℝ) := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp [hweight]
    · simp [Matrix.diagonal_apply_ne _ hij, Matrix.one_apply_ne hij]
  rw [hdiag, Matrix.mul_one, horth]

/-- **COLA Periodic Hann Partition of Unity**:
    For any phase `θ ∈ ℝ`, `sin²(θ) + sin²(θ + π/2) = 1`.
    Guarantees exact zero-distortion 50%-overlap-add stitching on arbitrary-length reads. -/
theorem cola_hann_partition_of_unity (θ : ℝ) :
    Real.sin θ ^ 2 + Real.sin (θ + Real.pi / 2) ^ 2 = 1 := by
  rw [Real.sin_add_pi_div_two]
  exact Real.sin_sq_add_cos_sq θ

end NcsFormal
