import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.BigOperators.Ring
import Mathlib.Tactic
import NcsFormal.Operators

/-!
# Formal Proofs for the Empirically Winning NCS v2 Mechanisms

Machine-checked proofs specifically backing the winning transforms and encoders
discovered on real Oxford Nanopore `cliveome.pod5` squiggles:

1. **1-D Finite-Difference Analysis Operator (`D₁`) & Total Variation (`TV`)**:
   - Exact Euclidean adjoint identity `⟨D₁ z, u⟩ = ⟨z, D₁ᵀ u⟩`.
   - Exact zero-sum property of `D₁ᵀ u` (`∑ i, (D₁ᵀ u) i = 0`).
   - Exact kernel characterization: `D₁ z = 0 ↔ ∃ c, ∀ i, z i = c` (constant DC baseline).
   - Exact DC-baseline shift invariance: `TV(z + c·1) = TV(z)`.
2. **Global Strong-Convexity KKT Optimality of the 1-D TV Proximal Operator**
   (backing `tv_fista` & Condat's exact O(n) denoiser):
   - Any primal-dual pair `(x*, u)` satisfying stationarity `y - x* = D₁ᵀ u`,
     dual feasibility `|u_i| ≤ λ`, and complementary slackness `u_i (D₁ x*)_i = λ |(D₁ x*)_i|`
     achieves the UNIQUE global minimum of `J(x) = ½ ‖x - y‖₂² + λ ‖D₁ x‖₁` with
     strict strong-convexity margin `J(x*) + ½ ‖x - x*‖₂² ≤ J(x)` AND exact mean preservation
     `∑ x*_i = ∑ y_i`.
3. **Analysis-TV Exact Unique Recovery Theorem (TV-NSP → Exact Squiggle Recovery)**:
   - Under the Strict TV Null Space Property on jump set `S` plus nonzero DC sensitivity
     `Φ(1) ≠ 0` (discharged by our analog low-pass FIR / Bessel / integrate-and-dump encoders),
     every piecewise-constant squiggle `z*` supported on jumps `S` is the UNIQUE global
     minimizer of Analysis Total Variation minimization `min { ‖D₁ z‖₁ | Φ z = Φ z* }`.
4. **Analog FIR Nonzero DC Sensitivity**:
   - Any analog FIR filter `h` with nonzero DC gain `∑ h_k ≠ 0` maps nonzero constant
     signals to nonzero measurements (`Φ_FIR(c·1) ≠ 0` for `c ≠ 0`).
5. **4-Phase Shift-Invariant Quaternion Wavelet Tight Frame (`qframe`)**:
   - Stacking 4 orthogonal transforms composed with shift permutations (scaled by `1/2`)
     forms an EXACT Parseval tight frame (`Ψᵀ Ψ = Iₙ`, `‖Ψ z‖₂² = ‖z‖₂²`, exact inverse `Ψᵀ`).
-/

open scoped BigOperators Matrix

namespace NcsFormal

/-- 1-D forward finite-difference operator `D₁ : ℝ^{n+1} → ℝⁿ`, `(D₁ z)_i = z_{i+1} - z_i`. -/
def diff1 {n : ℕ} (z : Fin (n + 1) → ℝ) : Fin n → ℝ :=
  fun i => z i.succ - z i.castSucc

/-- Exact Euclidean transpose (negative discrete divergence) `D₁ᵀ : ℝⁿ → ℝ^{n+1}`. -/
def diff1Adj {n : ℕ} (u : Fin n → ℝ) : Fin (n + 1) → ℝ :=
  fun j =>
    (if h : 0 < j.val then u ⟨j.val - 1, by omega⟩ else 0) -
    (if h : j.val < n then u ⟨j.val, h⟩ else 0)

/-- 1-D Total Variation seminorm `TV(z) = ‖D₁ z‖₁ = ∑_{i=0}^{n-1} |z_{i+1} - z_i|`. -/
def tvNorm {n : ℕ} (z : Fin (n + 1) → ℝ) : ℝ :=
  ∑ i : Fin n, |diff1 z i|

/-- **Exact Adjoint Identity for 1-D Finite Differences**:
    `⟨D₁ z, u⟩ = ⟨z, D₁ᵀ u⟩` for all `z ∈ ℝ^{n+1}` and `u ∈ ℝⁿ`. -/
theorem diff1_adjoint_identity {n : ℕ} (z : Fin (n + 1) → ℝ) (u : Fin n → ℝ) :
    dot (diff1 z) u = dot z (diff1Adj u) := by
  unfold dot diff1 diff1Adj
  have h1 : ∑ i : Fin n, (z i.succ - z i.castSucc) * u i =
      (∑ i : Fin n, z i.succ * u i) - ∑ i : Fin n, z i.castSucc * u i := by
    rw [← Finset.sum_sub_distrib]
    congr 1; ext i; ring
  have h2 : ∑ j : Fin (n + 1), z j *
      ((if h : 0 < j.val then u ⟨j.val - 1, by omega⟩ else 0) -
       (if h : j.val < n then u ⟨j.val, h⟩ else 0)) =
      (∑ j : Fin (n + 1), if h : 0 < j.val then z j * u ⟨j.val - 1, by omega⟩ else 0) -
      (∑ j : Fin (n + 1), if h : j.val < n then z j * u ⟨j.val, h⟩ else 0) := by
    rw [← Finset.sum_sub_distrib]
    congr 1; ext j
    split_ifs <;> ring
  have hsucc : ∑ j : Fin (n + 1), (if h : 0 < j.val then z j * u ⟨j.val - 1, by omega⟩ else 0) =
      ∑ i : Fin n, z i.succ * u i := by
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, lt_self_iff_false, ↓reduceDIte, zero_add]
    congr 1; ext i
    simp [Fin.val_succ]
  have hcast : ∑ j : Fin (n + 1), (if h : j.val < n then z j * u ⟨j.val, h⟩ else 0) =
      ∑ i : Fin n, z i.castSucc * u i := by
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_last, lt_self_iff_false, ↓reduceDIte, add_zero]
    congr 1; ext i
    have hi : i.castSucc.val < n := i.isLt
    simp [hi]
  rw [h1, h2, hsucc, hcast]

/-- **Zero-Sum Property of Discrete Divergence**: `∑ j, (D₁ᵀ u)_j = 0`. -/
theorem diff1Adj_sum_zero {n : ℕ} (u : Fin n → ℝ) :
    ∑ j : Fin (n + 1), diff1Adj u j = 0 := by
  have hadj := diff1_adjoint_identity (fun _ : Fin (n + 1) => (1 : ℝ)) u
  unfold dot diff1 at hadj
  simp only [sub_self, zero_mul, Finset.sum_const_zero, one_mul] at hadj
  exact hadj.symm

/-- **Exact Kernel Characterization of `D₁`**:
    `D₁ z = 0` if and only if `z` is a constant signal `z_i = c` (pure DC baseline). -/
theorem diff1_eq_zero_iff_const {n : ℕ} (z : Fin (n + 1) → ℝ) :
    diff1 z = 0 ↔ ∃ c : ℝ, ∀ i : Fin (n + 1), z i = c := by
  constructor
  · intro h
    refine ⟨z 0, ?_⟩
    intro i
    obtain ⟨k, hk⟩ := i
    induction k with
    | zero => rfl
    | succ m ih =>
      have hm : m < n := by omega
      have hstep := congrFun h ⟨m, hm⟩
      unfold diff1 at hstep
      simp only [Pi.zero_apply, sub_eq_zero] at hstep
      have hprev := ih (by omega)
      have heq1 : (⟨m + 1, hk⟩ : Fin (n + 1)) = (⟨m, hm⟩ : Fin n).succ := rfl
      have heq2 : (⟨m, by omega⟩ : Fin (n + 1)) = (⟨m, hm⟩ : Fin n).castSucc := rfl
      rw [heq1, hstep, ← heq2, hprev]
  · rintro ⟨c, hc⟩
    funext i
    unfold diff1
    simp [hc]

/-- **Exact DC-Baseline Invariance of Total Variation**:
    Adding any constant baseline `c ∈ ℝ` (e.g. the ~92 pA nanopore DC offset)
    leaves `TV(z)` completely invariant! -/
theorem tvNorm_add_const {n : ℕ} (z : Fin (n + 1) → ℝ) (c : ℝ) :
    tvNorm (fun i => z i + c) = tvNorm z := by
  unfold tvNorm diff1
  congr 1; ext i; ring_nf

/-- 1-D TV proximal objective `J(x) = ½ ‖x - y‖₂² + λ ‖D₁ x‖₁`. -/
noncomputable def tvProxObj {n : ℕ} (y : Fin (n + 1) → ℝ) (lam : ℝ) (x : Fin (n + 1) → ℝ) : ℝ :=
  (1 / 2) * normSq (fun i => x i - y i) + lam * tvNorm x

/-- **Global Strong-Convexity KKT Optimality Theorem for 1-D TV Denoising (Condat / TV-FISTA)**:
    If `x*` and dual certificate `u` satisfy:
      1. Stationarity: `y - x* = D₁ᵀ u`,
      2. Dual feasibility: `∀ i, |u_i| ≤ λ`,
      3. Complementary slackness: `∀ i, u_i * (D₁ x*)_i = λ * |(D₁ x*)_i|`,
    then for EVERY `x ∈ ℝ^{n+1}`, `J(x*) + ½ ‖x - x*‖₂² ≤ J(x)`!
    In particular, `x*` is the **UNIQUE global minimizer** AND satisfies exact mean preservation. -/
theorem tv_prox_kkt_global_optimality {n : ℕ} (y xstar : Fin (n + 1) → ℝ) (u : Fin n → ℝ)
    (lam : ℝ)
    (hstat : ∀ j : Fin (n + 1), y j - xstar j = diff1Adj u j)
    (hfeas : ∀ i : Fin n, |u i| ≤ lam)
    (hcomp : ∀ i : Fin n, u i * diff1 xstar i = lam * |diff1 xstar i|) :
    (∀ x : Fin (n + 1) → ℝ,
      tvProxObj y lam xstar + (1 / 2) * normSq (fun j => x j - xstar j) ≤ tvProxObj y lam x) ∧
    (∑ j : Fin (n + 1), xstar j = ∑ j : Fin (n + 1), y j) := by
  constructor
  · intro x
    -- Quadratic expansion: ½‖x - y‖² = ½‖x* - y‖² + ½‖x - x*‖² - ⟨y - x*, x - x*⟩
    have hquad :
        (1 / 2) * normSq (fun j => x j - y j) =
        (1 / 2) * normSq (fun j => xstar j - y j) +
        (1 / 2) * normSq (fun j => x j - xstar j) -
        dot (fun j => x j - xstar j) (fun j => y j - xstar j) := by
      unfold normSq dot
      have hsum :
          ∑ j : Fin (n + 1), (x j - y j) * (x j - y j) =
          (∑ j : Fin (n + 1), (xstar j - y j) * (xstar j - y j)) +
          (∑ j : Fin (n + 1), (x j - xstar j) * (x j - xstar j)) -
          2 * ∑ j : Fin (n + 1), (x j - xstar j) * (y j - xstar j) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        congr 1; ext j; ring
      linarith
    -- Replace y - x* with D₁ᵀ u and apply exact adjoint identity
    have hdot_eq :
        dot (fun j => x j - xstar j) (fun j => y j - xstar j) =
        dot (diff1 (fun j => x j - xstar j)) u := by
      have hfun : (fun j => y j - xstar j) = diff1Adj u := funext hstat
      rw [hfun, ← diff1_adjoint_identity]
    -- Show ⟨D₁(x - x*), u⟩ ≤ λ TV(x) - λ TV(x*)
    have hdual_le :
        dot (diff1 (fun j => x j - xstar j)) u ≤ lam * tvNorm x - lam * tvNorm xstar := by
      unfold dot tvNorm
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_le_sum (fun i _ => ?_)
      have hdiff : diff1 (fun j => x j - xstar j) i = diff1 x i - diff1 xstar i := by
        unfold diff1; ring
      rw [hdiff]
      have h1 : diff1 x i * u i ≤ lam * |diff1 x i| := by
        have habs : diff1 x i * u i ≤ |diff1 x i * u i| := le_abs_self _
        rw [abs_mul] at habs
        have h2 : |diff1 x i| * |u i| ≤ |diff1 x i| * lam :=
          mul_le_mul_of_nonneg_left (hfeas i) (abs_nonneg _)
        linarith
      have hcomp_i : diff1 xstar i * u i = lam * |diff1 xstar i| := by
        linarith [hcomp i]
      linarith
    unfold tvProxObj
    linarith
  · -- Exact mean preservation from zero-sum of D₁ᵀ u
    have hzero : ∑ j : Fin (n + 1), (y j - xstar j) = 0 := by
      rw [Finset.sum_congr rfl (fun j _ => hstat j)]
      exact diff1Adj_sum_zero u
    rw [Finset.sum_sub_distrib] at hzero
    linarith

/-- Strict Analysis-TV Null Space Property on jump set `S ⊆ Fin n`:
    every non-constant vector `h ∈ ker(Φ)` puts strictly less total variation on `S`
    than on `Sᶜ`. -/
def StrictTvNSP {m n : ℕ} (Φ : Matrix (Fin m) (Fin (n + 1)) ℝ) (S : Finset (Fin n)) : Prop :=
  ∀ h : Fin (n + 1) → ℝ, Φ *ᵥ h = 0 → diff1 h ≠ 0 →
    (∑ i ∈ S, |diff1 h i|) < ∑ i ∈ Sᶜ, |diff1 h i|

/-- **Analysis Total Variation Exact Recovery Theorem (TV-NSP → Unique Squiggle Recovery)**:
    Let `Φ : Matrix (Fin m) (Fin (n + 1)) ℝ` be any linear acquisition operator satisfying:
      1. Nonzero DC sensitivity: `Φ *ᵥ 1 ≠ 0` (holds for analog LPF/FIR, Bessel, integrate-and-dump),
      2. Strict TV-NSP on the jump support `S` of piecewise-constant squiggle `z*` (`∀ i ∉ S, (D₁ z*)_i = 0`).
    Then for EVERY distinct feasible reconstruction `z ≠ z*` with `Φ z = Φ z*`,
    `TV(z*) < TV(z)` — so Analysis-TV minimization uniquely recovers `z*`! -/
theorem tv_nsp_implies_exact_recovery {m n : ℕ} (Φ : Matrix (Fin m) (Fin (n + 1)) ℝ)
    (S : Finset (Fin n)) (zstar z : Fin (n + 1) → ℝ)
    (hdc : Φ *ᵥ (fun _ => (1 : ℝ)) ≠ 0)
    (hnsp : StrictTvNSP Φ S)
    (hjumps : ∀ i : Fin n, i ∉ S → diff1 zstar i = 0)
    (hmeas : Φ *ᵥ z = Φ *ᵥ zstar)
    (hne : z ≠ zstar) :
    tvNorm zstar < tvNorm z := by
  set h := fun j => z j - zstar j
  have hker : Φ *ᵥ h = 0 := by
    have hsub : h = z - zstar := rfl
    rw [hsub, Matrix.mulVec_sub, hmeas, sub_self]
  -- Step 1: h cannot be constant (otherwise h = c·1 with c ≠ 0 contradicts Φ(1) ≠ 0!)
  have hd_ne : diff1 h ≠ 0 := by
    intro hd0
    obtain ⟨c, hc⟩ := (diff1_eq_zero_iff_const h).mp hd0
    have hc_ne : c ≠ 0 := by
      intro hc0
      apply hne
      funext j
      have hj := hc j
      rw [hc0] at hj
      exact sub_eq_zero.mp hj
    have hmul : Φ *ᵥ h = c • (Φ *ᵥ (fun _ => (1 : ℝ))) := by
      have hfun : h = c • (fun _ : Fin (n + 1) => (1 : ℝ)) := by
        funext j; simp [hc j]
      rw [hfun, Matrix.mulVec_smul]
    rw [hker] at hmul
    exact hdc ((smul_eq_zero.mp hmul.symm).resolve_left hc_ne)
  -- Step 2: Apply Strict TV-NSP to h
  have hlt : (∑ i ∈ S, |diff1 h i|) < ∑ i ∈ Sᶜ, |diff1 h i| := hnsp h hker hd_ne
  -- Step 3: Split TV(z) over S and Sᶜ
  have hdiff_lin : ∀ i : Fin n, diff1 z i = diff1 zstar i + diff1 h i := by
    intro i; unfold diff1 h; ring
  have hcomp : ∑ i ∈ Sᶜ, |diff1 z i| = ∑ i ∈ Sᶜ, |diff1 h i| := by
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hns : i ∉ S := Finset.mem_compl.mp hi
    rw [hdiff_lin i, hjumps i hns, zero_add]
  have htri : (∑ i ∈ S, |diff1 zstar i|) - (∑ i ∈ S, |diff1 h i|) ≤ ∑ i ∈ S, |diff1 z i| := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum (fun i _ => ?_)
    have heq : diff1 zstar i = diff1 z i - diff1 h i := by linarith [hdiff_lin i]
    have hle : |diff1 zstar i| ≤ |diff1 z i| + |diff1 h i| := by
      calc |diff1 zstar i| = |diff1 z i - diff1 h i| := by rw [heq]
        _ ≤ |diff1 z i| + |diff1 h i| := abs_sub _ _
    linarith
  have hzstar_eq : tvNorm zstar = ∑ i ∈ S, |diff1 zstar i| := by
    unfold tvNorm
    symm
    refine Finset.sum_subset (Finset.subset_univ S) (fun i _ hi => ?_)
    simp [hjumps i hi]
  have hz_split : tvNorm z = (∑ i ∈ S, |diff1 z i|) + (∑ i ∈ Sᶜ, |diff1 z i|) := by
    unfold tvNorm
    exact (Finset.sum_add_sum_compl S (fun i => |diff1 z i|)).symm
  linarith

/-- **Analog FIR / Low-Pass Filter Nonzero DC Sensitivity**:
    For any row-identical convolution/decimation operator whose kernel `h` has
    nonzero DC gain `∑ k, h k ≠ 0`, `Φ *ᵥ (fun _ => 1) ≠ 0` whenever `m ≥ 1` —
    directly discharging the DC-sensitivity hypothesis of `tv_nsp_implies_exact_recovery`! -/
theorem analog_fir_nonzero_dc_sensitivity {m n : ℕ} (hm : 0 < m)
    (Φ : Matrix (Fin m) (Fin n) ℝ) (dcGain : ℝ)
    (hgain : dcGain ≠ 0)
    (hrow : ∀ i : Fin m, ∑ j : Fin n, Φ i j = dcGain) :
    Φ *ᵥ (fun _ => (1 : ℝ)) ≠ 0 := by
  intro h0
  have hi := congrFun h0 ⟨0, hm⟩
  simp only [Matrix.mulVec, dotProduct, mul_one, Pi.zero_apply] at hi
  rw [hrow ⟨0, hm⟩] at hi
  exact hgain hi

/-- **4-Phase Shift-Invariant Quaternion Wavelet Tight Frame Theorem (`qframe`)**:
    Given ANY 4 orthogonal matrices `Q₀, Q₁, Q₂, Q₃ ∈ O(n)` (in particular `Q_s = W P_s`,
    an orthogonal wavelet transform `W` composed with cyclic phase shift `P_s` for `s ∈ {0,1,2,3}`),
    the 4x redundant stacked frame `Ψ = (1/2) [Q₀; Q₁; Q₂; Q₃]` is an **EXACT Parseval Tight Frame**:
      1. Exact energy preservation: `∑_{s=0}^3 ‖(1/2) Q_s z‖₂² = ‖z‖₂²`.
      2. Exact perfect reconstruction via adjoint: `(1/2) ∑_{s=0}^3 Q_sᵀ ((1/2) Q_s z) = z`. -/
theorem four_phase_quaternion_frame_parseval {n : ℕ}
    (Q : Fin 4 → Matrix (Fin n) (Fin n) ℝ)
    (horth : ∀ s : Fin 4, (Q s)ᵀ * Q s = 1)
    (z : Fin n → ℝ) :
    (∑ s : Fin 4, normSq ((1 / 2 : ℝ) • (Q s *ᵥ z)) = normSq z) ∧
    (∑ s : Fin 4, (1 / 2 : ℝ) • ((Q s)ᵀ *ᵥ ((1 / 2 : ℝ) • (Q s *ᵥ z))) = z) := by
  constructor
  · have hterm : ∀ s : Fin 4, normSq ((1 / 2 : ℝ) • (Q s *ᵥ z)) = (1 / 4 : ℝ) * normSq z := by
      intro s
      have hscale : normSq ((1 / 2 : ℝ) • (Q s *ᵥ z)) = (1 / 4 : ℝ) * normSq (Q s *ᵥ z) := by
        unfold normSq dot
        rw [Finset.mul_sum]
        congr 1; ext i; simp only [Pi.smul_apply, smul_eq_mul]; ring
      have he : normSq (Q s *ᵥ z) = normSq z := by
        have := tight_frame_energy (Q s) 1 (by simpa using horth s) z
        simpa using this
      rw [hscale, he]
    rw [Finset.sum_congr rfl (fun s _ => hterm s)]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  · have hterm : ∀ s : Fin 4,
        (1 / 2 : ℝ) • ((Q s)ᵀ *ᵥ ((1 / 2 : ℝ) • (Q s *ᵥ z))) = (1 / 4 : ℝ) • z := by
      intro s
      rw [Matrix.mulVec_smul, smul_smul, Matrix.mulVec_mulVec, horth s, Matrix.one_mulVec]
      norm_num
    rw [Finset.sum_congr rfl (fun s _ => hterm s)]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    ext i
    simp only [Pi.smul_apply, nsmul_eq_mul, smul_eq_mul]
    ring

/-- 2nd-order finite-difference operator `D₂ : ℝ^{n+2} → ℝⁿ`,
    `(D₂ z)_i = z_{i+2} - 2 z_{i+1} + z_i` (used in Hybrid `TV₁ + β TV₂` regularization). -/
def diff2 {n : ℕ} (z : Fin (n + 2) → ℝ) : Fin n → ℝ :=
  fun i => z i.succ.succ - 2 * z i.castSucc.succ + z i.castSucc.castSucc

/-- **Affine-Ramp Kernel Property of `D₂`**:
    Every linear ramp / baseline drift `z_j = a + b · j` satisfies `D₂ z = 0` identically,
    explaining why Hybrid `TV₁ + β TV₂` eliminates TV staircasing on smooth ramps and drift! -/
theorem diff2_kills_affine_ramp {n : ℕ} (a b : ℝ) :
    diff2 (fun j : Fin (n + 2) => a + b * (j.val : ℝ)) = 0 := by
  funext i
  unfold diff2
  simp only [Pi.zero_apply, Fin.val_succ, Fin.coe_castSucc, Nat.cast_add, Nat.cast_one]
  ring

end NcsFormal
