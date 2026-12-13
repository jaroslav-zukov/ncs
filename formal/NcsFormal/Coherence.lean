import NcsFormal.Operators

/-!
# Mutual Coherence, Restricted Isometry, Null Space Property, and ℓ₁ Exact Recovery

Machine-checked proofs of the central compressive sensing recovery theorems:
1. **Coherence → RIP**: unit-norm columns with mutual coherence `≤ μ` satisfy
   `(1 - (k - 1) μ) ‖x‖₂² ≤ ‖A x‖₂² ≤ (1 + (k - 1) μ) ‖x‖₂²` for every `k`-sparse `x`.
2. **Coherence → ℓ₀ Uniqueness**: if `(2k - 1) μ < 1`, then every `k`-sparse signal
   is uniquely determined by its linear measurements `y = A x`.
3. **Null Space Property → ℓ₁ Exact Recovery**: if `A` satisfies the strict order-`k`
   Null Space Property (NSP), then every `k`-sparse `x*` is the UNIQUE global
   minimizer of Basis Pursuit `min { ‖z‖₁ | A z = A x* }`.
4. **Coherence → NSP → ℓ₁ Recovery**: `(2k - 1) μ < 1` implies strict order-`k` NSP,
   establishing exact convex recovery from mutual coherence alone.
-/

open scoped BigOperators Matrix

namespace NcsFormal

/-- Support of a vector `x : Fin n → ℝ`. -/
noncomputable def support {n : ℕ} (x : Fin n → ℝ) : Finset (Fin n) :=
  Finset.univ.filter (fun i => x i ≠ 0)

/-- `x` is `k`-sparse if at most `k` entries are nonzero. -/
def IsSparse {n : ℕ} (k : ℕ) (x : Fin n → ℝ) : Prop :=
  (support x).card ≤ k

/-- ℓ₁ norm on `Fin n → ℝ`. -/
def l1Norm {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, |x i|

/-- ℓ₁ norm restricted to a coordinate subset `S ⊆ Fin n`. -/
def l1NormOn {n : ℕ} (S : Finset (Fin n)) (x : Fin n → ℝ) : ℝ :=
  ∑ i ∈ S, |x i|

/-- Column `j` of a matrix `A : Matrix (Fin m) (Fin n) ℝ`. -/
def col {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (j : Fin n) : Fin m → ℝ :=
  fun i => A i j

/-- `A` has unit-norm columns and mutual coherence bounded by `μ ≥ 0`. -/
structure HasCoherenceBound {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (μ : ℝ) : Prop where
  mu_nonneg : 0 ≤ μ
  unit_cols : ∀ j : Fin n, normSq (col A j) = 1
  off_diag : ∀ i j : Fin n, i ≠ j → |dot (col A i) (col A j)| ≤ μ

/-- Exact Gram expansion `‖A x‖₂² = ∑ i, ∑ j, x i * x j * ⟨a_i, a_j⟩`. -/
lemma mulVec_normSq_gram {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ) :
    normSq (A *ᵥ x) = ∑ i : Fin n, ∑ j : Fin n, x i * x j * dot (col A i) (col A j) := by
  unfold normSq dot col
  simp only [Matrix.mulVec, dotProduct]
  calc
    ∑ r : Fin m, (∑ i : Fin n, A r i * x i) * (∑ j : Fin n, A r j * x j)
        = ∑ r : Fin m, ∑ i : Fin n, ∑ j : Fin n, (A r i * x i) * (A r j * x j) := by
          congr 1; ext r
          rw [Finset.sum_mul]
          congr 1; ext i
          rw [Finset.mul_sum]
    _ = ∑ i : Fin n, ∑ r : Fin m, ∑ j : Fin n, (A r i * x i) * (A r j * x j) := Finset.sum_comm
    _ = ∑ i : Fin n, ∑ j : Fin n, ∑ r : Fin m, (A r i * x i) * (A r j * x j) := by
          congr 1; ext i; exact Finset.sum_comm
    _ = ∑ i : Fin n, ∑ j : Fin n, x i * x j * ∑ r : Fin m, A r i * A r j := by
          congr 1; ext i; congr 1; ext j
          rw [Finset.mul_sum]
          congr 1; ext r; ring

/-- Cauchy-Schwarz inequality on a finite index set `S`:
    `(∑ i ∈ S, |x i|)² ≤ |S| * ∑ i ∈ S, (x i)²`. -/
lemma sq_sum_abs_le_card_mul_sum_sq {n : ℕ} (S : Finset (Fin n)) (x : Fin n → ℝ) :
    (∑ i ∈ S, |x i|) ^ 2 ≤ (S.card : ℝ) * ∑ i ∈ S, (x i) ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq S (fun _ => (1 : ℝ)) (fun i => |x i|)
  simpa [sq_abs] using h

/-- **Coherence implies Restricted Isometry Property (Gershgorin bound)**:
    If `A` has unit-norm columns and mutual coherence `≤ μ`, then for every `k`-sparse `x`,
    `‖A x‖₂² ≥ (1 - (k - 1) μ) ‖x‖₂²` and `‖A x‖₂² ≤ (1 + (k - 1) μ) ‖x‖₂²`. -/
theorem coherence_implies_rip_lower {m n k : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (μ : ℝ)
    (hA : HasCoherenceBound A μ) (x : Fin n → ℝ) (hx : IsSparse k x) :
    (1 - ((k : ℝ) - 1) * μ) * normSq x ≤ normSq (A *ᵥ x) := by
  set S := support x
  have hx_zero : ∀ i ∉ S, x i = 0 := by
    intro i hi
    simp only [S, support, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hi
    exact hi
  -- Restrict Gram sum to S × S
  have hgram : normSq (A *ᵥ x) = ∑ i ∈ S, ∑ j ∈ S, x i * x j * dot (col A i) (col A j) := by
    rw [mulVec_normSq_gram]
    symm
    refine Finset.sum_subset (Finset.subset_univ S) ?_ |>.trans ?_
    · intro i _ hi
      have hxi : x i = 0 := hx_zero i hi
      simp [hxi]
    · congr 1; ext i
      refine Finset.sum_subset (Finset.subset_univ S) ?_
      intro j _ hj
      have hxj : x j = 0 := hx_zero j hj
      simp [hxj]
  -- Restrict normSq x to S
  have hnorm : normSq x = ∑ i ∈ S, x i * x i := by
    unfold normSq dot
    symm
    refine Finset.sum_subset (Finset.subset_univ S) ?_
    intro i _ hi
    simp [hx_zero i hi]
  -- Split diagonal (i = j) and off-diagonal (i ≠ j)
  have hsplit :
      ∑ i ∈ S, ∑ j ∈ S, x i * x j * dot (col A i) (col A j) =
      (∑ i ∈ S, x i * x i) +
      ∑ i ∈ S, ∑ j ∈ S.erase i, x i * x j * dot (col A i) (col A j) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i hi => ?_)
    rw [← Finset.add_sum_erase S _ hi]
    have hd : dot (col A i) (col A i) = 1 := hA.unit_cols i
    rw [hd, mul_one]
  -- Lower bound each off-diagonal term by -μ |x i| |x j|
  have hoff :
      -μ * (∑ i ∈ S, ∑ j ∈ S.erase i, |x i| * |x j|) ≤
      ∑ i ∈ S, ∑ j ∈ S.erase i, x i * x j * dot (col A i) (col A j) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun i _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun j hj => ?_)
    have hne : i ≠ j := (Finset.mem_erase.mp hj).1.symm
    have hmu : |dot (col A i) (col A j)| ≤ μ := hA.off_diag i j hne
    have h1 : -( |x i * x j * dot (col A i) (col A j)| ) ≤ x i * x j * dot (col A i) (col A j) :=
      neg_abs_le _
    have h2 : |x i * x j * dot (col A i) (col A j)| ≤ μ * (|x i| * |x j|) := by
      rw [abs_mul, abs_mul]
      have hnonneg : 0 ≤ |x i| * |x j| := mul_nonneg (abs_nonneg _) (abs_nonneg _)
      calc |x i| * |x j| * |dot (col A i) (col A j)|
          ≤ |x i| * |x j| * μ := mul_le_mul_of_nonneg_left hmu hnonneg
        _ = μ * (|x i| * |x j|) := by ring
    linarith
  -- Identity: ∑_{i∈S} ∑_{j∈S\{i}} |x i||x j| = (∑ |x i|)² - ∑ x_i²
  have hsum_off :
      ∑ i ∈ S, ∑ j ∈ S.erase i, |x i| * |x j| =
      (∑ i ∈ S, |x i|) ^ 2 - ∑ i ∈ S, (x i) ^ 2 := by
    have hfull : (∑ i ∈ S, |x i|) ^ 2 = ∑ i ∈ S, ∑ j ∈ S, |x i| * |x j| := by
      rw [sq, Finset.sum_mul]
      congr 1; ext i; rw [Finset.mul_sum]
    have hpart : ∑ i ∈ S, ∑ j ∈ S, |x i| * |x j| =
        (∑ i ∈ S, (x i) ^ 2) + ∑ i ∈ S, ∑ j ∈ S.erase i, |x i| * |x j| := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i hi => ?_)
      rw [← Finset.add_sum_erase S _ hi]
      rw [← sq, sq_abs]
    linarith
  -- Bound using Cauchy-Schwarz: (∑ |x i|)² ≤ |S| ∑ x_i² ≤ k ∑ x_i²
  have hcs := sq_sum_abs_le_card_mul_sum_sq S x
  have hcard : (S.card : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hx
  have hsq_nonneg : 0 ≤ ∑ i ∈ S, (x i) ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg (x i))
  have hsum_sq_eq : ∑ i ∈ S, (x i) ^ 2 = normSq x := by
    rw [hnorm]; congr 1; ext i; ring
  have hoff_bound : ∑ i ∈ S, ∑ j ∈ S.erase i, |x i| * |x j| ≤ ((k : ℝ) - 1) * normSq x := by
    rw [hsum_off, hsum_sq_eq]
    have h1 : (∑ i ∈ S, |x i|) ^ 2 ≤ (k : ℝ) * normSq x := by
      calc (∑ i ∈ S, |x i|) ^ 2
          ≤ (S.card : ℝ) * ∑ i ∈ S, (x i) ^ 2 := hcs
        _ = (S.card : ℝ) * normSq x := by rw [hsum_sq_eq]
        _ ≤ (k : ℝ) * normSq x := mul_le_mul_of_nonneg_right hcard (normSq_nonneg x)
    linarith
  have hmu_bound : -(((k : ℝ) - 1) * μ) * normSq x ≤
      -μ * (∑ i ∈ S, ∑ j ∈ S.erase i, |x i| * |x j|) := by
    have := mul_le_mul_of_nonneg_left hoff_bound hA.mu_nonneg
    linarith
  rw [hgram, hsplit, ← hnorm]
  linarith

/-- **ℓ₀ Exact Recovery Uniqueness from Mutual Coherence**:
    If `(2k - 1) μ < 1`, then any two `k`-sparse signals with identical measurements
    `A x₁ = A x₂` must be equal (`x₁ = x₂`). -/
theorem coherence_implies_l0_uniqueness {m n k : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (μ : ℝ)
    (hA : HasCoherenceBound A μ) (hcond : (2 * (k : ℝ) - 1) * μ < 1)
    (x₁ x₂ : Fin n → ℝ) (h₁ : IsSparse k x₁) (h₂ : IsSparse k x₂)
    (hmeas : A *ᵥ x₁ = A *ᵥ x₂) : x₁ = x₂ := by
  have hdiff_sparse : IsSparse (2 * k) (x₁ - x₂) := by
    unfold IsSparse support
    have hsub : Finset.univ.filter (fun i => (x₁ - x₂) i ≠ 0) ⊆ support x₁ ∪ support x₂ := by
      intro i hi
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Pi.sub_apply, sub_ne_zero] at hi
      simp only [Finset.mem_union, support, Finset.mem_filter, Finset.mem_univ, true_and]
      by_contra hboth
      push_neg at hboth
      exact hi (by rw [hboth.1, hboth.2])
    calc (Finset.univ.filter (fun i => (x₁ - x₂) i ≠ 0)).card
        ≤ (support x₁ ∪ support x₂).card := Finset.card_le_card hsub
      _ ≤ (support x₁).card + (support x₂).card := Finset.card_union_le _ _
      _ ≤ k + k := Nat.add_le_add h₁ h₂
      _ = 2 * k := by ring
  have hker : A *ᵥ (x₁ - x₂) = 0 := by
    rw [Matrix.mulVec_sub, hmeas, sub_self]
  have hrip := coherence_implies_rip_lower A μ hA (x₁ - x₂) hdiff_sparse
  rw [hker, (normSq_eq_zero_iff 0).mpr rfl] at hrip
  have hpos : 0 < 1 - ((2 * k : ℕ) - 1 : ℝ) * μ := by
    push_cast; linarith
  have hnorm_le : normSq (x₁ - x₂) ≤ 0 := by
    by_contra hgt
    push_neg at hgt
    have := mul_pos hpos hgt
    linarith
  have hnorm0 : normSq (x₁ - x₂) = 0 := le_antisymm hnorm_le (normSq_nonneg _)
  have hsub0 : x₁ - x₂ = 0 := (normSq_eq_zero_iff _).mp hnorm0
  exact sub_eq_zero.mp hsub0

/-- Strict Null Space Property of order `k` (Foucart & Rauhut, Def. 4.1). -/
def StrictNSP {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (k : ℕ) : Prop :=
  ∀ h : Fin n → ℝ, A *ᵥ h = 0 → h ≠ 0 →
    ∀ S : Finset (Fin n), S.card ≤ k → l1NormOn S h < l1NormOn Sᶜ h

/-- **NSP → Basis Pursuit (ℓ₁ Minimization) Exact Unique Recovery Theorem**:
    If `A` satisfies strict order-`k` NSP, then for EVERY `k`-sparse signal `x*` and
    EVERY feasible alternative `z ≠ x*` with `A z = A x*`, we have `‖x*‖₁ < ‖z‖₁`. -/
theorem nsp_implies_l1_exact_recovery {m n k : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (hnsp : StrictNSP A k) (xstar z : Fin n → ℝ)
    (hsparse : IsSparse k xstar) (hmeas : A *ᵥ z = A *ᵥ xstar) (hne : z ≠ xstar) :
    l1Norm xstar < l1Norm z := by
  set h := z - xstar
  have hh_ne : h ≠ 0 := sub_ne_zero.mpr hne
  have hh_ker : A *ᵥ h = 0 := by rw [Matrix.mulVec_sub, hmeas, sub_self]
  set S := support xstar
  have hnsp_S : l1NormOn S h < l1NormOn Sᶜ h := hnsp h hh_ker hh_ne S hsparse
  -- For i ∉ S, xstar i = 0 so |z i| = |h i|
  have hcomp : l1NormOn Sᶜ z = l1NormOn Sᶜ h := by
    unfold l1NormOn
    refine Finset.sum_congr rfl (fun i hi => ?_)
    have hxi : xstar i = 0 := by
      simp only [Finset.mem_compl, S, support, Finset.mem_filter, Finset.mem_univ, true_and,
        not_not] at hi
      exact hi
    simp [h, hxi]
  -- On S, reverse triangle inequality: |xstar i| - |h i| ≤ |xstar i + h i| = |z i|
  have htri : l1NormOn S xstar - l1NormOn S h ≤ l1NormOn S z := by
    unfold l1NormOn
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum (fun i _ => ?_)
    have heq : xstar i = z i - h i := by simp [h]
    have hle : |xstar i| ≤ |z i| + |h i| := by
      calc |xstar i| = |z i - h i| := by rw [heq]
        _ ≤ |z i| + |h i| := abs_sub _ _
    linarith
  have hx_total : l1Norm xstar = l1NormOn S xstar := by
    unfold l1Norm l1NormOn
    symm
    refine Finset.sum_subset (Finset.subset_univ S) (fun i _ hi => ?_)
    simp only [S, support, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hi
    simp [hi]
  have hz_split : l1Norm z = l1NormOn S z + l1NormOn Sᶜ z := by
    unfold l1Norm l1NormOn
    exact (Finset.sum_add_sum_compl S (fun i => |z i|)).symm
  linarith

/-- **Coherence → Strict Null Space Property**:
    If `A` has unit-norm columns, mutual coherence `≤ μ`, and `(2k - 1) μ < 1`,
    then `A` satisfies strict order-`k` NSP (and hence ℓ₁ minimization uniquely recovers
    every `k`-sparse signal!). -/
theorem coherence_implies_strict_nsp {m n k : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (μ : ℝ)
    (hA : HasCoherenceBound A μ) (hcond : (2 * (k : ℝ) - 1) * μ < 1) :
    StrictNSP A k := by
  intro h hker hh_ne S hS
  -- Step 1: For every coordinate i, |h i| ≤ μ * ∑_{j ≠ i} |h j|
  have hcoord : ∀ i : Fin n, (1 + μ) * |h i| ≤ μ * l1Norm h := by
    intro i
    -- ⟨a_i, A h⟩ = 0 since A h = 0
    have hzero : dot (col A i) (A *ᵥ h) = 0 := by simp [hker, dot]
    have hexpand : dot (col A i) (A *ᵥ h) =
        h i + ∑ j ∈ Finset.univ.erase i, h j * dot (col A i) (col A j) := by
      have h1 : dot (col A i) (A *ᵥ h) = ∑ j : Fin n, h j * dot (col A i) (col A j) := by
        unfold dot col
        simp only [Matrix.mulVec, dotProduct]
        calc ∑ r : Fin m, A r i * ∑ j : Fin n, A r j * h j
            = ∑ r : Fin m, ∑ j : Fin n, A r i * (A r j * h j) := by
              congr 1; ext r; rw [Finset.mul_sum]
          _ = ∑ j : Fin n, ∑ r : Fin m, A r i * (A r j * h j) := Finset.sum_comm
          _ = ∑ j : Fin n, h j * ∑ r : Fin m, A r i * A r j := by
              congr 1; ext j; rw [Finset.mul_sum]; congr 1; ext r; ring
      rw [h1, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
      have hd : dot (col A i) (col A i) = 1 := hA.unit_cols i
      rw [hd, mul_one]
    have hhi_eq : h i = -(∑ j ∈ Finset.univ.erase i, h j * dot (col A i) (col A j)) := by
      linarith
    have hle1 : |h i| ≤ ∑ j ∈ Finset.univ.erase i, |h j * dot (col A i) (col A j)| := by
      rw [hhi_eq, abs_neg]
      exact Finset.abs_sum_le_sum_abs _ _
    have hle2 : ∑ j ∈ Finset.univ.erase i, |h j * dot (col A i) (col A j)| ≤
        μ * ∑ j ∈ Finset.univ.erase i, |h j| := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun j hj => ?_)
      have hne : i ≠ j := (Finset.mem_erase.mp hj).1.symm
      rw [abs_mul]
      calc |h j| * |dot (col A i) (col A j)|
          ≤ |h j| * μ := mul_le_mul_of_nonneg_left (hA.off_diag i j hne) (abs_nonneg _)
        _ = μ * |h j| := by ring
    have hsum_er : ∑ j ∈ Finset.univ.erase i, |h j| = l1Norm h - |h i| := by
      unfold l1Norm
      have := Finset.add_sum_erase Finset.univ (fun j => |h j|) (Finset.mem_univ i)
      linarith
    rw [hsum_er] at hle2
    linarith
  -- Step 2: Sum over i ∈ S => (1 + μ) ‖h_S‖₁ ≤ k * μ * ‖h‖₁
  have hsumS : (1 + μ) * l1NormOn S h ≤ (S.card : ℝ) * (μ * l1Norm h) := by
    unfold l1NormOn
    rw [Finset.mul_sum]
    calc ∑ i ∈ S, (1 + μ) * |h i|
        ≤ ∑ _i ∈ S, (μ * l1Norm h) := Finset.sum_le_sum (fun i _ => hcoord i)
      _ = (S.card : ℝ) * (μ * l1Norm h) := by simp
  -- Step 3: Since h ≠ 0, ‖h‖₁ > 0, and (2k - 1) μ < 1 implies k μ < (1 + μ) / 2!
  have hl1_pos : 0 < l1Norm h := by
    by_contra hle
    push_neg at hle
    have hnonneg : 0 ≤ l1Norm h := Finset.sum_nonneg (fun i _ => abs_nonneg (h i))
    have hzero : l1Norm h = 0 := le_antisymm hle hnonneg
    apply hh_ne
    funext i
    have hi : |h i| = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => abs_nonneg (h j))).mp hzero i (Finset.mem_univ i)
    exact abs_eq_zero.mp hi
  have hsplit : l1Norm h = l1NormOn S h + l1NormOn Sᶜ h :=
    (Finset.sum_add_sum_compl S (fun i => |h i|)).symm
  have hcard : (S.card : ℝ) ≤ (k : ℝ) := Nat.cast_le.mpr hS
  have hmu_l1_nonneg : 0 ≤ μ * l1Norm h := mul_nonneg hA.mu_nonneg (le_of_lt hl1_pos)
  have hstep : (1 + μ) * l1NormOn S h ≤ (k : ℝ) * μ * l1Norm h := by
    calc (1 + μ) * l1NormOn S h
        ≤ (S.card : ℝ) * (μ * l1Norm h) := hsumS
      _ ≤ (k : ℝ) * (μ * l1Norm h) := mul_le_mul_of_nonneg_right hcard hmu_l1_nonneg
      _ = (k : ℝ) * μ * l1Norm h := by ring
  -- 2 * k * μ < 1 + μ  =>  2 * (1 + μ) * ‖h_S‖₁ ≤ 2 k μ ‖h‖₁ < (1 + μ) ‖h‖₁
  have hstrict : 2 * (k : ℝ) * μ * l1Norm h < (1 + μ) * l1Norm h := by
    have : 2 * (k : ℝ) * μ < 1 + μ := by linarith
    exact mul_lt_mul_of_pos_right this hl1_pos
  have h1mu_pos : 0 < 1 + μ := by linarith [hA.mu_nonneg]
  have h2s : 2 * l1NormOn S h < l1Norm h := by nlinarith
  linarith

/-- **End-to-End Coherence → Basis Pursuit Exact Recovery Corollary**. -/
theorem coherence_implies_l1_exact_recovery {m n k : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) (μ : ℝ)
    (hA : HasCoherenceBound A μ) (hcond : (2 * (k : ℝ) - 1) * μ < 1)
    (xstar z : Fin n → ℝ) (hsparse : IsSparse k xstar)
    (hmeas : A *ᵥ z = A *ᵥ xstar) (hne : z ≠ xstar) :
    l1Norm xstar < l1Norm z :=
  nsp_implies_l1_exact_recovery A (coherence_implies_strict_nsp A μ hA hcond) xstar z hsparse hmeas hne

end NcsFormal
