import NcsFormal.Operators

/-!
# Uniform Decimation Blind-Spot Theorem & Integrate-and-Dump vs. Decimation

Formalizes why bare uniform `q`-decimation (taking every `q`-th sample, e.g. `q = 3`)
has a nontrivial kernel containing compactly supported finest-scale Haar detail atoms,
rendering exact recovery of Haar-sparse signals mathematically impossible without either
analog mixing (integrate-and-dump / analog FIR / random demodulator) or delocalized priors.
-/

open scoped BigOperators

namespace NcsFormal

/-- Uniform `q`-decimation operator `S_q : ℝⁿ → ℝᵐ`, sampling `(S_q z)_j = z_{q * j}`. -/
def uniformDecimation {m n q : ℕ} (hbound : ∀ j : Fin m, q * j.val < n)
    (z : Fin n → ℝ) : Fin m → ℝ :=
  fun j => z ⟨q * j.val, hbound j⟩

/-- A finest-scale 2-tap Haar detail atom supported strictly on adjacent indices `{1, 2}`:
    `ψ(1) = +1/√2`, `ψ(2) = -1/√2`, and `0` elsewhere. -/
noncomputable def haarBlindAtom {n : ℕ} : Fin n → ℝ :=
  fun i =>
    if i.val = 1 then (Real.sqrt 2)⁻¹
    else if i.val = 2 then -(Real.sqrt 2)⁻¹
    else 0

/-- The blind-spot Haar atom has exact unit Euclidean norm `‖ψ‖₂² = 1` whenever `n ≥ 3`. -/
theorem haarBlindAtom_unit_norm {n : ℕ} (hn : 3 ≤ n) :
    normSq (haarBlindAtom (n := n)) = 1 := by
  unfold normSq dot haarBlindAtom
  let i1 : Fin n := ⟨1, by omega⟩
  let i2 : Fin n := ⟨2, by omega⟩
  have h12 : i1 ≠ i2 := by
    intro h
    have hv := congrArg Fin.val h
    simp [i1, i2] at hv
  have hsub : ({i1, i2} : Finset (Fin n)) ⊆ Finset.univ := Finset.subset_univ _
  rw [← Finset.sum_subset hsub]
  · rw [Finset.sum_pair h12]
    have h1 : i1.val = 1 := rfl
    have h2 : i2.val = 2 := rfl
    simp only [h1, h2, ↓reduceIte, OfNat.ofNat_ne_one]
    have hsq : (Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹ = (2 : ℝ)⁻¹ := by
      rw [← mul_inv, Real.mul_self_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
    linarith
  · intro i _ hi
    have hne1 : i.val ≠ 1 := by
      intro h
      apply hi
      exact Finset.mem_insert.mpr (Or.inl (Fin.ext h))
    have hne2 : i.val ≠ 2 := by
      intro h
      apply hi
      exact Finset.mem_insert.mpr (Or.inr (Finset.mem_singleton.mpr (Fin.ext h)))
    simp [hne1, hne2]

/-- **Uniform `q`-Decimation Blind-Spot Theorem**:
    For every stride `q ≥ 3`, the unit-norm finest-scale Haar atom `ψ` supported on
    `{1, 2}` lies **identically in the kernel** of uniform `q`-decimation: `S_q(ψ) = 0`. -/
theorem uniform_decimation_kills_haar_atom {m n q : ℕ} (hq : 3 ≤ q)
    (hbound : ∀ j : Fin m, q * j.val < n) :
    uniformDecimation hbound (haarBlindAtom (n := n)) = 0 := by
  funext j
  unfold uniformDecimation haarBlindAtom
  simp only [Pi.zero_apply]
  have hne1 : q * j.val ≠ 1 := by
    cases hj : j.val with
    | zero => omega
    | succ k => nlinarith
  have hne2 : q * j.val ≠ 2 := by
    cases hj : j.val with
    | zero => omega
    | succ k => nlinarith
  simp [hne1, hne2]

/-- **Non-Identifiability Corollary**: adding any scalar multiple `α • ψ` of the blind-spot
    Haar atom leaves uniform `q`-decimation measurements unchanged while changing the signal
    by `‖α ψ‖₂² = α²`. -/
theorem uniform_decimation_non_identifiable {m n q : ℕ} (hq : 3 ≤ q)
    (hbound : ∀ j : Fin m, q * j.val < n) (z : Fin n → ℝ) (α : ℝ) :
    uniformDecimation hbound (fun i => z i + α * haarBlindAtom (n := n) i) =
    uniformDecimation hbound z := by
  funext j
  have hkill := congrFun (uniform_decimation_kills_haar_atom (n := n) hq hbound) j
  unfold uniformDecimation at hkill ⊢
  simp only [Pi.zero_apply] at hkill
  dsimp only
  rw [hkill, mul_zero, add_zero]

/-- **Integrate-and-Dump Energy Preservation on Constant Plateaus**:
    Analog integrate-and-dump over blocks of width `q > 0` (normalized by `1 / √q`)
    preserves exact Euclidean energy on EVERY constant signal `z_i = c`:
    `‖Φ_iad (c · 1)‖₂² = m · q · c² = ‖c · 1‖₂²`. -/
theorem integrate_and_dump_preserves_dc_energy {m q : ℕ} (hq : 0 < q) (c : ℝ) :
    ∑ _b : Fin m, ((Real.sqrt q)⁻¹ * ∑ _r : Fin q, c) ^ 2 = (m * q : ℝ) * c ^ 2 := by
  have hq_nonneg : (0 : ℝ) ≤ q := Nat.cast_nonneg q
  have hq_ne : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hq)
  have hterm : ((Real.sqrt q)⁻¹ * ∑ _r : Fin q, c) ^ 2 = (q : ℝ) * c ^ 2 := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [mul_pow, mul_pow, inv_pow, Real.sq_sqrt hq_nonneg]
    field_simp [hq_ne]
    ring
  rw [Finset.sum_congr rfl (fun _ _ => hterm)]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

end NcsFormal
