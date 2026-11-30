// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (red-test stage, tensor4all/colmat-rs#325): this file holds the
// public signatures of the Sylvester and continuous Lyapunov solvers as
// `todo!()` stubs. The implementation ports LAPACK 3.12.0 (as shipped in
// OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80, `lapack-netlib/SRC`)
// `?TRSYL` and `?TRSYL3` for `f32`/`f64`/`c32`/`c64`; the arithmetic of both is
// identical to Reference-LAPACK 3.12.1 `6ec7f2bc`. Port files, one per LAPACK
// routine, are added with the implementation: `trsyl_real.rs`, `trsyl_cplx.rs`,
// `trsyl3.rs`, and the helpers below.
//! the Sylvester equation $A X + X B = C$ and the continuous Lyapunov equation
//! $A X + X A^H = Q$.
//!
//! [`sylvester`] and [`continuous_lyapunov`] are Bartels-Stewart drivers:
//! Schur-decompose the coefficient matrices, solve the triangular
//! (quasi-triangular for real input) problem with the kernels
//! [`sylvester_from_schur_real`] and [`sylvester_from_schur_cplx`], which
//! mirror LAPACK's `?TRSYL` and `?TRSYL3`, and transform back.
//!
//! **red-test stage**: every function here is a `todo!()` stub
//! (tensor4all/colmat-rs#325).
use crate::internal_prelude::*;
use linalg::evd::hessenberg::HessenbergParams;
use linalg::evd::schur::SchurParams;

pub(crate) mod laln2;
pub(crate) mod larmm;
pub(crate) mod lasy2;
#[cfg(test)]
mod tests;
mod trsyl3;
mod trsyl_cplx;
mod trsyl_real;

/// error of [`sylvester`] and [`continuous_lyapunov`]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SylvesterError {
	/// $A$ and $-B$ (Lyapunov: $A$ and $-A^H$) have common or very close
	/// eigenvalues. LAPACK perturbed the near-singular pivots and solved; `X`
	/// holds that perturbed solution, back-transformed and rescaled.
	NearCommonEigenvalues,
	/// non-finite input, Schur (QR) nonconvergence, or a solution that is not
	/// representable after removing LAPACK's scale factor. `X` is unspecified,
	/// except for non-finite input, where it is not written.
	NoConvergence,
}

/// what `?TRSYL`/`?TRSYL3` return besides the solution: the solution written to
/// `C` solves $\mathrm{op}(A) X \pm X \mathrm{op}(B) = \mathrm{scale} \cdot
/// C_\text{original}$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TrsylReport<R> {
	/// $0 \le \mathrm{scale} \le 1$, chosen to keep `X` from overflowing (`0`
	/// only from the blocked path, when no representable scaling exists)
	pub scale: R,
	/// LAPACK `info = 1`: perturbed values were used
	pub near_common: bool,
}

/// $\mathrm{op}(\cdot)$ of the kernel: LAPACK `'N'`, or `'T'` (real) / `'C'`
/// (complex)
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SylvesterOp {
	/// `'N'`
	Identity,
	/// `'T'` for real input, `'C'` for complex input
	Adjoint,
}

/// `isgn` of the kernel: $\mathrm{op}(A) X + X \mathrm{op}(B)$ or
/// $\mathrm{op}(A) X - X \mathrm{op}(B)$
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SylvesterSign {
	/// `isgn = +1`
	Plus,
	/// `isgn = -1`
	Minus,
}

/// the algorithm of the kernels
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TrsylMethod {
	/// [`Blocked`](Self::Blocked) when $\min(m, n) \ge$ `blocked_threshold`, else
	/// [`Unblocked`](Self::Unblocked)
	Auto,
	/// LAPACK `?TRSYL`
	Unblocked,
	/// LAPACK `?TRSYL3`, including its own fallback to `?TRSYL` when either
	/// dimension has one tile
	Blocked,
}

/// kernel tuning parameters
#[derive(Copy, Clone, Debug)]
pub struct TrsylParams {
	/// the algorithm, [`TrsylMethod::Auto`] by default
	pub method: TrsylMethod,
	/// tile size of [`TrsylMethod::Blocked`]; `0` = LAPACK 3.12.0's `ILAENV(1,
	/// '?TRSYL')`, and values below 8 are raised to 8, as in `?TRSYL3`
	pub block_size: usize,
	/// crossover of [`TrsylMethod::Auto`]; provisional default `0` (= always
	/// `?TRSYL3`, i.e. LAPACK's own behaviour) until the faer-benchmark
	/// campaign measures it
	pub blocked_threshold: usize,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}

impl<T: ComplexField> Auto<T> for TrsylParams {
	fn auto() -> Self {
		Self {
			method: TrsylMethod::Auto,
			block_size: 0,
			blocked_threshold: 0,
			non_exhaustive: NonExhaustive(()),
		}
	}
}

/// Sylvester and Lyapunov driver tuning parameters
#[derive(Copy, Clone, Debug)]
pub struct SylvesterParams {
	/// Hessenberg reduction of the coefficient matrices
	pub hessenberg: HessenbergParams,
	/// Schur decomposition of the coefficient matrices
	pub schur: SchurParams,
	/// the triangular solve
	pub trsyl: TrsylParams,
	#[doc(hidden)]
	pub non_exhaustive: NonExhaustive,
}

impl<T: ComplexField> Auto<T> for SylvesterParams {
	fn auto() -> Self {
		Self {
			hessenberg: <HessenbergParams as Auto<T>>::auto(),
			schur: <SchurParams as Auto<T>>::auto(),
			trsyl: <TrsylParams as Auto<T>>::auto(),
			non_exhaustive: NonExhaustive(()),
		}
	}
}

/// computes the size and alignment of the workspace required by
/// [`sylvester_from_schur_real`] / [`sylvester_from_schur_cplx`] for `A` of
/// shape `m x m` and `B` of shape `n x n`
///
/// # Examples
/// ```no_run
/// use colmat::linalg::evd::sylvester_from_schur_scratch;
/// let req = sylvester_from_schur_scratch::<f64>(
/// 	4,
/// 	3,
/// 	colmat::ParShape::Seq,
/// 	Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn sylvester_from_schur_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	par: ParShape,
	params: Spec<TrsylParams, T>,
) -> StackReq {
	let _ = par;
	if use_blocked(&params, m, n) {
		trsyl3::trsyl3_scratch::<T>(m, n, params.block_size)
	} else {
		StackReq::EMPTY
	}
}

/// whether the kernel runs `?TRSYL3` for an `m x n` problem
fn use_blocked(params: &TrsylParams, m: usize, n: usize) -> bool {
	match params.method {
		TrsylMethod::Unblocked => false,
		TrsylMethod::Blocked => true,
		TrsylMethod::Auto => Ord::min(m, n) >= params.blocked_threshold,
	}
}

/// solves $\mathrm{op}(A) X \pm X \mathrm{op}(B) = \mathrm{scale} \cdot C$ for
/// upper quasi-triangular `A` (`m x m`) and `B` (`n x n`), mirroring LAPACK's
/// `?TRSYL` / `?TRSYL3`.
///
/// a nonzero subdiagonal entry opens a $2 \times 2$ block; no two consecutive
/// ones; entries below the first subdiagonal are not read. `C` (`m x n`) is
/// overwritten by `X`. Non-finite input gives an unspecified output, without a
/// panic.
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Examples
/// ```no_run
/// use colmat::linalg::evd::*;
/// use colmat::{Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[2.0f64]];
/// let b = mat![[1.0f64]];
/// let mut c = mat![[6.0f64]];
/// let mut mem = MemBuffer::new(sylvester_from_schur_scratch::<f64>(
/// 	1,
/// 	1,
/// 	colmat::ParShape::Seq,
/// 	Default::default(),
/// ));
/// let report = sylvester_from_schur_real(
/// 	SylvesterOp::Identity,
/// 	SylvesterOp::Identity,
/// 	SylvesterSign::Plus,
/// 	a.as_ref(),
/// 	b.as_ref(),
/// 	c.as_mut(),
/// 	Par::Seq,
/// 	MemStack::new(&mut mem),
/// 	Default::default(),
/// );
/// assert_eq!(report.scale, 1.0);
/// assert_eq!(c[(0, 0)], 2.0);
/// ```
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
pub fn sylvester_from_schur_real<T: RealField>(
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	A: MatRef<'_, T>,
	B: MatRef<'_, T>,
	C: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<TrsylParams, T>,
) -> TrsylReport<T> {
	let (ta, tb) = (op_a == SylvesterOp::Adjoint, op_b == SylvesterOp::Adjoint);
	if use_blocked(&params, C.nrows(), C.ncols()) {
		trsyl3::trsyl3(
			ta,
			tb,
			sign,
			A,
			B,
			C,
			par,
			stack,
			params.block_size,
			|a, b, c| trsyl_real::trsyl_real(ta, tb, sign, a, b, c),
		)
	} else {
		trsyl_real::trsyl_real(ta, tb, sign, A, B, C)
	}
}

/// complex version of [`sylvester_from_schur_real`]: `A` and `B` are upper
/// triangular (entries below the diagonal are not read).
///
/// # Panics
/// Panics on a real `T`, on incompatible dimensions or on insufficient scratch.
///
/// # Examples
/// ```no_run
/// use colmat::linalg::evd::*;
/// use colmat::{Par, c64, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[c64::new(2.0, 0.0)]];
/// let b = mat![[c64::new(1.0, 0.0)]];
/// let mut c = mat![[c64::new(6.0, 0.0)]];
/// let mut mem = MemBuffer::new(sylvester_from_schur_scratch::<c64>(
/// 	1,
/// 	1,
/// 	colmat::ParShape::Seq,
/// 	Default::default(),
/// ));
/// let report = sylvester_from_schur_cplx(
/// 	SylvesterOp::Identity,
/// 	SylvesterOp::Identity,
/// 	SylvesterSign::Plus,
/// 	a.as_ref(),
/// 	b.as_ref(),
/// 	c.as_mut(),
/// 	Par::Seq,
/// 	MemStack::new(&mut mem),
/// 	Default::default(),
/// );
/// assert_eq!(report.scale, 1.0);
/// assert_eq!(c[(0, 0)], c64::new(2.0, 0.0));
/// ```
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
pub fn sylvester_from_schur_cplx<T: ComplexField>(
	op_a: SylvesterOp,
	op_b: SylvesterOp,
	sign: SylvesterSign,
	A: MatRef<'_, T>,
	B: MatRef<'_, T>,
	C: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<TrsylParams, T>,
) -> TrsylReport<T::Real> {
	crate::assert!(!T::IS_REAL);
	let (ta, tb) = (op_a == SylvesterOp::Adjoint, op_b == SylvesterOp::Adjoint);
	if use_blocked(&params, C.nrows(), C.ncols()) {
		trsyl3::trsyl3(
			ta,
			tb,
			sign,
			A,
			B,
			C,
			par,
			stack,
			params.block_size,
			|a, b, c| trsyl_cplx::trsyl_cplx(ta, tb, sign, a, b, c),
		)
	} else {
		trsyl_cplx::trsyl_cplx(ta, tb, sign, A, B, C)
	}
}

/// computes the size and alignment of the workspace required by [`sylvester`]
/// for `A` of shape `m x m` and `B` of shape `n x n`
///
/// # Examples
/// ```no_run
/// use colmat::linalg::evd::sylvester_scratch;
/// let req = sylvester_scratch::<f64>(
/// 	4,
/// 	3,
/// 	colmat::ParShape::Seq,
/// 	Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn sylvester_scratch<T: ComplexField>(
	m: usize,
	n: usize,
	par: ParShape,
	params: Spec<SylvesterParams, T>,
) -> StackReq {
	let _ = (m, n, par, params);
	todo!("colmat-rs#325")
}

/// solves $A X + X B = C$ ($A$ is `m x m`, $B$ is `n x n`, $C$ and $X$ are `m x
/// n`); real input uses the real Schur form.
///
/// `X` is workspace and is fully overwritten on success.
///
/// # Errors
/// - [`SylvesterError::NearCommonEigenvalues`]: $A$ and $-B$ have common or
///   very close eigenvalues; `X` holds LAPACK's perturbed solution.
/// - [`SylvesterError::NoConvergence`]: non-finite input (`X` is not written),
///   Schur nonconvergence, or a solution that is not representable.
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Examples
/// ```no_run
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[2.0f64, 1.0], [0.0, 3.0]];
/// let b = mat![[1.0f64]];
/// let c = mat![[1.0f64], [2.0]];
/// let mut x = Mat::<f64>::zeros(2, 1);
/// let mut mem = MemBuffer::new(sylvester_scratch::<f64>(
/// 	2,
/// 	1,
/// 	colmat::ParShape::Seq,
/// 	Default::default(),
/// ));
/// sylvester(
/// 	a.as_ref(),
/// 	b.as_ref(),
/// 	c.as_ref(),
/// 	x.as_mut(),
/// 	Par::Seq,
/// 	MemStack::new(&mut mem),
/// 	Default::default(),
/// )
/// .unwrap();
/// assert!((&a * &x + &x * &b - &c).norm_l2() < 1e-14);
/// ```
pub fn sylvester<T: ComplexField>(
	A: MatRef<'_, T>,
	B: MatRef<'_, T>,
	C: MatRef<'_, T>,
	X: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SylvesterParams, T>,
) -> Result<(), SylvesterError> {
	let _ = (A, B, C, X, par, stack, params);
	todo!("colmat-rs#325")
}

/// computes the size and alignment of the workspace required by
/// [`continuous_lyapunov`] for `A` of shape `n x n`
///
/// # Examples
/// ```no_run
/// use colmat::linalg::evd::continuous_lyapunov_scratch;
/// let req = continuous_lyapunov_scratch::<f64>(
/// 	4,
/// 	colmat::ParShape::Seq,
/// 	Default::default(),
/// );
/// let _buffer = dyn_stack::MemBuffer::new(req);
/// ```
pub fn continuous_lyapunov_scratch<T: ComplexField>(
	n: usize,
	par: ParShape,
	params: Spec<SylvesterParams, T>,
) -> StackReq {
	let _ = (n, par, params);
	todo!("colmat-rs#325")
}

/// solves $A X + X A^H = Q$ (the SciPy sign convention), with one Schur
/// decomposition of $A$. `X` is not symmetrized.
///
/// For the controllability Gramian $P$ of $\dot x = A x + B_c u$ (Hurwitz $A$),
/// solve $A P + P A^H = -B_c B_c^H$, i.e. pass $Q = -B_c B_c^H$.
///
/// # Errors
/// As [`sylvester`]; the eigenvalue condition is on $\lambda_i +
/// \bar\lambda_j$.
///
/// # Panics
/// Panics on incompatible dimensions or insufficient scratch.
///
/// # Examples
/// ```no_run
/// use colmat::linalg::evd::*;
/// use colmat::{Mat, Par, mat};
/// use dyn_stack::{MemBuffer, MemStack};
/// let a = mat![[-1.0f64]];
/// let q = mat![[-1.0f64]];
/// let mut x = Mat::<f64>::zeros(1, 1);
/// let mut mem = MemBuffer::new(continuous_lyapunov_scratch::<f64>(
/// 	1,
/// 	colmat::ParShape::Seq,
/// 	Default::default(),
/// ));
/// continuous_lyapunov(
/// 	a.as_ref(),
/// 	q.as_ref(),
/// 	x.as_mut(),
/// 	Par::Seq,
/// 	MemStack::new(&mut mem),
/// 	Default::default(),
/// )
/// .unwrap();
/// assert!((x[(0, 0)] - 0.5).abs() < 1e-15);
/// ```
pub fn continuous_lyapunov<T: ComplexField>(
	A: MatRef<'_, T>,
	Q: MatRef<'_, T>,
	X: MatMut<'_, T>,
	par: Par,
	stack: &mut MemStack,
	params: Spec<SylvesterParams, T>,
) -> Result<(), SylvesterError> {
	let _ = (A, Q, X, par, stack, params);
	todo!("colmat-rs#325")
}
