// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (red-test stage, tensor4all/colmat-rs#325): stub. The implementation ports LAPACK
// 3.12.0 `SRC/dlasy2.f` (and `slasy2.f`) as shipped in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80; the arithmetic is identical to Reference-LAPACK
// 3.12.1 `6ec7f2bc` (only a doc-group comment differs). It is a separate port from the private
// `lasy2` and `lasy2_12_21` of `schur::real_schur`, which stay untouched.
//! full DLASY2: solves $\mathrm{op}(T_L) X + \mathrm{isgn} \cdot X \mathrm{op}(T_R) = \mathrm{scale}
//! \cdot B$ for $1 \times 1$ or $2 \times 2$ real $T_L$ and $T_R$.
use super::SylvesterSign;
use crate::internal_prelude::*;

/// result of [`lasy2`]
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Lasy2<T> {
	/// `scale <= 1`, chosen to keep `X` from overflowing
	pub scale: T,
	/// the infinity norm of `X`
	pub xnorm: T,
	/// LAPACK `info = 1`: perturbed pivots were used
	pub perturbed: bool,
}

/// DLASY2 for `n1, n2 in {1, 2}`: `tl` is `n1 x n1`, `tr` is `n2 x n2`, `b` and the output `x`
/// are `n1 x n2`; `ltranl` / `ltranr` transpose `tl` / `tr`.
#[allow(clippy::too_many_arguments)] // LAPACK argument list, kept flat
#[allow(dead_code)] // red-test stage: wired up by the implementation
pub(crate) fn lasy2<T: RealField>(
	ltranl: bool,
	ltranr: bool,
	sign: SylvesterSign,
	n1: usize,
	n2: usize,
	tl: MatRef<'_, T>,
	tr: MatRef<'_, T>,
	b: MatRef<'_, T>,
	x: MatMut<'_, T>,
) -> Lasy2<T> {
	let _ = (ltranl, ltranr, sign, n1, n2, tl, tr, b, x);
	todo!("colmat-rs#325")
}
