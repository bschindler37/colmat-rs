// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (red-test stage, tensor4all/colmat-rs#325): stub. The implementation ports LAPACK
// 3.12.0 `SRC/dlaln2.f` as shipped in OpenBLAS 791b02a1a00c996b66a894f6df93421c53b62d80,
// restricted to the case `?TRSYL` uses (`na = 2`, `nw = 1`, `ca = d1 = d2 = 1`, `wi = 0`).
//! DLALN2 restricted to `na = 2`, `nw = 1`, `wi = 0`, `ca = d1 = d2 = 1`: solves
//! $(\mathrm{op}(A) - w I) x = \mathrm{scale} \cdot b$ for a $2 \times 2$ real $A$ and a real
//! shift $w$, perturbing near-singular pivots to `smin`.
use crate::internal_prelude::*;

/// result of [`laln2_2x1`]
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Laln2<T> {
	/// the solution `x`
	pub x: [T; 2],
	/// `scale <= 1`, chosen to keep `x` from overflowing
	pub scale: T,
	/// the infinity norm of `x`
	pub xnorm: T,
	/// LAPACK `info = 1`: a pivot below `smin` was perturbed
	pub perturbed: bool,
}

/// restricted DLALN2: `a` is `2 x 2`, `ltrans` solves with its transpose, `wr` is the real
/// shift, `b` the right-hand side
#[allow(dead_code)] // red-test stage: wired up by the implementation
pub(crate) fn laln2_2x1<T: RealField>(
	ltrans: bool,
	smin: T,
	a: MatRef<'_, T>,
	wr: T,
	b: [T; 2],
) -> Laln2<T> {
	let _ = (ltrans, smin, a, wr, b);
	todo!("colmat-rs#325")
}
