// Copyright (c) tensor4all contributors
// SPDX-License-Identifier: MIT
//
// Provenance (red-test stage, tensor4all/colmat-rs#325): stub. The implementation ports LAPACK
// 3.12.0 `SRC/dlarmm.f` (and `slarmm.f`) as shipped in OpenBLAS
// 791b02a1a00c996b66a894f6df93421c53b62d80; the code is identical in Reference-LAPACK 3.12.1
// `6ec7f2bc`. Reference: C. C. Kjelgaard Mikkelsen and L. Karlsson, "Blocked Algorithms for
// Robust Solution of Triangular Linear Systems", PPAM 2017.
//! DLARMM: a scale factor $s \le 1$ such that $s (C_\text{norm} + A_\text{norm} B_\text{norm})$
//! cannot overflow.
use crate::internal_prelude::*;

/// DLARMM: `anorm`, `bnorm` and `cnorm` are infinity norms of the factors of the update
/// `C <- C - A * B`; the result is `1` when no overflow is possible.
#[allow(dead_code)] // red-test stage: wired up by the implementation
pub(crate) fn larmm<T: RealField>(anorm: T, bnorm: T, cnorm: T) -> T {
	let _ = (anorm, bnorm, cnorm);
	todo!("colmat-rs#325")
}
