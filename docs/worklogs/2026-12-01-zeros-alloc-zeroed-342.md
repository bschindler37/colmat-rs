# `Mat::zeros` from `alloc_zeroed` (colmat-rs#342)

## Decisions

- `Mat::zeros` for the native scalars (the `IS_NATIVE_*` branch of #307)
  allocates with `alloc::alloc::alloc_zeroed` instead of `alloc` followed by
  `write_bytes`. Every element is still `+0.0`, row padding included. The point
  is residency, not speed: a large zero buffer comes from fresh pages (glibc
  serves requests above its mmap threshold, at most 32 MiB, with `mmap`, and
  `calloc` skips the clear for them), so pages nobody writes never become
  resident. The motivating downstream case keeps a dense `m x m` Schur
  complement from `Mat::zeros` and writes, factors and solves only its lower
  triangle; at `m = 10121` the whole 819 MB became resident, half of it zeros
  that were never read.
- std's `System::alloc_zeroed` calls `calloc` only when the alignment is at most
  `MIN_ALIGN` (16 on x86_64 and aarch64). Above that it allocates aligned memory
  and writes the zeros itself, and the native scalars' buffers are 64-byte
  aligned (`align_for`). So the zeroed path asks for `size + align - A` bytes at
  `A = align_of::<usize>()` (at most `MIN_ALIGN` on every target), aligns the
  pointer up inside that allocation, and stores the offset to the allocation's
  start next to its layout (`alloc_offset` in `RawMatUnit` / `RawMat`). `Drop`
  frees `ptr - alloc_offset` with the stored layout. Every other allocation
  keeps `alloc` at the full alignment and an offset of 0, so the cost for them
  is one `usize` per matrix and a subtraction of zero in `Drop`.
- Rejected: plain `alloc_zeroed` at the 64-byte alignment. It is lazy under
  mimalloc or jemalloc as the global allocator, but with the default allocator
  it writes every byte, which is what #307 already did.
- Rejected: lowering the alignment of zeroed matrices to 16. Kernels and the
  row padding assume the alignment `align_for` gives.

## Verification conclusions and constraints

- `faer/tests/zeros_lazy_pages.rs` (Linux only, its own process): on this
  branch `Mat::<f64>::zeros(4096, 4096)` raises `VmRSS` by under 4 MiB, then
  writing the lower triangle makes resident exactly the pages that hold it
  (within 4 MiB), and writing the rest makes the whole 128 MiB resident. On
  `main` (f79457c5) the first assertion fails with 131084 KiB.
- The test disables transparent huge pages for its process
  (`prctl(PR_SET_THP_DISABLE)`). With THP set to `always` (x86_64 laptop,
  kernel 7.3), writing only the lower triangle made the whole matrix resident
  again (131532 KiB of 131072), because every 2 MiB of a column-major matrix
  holds part of that triangle. A triangle-only caller sees the saving only with
  THP off for its process or `madvise(MADV_NOHUGEPAGE)` on the buffer. The
  write-free part (a zero matrix that is not touched) holds with THP on as well.
- At page granularity the lower triangle of a 4096 x 4096 `f64` matrix is 0.67
  of the buffer, not 0.5: a column is 32 KiB (8 pages) and the triangle starts
  partway into each column's pages. The fraction tends to one half as columns
  get longer.
- `test_zeros_storage` (f32/f64/c32/c64, shapes with zero, one and padded
  dimensions) checks the alignment, the zero padding, and every path that frees
  or moves the buffer: drop, `into_shape`, `truncate` then regrowth inside the
  capacity, and `reserve` into a plain allocation. It passed under Miri on an
  x86_64 host; it is not added to `scripts/miri-colmat-tests.txt`, whose entries
  must have passed on aarch64.
- Not verified: other global allocators, non-glibc targets, and Windows, where
  `alloc_zeroed` at a small alignment is `HeapAlloc` with `HEAP_ZERO_MEMORY`.
  The values are correct on any allocator; only the residency claim is
  glibc-specific. No benchmark-campaign measurement: the change targets peak
  memory, not time.
