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
- Open: the over-allocation applies to every zeroed matrix and every global
  allocator. A 1 x 1 `f64` zero matrix takes 120 bytes instead of 64, and under
  mimalloc or jemalloc, whose aligned `alloc_zeroed` is already lazy, the extra
  bytes buy nothing. Taking the over-allocated path only above a size threshold
  (a page, or glibc's 128 KiB mmap threshold) would remove that; it is left to
  the maintainers.
- Behaviour change: the page faults that `Mat::zeros` used to take up front,
  on the calling thread, now happen at the first write to each page. For a
  matrix filled by a parallel kernel (a product into `zeros`, a factorization on
  a team) the faults happen inside the threaded region, and first-touch NUMA
  placement follows the writing threads instead of the caller.

## Verification conclusions and constraints

- `faer/tests/zeros_lazy_pages.rs` (Linux only, its own process): on this
  branch a 128 MiB `Mat::<f64>::zeros` raises `VmRSS` by under 4 MiB, then
  writing a lower-trapezoidal half (column `j`, rows `j * m / n..m`) makes
  resident exactly the pages that hold it (within 4 MiB), and writing the rest
  makes the whole 128 MiB resident. The columns span 16 base pages (8192 x 2048
  with 4 KiB pages, 131072 x 128 with 64 KiB pages), so the page rounding at the
  ends of each column's written part stays near the same fraction (0.59 of the
  buffer) for any page size. On `main` (f79457c5) the first assertion fails
  with 131080 KiB.
- The test returns early, with a message, when `MALLOC_PERTURB_` is set (glibc's
  `calloc` then writes every page) or `prctl(PR_SET_THP_DISABLE)` fails (e.g.
  in a seccomp or gVisor sandbox). It still assumes an allocator that serves a
  128 MiB `calloc` from fresh pages: glibc does (musl was not checked); ASan,
  Valgrind or a preloaded junk-filling allocator do not.
- The test disables transparent huge pages for its process
  (`prctl(PR_SET_THP_DISABLE)`). With THP set to `always` (x86_64 laptop,
  kernel 7.3), writing only the lower triangle made the whole matrix resident
  again (131532 KiB of 131072), because every 2 MiB of a column-major matrix
  holds part of that triangle. A triangle-only caller sees the saving only with
  THP off for its process or `madvise(MADV_NOHUGEPAGE)` on the buffer. The
  write-free part (a zero matrix that is not touched) holds with THP on as well.
- At page granularity the lower triangle of a 4096 x 4096 `f64` matrix is 0.67
  of the buffer, not 0.5: a column is 32 KiB (8 pages) and the triangle starts
  partway into each column's pages, so only a third stays off RSS. The fraction
  tends to one half as columns get longer (about 0.55 at `m = 10121` with 4 KiB
  pages), and with 64 KiB pages a 4096-row `f64` column fits in one page, so a
  triangle-only writer saves nothing there.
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
