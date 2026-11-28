# raytracing-c

Ray tracing in a weekend in C, ported from the
[`optimized`](https://github.com/aguspiza/raytracing-nim/tree/optimized) branch of
[raytracing-nim](https://github.com/aguspiza/raytracing-nim). It writes the same
`ray.tga` as that branch, [raytracing-goose](https://github.com/aguspiza/raytracing-goose),
[raytracing-bend2](https://github.com/aguspiza/raytracing-bend2) and
[raytracing-gossamer](https://github.com/aguspiza/raytracing-gossamer), byte for byte.

![64 samples per pixel](ray.png)

## Run

One file, no dependencies beyond libm and OpenMP:

```
gcc -O3 -march=native -ffp-contract=off -fopenmp main.c -o ray -lm
./ray                  # 64 samples per pixel -> ray.tga
./ray 16               # 16 samples per pixel
./ray 16 ppm           # also write ray.ppm (P3)
./ray 16 --threads 1   # cap the worker threads (default: every CPU)
./test.sh              # builds, and checks ray.tga against the Nim/Goose/Bend one
```

On Windows the same build works with MinGW gcc, adding
`-Wa,-muse-unaligned-vector-move`: without it, gcc's 32-byte AVX stack spills
crash under Win64 (`test.sh` adds it). Add `-static` for an `.exe` that does not
need `libgomp-1.dll`. Without `-fopenmp` (clang on a stock Ubuntu has no
`omp.h`) it builds and renders on one thread.

## Same image as Nim

The math, the random numbers and the scene are those of the Nim branch,
operation by operation and all in `float`: the per-pixel xorshift32 state of
the Bend port, `in_sphere`/`in_disk` accepting points outside the unit ball and
giving up after 64 redraws, and the spheres in Bend's list order so a tie goes
the same way.

`-ffp-contract=off` is part of that: without it gcc fuses multiply-adds and a
few pixels differ in the low bits. `test.sh` fails then, and with `-ffast-math`.

The sha256 of `ray.tga` matches at 1, 4, 16 and 64 samples per pixel, on one
thread and on all, with MinGW gcc 15 on Windows and with gcc 13 and clang 18 on
Linux.

## Layout

The same as the Goose and Nim ports, in C:

- **Spheres as flat arrays.** The hit test reads centers and `r * r` from four
  `float` arrays; materials sit in their own array, read once for the sphere hit.
- **Two passes over the spheres.** The first has no branches and gcc vectorizes
  it at `-O3`; the second takes the `sqrt` only for the spheres with `disc > 0`.
- **One row per job.** `#pragma omp parallel for schedule(dynamic, 1)` hands out
  rows; each thread writes its row straight into the image. The scene is built
  before the threads start and only read after.

## Timing

1200x600, Windows 11 on a 16-thread Ryzen 7 5700U, all three built with MinGW
gcc 15.2 `-O3 -march=native`, median of 3 runs. Peak RAM is sampled every 5 ms.

| Samples, threads    | C      | Nim `optimized` | Goose  |
| ------------------- | ------ | --------------- | ------ |
| 4 spp, 1 thread     | 2.58 s | 2.69 s          | 2.45 s |
| 4 spp, 16 threads   | 0.44 s | 0.51 s          | 0.45 s |
| 64 spp, 16 threads  | 6.47 s | 6.15 s          | 6.06 s |
| Peak RAM            | 6-8 MB | 13 MB           | 8 MB   |
| Binary, stripped    | 54 KB  | 129 KB          | 74 KB  |

Laid out the same way, the three take the same time: the gap to the original
Nim port is in the data layout, not the language (see raytracing-goose's README).

## Compile time

A full build from source, WSL2 (Ubuntu 24.04) on the same machine, gcc 13.3
and Nim 2.2.12, median of 3 runs. Peak RAM is that of the largest process in
the build (`/usr/bin/time -f %M`).

| Build                                         | Wall time | Compiler peak RAM |
| --------------------------------------------- | --------- | ----------------- |
| C, gcc `-O3 -fopenmp`                         | 0.57 s    | 43 MB             |
| C, gcc `-O3`, no OpenMP                       | 0.50 s    | 43 MB             |
| Goose, emit C and gcc `-O3`                   | 1.03 s    | 60 MB             |
| Nim `optimized`, `-f` (flags in config.nims)  | 2.49 s    | 91 MB             |
