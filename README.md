# Parallel Worlds CUDA

A small CUDA image-processing project: it loads a webcam frame (or a fallback
image), runs a set of GPU filters over it, and displays the results. A second
program benchmarks the pixelation filter. The CUDA code is compiled as C++
with `clang++` — no `nvcc` required (see `CMakeLists.txt`).

## Contents

| File | What it is |
|------|------------|
| `main.cu` | The demo (`parallel_worlds`): runs every filter, shows OpenCV windows. |
| `benchmark.cu` | The timing program (`pixelate_benchmark`): console-only table. |
| `GreyFilter.cu` | Colour → greyscale. |
| `SobelFilter.cu` | Edge detection (shared memory, overlapping tiles). |
| `EffectFilter.cu` | Comic/outline effect from colour + edge image. |
| `PixelateFilter.cu` | Mosaic filter, plus the `benchmark()` timing method. |
| `ImageFilter.hpp` | Base class: GPU buffers, grid/block setup. |
| `CUDAInterface.hpp`, `helper_*.h` | CUDA helpers (`SAFE_CALL`, error checks). |

Each filter is a functor: a `__global__` kernel in the `.cu` file and an
`operator()` wrapper that does copy-in → launch → copy-out. Call like a
function: `greyFilter(input, output, w, h)`.

## Requirements

CUDA-capable GPU + `cudart`, OpenCV (core/imgproc/highgui), `clang++`
(override via `CLANG_CXX`; `g++` doesn't work with this setup), CMake ≥ 3.18.

## Building & running

`preview.png` must sit one directory **above** the source folder; CMake copies
the image into the build dir at configure time:

```
project/
├── preview.png
└── src/            <-- CMakeLists.txt + sources
    └── build/
```
(p.s. the uploaded version most probably doesn't have a build folder.) 

In the src folder follow the below command prompts to build the project.

```bash
mkdir build && cd build
cmake ..
cmake --build .
./parallel_worlds      # visual demo
./pixelate_benchmark   # timing table
```

Run both from the build directory so they find `preview.png`.

## parallel_worlds (visual demo)

Tries the default camera; if none is found it prints `No camera detected` and
falls back to `preview.png`. It opens five windows: `preview`, `converted`
(grey), `edge`, `effect` (comic), and `pixelate 8/16/32/64` — the four block
sizes tiled into one 2×2 grid. Press any key in a window to quit.

To force the still image even with a camera attached, change
`bool cameraOn = capture.isOpened();` in `main.cu` to
`... isOpened() && false;`.

## pixelate_benchmark (timing table)

Console only, always uses `preview.png` . Times the pixelation kernel for block
sizes 8/16/32/64, averaged over 100 iterations each:

```
block size      kernel avg (ms)     total avg (ms)
------------------------------------------------------------
8                       <...>              <...>
...
```

- **kernel avg** — pure GPU compute, via CUDA events (kernel launches are
  asynchronous, so a host clock alone would measure almost nothing).
- **total avg** — includes host↔device copies, measured with the host clock.

The gap between the columns is the cost of moving the image to the GPU and
back — memory transfer, not computation, dominates the runtime.

Note: 
-There is an interesting bug ,which later turned into a feature(couldn't debug it). While running **./parallel_worlds**, the console output of the **./pixelate_benchmark** is also visible.
