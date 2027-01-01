# Tellus

Distributed localisation and mapping for a team of robots, by Gaussian belief propagation on one factor graph.

Every robot estimates its own trajectory and its own map from odometry and from range-bearing observations of landmarks and of
other robots. No robot ever holds the whole problem. The robots exchange Gaussian beliefs over single poses and landmarks, and
add up one small linear system per step.

- **Same-Landmark factors.** Each robot keeps its own copy of every landmark. A factor states that the copies of two robots are
  the same point and so ties their maps together. All other factors stay within one robot, except for mutual observations.
- **Exact inside, messages between.** Each robot solves its own system exactly. Messages are needed only at the factors that
  two robots share, and both compute them from the beliefs they send each other.
- **A coarse level.** Messages correct local errors quickly, but an error common to the whole team slowly. A small system of
  rigid motions removes it in every step.
- **Bounded cost.** Old poses are eliminated exactly, into a prior that never leaves the robot. The full trajectory can still be
  recovered.
- **Robustness.** A gate and a robust kernel judge each observation by what the rest of the graph predicts.

This repository holds the method and a simulator in about 1200 lines of C++. All robots run in one process, without a network.

## Build and run

Tellus needs CMake, a C++20 compiler and Eigen 3.4. OpenMP is optional and only makes it faster. It has been tested with GCC 13
on Linux.

```bash
sudo apt install cmake g++ libeigen3-dev
cmake -S . -B build && cmake --build build
build/tellus --robots 64 --landmarks 80 --range 30
```

| Option | Default | Meaning |
|---|---|---|
| `--robots`, `--landmarks`, `--steps`, `--seed` | 16, 20, 200, 0 | the team, the map and the length of the run |
| `--beacons` | 0 | how many of the landmarks have known positions |
| `--range` | 20 | of the sensor, in metres |
| `--sigma-range`, `--sigma-bearing` | 0.01, 0.05 | noise of an observation, in metres and radians |
| `--corrupted` | 0 | share of the observations that are replaced by random ones |
| `--lost` | 0 | probability that an exchange between two robots, or the coarse level of a step, is lost |
| `--out` | | directory for the measurements, trajectories and maps |

The solver has options too, for example `--window 0` or `--coarse 0`. They are listed in [src/main.cpp](src/main.cpp) and
explained in [src/config.h](src/config.h).

## Compare with the centralised solution

[evaluate.py](evaluate.py) gives all measurements of a run to GTSAM, with one variable per landmark, and compares the team's
result with this centralised MAP estimate.

```bash
pip install gtsam "numpy<2"
build/tellus --landmarks 80 --range 30 --out run
python evaluate.py run
```

```text
rms distance in mm   online poses   final poses   landmark copies
Tellus to the truth         69.69         68.84             62.68
MAP to the truth                          69.41             63.07
Tellus to the MAP                          1.40              2.12
```

The same distance to the MAP estimate in other settings, as a mean over the seeds 0 to 9:

| Robots | Landmarks | Range | Final poses (mm) | Landmark copies (mm) |
|---:|---:|---:|---:|---:|
| 16 | 20 | 20 m | 37.0 | 15.2 |
| 16 | 20 | 30 m | 7.6 | 3.0 |
| 16 | 80 | 30 m | 1.5 | 2.2 |
| 64 | 20 | 20 m | 7.1 | 2.3 |
| 64 | 20 | 30 m | 1.0 | 2.2 |
| 64 | 80 | 30 m | 0.6 | 2.1 |
| 256 | 20 | 20 m | 0.9 | 2.1 |
| 256 | 20 | 30 m | 0.3 | 2.1 |
| 256 | 80 | 30 m | 0.2 | 2.1 |

## Code

| File | Content |
|---|---|
| [src/team.h](src/team.h), [src/team.cpp](src/team.cpp) | the factor graph: observations, shared maps, elimination of old poses |
| [src/solver.cpp](src/solver.cpp) | the fine level: exact solution within a robot, messages between robots, robust kernel |
| [src/coarse.cpp](src/coarse.cpp) | the coarse level: rigid motions of the robots and of the team |
| [src/geometry.h](src/geometry.h) | poses, increments and the range-bearing sensor |
| [src/config.h](src/config.h) | the parameters |
| [src/world.h](src/world.h), [src/world.cpp](src/world.cpp) | the simulated world |
| [src/main.cpp](src/main.cpp) | options and result tables |
