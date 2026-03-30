# Doom Navigation Bot (AGV Task 4)

This project implements an automated navigation system within the ViZDoom environment. It covers path generation and simulation tasks using high-performance Python libraries and is managed using the `uv` package manager.

## Overview
DEMO:  https://drive.google.com/file/d/1T-ZMDzM6UZLHsu7VhV_1ZG3M80ielumo/view



The goal of this project is to develop a bot capable of navigating 3D environments in Doom. The project is split into two primary tasks:
* **Task 1:** Path generation logic and basic simulation to follow the path.
* **Task 2:** Path finding in 3d space with the depth buffer only.

## Tech Stack

- **Core:** [ViZDoom](https://vizdoom.cs.put.poznan.pl/) (Doom-based AI Research Platform)
- **Computation:** `numpy`, `scipy`, `numba` (JIT acceleration)
- **Visualization:** `matplotlib`, `opencv-python`
- **Tooling:** `uv` (Fast Python package manager)

## Installation

Ensure you have [uv installed](https://docs.astral.sh/uv/getting-started/installation/). Then, synchronize the environment:

```bash
# Install dependencies and create a virtual environment
uv sync
```

## Running

### For Task 1
```bash
# Generate the path for the bot to follow and save in temp/path.npy
uv run -u scripts.task_1.generate_path
# Run the simulation and follow the path
uv run -u scripts.task_1.run_simulation
```

### For Task 2
```bash
# Run simulation
uv run -u scripts.task_2.run_simulation
```
