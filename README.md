# TASC.jl

In `TASC.jl` I use the data for all the units up to the last date before treatment to fit a low-rank linear Gaussian state-space model. Say unit 1 is treated. I leave out its observations after treatment. I keep the observations for the other units. I use Kalman filtering and Rauch-Tung-Striebel smoothing to get the path for unit 1 without treatment. This is time-aware synthetic control.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/xiangao/TASC.jl")
```

For local development:

```julia
using Pkg
Pkg.develop(path = "/home/xao/projects/software/TASC.jl")
```

## Quick Start

```julia
using TASC
using Statistics

Y, params, signal = simulate_tasc(N = 20, T = 80, d = 3, seed = 11)
T0 = 50

model = fit_tasc(Y; d = 3, T0 = T0, n_em = 30, tol = 1e-4)
pred = predict_counterfactual(model, Y)

att = mean(pred.effect[(T0 + 1):end])
```

What do we subtract from the outcome we actually observed for unit 1? For each date we subtract `pred.target` and get `pred.effect`. Under our model we also have a variance for that one date, `pred.variance`. We calculate it from the covariance of the smoothed latent state.

## Documentation

Documentation and vignettes are published at:

https://xiangao.github.io/TASC.jl/

To build them locally:

```bash
julia --project=docs docs/make.jl
```

The generated docs are written to `docs/build`.
