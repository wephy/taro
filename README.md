# Taro

Taro trains physics-informed neural networks with the DSGNAR optimiser.

[![arXiv](https://img.shields.io/badge/arXiv-2612.19408-b31b1b.svg)](https://arxiv.org/abs/2612.19408)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/mosaic-dark.webp">
  <img src="media/mosaic-light.webp" alt="Nine solutions computed with Taro: a cylinder wake, a lid-driven cavity with its corner eddies, Kovasznay flow from 50 velocity samples, a 3D backward-facing step, flow past a NACA 0012 section, Kolmogorov flow, Kuramoto–Sivashinsky, complex Ginzburg–Landau and Landau damping, each labelled with its relative error or Reynolds number" width="100%">
</picture>

A problem is a set of conditions on a function *u*: a differential equation,
its initial and boundary conditions, data. A network represents *u*, and
DSGNAR, a doubly sketched Gauss–Newton optimiser with a novel step selection procedure, trains it to satisfy them.
The method is described in the paper [*Robust and accurate physics-informed
neural networks*](https://arxiv.org/abs/2612.19408) (Webb and Cartis), and every solved problem is recorded at
[taro.wephy.com](https://taro.wephy.com).

## Watch it train

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/train-ldc-dark.webp">
  <img src="media/train-ldc-light.webp" alt="Recording of a run on the lid-driven cavity at Reynolds number 100: the speed and its error, beside the relative error, the loss, the ratio and its target, the regularisation, the radius, the truncation size, the residual of each condition and the weights, iteration by iteration" width="100%">
</picture>

The lid-driven cavity at Re = 100: the solution, its error and the
optimiser's record as training proceeds.

## Gallery

<img src="media/wake.webp" alt="Vorticity behind a cylinder in a channel at Reynolds number 1000, shedding a vortex street" width="100%">

Vortex street behind a cylinder, Re = 1000.

<table>
<tr>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/cavity-re10000-dark.webp">
  <img src="media/cavity-re10000-light.webp" alt="Streamlines over the speed in a lid-driven cavity at Reynolds number 10,000, with eddies in three corners" width="100%">
</picture>
<br>Lid-driven cavity, Re = 10,000.
</td>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/stokes-wedge-dark.webp">
  <img src="media/stokes-wedge-light.webp" alt="Tracer particles circling in Stokes flow in a wedge, the view zooming from the whole wedge into its apex through five nested counter-rotating eddies" width="100%">
</picture>
<br>Moffatt eddies in a wedge.
</td>
</tr>
</table>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/step3d-dark.webp">
  <img src="media/step3d-light.webp" alt="Streamlines of the flow over a backward-facing step in three dimensions, with the recirculation behind the step" width="100%">
</picture>

3D backward-facing step, Re = 1000.

## Results

A selection from the paper's table of results. The error is relative, in
the norm and of the quantity given; for the inverse problem it is that of
the recovered coefficient. Times are compute times on one NVIDIA H100,
without compilation. Every problem is at
[taro.wephy.com](https://taro.wephy.com).

| Problem | Measure | Relative error | Time (s) |
|---|---|---:|---:|
| Helmholtz | L², *u* | 3.6e-14 | 97 |
| 10D Poisson | L², *u* | 3.1e-16 | 1,904 |
| Lid-driven cavity | L², velocity | 3.1e-10 | 1,959 |
| NACA 0012, manufactured | L², velocity | 1.3e-11 | 8,252 |
| Viscous Burgers | L², *u* | 2.3e-15 | 191 |
| Cahn–Hilliard | L², *u* | 2.4e-14 | 14,407 |
| 100D Hamilton–Jacobi–Bellman | L², *u* | 3.8e-10 | 29,420 |
| Korteweg–de Vries | L², *u* | 5.6e-13 | 555 |
| Kuramoto–Sivashinsky | L², *u* | 1.7e-10 | 13,462 |
| Kovasznay flow, identification | viscosity | 3.9e-14 | 510 |

## Installation

```bash
git clone https://github.com/wephy/taro
cd taro
pip install -e .
```

Every command and path below is written from inside the clone; keep your
scripts there too.

Install the build of [JAX](https://docs.jax.dev/en/latest/installation.html)
for your GPU first. Everything runs in double precision. JAX takes the first
GPU of the machine; to use another, name it, as in
`CUDA_VISIBLE_DEVICES=2 python examples/burgers.py`.

## A problem and a run

```python
import jax.numpy as jnp
import taro
from taro import grad, grad2, sampling

X, T = 0, 1


def pde(u, x):
    """The residual of u_t + u u_x = 0.01 u_xx at one point."""
    return grad(u, x, T) + u(x) * grad(u, x, X) - 0.01 * grad2(u, x, X)


problem = taro.Problem(
    name="burgers",
    space=[(-1.0, 1.0)],
    time=(0.0, 1.0),
    conditions={
        "pde": taro.Condition(pde, sampling.interior, n=2**15),
        "ic": taro.Initial(lambda x: -jnp.sin(jnp.pi * x[X]), sampling.initial_line, n=2**14),
    },
    reference="examples/data/burgers.npz",
)

config = taro.Config(
    network=lambda key: taro.SineNetwork(key, problem, hidden=(50,) * 4, periodic=True),
)

run = taro.train(problem, config, view=True)
```

A condition is a residual, zero where the condition holds, with the points
at which it is imposed. The residual takes the network and one point, and
derivatives are written as in the mathematics. `Initial` is the state at the
start of a time subdomain: the given state on the first subdomain, and the solution of
the subdomain before on every later one.

Each residual is a scalar condition with a weight of its own, and a name: the
condition's, `pde`, or with several residuals `pde.key` where they are given
as a dictionary (`ic.u` for the output `u` of an initial state, `ic.0` where
they have no names). A condition split into intervals of time by `time_bins`
adds the interval in brackets: `pde[0]`, `pde.u[1]`.
`taro.condition_names(problem, network)` returns the names a run records.

`train` returns the run. `run(x)` evaluates the solution at points, and
`run.history` holds every iteration.

## Networks

| Network | For | |
|---|---|---|
| `taro.SineNetwork(key, problem, hidden)` | a few dimensions, time subdomains | sine layers on the normalised inputs, with `periodic=True` on their periodic embedding |
| `taro.SeparableNetwork(key, problem, rank, hidden, head)` | many dimensions | one sine branch for each input, multiplied across the inputs, and a sine head on the products |

The separable network grows linearly with the number of inputs. It suits a
solution that is close to a short sum of products of functions of one
variable, and fails on one that is not. `laplacian(u, x)` uses its exact
Laplacian, which costs one pass over the branches. Give it many more points
than it has parameters, and the whole time interval as one subdomain
(`examples/poisson_5d.py`).

Any Equinox module can be trained in their place. `taro.n_parameters(network)`
counts the parameters of a network, to size the sketches by.

## Following a run

Every run is recorded in a directory of its own, `runs/<name>-<time>` by
default: its settings, one line per iteration with every quantity of the
optimiser, snapshots of the solution, and the network of each time subdomain.

With `view=True`, and no `taro view` already serving the run, `train` serves a
page that follows the run while it trains, and prints its address. The same
page examines runs afterwards, and follows any still training:

```bash
taro view runs/              # every run in a directory
taro view runs/burgers       # one run
taro export runs/burgers     # one run as a single file, burgers.html
```

Opened on a directory, the page lists its runs: those training now, with how
far they have got, then the earlier ones. Until a run's first iteration, its
page says that it is compiling. While `taro view` serves a directory it keeps
a note of its address there, and a run recorded under that directory prints
the address of its own page before anything is compiled. A run that prints no
address found no viewer serving it: start `taro view` again.

The page shows the solution and its error beside the traces of the optimiser:
the loss with the error, the regularisation, the step length with the
gradient, the ratio and its target, the truncation size and the weights.
Clicking an iteration shows its searches for the target step, on one graph.

**On a remote machine.** The page is served to the machine that holds the
runs, and to no other. Reached over SSH, `taro view`, and a run that serves
its own page, print the command that brings the page to your own machine:

```bash
ssh -N -L 8642:127.0.0.1:8642 you@machine    # on your own machine
```

Then open `http://127.0.0.1:8642/` there. An editor connected to the remote
machine, such as VS Code, forwards the port itself when the printed address
is clicked: run `taro view` on the machine the editor is connected to, which
need not be the one that trains if they share the runs. A file written by
`taro export` needs none of this: copy it and open it.

## Settings

Every setting has a default, taken from the paper's table of defaults. The
sketch sizes are the exception: the paper chooses them for each problem, and
the default here is a rule of thumb. The settings most often set:

| Setting | Default | |
|---|---|---|
| `network` | | a function from a random key to a network |
| `dt` | one subdomain | length of a time subdomain |
| `subdomain_boundaries` | none | the times at which subdomains of unequal length meet, in place of `dt` |
| `parameter_sketch` | about half the parameters | columns of the sketched Jacobian |
| `residual_sketch` | twice that | rows of the sketched Jacobian |
| `n_hashes` | 4 | hashes of the residual sketch; 0 keeps every residual row and sketches none |
| `refresh_every` | never | draw the points afresh every this many iterations |
| `fixed_q` | adaptive | fix the truncation size, for fast approximate runs |
| `loss_fall`, `lambda_fall` | 5, 8 | decades the loss, or the regularisation, must fall before stage 2 may start: fewer start it sooner |
| `lambda_history` | 30 | iterations of the regularisation that the switch to stage 2 reads |
| `weight_balance` | `"bound"` | the quantity balanced across the conditions |
| `fixed_weights` | none | a weight for each condition named, which it keeps; the others are balanced |
| `max_radius` | 10 | the longest step; a network can name a shorter one, as the separable network does |
| `seed` | 0 | the seed of the network, the points and the sketches |
| `cache` | `~/.cache/taro` | where compiled programs are kept, so that a problem compiles once |

`taro/config.py` lists them all, grouped as in the paper.

## The code

Each module does one thing, and most implement one idea of the paper.

| Module | |
|---|---|
| `problem.py` | a problem as a set of conditions |
| `networks.py`, `operators.py`, `sampling.py` | the two networks, derivatives, points |
| `sketch.py` | the residual sketch and the parameter sketch |
| `model.py` | the sketched model, built batch by batch |
| `factorise.py` | the dense and the truncated factorisation |
| `search.py` | the step family, its correction, the telescoping search |
| `dsgnar.py` | one iteration: build, factorise, search |
| `weights.py` | balancing the conditions |
| `stages.py` | the two stages, the target from the curvature, the exits |
| `train.py` | training, subdomain by subdomain in time |
| `run.py`, `reference.py`, `viewer/` | the record of a run, its error, its page |
| `config.py`, `batching.py`, `__main__.py` | the settings, the batch sizes, the `taro` command |

## Examples

| | |
|---|---|
| `examples/burgers.py` | the viscous Burgers equation |
| `examples/poisson.py` | a steady problem with an exact solution |
| `examples/poisson_5d.py` | a problem in five dimensions, with the separable network |
| `examples/burgers_identification.py` | an inverse problem: two coefficients from data |

## Tests

```bash
pip install -e ".[test]"
JAX_PLATFORMS=cpu pytest
```

## Citation

```bibtex
@misc{webb2026robust,
  title         = {Robust and accurate physics-informed neural networks},
  author        = {Webb, Joseph and Cartis, Coralia},
  year          = {2026},
  eprint        = {2612.19408},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.19408},
  url           = {https://arxiv.org/abs/2612.19408}
}
```

## Licence

Copyright (c) 2026 Joseph Webb. Taro is free software, released under the GNU
General Public License, version 3 ([`LICENSE`](LICENSE)). It comes without
any warranty. The viewer includes the Libertinus fonts, under the SIL Open
Font License (`taro/viewer/fonts/OFL.txt`).
