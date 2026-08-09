# Active Di-Patch Colloid Brownian Dynamics

A compact quasi-two-dimensional Brownian-dynamics simulation inspired by
photoactive TiO2-TPM di-patch colloids. It explores how short-range equatorial
attraction and anisotropic active repulsion can reorganize a dense suspension
into an open particle network.

![Reference final state](example/reference/final_snapshot.png)

## How the model works

Each particle has two equivalent active poles and a TPM-rich equator. Its
motion combines:

- soft steric exclusion between particle bodies;
- short-range TPM attraction, strongest at equatorial contacts;
- screened repulsion between the two pairs of active poles;
- angular shielding by nearer particles;
- a weaker inward osmotic drift; and
- translational and rotational Brownian motion.

The active terms are represented as direct pairwise interactions. Particle
positions and orientations are integrated with an overdamped
Euler-Maruyama scheme under periodic boundary conditions.

Contact networks, local open order and six-member holes are measured after
the trajectory is generated. They do not affect the dynamics.

## Reference run

The default run uses the parameter set that produced the included example:

```text
particles = 512
area fraction = 0.58
steps = 180000
stored frames = 501
seed = 25
TPM attraction = 6.2
activity density = 2.5
osmotic strength = 0.30
```

Its final structure has:

| measurement | value |
|---|---:|
| local open-order fraction | 0.703125 |
| largest open-order domain | 0.701172 |
| four-coordinate fraction | 0.792969 |
| strict six-member holes | 42 |
| late hole persistence | 0.976191 |

The initial configuration is a dense staggered arrangement with random
particle orientations. During the run it relaxes into the open network shown
above.

You can also view the [evolution GIF](example/reference/evolution.gif), the
[orientation close-up](example/reference/orientation_zoom.png), and the
[complete numerical summary](example/reference/summary.json).

## Installation

Python 3.12 or 3.13 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Running the simulation

Run the reference parameters:

```bash
python run.py --output outputs/reference
```

Create a GIF or save the full trajectory:

```bash
python run.py --gif --output outputs/reference
python run.py --save-trajectory --output outputs/reference
```

Run a short software check:

```bash
python run.py --quick --output outputs/quick
```

The first run compiles the Numba kernel. The full reference integration takes
about one minute on a recent laptop, followed by structural analysis and
plotting.

Selected parameters can be changed from the command line:

```bash
python run.py --epsilon-tpm 5.0 --output outputs/weaker_attraction
python run.py --activity-density 2.0 --output outputs/weaker_repulsion
python run.py --osmotic-strength 0.0 --output outputs/no_osmotic_drift
```

Use `python run.py --help` to see all available options.

## Outputs

Each run writes:

- `summary.json`: parameters and final measurements;
- `frame_metrics.csv`: measurements for every stored frame;
- `initial_snapshot.png` and `final_snapshot.png`;
- `orientation_zoom.png`: a local view of particle axes and poles;
- `history.png`: structural evolution; and
- optionally, `evolution.gif` and `trajectory.npz`.

## Repository layout

```text
run.py                  command-line runner
di_patch/model.py       interactions and Brownian integrator
di_patch/analysis.py    contact and open-order analysis
di_patch/visualize.py   figures and GIF generation
tests/test_model.py     regression tests
docs/MODEL.md           model equations and parameters
docs/VALIDATION.md      reference checks across random seeds
example/reference/      reference result
```

Run the tests with:

```bash
python -m unittest discover -s tests -v
```

## Further details

The simulation uses reduced length and time units. Its screening, shielding
and osmotic coefficients are effective parameters rather than direct
experimental measurements. See [docs/MODEL.md](docs/MODEL.md) for the full
model definition.
