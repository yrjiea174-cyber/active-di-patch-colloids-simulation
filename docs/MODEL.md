# Model details

## Particle state

Particle `i` has a two-dimensional centre `r_i` and an in-plane axis

```text
p_i = (cos theta_i, sin theta_i).
```

The two poles are equivalent, so `theta` is stored modulo `pi`. Particle
diameter is the length unit, `sigma = 1`.

The overdamped dynamics are

```text
dr_i/dt = F_core + F_TPM + v_pole + v_osmotic + translational noise
dtheta_i/dt = torque_TPM + torque_pole + rotational noise.
```

## Steric exclusion

Overlapping particles experience a linear soft-core force:

```text
F_core = k_core (sigma - r),    r < sigma.
```

The reference run uses `k_core = 340` and `dt = 2.2e-4`.

## TPM attraction

For a bond at angle `phi_ij`, the polar exposure of particle `i` is

```text
q_i = |cos(theta_i - phi_ij)|^m.
```

The exponent `m` is chosen so that `q = 1/2` at a patch half-angle of
32 degrees. The complementary TPM exposure is `s_i = 1 - q_i`, giving

```text
U_TPM = -epsilon_TPM exp[-(r-r0)^2/(2w^2)] s_i s_j.
```

The reference values are:

```text
epsilon_TPM = 6.2
r0 = 1.035
w = 0.22
cutoff = 1.72
```

The radial force and orientational torque are obtained from the same smooth
interaction.

## Active pole repulsion

Two active sites are placed at

```text
r_i plus or minus a p_i,
```

with `a = 0.34`. Each particle pair therefore has four pole-pole
contributions. For pole displacement `d`, the velocity contribution is
proportional to

```text
A V exp[-max(0, |d|-delta)/lambda]
----------------------------------- d,
       (|d|^2 + delta^2)^(3/2)
```

where `V` is the pair visibility. The reference uses:

```text
A = 4.05455
delta = 0.20
lambda = 0.95
centre-distance cutoff = 2.55
```

The pole forces translate the particles and generate torque through their
off-centre lever arms.

## Angular shielding

The space around each particle is divided into 12 angular sectors. The
nearest neighbour in a sector is fully visible. A farther neighbour in the
same sector is multiplied by `0.07` when it lies more than `0.16` behind the
nearest particle. The visibility of a pair is the geometric mean of the two
directed values.

## Inward osmotic drift

The opposing inward drift has magnitude

```text
v_osmotic = B A V_o exp[-max(0,r-sigma)/lambda_o]
             / (r^2 + delta_o^2).
```

The reference values are:

```text
B = 0.30
lambda_o = 0.80
delta_o = 0.48
cutoff = 2.55
osmotic shielding fraction = 0.65
```

## Brownian update

Euler-Maruyama noise amplitudes are

```text
sqrt(2 D_t dt) and sqrt(2 D_r dt),
```

with `D_t = 0.0075` and `D_r = 0.014`.

The initial centres form a staggered grid with small random displacements;
orientations are random. Interactions remain off for 1,400 premix steps and
then ramp to their fixed values over 4,200 steps.

The neighbour list is rebuilt every 35 steps. The active pair terms are
updated every five steps, while steric and TPM forces are updated at every
integration step.

## Structural measurements

Two particles are considered in contact when their centre separation is below
`1.38`.

A particle belongs to the local open-order set when it has:

1. exactly four neighbours;
2. exactly two contacts among those neighbours; and
3. angular gaps close to `[60, 60, 120, 120]` degrees.

A strict six-member hole is an empty, chordless, convex contact cycle with
six contact-scale edges and approximately regular turning angles. A cycle is
not counted when another particle centre lies inside it. These measurements
are calculated after simulation.
