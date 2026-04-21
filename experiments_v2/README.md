# EnKF vs WW-EnKF vs PC-WW-EnKF

Experimental comparison of three ensemble Kalman filters on 2D and chaotic
(Lorenz-63, Lorenz-96) systems, varying observation operators and dynamics.

---

## State-Space Model

All experiments share the discrete-time filtering model:

**Dynamics:**
$$X_{n+1} = f(X_n) + \xi_{n+1}, \qquad \xi_n \overset{i.i.d.}{\sim} \mathcal{N}(0, \Sigma)$$

**Observation:**
$$Y_{n+1} = h(X_{n+1}) + \eta_{n+1}, \qquad \eta_n \overset{i.i.d.}{\sim} \mathcal{N}(0, \Gamma)$$

**Prior** (at $t=0$):
$$X_0 \sim \hat{\pi}_0 \propto e^{-U(x)}$$

where $U$ is strictly convex (log-concave prior). The goal is to track
the conditional distribution $\pi_n = \mathcal{L}(X_n \mid Y_1,\ldots,Y_n)$.

---

## The Three Filters

All filters are run at $\tau = 1$ (standard discrete time), can be varied.

### EnKF — Standard Ensemble Kalman Filter

**Global cross-covariance gain:**

$$\hat{C}_{xh} = \frac{1}{N-1}\sum_{i=1}^N (\hat{x}_i - \bar{x})(h(\hat{x}_i) - \bar{h})^T \in \mathbb{R}^{d \times m}$$

$$\hat{C}_{hh} = \frac{1}{N-1}\sum_{i=1}^N (h(\hat{x}_i) - \bar{h})(h(\hat{x}_i) - \bar{h})^T \in \mathbb{R}^{m \times m}$$

$$K = \hat{C}_{xh}(\hat{C}_{hh} + \Gamma)^{-1} \in \mathbb{R}^{d \times m}$$

**Update** (perturbed observations):
$$x_i \leftarrow \hat{x}_i + K(y^\dagger - h(\hat{x}_i) - \eta_i), \qquad \eta_i \sim \mathcal{N}(0,\Gamma)$$

**Justification:** Exact in the mean-field ($N\to\infty$) limit if and only if
$h$ is linear AND the forecast distribution is Gaussian. For nonlinear $h$,
$\hat{C}_{xh}$ is a first-order approximation to the optimal gain, averaged
over the full ensemble.

---

### WW-EnKF — Wasserstein-Weighted EnKF

Derived from the variational problem (notes eq. 2.4):

$$\pi_\tau \in \underset{\mu \in \mathscr{P}_2(\mathbb{R}^d)}{\operatorname{argmin}}\;
\frac{W_{2,\hat{C}^{-1}}^2(\mu, \hat{\pi})}{2\tau}
+ \frac{1}{2}\int \|h(x) - \dot{z}^\dagger\|^2_\Gamma \, d\mu(x)$$

where $W_{2,M}$ is the matrix-weighted 2-Wasserstein distance with metric $M$.

**Ensemble metric** (Brascamp-Lieb proxy for $[\nabla^2\hat{U}]^{-1}$, notes eq. 3.1):

$$\hat{C} = \mathrm{Cov}(\{\hat{x}_i\}) + \varepsilon I_d \approx \left[\nabla^2 \hat{U}\right]^{-1}$$

**Per-particle Jacobian and gain:**

$$J_i = \nabla h(\hat{x}_i) \in \mathbb{R}^{m \times d}, \qquad
S_i = J_i \hat{C} J_i^T + \Gamma \in \mathbb{R}^{m \times m}$$

$$K_i = \hat{C}\, J_i^T S_i^{-1} \in \mathbb{R}^{d \times m}$$

**Update:**
$$x_i \leftarrow \hat{x}_i + K_i(y^\dagger - h(\hat{x}_i) - \eta_i)$$

**Key distinction from EnKF:** EnKF computes one global gain $K$ by
averaging ensemble statistics; WW-EnKF evaluates the exact derivative
$\nabla h$ at each particle's position. For linear $h$: $J_i = H$ for all $i$,
so $K_i = K$ and WW $\equiv$ EnKF. The difference grows with the curvature
of $h$ and the spread of the ensemble.

---

### PC-WW-EnKF — Predictor-Corrector WW-EnKF

Iterates $n_\mathrm{inner}$ preconditioned gradient descent sub-steps on the
per-particle cost $\mathcal{F}_i(x) = \tfrac{1}{2}\|h(x) - \tilde{y}_i\|^2_\Gamma$
where $\tilde{y}_i = y^\dagger - \eta_i$ is drawn once and held fixed.

**Step size:** $\alpha = 1/n_\mathrm{inner}$

**Sub-step $k = 0,\ldots,n_\mathrm{inner}-1$:**

$$\hat{C}^{(k)} = \mathrm{Cov}(\{x_i^{(k)}\}) \qquad \text{(recomputed)}$$

$$J_i^{(k)} = \nabla h(x_i^{(k)}) \qquad \text{(recomputed)}$$

$$S_i^{(k)} = \alpha J_i^{(k)}\hat{C}^{(k)}(J_i^{(k)})^T + \Gamma$$

$$K_i^{(k)} = \alpha\, \hat{C}^{(k)} (J_i^{(k)})^T (S_i^{(k)})^{-1}$$

$$x_i^{(k+1)} = x_i^{(k)} + K_i^{(k)}\bigl(\tilde{y}_i - h(x_i^{(k)})\bigr)$$

**Properties:**
| $n_\mathrm{inner}$ | behaviour |
|---|---|
| 1 | identical to WW-EnKF (single step) |
| linear $h$, any $n$ | first step already exact Kalman; more steps add MC noise only |
| $n \to \infty$ | continuous Wasserstein gradient flow $\to$ exact Bayes posterior (under log-concavity) |

The PC scheme is an attempt at compensating for the covariance underestimation:
- single-step WW undershoots the true posterior because the transport distance $W_{2,M}$ is a bounded above by the KL divergence when $h$ is strongly nonlinear.

---

## Dynamics Catalogue

### 2D Systems

All 2D dynamics have the form $x_{n+1} = f(x_n) + \xi$, $\xi \sim \mathcal{N}(0, \sigma^2 I_2)$.

| Key | Map $f(x)$ | Notes |
|-----|-----------|-------|
| `dyn_rot` | $R(\theta)\, x$ | Rigid rotation, $\rho(A)=1$, neutral stability |
| `dyn_stable` | $0.80\, R(\theta)\, x$ | Contractive rotation, $\rho(A)=0.80$ |
| `dyn_unstable` | $R(\theta)\,\mathrm{diag}(1.08,0.88)\,R(\theta)^T x$ | One expanding eigenvalue (tests detectability) |
| `dyn_nonlin` | $[0.85x_1 + 0.20\sin(x_2),\; 0.85x_2 + 0.20\sin(x_1)]$ | Bounded sinusoidal mixing; model error accumulates |
| `dyn_vanderpol` | RK4 integration of Van der Pol ODE (below) | Physically motivated; stable limit cycle |

**Van der Pol oscillator** ($\mu = 0.5$, $\Delta t = 0.10$):

$$\dot{x}_1 = x_2, \qquad \dot{x}_2 = \mu(1 - x_1^2)\,x_2 - x_1$$

Interpretation: $x_1$ is displacement (position along one axis), $x_2$ is velocity. The $\mu(1-x_1^2)$ damping term is negative (energy injection) for $|x_1| < 1$ and positive (dissipation) for $|x_1| > 1$. Trajectories starting anywhere spiral onto a stable elliptical **limit cycle** in the $(x_1, x_2)$ plane, making this a realistic analogue for:
- oscillating mechanical systems with velocity-dependent friction,
- certain biological rhythms (FitzHugh-Nagumo variant),
- RLC circuits with a nonlinear resistor.

The limit cycle amplitude is approximately $|x_1|_\max \approx 2$, well within the quartic prior's support.

### Lorenz Systems

| System | ODE | Integration |
|--------|-----|-------------|
| Lorenz-63 | $\dot{x}=\sigma(y-x),\;\dot{y}=x(\rho-z)-y,\;\dot{z}=xy-\beta z$ | RK4, $\Delta t=0.01$, 10 steps per obs |
| Lorenz-96 | $\dot{x}_k = (x_{k+1}-x_{k-2})x_{k-1} - x_k + F$ | RK4, $\Delta t=0.05$, 4 steps per obs |

Parameters: L63 uses $\sigma=10$, $\rho=28$, $\beta=8/3$ (classical chaotic attractor). L96 uses $F=8$, $d=10$.

---

## Observation Operator Catalogue

All observation functions and their analytic Jacobians.

### Linear Operators

**Full identity:** $h(x) = x$,  $J = I_d$

Used for WW $\equiv$ EnKF sanity checks. Any difference between filters at $\tau=1$ for linear $h$ is Monte Carlo noise.

**Partial identity (1D):** $h(x) = x_1$,  $J = [1,\; 0]$

Observes only the first component. The second component $x_2$ is inferred through the rotational dynamics coupling.

**Lorenz-63 full:** $h(x,y,z) = (x,y,z)$,  $J = I_3$

### Nonlinear Saturating Operators

**Component-wise arctan:**

$$h(x) = \begin{pmatrix}\arctan(2x_1)\\ \arctan(2x_2)\end{pmatrix}, \qquad
J(x) = \begin{pmatrix}2/(1+4x_1^2) & 0 \\ 0 & 2/(1+4x_2^2)\end{pmatrix}$$

Range: $(-\pi/2, \pi/2)$ per component. The Jacobian entry $2/(1+4x_i^2)$ decreases towards 0 as $|x_i|\to\infty$, making the observation progressively less informative in the tails. This is the primary driver of PC-WW advantage over single-step WW.

**Lorenz-63 partial tanh:**

$$h(x,y,z) = \begin{pmatrix}\tanh(x/15)\\ \tanh((z-25)/15)\end{pmatrix}, \qquad
J = \begin{pmatrix} (15\cosh^2(x/15))^{-1} & 0 & 0 \\ 0 & 0 & (15\cosh^2((z-25)/15))^{-1}\end{pmatrix}$$

The shift $(z-25)$ centres the tanh on the attractor's mean $z \approx 25$. Avoids the aliasing of raw $\sin$ on the attractor extent (which cycles $[-20,45]$).

**Lorenz-96 partial tanh:**

$$h_k(x) = \tanh(x_{2k}/3.5), \qquad J_{k,j} = \frac{\mathbf{1}[j=2k]}{3.5\,\cosh^2(x_j/3.5)}$$

The scale $3.5 \approx \sigma_\mathrm{attractor}$ for $F=8$, keeping the effective slope $\approx 1$ near the attractor centre.

### Nonlinear Algebraic Operators

**Coupled quadratic:**

$$h(x) = \begin{pmatrix}x_1^2 + x_2 \\ x_1 - x_2^2\end{pmatrix}, \qquad
J(x) = \begin{pmatrix}2x_1 & 1 \\ 1 & -2x_2\end{pmatrix}$$

The Jacobian has $\det J = -4x_1 x_2 - 1$, which changes sign in different quadrants. The EnKF global cross-covariance averages over these sign changes; per-particle updates see the local sign correctly.

**Bilinear (cross-product):**

$$h(x) = \begin{pmatrix}x_1 x_2 \\ x_1^2 - x_2^2\end{pmatrix}, \qquad
J(x) = \begin{pmatrix}x_2 & x_1 \\ 2x_1 & -2x_2\end{pmatrix}$$

Note $h(-x) \neq h(x)$ in general, but $h$ has multiple preimages near the origin. The per-particle update can direct particles toward different preimages, causing ensemble collapse for WW/PC. EnKF's global averaging is more robust here.

---

## Prior Catalogue

| Prior | $U(x)$ | $\nabla U$ | $[\nabla^2 U]^{-1}$ | Notes |
|-------|---------|-----------|---------------------|-------|
| Gaussian | $\|x\|^2/2$ | $x$ | $I$ | Trivial metric; WW metric variation absent |
| Quartic | $\sum_i x_i^4/4 + x_i^2/2$ | $x^3 + x$ | $\mathrm{diag}(1/(3x_i^2+1))$ | Non-Gaussian, anisotropic metric |

**Why quartic?** The quartic prior is the minimal example that:
1. Activates *both* WW sources: position-dependent metric $[\nabla^2 U]^{-1}$ (absent for Gaussian) AND per-particle Jacobian $J_i$ variation.
2. Makes the Brascamp-Lieb bound (notes eq. 3.1) a strict, non-trivial sandwich: $[\int \nabla^2 U \, d\hat{\pi}]^{-1} \leq \hat{C} \leq \int [\nabla^2 U]^{-1} d\hat{\pi}$.
3. Maintains log-concavity throughout filtering: $\nabla^2 U(x) = \mathrm{diag}(3x_i^2+1) \geq I > 0$ ensures the Prékopa–Leindler inequality preserves log-concavity through the Gaussian convolution in the forecast step.

After several assimilation steps, the prior shape washes out (dominated by the $\mathcal{N}(0,\Sigma)$ forecast noise convolution) and Gaussian/quartic priors give similar ensemble distributions. The quartic matters most at $t=0,1$.

---

## Metrics

**RMSE:** $\|\bar{x}_n - x_n^*\|_2$ where $\bar{x}_n = \frac{1}{N}\sum_i x_i^{(n)}$ is the ensemble mean.

**Spread:** $\mathrm{tr}(\hat{C}_n)$ where $\hat{C}_n = \mathrm{Cov}(\{x_i^{(n)}\})$ is the ensemble covariance.

**Energy score** (proper scoring rule):

$$\mathrm{ES}(F, x^*) = \mathbb{E}_{X\sim F}\|X - x^*\| - \tfrac{1}{2}\mathbb{E}_{X,X'\sim F}\|X - X'\|$$

Lower is better. Simultaneously penalises bias (first term) and over/under-dispersion (second term). Computed via random subsampling for efficiency.

---

## File Structure

```
enkf_project/
│
├── systems.py      System dataclasses, dynamics, observation operators,
│                   prior samplers, posterior grid computation.
│
├── filters.py      All filter analysis steps (EnKF, WW-EnKF, PC-WW-EnKF)
│                   and forecast steps (2D, Lorenz).
│
├── utils.py        Logging setup, energy score metric, exact Kalman
│                   (1D oracle), and all visualisation functions.
│
├── main.py         Configuration (CHANGE ME blocks), experiment runners,
│                   summary table, and entry point.
│
├── outputs/
│   ├── experiment.log          Full numerical log of every run
│   ├── 1d_verification.png     1D sanity checks (4 panels)
│   ├── 2d_summary.png          Per-system metric traces + snapshots
│   ├── 2d_comparison_bar.png   Δ% bar chart vs EnKF baseline
│   ├── lorenz63_results.png    L63 tanh partial obs metric traces
│   ├── lorenz63_lin_results.png L63 linear full obs (sanity)
│   └── lorenz96_results.png    L96 tanh partial obs metric traces
│
└── README.md
```

---

## Running

```bash
# Full experiment suite (writes outputs/experiment.log + plots)
python main.py

# View live log while running
python main.py & tail -f outputs/experiment.log

# Check summary table after run
grep -A 30 "SUMMARY TABLE" outputs/experiment.log
```

To change any experiment:
1. Edit the `CHANGE ME` blocks in `main.py` (config dataclasses, `RUN` dict, `ACTIVE_2D` list).
2. Add new systems in `systems.py` (new observation function + Jacobian + dynamics function, then register in `build_2d_systems`).
3. Add new filter variants in `filters.py`.

---

## Key Experimental Findings

| Regime | System type | Winner | Explanation |
|--------|-------------|--------|-------------|
| Linear $h$ | Any prior/dynamics | All tied | $K_i = K$ for all $i$; no distinction possible |
| Saturating $h$ (arctan) | Any prior | **PC > EnKF > WW** | Single WW step undershoots; PC iterates towards Bayes. EnKF global average outperforms one-shot local linearisation |
| Unstable dynamics | $\lambda_\max = 1.08$ | **WW >> EnKF** | Per-particle gain targets correction along expanding eigendirection more precisely than global cross-cov |
| Multi-valued $h$ (bilinear) | Quartic | **EnKF >> WW, PC** | Multiple preimages near origin: per-particle updates direct particles to conflicting targets; global averaging is robust |
| Chaotic (Lorenz-63/96) | tanh partial obs | **PC > WW $\approx$ EnKF** | PC provides marginal improvement (3–4%); attractor divergence dominates |
| Partial obs (1D $h$) | Rotation | All tied | $J_i = [1,0]$ constant; no variation between filters |
