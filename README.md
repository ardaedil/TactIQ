# TactIQ

**The mathematics behind football intelligence.**

TactIQ is an independent football analytics research platform combining broadcast computer vision, temporal geometric deep learning and physically constrained counterfactual simulation. It asks a concrete question. When one defender challenges for a corner, who covers the far side?

![Synthetic example comparing two simulated defensive responses](assets/synthetic.png)

*Fictional positions, identical launch, two different first touches.* In this example balanced coverage gets a defensive header but scores slightly worse on exposure. Winning the first ball and covering space are different objectives.

## Why I built it

In EECS 445 (Machine Learning) at the University of Michigan, my team used CNNs to classify labeled images. I wanted to take supervised learning, optimization and generalization into a sport I love. Football adds a harder question to image recognition. How do you reason about interactions when players move, the camera pans and the ball disappears?

[TacticAI](https://www.nature.com/articles/s41467-024-45965-x) inspired the focus on corners. This is my independent implementation. There is no affiliation with or endorsement by Google DeepMind, Liverpool FC, the University of Michigan, Galatasaray or the Bundesliga.

## Run a corner in a few minutes

From a checkout with **Python 3.12**, create an isolated environment. On Windows use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[test]"
.\.venv\Scripts\python.exe -m tactiq.demo
.\.venv\Scripts\python.exe -m pytest -q
```

On macOS or Linux the interpreter path inside the environment is `.venv/bin/python`. The verified development platform is Windows. The demo runs on CPU without credentials, external data or pretrained models.

Open `outputs/demo/studio.html` locally. Scrub from the starting graph to the first contact. The demo writes graph.png, corner.png and simulation.json alongside the replay. The graph has 11 synthetic players and 55 pairs per frame. Only edges shorter than five metres are drawn at setup.

| Synthetic strategy | First touch | Exposure score | Defensive travel |
|---|---|---:|---:|
| Persistent marking | Attacking flick | 0.952 | 20.06 m |
| Balanced coverage | Defensive header | 1.028 | 24.60 m |

## Architecture

```mermaid
flowchart TD
    A[Broadcast frames] --> B[Detect and track players]
    B --> C[Moving camera calibration and pitch projection]
    C --> D[Player states and temporal graph]
    E[Professional tracking windows] --> D
    D --> F[Motion model • D2 graph attention and GRU]
    F --> G[Held-out displacement errors]
    D --> H[Pre-delivery state and assumed launch]
    H --> I[Defensive roles and local quadratic programs]
    I --> J[3D flight and swept contacts]
    J --> K[Paired trajectories and coverage costs]
```

The branches share a representation. The physics engine consumes positions and policy rules independently of learned forecasts. The professional movement experiment uses tracking records, not broadcast detections.

| Module | What it does |
|---|---|
| [Broadcast](tactiq/broadcast.py) | Combines optional detection, tracking, team cues, shot boundaries and pitch calibration |
| [Temporal graph](tactiq/setpiece/temporal_graph.py) | Maintains identities, missing observations, relative motion and proximity |
| [Learning](tactiq/setpiece/motion13.py) | Compares static and recurrent graph models under reflections |
| [SetPiece](tactiq/setpiece/joint_environment.py) | Simulates assignments, feasible movement, ball flight and contact-dependent responses |
| [Evaluation](tactiq/setpiece/validation14.py) | Separates grouped calibration, candidate screening and annotation agreement |
| [Tools](docs/reproduction.md) | Local synthetic replay, offline reviewer and evaluation instructions |

## Mathematics

Each frame becomes a graph. Positions are measured in metres. Velocity features depend on recent observations and masks distinguish missing tracks.

$$
G_t=(V_t,E_t),\qquad x_i^{(t)}=[x_i,y_i,v_{x,i},v_{y,i},\ldots]
$$

The [GATv2](https://arxiv.org/abs/2105.14491) formulation below illustrates neighbor weighting. The [implementation](tactiq/setpiece/networks.py) also projects pair features before the nonlinearity. Attention weights affect aggregation and do not establish causality.

$$
e_{ij}=a^\top\mathrm{LeakyReLU}(W[h_i\Vert h_j]),\qquad
\alpha_{ij}=\mathrm{softmax}_j(e_{ij})
$$

Reflections of the pitch should produce corresponding reflections of predicted movement. We average over four orientations after mapping displacements back. The recurrent variant updates a hidden vector for each tracked player.

$$
F(g\cdot G)=g\cdot F(G),\qquad g\in D_2
$$

$$
z_i^t=\mathrm{GATv2}(G_t)_i,\qquad h_i^t=\mathrm{GRU}(z_i^t,h_i^{t-1})
$$

The tactical objective is conceptual. Local assignment rules generate desired velocities and a [quadratic safety filter](tactiq/setpiece/constrained.py) adjusts them. The solver does not globally optimize an entire match trajectory.

$$
\min_{u_{1:T}}\sum_t J_{\mathrm{tactical}}(S_t,u_t)
$$

$$
\Vert v_i\Vert\le v_{\max},\qquad \Vert a_i\Vert\le a_{\max},\qquad \Vert p_i-p_j\Vert\ge d_{\min}
$$

Acceleration and braking have separate limits. A swept-distance check tests spacing between integration points.

## Evidence

### Movement forecasting

The [Bassek et al. study](https://www.nature.com/articles/s41597-025-04505-y) and [tracking release](https://doi.org/10.6084/m9.figshare.28196177.v1) supplied seven Bundesliga matches. We aligned 48 of 57 corners, covering 132,174 player observations and 4,848 post-release XYZ ball samples. Mean displacement errors below give each held-out match equal weight.

| Seven-fold leave-one-match-out | 0.4 s | 0.8 s | 1.2 s |
|---|---:|---:|---:|
| Recent velocity | 0.2384 m | 0.6892 m | 1.2553 m |
| D2 GATv2 | 0.2434 m | 0.6907 m | 1.2447 m |
| D2 GATv2–GRU | 0.2370 m | 0.6857 m | 1.2390 m |

The 1.2 s difference is about **1.63 cm (1.3%)**. Seven matches provide preliminary evidence. Generalization to unseen leagues or broadcast estimates remains open.

### Galatasaray–Alanyaspor case study

An apparent aerial redirection preceded the equalizer. Two attackers shared a nearest defender before delivery. That suggests a possible handoff problem, though proximity cannot identify coaching instructions.

In one hypothetical comparison, persistent marking followed a runner while balanced coverage reserved a defender for the far side. At 1.6 simulated seconds the nearest defender was **4.22 m versus 0.51 m** from the far-side target. Both policies generated defensive headers and missed the apparent attacking redirection. Neither establishes that the real goal could have been prevented.

Across nine policies, 774 of 972 attempts passed physical checks and produced 574 resolved modeled contacts. In 86 matched comparisons of the same setup, balanced coverage lowered modeled exposure in **73**, required more collective movement in **85**, and allowed **eight** attacking first contacts versus **three**. These counts measure simulated trade-offs. Exposure integrates geometry over time and has no probability interpretation.

### Verification and limits

The complete private development suite passed 422 checks, including integration and upstream tests. The public test subset covers the redistributable code and synthetic example. Neither test count measures football accuracy.

Automatic ball detection struggles in congestion. Camera calibration, identity continuity, jump timing, player intent and the simplified collision response all limit interpretation. Independent contact labels and real counterfactual outcomes are unavailable. No neural contact predictor is validated or deployed here. Next steps are independent annotation, measurement-aware player spacing and empirical contact-response calibration.

See [experiment details and failures](docs/reproduction.md), [dataset access](docs/data.md), [third-party notices](THIRD_PARTY_NOTICES.md) and [contribution guidelines](CONTRIBUTING.md).

## Author

**Arda Edil** · Computer Science, University of Michigan

Independent research software. TactIQ software is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only). Third-party code, datasets, footage and model weights retain their own terms.
