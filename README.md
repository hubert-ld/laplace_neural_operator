# Scientific ML Project — Neural Operators for ODE/PDE Systems

Course project for **APM52009 — Machine Learning for Scientific Computing and Numerical Analysis**.

This repository benchmarks **Laplace Neural Operator (LNO)** against **Fourier Neural Operator (FNO)** and, for 1D ODE tasks, **GRU** baselines on multiple dynamical systems.

---

## Final scope

The project is now organized around 5 finalized equation families:

- **1D ODEs**
  - Duffing oscillator
  - Lorenz system
  - Driven pendulum
- **2D PDE**
  - Euler–Bernoulli beam
- **3D spatio-temporal system**
  - Brusselator


<center>

| Application | Input function | Model Output |
|---|---|---|
| Duffing oscillator | $f_{\text{train}}(t)=A\sin(\omega t)$  <br> $f_{\text{test}}(t)=Ae^{-0.05t}\sin(\omega t)$  <br> $A\in[0.05:0.05:10]$ | $\boxed{\ddot{x}+c\dot{x}+x+x^3=f(t)}$ <br> $x(0)=0,\ \dot{x}(0)=0$ <br> $G_\theta:f(t)\rightarrow x(t)$ |
| Driven pendulum | $f_{\text{train}}(t)=A\sin(\omega t)$ <br> $f_{\text{test}}(t)=Ae^{-0.05t}\sin(\omega t)$ <br> $A\in[0.05:0.05:10]$ | $\boxed{\ddot{x}+c\dot{x}+\sin(x)=f(t)}$ <br> $x(0)=0,\ \dot{x}(0)=0$ <br> $G_\theta:f(t)\rightarrow x(t)$ |
| Lorenz system | $f_{\text{train}}(t)=Ae^{-0.05t}(1-\omega^2)\sin(\omega t)$ <br> $f_{\text{test}}(t)=Ae^{-t}(1-\pi^2)\sin(\pi t)$ <br> $A\in[0.14:0.05:9.09]$ | $\boxed{\begin{cases}\dot{x} = \sigma (y-x),\\\dot{y} = x(\rho-z)-y,\\\dot{z} = xy-\beta z\end{cases}}$ <br> $x(0)=1,\ y(0)=0,\ z(0)=0$ <br> $G_\theta:f(t)\rightarrow x(t)$ |
| Euler–Bernoulli beam | $f_{\text{train}}(x,t)=Ae^{-0.05t}(1-\omega^2)\sin(\pi x)$ <br> $f_{\text{test}}(x,t)=Ae^{-x}(1-\omega^2)\sin(\pi x)$ <br> $A\in[1.24:0.05:10.19]$ | $\boxed{EI\frac{\partial^4 y}{\partial x^4}+\rho A\frac{\partial^2 y}{\partial t^2}=f(x,t)}$ <br> $G_\theta:f(x,t)\rightarrow y(x,t)$ |
| Brusselator | $f_{\text{train}}(x,t)=Ae^{-0.05t}+A^2e^{-0.1t}\sin(\pi x)$ <br> $f_{\text{test}}(x,t)=Ae^{-t}(1-\pi^2)\sin(\pi x)+A^2e^{-2t}\sin^2(\pi x)$ <br> $A\in[0.14:0.05:9.09]$ | $\boxed{D\frac{\partial^2 y}{\partial x^2}+ky^2-\frac{\partial y}{\partial t}=f(x,t)}$ <br> $G_\theta:f(x,t)\rightarrow y(x,t)$ |

</center>
---

## Repository structure

```text
.
├── Beam_2D/
├── Brusselator_3D/
├── Duffing_1D/
├── Lorenz_1D/
├── Pendulum_1D/
├── data/
├── models/
├── res/
├── report.ipynb
├── README.md
├── TODO.md
└── usfeul_links.md
```

Each system folder follows the same pattern:

- `numeric.py` — reference numerical solver
- `utils.py` — dataset generation, stats, timing helpers
- `fno.py` — Fourier Neural Operator model + train/eval/predict helpers
- `lno.py` — Laplace Neural Operator model + train/eval/predict helpers
- `gru.py` — recurrent baseline (1D systems only)
- `vis.py` — plotting and visual diagnostics
- `metrics.ipynb` — task-specific metrics and benchmark analysis
- `*_*.ipynb` — full task workflow notebook (data → training → evaluation)
- `plots/` — generated figures for the task

Global artifacts:

- `data/` — saved datasets
- `models/` — trained checkpoints
- `res/` — exported benchmark outputs
- `benchmark_l2.png` — global comparison figure

---

## Environment setup

Recommended: Python 3.10+ with a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy scipy matplotlib torch jupyter ipykernel
```

If you use CUDA, install the matching PyTorch build from the official selector.

---

## How to run experiments

### Notebook-first workflow (recommended)

1. Open one system notebook (for example `Duffing_1D/Duffing_1D.ipynb`).
2. Run dataset generation cells from `utils.py` helpers.
3. Train `FNO`, `LNO` (and `GRU` for 1D tasks).
4. Run `metrics.ipynb` for quantitative comparison and plots.
5. Consolidate global analysis in `report.ipynb`.

### Important note on imports

Several modules use local imports such as `from numeric import ...`.
Run notebooks/scripts from inside their corresponding task folder (or add that folder to `PYTHONPATH`).

---

## Typical pipeline per system

1. Generate trajectories/fields with `numeric.py`.
2. Build train/test sets with `utils.py`.
3. Train neural operators (`fno.py`, `lno.py`, and `gru.py` where available).
4. Compute relative errors (`L1`, `L2`, `L∞`) and timing metrics.
5. Export plots to `plots/` and summary outputs to `res/`.

---

## Final results

<center>
  <img src="plots/benchmark_l2.png" alt="L2 error comparison" width="800"/>

  <b><u>Benchmarking L2 relative error across all systems</u></b>

  <img src="plots/benchmark_time.png" alt="Inference time comparison" width="800"/>

  <b><u>Benchmarking average inference time per trajectory/field</u></b>

</center>

## Duffing stabe vs instable regimes


<center>
  <img src="Duffing_1D/plots/ground_truth_vs_pred_c00.png" alt="Duffing vs Lorenz L2 error" width="800"/>

  <b><u>Duffing oscillator (c=0.0)</u></b>

  <img src="Duffing_1D/plots/ground_truth_vs_pred_c05.png" alt="Duffing vs Lorenz L2 error" width="800"/>

  <b><u>Duffing oscillator (c=0.5)</u></b>
</center>

---

## References

- Laplace Neural Operator (Nature Machine Intelligence, 2024): https://www.nature.com/articles/s42256-024-00844-4
- Official LNO repository: https://github.com/qianyingcao/Laplace-Neural-Operator
- Fourier Neural Operator paper: https://arxiv.org/abs/2010.08895