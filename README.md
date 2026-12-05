# DDPG on Pendulum-v1

This repository implements DDPG directly in PyTorch for Gymnasium's continuous-control `Pendulum-v1`. It includes training, CSV/JSON return logs, a moving-average plot, best/final checkpoints, deterministic evaluation, live rendering, and video recording. The implementation uses no RL algorithm library.

### Rollout of best policy

[![Animated DDPG Pendulum rollout — click to open the MP4](results/videos/rollout-preview.gif)](results/videos/ddpg-pendulum-episode-0.mp4)

Recorded with `checkpoints/best.pt` (episode return: `-117.88`). The animation previews the rollout; click it to open the full MP4.

## DDPG in brief

Pendulum observations contain the cosine and sine of the pole angle and its angular velocity. The action is one continuous torque in `[-2, 2]`. Each step rewards keeping the pole upright with low angular velocity and modest torque; the objective is to maximize the expected discounted sum of rewards over an episode.

DDPG is an off-policy actor-critic method for continuous actions. The actor `mu(s)` learns a deterministic action. The critic `Q(s,a)` estimates the return from taking an action in a state. A replay buffer reuses previously collected transitions, while slowly updated target networks provide more stable critic targets. Exploration noise is added to actions during training and removed at evaluation.

## Map of Equation-to-code 

| Update | Equation | Code location |
|---|---|---|
| Critic target | `y = r + gamma * (1 - d) * Q_target(s', mu_target(s'))` | `ddpg/agent.py`, `DDPGAgent.update`, Eq. 1 |
| Critic loss | `mean((Q(s,a) - y)^2)` | `ddpg/agent.py`, `DDPGAgent.update`, Eq. 2 |
| Deterministic policy gradient | maximize `Q(s, mu(s))`; minimize `-mean(Q(s, mu(s)))` | `ddpg/agent.py`, `DDPGAgent.update`, Eq. 3 |
| Soft target update | `theta_target <- tau * theta + (1 - tau) * theta_target` | `ddpg/agent.py`, `DDPGAgent.soft_update`, called from Eq. 4 in `update` |
| Replay and noise | uniform `(s,a,r,s',done)` samples; Gaussian by default or OU | `ddpg/replay_buffer.py`; `ddpg/noise.py`; action collection in `train.py` |

The actor ends with `tanh` multiplied by the environment's action limit in `ddpg/networks.py`, so its unperturbed output lies in `[-2, 2]`. Training clips the noisy action to the same bounds.

## Symbols and one numerical update

`s` and `s'` are current and next observations, `a` is the applied torque, `r` is the scalar reward, `d` is the terminal flag, and `gamma` discounts future rewards. `mu` is the actor and `Q` the critic; the subscript `target` means the slowly moving copy of a network. `tau` is the soft-update rate. The minibatch is sampled uniformly from replay. The critic estimates `Q` from that batch and the TD target; gradient descent optimizes critic weights against the target. The actor weights are optimized using the critic's gradient with respect to its action. Target weights are updated by Polyak averaging rather than a gradient step.

For a single sampled transition, suppose `r=-1`, `d=0`, `gamma=0.99`, and the target critic estimates `Q_target(s', mu_target(s'))=2`. Then `y=-1 + 0.99*2 = 0.98`. If the online critic predicts `Q(s,a)=3.2`, its squared error for this item is `(3.2-0.98)^2 = 4.9284` (the minibatch loss is the mean of such errors). If the online actor's action gives `Q(s,mu(s))=1.5`, its contribution to the actor objective is `-1.5`; minimizing this objective pushes the policy toward actions with larger critic values. Finally, if one online parameter is `0.8`, its target copy is `0.2`, and `tau=0.005`, the updated target is `0.005*0.8 + 0.995*0.2 = 0.203`.

The action chosen by the actor is deterministic. During training, a random warmup may first sample actions directly from the environment; afterward Gaussian noise is the default, with OU noise available as an option. Replay sampling is uniform and with no replacement within a minibatch.

## Setup

Use Python 3.10 or newer. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


## Run commands

Train with defaults (50,000 environment steps, seed 42):

```bash
python train.py
```

Change training length, seed, or noise process:

```bash
python train.py --total-steps 30000 --seed 7 --noise ou
python train.py --total-steps 50000 --batch-size 256 --noise-std 0.1 --warmup-steps 1000
```

Evaluate the final policy for 10 episodes with no exploration noise:

```bash
python evaluate.py --checkpoint checkpoints/final.pt --episodes 10
```

Open a live rollout window, or record the first episode into `results/videos/`:

```bash
python evaluate.py --checkpoint checkpoints/best.pt --episodes 1 --render
python evaluate.py --checkpoint checkpoints/best.pt --episodes 1 --save-video
```

Regenerate the plot from the CSV log:

```bash
python plot_results.py
```

An optional convenience command runs all three stages:

```bash
bash run_all.sh --total-steps 50000 --seed 42
```

Training saves `checkpoints/best.pt` and `checkpoints/final.pt`; episode returns are written to `results/episode_returns.csv` and `results/episode_returns.json`. The learning curve is saved as `results/learning_curve.png`. The CSV/JSON logs, learning-curve plot, and recorded demo video are kept in the repository so the run artifacts can be reviewed. The last completed training episode return is printed by training; evaluation prints the mean and standard deviation across its episodes.

## Defaults and expected behavior

| Hyperparameter | Default |
|---|---:|
| Hidden layers | 256, 256 |
| Actor / critic learning rate | 0.001 / 0.001 |
| Discount `gamma` / target rate `tau` | 0.99 / 0.005 |
| Batch size / replay capacity | 256 / 1,000,000 |
| Training steps / warmup steps | 50,000 / 1,000 |
| Exploration | Gaussian, standard deviation 0.1 |
| Random seed | 42 |

Returns vary with software versions, hardware, and seed. A trained policy should improve substantially over the initial random policy; around `-150` average return is a reasonable target for the configured training budget, not a guaranteed outcome. For reproducibility, the Python, NumPy, PyTorch, Gymnasium reset, and action-space RNGs are seeded. PyTorch/CUDA operations may still have platform-dependent nondeterminism.

### Results from this run

With seed 42 and 50,000 environment steps, training completed 250 episodes. The final training episode return was `-127.37`; the mean over the final 20 training episodes was `-126.26`. Over 10 evaluation episodes with no exploration noise (reset seeds 42–51), the final checkpoint scored `-158.15 ± 52.11` mean ± standard deviation. The best checkpoint scored `-156.93 ± 53.98` on the same resets. These 10-episode evaluation estimates show the policy is near the rough `-150` target, with noticeable variation across resets.

The generated plot appears below after training:

![DDPG Pendulum learning curve](results/learning_curve.png)

The saved rollout is `results/videos/ddpg-pendulum-episode-0.mp4`.


## Sources

- [Gymnasium Pendulum-v1 documentation](https://gymnasium.farama.org/environments/classic_control/pendulum/)
- [OpenAI Spinning Up DDPG guide](https://spinningup.openai.com/en/latest/algorithms/ddpg.html)
- Lillicrap et al. (2015), [Continuous control with deep reinforcement learning](https://arxiv.org/pdf/1509.02971)
