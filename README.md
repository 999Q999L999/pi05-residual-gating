# Dual-Noise Residual Gating for π0.5

How much should a pretrained robot policy change when a demonstration disagrees with it? This experiment uses two independently noised versions of the same action sequence to decide how strongly to update each action group.

On five RoboCasa365 tasks the adapted policy completed **20 of 50 trials**, compared with **17 of 50** for the starting π0.5 checkpoint. The difference came mostly from opening drawers. Results are exploratory and specific to these scenes.

## Watch the policy

The previews loop at **3× speed** and pause on the last frame. Select any preview for the **full-speed MP4**. Each shows the left, wrist and right cameras in sync.

<p align="center">
  <a href="media/OpenDrawer-402.mp4"><img src="media/OpenDrawer-402.gif" width="680" alt="Open a drawer, episode 402"></a>
</p>

| Place a mug under the dispenser | Close the refrigerator |
|:---:|:---:|
| [![Mug, episode 403](media/CoffeeSetupMug-403.gif)](media/CoffeeSetupMug-403.mp4) | [![Fridge, episode 405](media/CloseFridge-405.gif)](media/CloseFridge-405.mp4) |
| **Turn on the faucet** | **Move an item into the cabinet** |
| [![Faucet, episode 407](media/TurnOnSinkFaucet-407.gif)](media/TurnOnSinkFaucet-407.mp4) | [![Cabinet, episode 403](media/PickPlaceCounterToCabinet-403.gif)](media/PickPlaceCounterToCabinet-403.mp4) |

Each video replays a saved policy action sequence from the original simulation state. The simulator reported success at the same step as in the closed-loop trial. These are selected successes recorded at 20 Hz. No expert actions were substituted.

|Task|Episode|Steps|Duration|
|---|---:|---:|---:|
|[Place a mug under the dispenser](media/CoffeeSetupMug-403.mp4)|403|405|20.25 s|
|[Open a drawer](media/OpenDrawer-402.mp4)|402|264|13.20 s|
|[Close the refrigerator](media/CloseFridge-405.mp4)|405|381|19.05 s|
|[Turn on the faucet](media/TurnOnSinkFaucet-407.mp4)|407|335|16.75 s|
|[Move an item into the cabinet](media/PickPlaceCounterToCabinet-403.mp4)|403|289|14.45 s|

## Test results

Each task column counts successes out of ten. Run `python tools/scores.py` to audit the [seven-policy test panel](results/seven_test.csv) and check the video IDs. Python 3.10+ is sufficient for this step.

|Policy|Mug|Drawer|Fridge|Faucet|Cabinet|Total|
|---|---:|---:|---:|---:|---:|---:|
|ACT, local task-ID variant|0|0|0|0|0|0/50 · 0%|
|Diffusion Policy|0|0|0|1|2|3/50 · 6%|
|π0.5 base|2|3|2|6|4|17/50 · 34%|
|π0.5 + dual-branch LoRA|0|1|0|4|2|7/50 · 14%|
|π0.5 + action-only LoRA|0|4|0|2|2|8/50 · 16%|
|**π0.5 + dual-noise residual gating**|2|6|1|6|5|**20/50 · 40%**|

**Additional reference.** π0 achieved 4, 3, 2, 5 and 6 successes respectively, tying the adapted policy at 20/50. ACT used 500 training demonstrations with task IDs and an ImageNet-initialized ResNet-18. Diffusion Policy, π0 and the starting π0.5 used [RoboCasa Human300 checkpoints](https://robocasa.ai/docs/build/html/benchmarking/multitask_learning.html). Training histories and observation interfaces differ. The ACT result is specific to this implementation.

Against π0.5, seven failures became successes and four successes became failures. The two-sided exact paired sign test gives p = 0.549. The scenes were previously examined during development. This small panel does not establish a statistically reliable advantage or measure retention on unrelated tasks. This is a custom evaluation with demonstration initial states and a 500-step cap.

## How it works

For an observation and a 50-step demonstration, freeze the reference policy and reuse its visual prefix. Sample a shared flow time and two independent noise tensors. Compute a velocity residual for each draw.

    x_i = (1 − t) a + t z_i
    r_i = (z_i − a) − v_base(x_i, t, obs)
    g   = clip(2 ⟨r_1, r_2⟩ / (‖r_1‖² + ‖r_2‖² + 1e−6), 0, 1)
    target = stop_gradient(v_base(x_1, t, obs) + w g r_1)

Compute the gate separately for translation, rotation, gripper, base motion and mode in five-step windows. The first window uses w = 1, later windows use 0.25. The controller executes five actions before replanning. Agreement across noise draws can also occur for a biased demonstration.

Only the action expert LoRA is updated. The deployed policy needs one network. In the matched action-only comparison, the gated policy preserved all eight successful trials and gained twelve. Both used the same 40,000 training starts and step 1000 for testing. The objective also changes padding masks and horizon weighting, so the difference cannot be attributed solely to the gate.

## Experiment archive

Start with [the gate](method/repeat_velocity.py), [training loop](training/train_final.py) and [evaluation protocol](evaluation/assess_final.py). See the [run notes](docs/RUNS.md) for setup and checkpoint selection.

|Directory|Contents|
|---|---|
|[method](method) · [training](training)|Velocity targets, adapters and optimizers|
|[data_prep](data_prep) · [simulation](simulation)|Demonstrations, state restoration and video replay|
|[baselines](baselines) · [evaluation](evaluation)|Control policies, rollout verification and selection|
|[reports](reports) · [tools](tools)|Aggregation, workspace preparation and score checks|
|[results](results) · [media](media)|Episode-level records, previews and full replays|

Large weights, simulation assets and raw demonstrations are excluded.

Related work includes [ConSFT](https://arxiv.org/abs/2605.08879), [Residual Velocity Steering](https://arxiv.org/abs/2612.18383) and [Reshaping Action Flow](https://arxiv.org/abs/2612.19798).
