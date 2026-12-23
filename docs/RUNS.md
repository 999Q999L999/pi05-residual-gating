# Run notes

## Start here

From the repository root, run `python tools/scores.py` to verify the published seven-policy CSV without a GPU. The earlier six-policy snapshot is retained to check that the original scores did not change.

The source folders group scripts by purpose. The archived programs use sibling imports, generate auxiliary scripts and launch simulation subprocesses by filename. Before training or evaluation, stage the scripts together in a fresh directory. Run the remaining instructions from that directory.

```bash
python tools/prepare_workspace.py ../robocasa-run
cd ../robocasa-run
```

For the action-only control, the validation counts at 1000 through 5000 steps were 5, 5, 4, 4 and 5 out of 25. The earliest tied trained checkpoint was selected. Its 50 test trials are recorded in the action_only_1000 column. After six_scores.py, run action_only_report.py to append this column from the raw experiment files.

## Test panel

The [data snapshot](https://huggingface.co/datasets/huiwon/robocasa365/tree/d27162d8b7d006e997cb9de6b719bc5a055479fb) uses target/atomic. For each task, episodes 0–99 supply demonstrations, 390–394 select checkpoints, and 400–409 form the reported panel. Episode IDs are disjoint. Layout independence was not established. The task order is CoffeeSetupMug, OpenDrawer, CloseFridge, TurnOnSinkFaucet and PickPlaceCounterToCabinet.

At each reset, checked_roll.py checks the requested task against metadata and the instantiated class and verifies the initial robot state. The inference seed is 1000 times the episode ID plus the current step. Replan every five steps, stop on simulator success or termination, and cap at 500 steps. The policy receives no future demonstration actions.

## Reconstructing the research environment

The scripts assume an existing Linux GPU environment. They have been run on a single L40S. A clean installation has not been tested. Use an isolated directory and keep the original checkout files unchanged, as the audit checks hashes. Use only trusted checkpoint files.

|Dependency|Recorded version|
|---|---|
|[OpenPI](https://github.com/robocasa-benchmark/openpi)|5a6beda9ff99da30b4e1b59320f6a32971d7c397|
|[RoboCasa](https://github.com/robocasa/robocasa)|8471065f52d088a0070d310c0d6ed599d099089e|
|robosuite|5ce6643f3092639d08f7b0f90ed1c6a84f50552c|
|Policy environment, policy/bin/python|Python 3.11, JAX 0.5.3, Flax 0.10.2, Optax 0.2.9, PyTorch 2.7.1|
|Simulation environment, py/bin/python|Python 3.11, MuJoCo 3.3.1, NumPy 2.2.5, OpenCV 5.1.0|

Set MUJOCO_GL=egl and XLA_PYTHON_CLIENT_PREALLOCATE=false. Include suite, robocasa, openpi/src and openpi/packages/openpi-client/src in PYTHONPATH. Provide the PaliGemma tokenizer at tmp/tokenizer. Set CK to the local pi05_pretrain_human300/multitask_learning/75000 directory. D points to a prepared task's lerobot directory. The official checkpoints are available [here](https://huggingface.co/robocasa/robocasa365_checkpoints).

1. Save the Hugging Face dataset metadata including sha and siblings as tmp/huiwon.ds. Use fixed_fetch.py with the Hugging Face CLI and run fixed_prepare.py once per shard index 0 through 5. The latter expects D to point to a schema-compatible task. Allocate space for videos, simulator assets and decoded frames.
2. Run fixed_train.py with argument 2, then checked_eval.py all using the policy environment. The original dual-branch experiment selected step zero when allowed. control_test.py separately evaluates the highest-scoring trained adapter at step 2000. Its digest is specific to the archived run.
3. Create finalrun and launch train_final.py with unbuffered logging to finalrun/train.log. Record the PID in finalrun/train.pid. Run final_main.py to validate five checkpoints and test the best trained checkpoint. Ties favor earlier steps. Step 1000 was used for the videos. The evaluation code checks historical scores and digests for this particular run. Independent reproductions must record their own references separately.
4. For the action-only control, action_only_setup.py generates training and evaluation scripts. Use an isolated action_only directory with the same log and PID conventions. This control retains the ordinary OpenPI objective.
5. The ACT implementation uses the torchvision ResNet18 f37072fd checkpoint at compare/resnet18.pth. Run act_fit.py and act_eval.py. For π0 use compare_runner.py with the official checkpoint tree under data/compare. For Diffusion Policy use dp_setup.py to build dp_test.py and the native two-frame rollout interface. Provide the [DP code](https://github.com/robocasa-benchmark/diffusion_policy) at 41212698b6f481ed92a55f0d5f1778ec56bea417 and [robomimic](https://github.com/robocasa-benchmark/robomimic) at 7dc18461c4fc497095f1044f4c40cd44fff62e6a, CLIP ViT-L/14 at compare/clip and the official EMA checkpoint under data/compare/diffusion_policy. Use 100 denoising steps. The DP evaluation skips training-only optimizer scheduling.
6. six_scores.py aggregates the archived simulation folders. showcase.py requires the original traces, episode states and an imageio-ffmpeg Linux binary under compare/libs/imageio_ffmpeg/binaries. For each task it attempts the shortest recorded successes first. Videos are illustrative, never used to compute the table.

## Training protocol

For π0.5 adaptation, shuffle all 20 Hz start frames independently per task with seed 23, then cycle tasks. Use 8000 start frames per task, 50-step action chunks and three 224×224 views. Run 5000 updates with microbatch 2 and four gradient accumulation steps. AdamW warms up over 250 steps to 5e-5 and decays to 5e-6. The gated run updates 22,118,400 action-expert parameters. See repeat_velocity.py for the gate and train_final.py for the objective. Training losses from different objectives are not comparable.
