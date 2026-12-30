# HandOff

Teach an SO-101 arm a pick-and-place task mostly from videos of a human hand, and let the robot
ask for help when it is unsure.

Two ideas are combined:

1. **Learning from hand videos.** Two fixed cameras film a person doing the task, either with
   the bare hand or with a handheld gripper carrying ArUco markers. The hand is tracked in 3D,
   converted to the robot's end-effector action space, and trained together with a small number
   of teleoperated robot demonstrations (one diffusion policy, shared trunk, separate input and
   output layers per embodiment).
2. **Asking for a takeover.** While the policy runs, three cheap signals estimate whether it
   knows what it is doing. When their combination crosses a calibrated threshold the arm stops
   and an LED turns on; the person takes over with the leader arm, fixes the situation, and
   hands control back with a button. The takeover segments become new training data, and the
   moments at which the person stepped in train a failure predictor.

## Status

**Simulation only.** No part of this has run on a real robot or on real camera footage yet.
The policy, the monitor and the takeover loop are exercised end to end in MuJoCo with a scripted
expert standing in for the person. Hand videos are replaced by animated hand keypoints projected
into two simulated cameras. The code for the real setup (calibration, tracking, recording,
robot and leader-arm drivers, takeover box firmware) is written and unit-tested against
synthetic inputs; [HW_TODO.md](HW_TODO.md) lists what has to be done and measured on hardware.

All numbers below are produced by the scripts in `handoff/experiments/` and written to
`results/`; the tables are generated from those files by `scripts/update_readme.py`.
They say how the method behaves in this simulator and nothing about the real robot.

## How it fits together

```
 hand clips (2 cameras) ──> hand_track / tool_track ──> to_dataset ──┐
                                                                     ├─> policy/train ──> diffusion policy
 robot demos (leader arm) ───────────────────────────────────────────┘                        │
                                                                                              v
            takeover data  <── takeover/session <── state machine <── monitor (spread, embed, consistency)
                 │                    ^                                        ^
                 └── takeover/dagger ─┘ (retrain, recalibrate)                 └── takeover/predictor
```

| Package | What is in it |
|---|---|
| `handoff/calib` | ChArUco intrinsics, camera pose from a board on the table, stereo pair |
| `handoff/human_video` | hand keypoints (MediaPipe, or HaMeR keypoint files), marker-gripper tracking, triangulation, filtering, conversion to episodes with a reach check, end-effector masking |
| `handoff/data` | episode format shared by human clips, robot demos and takeover segments |
| `handoff/policy` | diffusion policy with per-embodiment layers, mixed human/robot batches |
| `handoff/monitor` | the three uncertainty scores and the conformal alarm threshold |
| `handoff/takeover` | state machine, control loop, retraining on takeovers, failure predictor |
| `handoff/sim` | MuJoCo scenes (toy in bowl, tube in rack), IK, scripted expert and operator, synthetic hand clips |
| `handoff/hardware` | SO-101 follower and leader through LeRobot, LED/button box over serial |
| `handoff/experiments` | the simulated experiments behind the tables below |
| `firmware/takeover_box` | Arduino sketch for the LED and the button |

The action space is the same for hand and robot: end-effector position, yaw about the approach
axis, and gripper opening, `[x, y, z, yaw, grip]`. A hand clip turns into such a trajectory via
the midpoint and distance of thumb tip and index tip; frames the arm cannot reach are detected
with IK and clips with too many of them are dropped.

The uncertainty scores, computed every time the policy plans (every 8 control steps):

- `spread`: disagreement among 8 action chunks sampled for the same observation
- `embed`: distance of the observation embedding to its nearest neighbours in the training data
- `consistency`: how far the new plan departs from what the previous plan intended for the same steps

Each is standardised on successful runs; the alarm threshold on the smoothed score is a
conformal quantile of the per-episode maximum over successful runs, so the tolerated
false-alarm rate is chosen up front.

## Quick start

```bash
pip install -e ".[dev]"
sudo apt-get install -y libegl1 libgles2        # headless rendering for MuJoCo
export MUJOCO_GL=egl

pytest -m "not slow"                            # unit tests, about a minute
pytest -m slow                                  # trains small policies, runs the takeover loop in sim

python -m handoff.experiments.takeover_loop --smoke     # reduced version of an experiment, a few minutes on CPU
```

The full experiments take between half an hour and a few hours each on 4 CPU cores:

```bash
python -m handoff.experiments.takeover_loop
python -m handoff.experiments.failure_detection
python -m handoff.experiments.failure_predictor
python -m handoff.experiments.cotrain --study amount
python -m handoff.experiments.cotrain --study tracking
python scripts/update_readme.py
```

Intermediate policies and rollouts are cached under `outputs/`, so an interrupted run continues
where it stopped.

## Results (simulation)

Scripted demonstrations, a scripted operator, privileged object positions as policy input
(no images), one training seed unless stated otherwise. With 20 to 40 episodes per cell the
confidence intervals are wide; read differences accordingly.

### Learning from takeovers

Does retraining on takeover segments improve the policy, and how does that compare with spending
the same human time on additional full demonstrations?

<!-- BEGIN:takeover_loop -->
_Not run yet._
<!-- END:takeover_loop -->

![takeover loop](results/sim_takeover_loop/takeover_loop.png)

### Failure detection

Which score notices a failing episode, and how early?

<!-- BEGIN:failure_detection -->
| Score | Failures flagged | Flagged before the failure | False alarms | Mean lead time | AUROC |
|---|---|---|---|---|---|
| `spread` | 5/27 | 0/27 | 2/33 | -7.3 s | 0.46 |
| `embed` | 26/27 | 13/27 | 1/33 | +2.3 s | 1.00 |
| `consistency` | 3/27 | 2/27 | 3/33 | +5.6 s | 0.62 |
| `spread+embed` | 26/27 | 10/27 | 2/33 | +1.0 s | 0.99 |
| `spread+consistency` | 5/27 | 1/27 | 2/33 | -4.1 s | 0.53 |
| `embed+consistency` | 26/27 | 11/27 | 2/33 | +0.8 s | 0.97 |
| `combined` | 23/27 | 10/27 | 2/33 | +1.5 s | 0.97 |
| real robot | TBD (needs the robot, see HW_TODO.md) |  |  |  |  |

Simulation, policy from 25 scripted demos. Thresholds from 42 successful calibration runs at a tolerated false-alarm rate of 5%. Test: 40 runs with training objects (policy success 28/40 (55-82%)) and 20 with unseen objects (5/20 (11-47%)). Lead time is failure time minus alarm time, averaged over detected failures; negative means the alarm came after the failure was already visible in the simulator state.
<!-- END:failure_detection -->

![failure detection](results/sim_failure_detection/detection.png)

### Co-training: how much does video help

<!-- BEGIN:cotrain_amount -->
| Training data | Positions covered by robot demos | Positions only in hand clips | All |
|---|---|---|---|
| 10 robot demos | 9/20 (26-66%) | 10/20 (30-70%) | 19/40 (33-63%) |
| 10 robot demos + 200 hand clips | 9/20 (26-66%) | 6/20 (15-52%) | 15/40 (24-53%) |
| 25 robot demos | 11/20 (34-74%) | 11/20 (34-74%) | 22/40 (40-69%) |
| 25 robot demos + 200 hand clips | 11/20 (34-74%) | 13/20 (43-82%) | 24/40 (45-74%) |
| 50 robot demos | 14/20 (48-85%) | 15/20 (53-89%) | 29/40 (57-84%) |
| 50 robot demos + 200 hand clips | 14/20 (48-85%) | 16/20 (58-92%) | 30/40 (60-86%) |
| 10 robot demos + 200 hand clips, no embodiment-specific layers | 10/20 (30-70%) | 4/20 (8-42%) | 14/40 (22-50%) |
| real robot | TBD (needs the robot, see HW_TODO.md) |  |  |

Simulation with synthetic hand clips (animated hand keypoints seen by the two simulated cameras). 20 evaluation episodes per group and seed, seeds [0], 4000 training steps each. Robot demos cover start zones [0, 3], hand clips cover all four.
<!-- END:cotrain_amount -->

### Co-training: tracking method

<!-- BEGIN:cotrain_tracking -->
_Not run yet._
<!-- END:cotrain_tracking -->

### Failure predictor trained on takeovers

<!-- BEGIN:failure_predictor -->
_Not run yet._
<!-- END:failure_predictor -->

## Real setup

Everything needed for the real robot is in `scripts/` and described step by step in
[HW_TODO.md](HW_TODO.md):

| Script | Purpose |
|---|---|
| `python -m handoff.calib.cameras ...` | print the board, calibrate intrinsics, camera poses, stereo |
| `scripts/capture_images.py` | stills for calibration |
| `scripts/tracking_accuracy.py` | nine-point accuracy test of the hand / tool tracking |
| `scripts/record_clips.py` | record human clips with both cameras |
| `scripts/run_hamer.py` | HaMeR keypoints for recorded clips (GPU, offline) |
| `scripts/process_clips.py` | track clips, reject bad ones, write human episodes |
| `scripts/replay_in_sim.py` | check retargeted clips on the simulated arm |
| `scripts/record_demos.py` | teleoperated robot demonstrations |
| `scripts/run_takeover.py` | run the policy with monitor and takeover; `--sim` uses MuJoCo |

Machine-specific settings live in `configs/robot.yaml` and, optionally, a `.env` file
(see `.env.example`).

## Limitations

- The simulated policies get the object position as input. An image policy is implemented but
  has not been trained to a working level.
- The synthetic hand clips are far cleaner than real footage: no occlusion by the object, no
  motion blur, tracking noise of an assumed size, and a hand that moves like the scripted expert.
- The simulated arm is a simplified SO-101 model made of primitive shapes; contact behaviour is
  only roughly right.
- The scripted operator reacts within a fraction of a second and always recovers. A person
  will be slower and less consistent.

## Related work this builds on

Diffusion Policy (Chi et al.), co-training on human and robot data with a shared action space,
HG-DAgger (Kelly et al.) for learning from interventions, conformal prediction for calibrated
alarm thresholds, MediaPipe Hands and HaMeR for hand pose.

## License

MIT
