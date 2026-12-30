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
| Round | Success alone, takeover data | Takeover data so far | Success alone, extra demos | Extra demos so far | Takeovers per episode | Human time in round | Success with help |
|---|---|---|---|---|---|---|---|
| 0 | 25/40 (47-76%) | 0 s | - | - | 0.25 | 27 s | 16/20 (58-92%) |
| 1 | 29/40 (57-84%) | 11 s | 26/40 (50-78%) | 20 s | 0.45 | 54 s | 17/20 (64-95%) |
| 2 | 24/40 (45-74%) | 51 s | 27/40 (52-80%) | 71 s | 0.25 | 28 s | 13/20 (43-82%) |
| 3 | 26/40 (50-78%) | 59 s | 29/40 (57-84%) | 97 s | - | - | - |

Simulation, place_in_bowl, 10 scripted demos to start, 20 shared-control episodes per round with a scripted operator, 40 evaluation episodes per policy (same scenes for every policy). Success counts with 95% Wilson intervals.
<!-- END:takeover_loop -->

What this shows: in this simulation, retraining on takeover segments did not make the policy
measurably better; the intervals of all rounds overlap, and the same holds for the control arm.
The takeover segments here are short recoveries by a scripted expert from states the policy got
itself into, a few tens of seconds in total, so this run is mostly a check that the loop
(alarm, stop, hand-over, hand-back, retrain, recalibrate) works and does not harm the policy.
It did harm the policy in an earlier version, see the note on takeover data below.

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

What this shows: with object positions as policy input, the embedding distance alone separates
failed from successful runs almost perfectly, because a knocked-over or dropped object puts the
observation far from anything in the demonstrations. That is a property of this state-based
setup and will be much less clean with images. The spread of sampled actions carries no signal
here (the policy is confidently wrong), and plan consistency fires rarely. Half of the detected
failures are flagged only after the simulator already counts them as failed, so "detection"
here is mostly quick recognition, not prediction.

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

What this shows: no benefit from the hand clips in this simulation. Two reasons make this setup
a weak test of the idea. The state-based policy sees the object position relative to the gripper
and already works about as well on start positions it has no robot demos for, so there is no
coverage gap for the hand clips to fill. And the synthetic hand moves about twice as fast as
the scripted robot expert and closes exactly on the object centre, a gap the separate
input/output layers have to absorb. The row without embodiment-specific layers is the lowest,
but by a margin well inside the noise. The real test needs images and real clips.

### Co-training: tracking method

<!-- BEGIN:cotrain_tracking -->
| Training data | Positions covered by robot demos | Positions only in hand clips | All |
|---|---|---|---|
| 10 robot demos | 9/20 (26-66%) | 10/20 (30-70%) | 19/40 (33-63%) |
| 10 robot demos + 100 clips, mediapipe tracking | 12/20 (39-78%) | 7/20 (18-57%) | 19/40 (33-63%) |
| 10 robot demos + 100 clips, hamer tracking | 6/20 (15-52%) | 6/20 (15-52%) | 12/40 (18-45%) |
| 10 robot demos + 100 clips, tool tracking | 9/20 (26-66%) | 7/20 (18-57%) | 16/40 (26-55%) |
| 10 robot demos + 100 clips, perfect tracking | 9/20 (26-66%) | 4/20 (8-42%) | 13/40 (20-48%) |
| real robot | TBD (needs the robot, see HW_TODO.md) |  |  |

Simulation with synthetic hand clips (animated hand keypoints seen by the two simulated cameras). 20 evaluation episodes per group and seed, seeds [0], 4000 training steps each. Robot demos cover start zones [0, 3], hand clips cover all four.

| Tracker (simulated noise) | Usable clips | Frames lost | Position error |
|---|---|---|---|
| mediapipe | 100/104 | 13.5% | 5.0 mm |
| hamer | 100/103 | 9.9% | 2.5 mm |
| tool | 100/100 | 2.0% | 1.7 mm |
| perfect | 100/103 | 4.2% | 0.0 mm |
| real cameras | TBD (needs the robot, see HW_TODO.md) |  |  |

The tracker noise levels are assumptions (`handoff/sim/human.py`), not measurements of MediaPipe, HaMeR or the marker gripper. This table shows how sensitive co-training is to tracking noise of that size, nothing more.
<!-- END:cotrain_tracking -->

What this shows: adding clips did not help at any of the assumed noise levels, and cleaner
tracking was not better than noisier tracking. With the caveats from the previous section this
says little about the trackers; the real comparison is the nine-point test and the clip
statistics in HW_TODO.md.

### Failure predictor trained on takeovers

<!-- BEGIN:failure_predictor -->
| Score | Failures flagged | Flagged before the failure | False alarms | Mean lead time | AUROC |
|---|---|---|---|---|---|
| `spread` | 3/23 | 0/23 | 3/37 | -7.2 s | 0.27 |
| `embed` | 23/23 | 13/23 | 3/37 | +3.9 s | 1.00 |
| `consistency` | 4/23 | 1/23 | 3/37 | -0.8 s | 0.70 |
| `combined` | 21/23 | 8/23 | 3/37 | +0.7 s | 0.97 |
| learned from takeovers | 15/23 | 5/23 | 3/37 | -0.6 s | 0.84 |
| real robot | TBD (needs the robot, see HW_TODO.md) |  |  |  |  |

Simulation. The predictor was trained on 80 shared-control episodes (29 takeovers in which the scripted operator actually drove, 208 positive planning steps) and tested on 60 unseen runs. All thresholds are set for a false-alarm rate of 10% on the test runs' successes, so the columns compare detectors at equal false alarms.
<!-- END:failure_predictor -->

What this shows: the predictor trained on takeover moments does better than chance but worse
than the plain embedding distance it gets as part of its input, trained on only a few dozen
takeovers.

### A note on takeover data

The first version of the takeover experiment made the policy much worse: after one round of
retraining it hardly succeeded at all. Two causes, both fixed and covered by tests:

- The scripted operator kept "reaching" for an object that had been knocked out of the
  workspace, and the poses it asked for (far outside the arm's reach) were recorded as actions. A few such
  samples stretch the min-max action normalisation and ruin everything else. A real leader arm
  cannot produce such poses, but the general point stands: check the range of takeover actions
  before retraining.
- Action chunks that start near the end of a takeover ran past the hand-back and picked up
  whatever happened afterwards as targets. Steps after the hand-back now get zero loss weight.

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
