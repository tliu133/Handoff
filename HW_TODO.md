# Hardware to-do

Everything in this repository has only been run in simulation or on synthetic data. This file
lists what has to be done on the real setup, in order. Each step says what to do, which script
to run, what to expect, and where the result goes.

Hardware assumed: SO-101 follower and leader arm, two USB cameras on clamps in front of the
table about 40 cm apart, an Arduino Nano with one LED and one push button, a printed ChArUco
board, and the 3D-printed handheld gripper with ArUco markers.

Install the extras first: `pip install -e ".[robot,hands]"`.

## Setup

**1. Arms.** Assemble and calibrate both arms with LeRobot (`lerobot-calibrate`), then put the
serial ports and ids into `configs/robot.yaml`.
Expected: `python scripts/record_demos.py --out /tmp/try --n 1` makes the follower track the
leader smoothly.
Also check here: the follower's zero pose and joint directions must match the simulated model
(`handoff/sim/assets/so101_body.xml`). Command the pose `[0, -60, 35, 75, 95, 50]` and compare
with the simulator's home pose. If a joint is mirrored or offset, fix the calibration, not the code.

**2. Takeover box.** Wire D3 -> 220 ohm -> LED -> GND and D2 -> button -> GND on the Nano and
flash it: `arduino-cli compile --upload -p <port> --fqbn arduino:avr:nano firmware/takeover_box`.
Put the port into `configs/robot.yaml` (`signal_io.port`).
Expected: sending `L1` in a serial monitor (115200 baud) lights the LED, pressing the button
prints `B` exactly once per press, and the LED blinks if the host stays silent for 2 s while it is on.
Not tested on a board; CI only compiles the sketch.

**3. Camera intrinsics.** Print the board (`python -m handoff.calib.cameras board`) at 100 %,
glue it to something flat, measure one square with a caliper. Take about 25 images per camera
(`python scripts/capture_images.py --camera front --out data/calib/front`), then
`python -m handoff.calib.cameras intrinsics --camera front --images data/calib/front`, same for `front2`.
Expected: reprojection error below 0.5 px (the script warns above that).
Result: `configs/cameras.yaml` (created by the script).

**4. Camera poses.** Lay the board flat on the table at a tape-measured position in the robot
base frame, take one image with `front`, and run the `extrinsics` sub-command. Then capture 15 or
more simultaneous pairs with the board in different poses (`capture_images.py --out data/calib/pairs`)
and run the `stereo` sub-command.
Expected: stereo error below 1 px, baseline within 1 cm of the tape-measured camera distance.
Result: `configs/cameras.yaml`. Redo this step whenever a camera or the robot base is moved.

**5. Tracking accuracy (hand).** Tape the 3 x 3 grid from `configs/tracking_grid.yaml` onto the
table and run `python scripts/tracking_accuracy.py --tracker mediapipe`.
Expected: no expectation yet; this is the first real measurement of the tracking error. The
simulated tracker noise in `handoff/sim/human.py` (`TRACKERS`) is a guess and should be replaced
by what is measured here.
Result: `results/tracking_accuracy_mediapipe.json`, then the tracking table in the README.

**6. Handheld gripper.** There is no CAD file in this repository yet: the marker layout in
`configs/handheld_gripper.yaml` describes design values (30 mm marker cube 80 mm behind the jaws,
one marker per jaw). Design and print the gripper around that layout, glue on the markers
(`DICT_4X4_50`, ids 0-3 body, 10/11 jaws), measure every marker centre with a caliper and
correct the YAML. Then run `python scripts/tracking_accuracy.py --tracker tool`.
Result: `configs/handheld_gripper.yaml`, `results/tracking_accuracy_tool.json`.

**7. HaMeR.** Needs a GPU machine with a HaMeR checkout (`HAMER_ROOT`). `scripts/run_hamer.py`
has never been executed; expect to fix small things on first use (the keypoint convention in
`crop_to_pixels` is the first thing to verify: overlay the returned keypoints on a frame).
For the accuracy number, record the nine grid points as clips and process them with
`process_clips.py --tracker hamer`.

## Data

**8. Human clips.** `python scripts/record_clips.py --session <date>_bowl --tracker-hint mediapipe`
(and one session with the handheld gripper, `--tracker-hint tool`). 200 clips of the bowl task
for the main experiment, spread over the table including positions the robot demos do not cover.
Then `python scripts/process_clips.py data/clips/<session> --tracker mediapipe|hamer|tool`
and `python scripts/replay_in_sim.py data/human/<session>_<tracker>`.
Expected: the report lists usable clips, tracking loss and seconds of human time per usable clip.
Result: `data/human/*/report.json`; the per-tracker numbers go into the README tracking table.
Open point: the two USB cameras are not hardware-synchronised. Check the offset once by filming
the takeover-box LED with both cameras and comparing the frame in which it turns on.

**9. Robot demonstrations.** `python scripts/record_demos.py --out data/robot/bowl_demos --n 50`.
Use the five training objects; keep the three held-out objects away from this step.
Result: `data/robot/bowl_demos`.

**10. Image policy.** The simulated experiments feed the policy the object position directly.
On the real robot it has to see the scene. Process the clips with `process_clips.py --images`
(stores 160 x 120 frames with a grey disc over the hand; the robot's frames get the same disc
over the gripper, see `policy_image` in `configs/robot.yaml`), then train on a GPU:
`python -m handoff.policy.train --data data/robot/bowl_demos data/human/<session>_<tracker> --cameras front front2 --backbone resnet18 --out runs/bowl/policy.pt`
Expected: unknown. The image path of the policy is unit-tested, but no image policy has been
trained to a working level anywhere yet, so plan time for tuning (image size, mask radius,
training steps). Check a few masked frames by eye first: the disc must cover the hand and the
gripper in both views, otherwise the camera calibration (step 4) is off.

## Experiments on the robot

All success rates: 20 trials per condition, counted by hand ("s"/"f" at the end of each episode).

**11. Co-training (amount of video).** Policies from 10 / 25 / 50 robot demos, each with and
without the 200 human clips; evaluate each on positions seen and unseen in the robot demos.
Result: README table "Co-training", real-robot rows (currently TBD).

**12. Co-training (tracking method).** 10 demos + 100 clips processed with each of the three
trackers. Result: README table "Tracking", real-robot rows.

**13. Failure detection.** Collect 60 runs without interruptions and calibrate:
`python scripts/run_takeover.py --policy ... --demos ... --out runs/bowl/shadow --episodes 60 --shadow --calibrate`
(40 with training objects, 20 with the held-out objects; mark the moment each failure becomes
visible when reviewing the logs). Result: README table "Failure detection", real-robot rows.
Also measure here: the planning time per step on the control computer. Eight samples per plan
must fit into the control period; if they do not, reduce `--n-samples` or `n_infer_steps`.

**14. Learning from takeovers.** Three rounds of 20 episodes with takeovers
(`run_takeover.py --monitor runs/bowl/shadow/monitor.json --out runs/bowl/round<k>`), retraining
on demos + `round*/takeovers` after each round and recalibrating. Control arm: the same total
human time spent on full demonstrations instead.
Expected: no number promised; the question is whether takeovers per episode go down round by
round and how the result compares with the control arm.
Things to check on the first takeover: the arm holds still while the LED is on, there is no jump
when the leader takes over (move the leader near the follower's pose first; the 1 s blend only
hides small differences), and `max_step_deg` in `configs/robot.yaml` is not limiting normal motion.

**15. Failure predictor.** Train on the logs of rounds 1-2, test on round 3:
`handoff/takeover/predictor.py` (`FailurePredictor.fit(logs)`), compared with the three
uncertainty scores at the same false-alarm rate. Result: README table "Failure predictor".

**16. Second task.** Repeat 8-14 for the tube-in-rack task (`--task tube_in_rack`).
