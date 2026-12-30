import json
import queue
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from handoff.hardware.signal_io import KeyboardIO, SerialIO
from handoff.hardware.so101 import LeaderArmOperator, limit_step, load_config
from handoff.human_video.clips import Clip, ClipWriter, make_tracker, track
from handoff.sim.kinematics import TASK_PITCH, EEController
from handoff.sim.scene import SceneParams, build_model
from handoff.sim.units import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


class FakePort:
    """Stands in for the serial port of the takeover box."""

    def __init__(self):
        self.written: list[bytes] = []
        self.incoming: queue.Queue[bytes] = queue.Queue()
        self.closed = False

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def readline(self) -> bytes:
        try:
            return self.incoming.get(timeout=0.01)
        except queue.Empty:
            return b""

    def close(self) -> None:
        self.closed = True


def _wait_for(cond, timeout=1.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_serial_io_led_and_button():
    port = FakePort()
    io = SerialIO(port)
    for on in (False, True, True, True, False):
        io.set_led(on)
    assert port.written == [b"L0\n", b"L1\n", b"L0\n"]  # only changes are sent

    assert not io.button_pressed()
    port.incoming.put(b"B\r\n")
    port.incoming.put(b"S,1,0\r\n")  # status lines are not presses
    assert _wait_for(lambda: io._presses == 1)
    assert io.button_pressed() and not io.button_pressed()

    io.set_led(True)
    io.close()
    assert port.closed and port.written[-1] == b"L0\n"


def test_keyboard_io_separates_button_from_labels():
    class Lines:
        def __init__(self, lines):
            self.lines = list(lines)

        def poll(self):
            return self.lines.pop(0) if self.lines else None

    io = KeyboardIO(Lines(["s", "b"]))
    assert not io.button_pressed()
    assert io.button_pressed()
    assert io.other_line() == "s" and io.other_line() is None


def test_limit_step_clamps_arm_joints_only():
    current = np.zeros(6, dtype=np.float32)
    target = np.array([20, -20, 3, 0, 7, 90], dtype=np.float32)
    assert limit_step(target, current, 6.0).tolist() == [6, -6, 3, 0, 6, 90]


def test_firmware_and_host_agree_on_the_protocol():
    sketch = (ROOT / "firmware" / "takeover_box" / "takeover_box.ino").read_text()
    assert "const unsigned long BAUD = 115200;" in sketch
    assert "Serial.println('B')" in sketch and "lineBuf[0] == 'L'" in sketch


def test_robot_config_is_complete():
    cfg = load_config()
    assert {"follower", "leader", "control", "cameras"} <= set(cfg)
    assert list(cfg["cameras"]) == ["front", "front2"] and cfg["control"]["fps"] == 30


def test_leader_arm_operator_reports_the_pose_it_asks_for():
    controller = EEController(build_model(SceneParams()), pitch=TASK_PITCH["place_in_bowl"])
    controller.reset(np.array([0.0, -60.0, 35.0, 75.0, 95.0, 50.0]))
    target = np.array([0.22, 0.05, 0.08, 0.2, 0.6])
    joints, ok = controller.to_joints(target)
    assert ok

    class Leader:
        def get_action(self):
            return dict(zip(FEATURE_NAMES, joints.tolist(), strict=True))

    class Button:
        presses = [True, False]

        def button_pressed(self):
            return self.presses.pop(0)

    op = LeaderArmOperator(Leader(), Button(), controller)
    assert op.button("auto", {}) and not op.button("human", {})
    cmd, action = op.command({})
    np.testing.assert_allclose(cmd, joints, atol=1e-4)
    np.testing.assert_allclose(action[:3], target[:3], atol=2e-3)
    assert abs(action[4] - 0.6) < 0.02


def test_clip_roundtrip_and_tool_tracking(tmp_path):
    """Render the marker gripper into both views, store the frames as a clip, track it back."""
    import cv2
    from test_human_video import _tool_images

    from handoff.human_video.tool_track import ToolModel
    from handoff.sim.human import sim_cameras

    cams = sim_cameras(image_size=(1280, 960))
    model = ToolModel.from_yaml()
    writer = ClipWriter(tmp_path / "clip_0000", ("front", "front2"), 30.0, (1280, 960))
    truth = []
    for i in range(5):
        pose = np.eye(4)
        pose[:3, :3] = (
            cv2.Rodrigues(np.array([0.0, 0.0, 1.2]))[0]
            @ cv2.Rodrigues(np.array([0.0, -0.5, 0.0]))[0]
            @ cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]
        )
        pose[:3, 3] = [0.26 + 0.004 * i, 0.02, 0.07]
        frames = [
            cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im for im in _tool_images(cams, model, pose, 0.04)
        ]
        writer.add(frames, 100.0 + i / 30)
        truth.append(pose[:3, 3])
    clip = writer.close(wall_s=12.5)

    again = Clip.open(clip.path)
    assert again.cameras == ("front", "front2") and again.wall_s == 12.5
    assert again.t[0] == 0.0 and len(again.t) == 5
    assert sum(1 for _ in again.frames()) == 5

    traj = track(again, make_tracker("tool", again, cams), "tool")
    assert traj.valid.sum() >= 4
    err = np.linalg.norm(traj.position[traj.valid] - np.array(truth)[traj.valid], axis=1)
    assert err.max() < 0.006


def test_tracking_accuracy_script_in_sim(tmp_path):
    out = subprocess.run(
        [sys.executable, "scripts/tracking_accuracy.py", "--sim", "--tracker", "hamer", "--out", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    result = json.loads((tmp_path / "tracking_accuracy_hamer_sim.json").read_text())
    assert result["simulated"] and result["points"] == 9 and result["mean_error_mm"] < 3.0


def test_replay_in_sim_script(tmp_path):
    from handoff.sim.demos import record_robot_demos

    for i, ep in enumerate(record_robot_demos(2, seed=0)):
        ep.save(tmp_path / f"ep_{i}.npz")
    out = subprocess.run(
        [sys.executable, "scripts/replay_in_sim.py", str(tmp_path)], cwd=ROOT, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    summary = json.loads(out.stdout)
    assert summary["episodes"] == 2 and summary["with_ik_failures"] == 0
    assert summary["mean_following_error_mm"] < 15


def test_mask_covers_the_end_effector_in_both_views():
    from handoff.human_video.masking import GREY, disc_in_image, policy_image
    from handoff.sim.human import sim_cameras

    cams = sim_cameras(image_size=(640, 480))
    tcp = np.array([0.22, 0.03, 0.06])
    rng = np.random.default_rng(0)
    for cam in cams:
        image = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        (u, v), r = disc_in_image(cam, tcp, 0.09)
        assert 0 <= u < 640 and 0 <= v < 480 and 20 < r < 300
        small = policy_image(image, (160, 120), cam, tcp, 0.09)
        assert small.shape == (120, 160, 3)
        assert np.abs(small[v // 4, u // 4].astype(int) - GREY[0]).max() <= 2
    assert disc_in_image(cams[0], np.full(3, np.nan), 0.09) is None


def test_image_settings_require_a_calibration_only_when_masking(tmp_path):
    import pytest

    from handoff.hardware.so101 import image_settings

    cfg = load_config()
    with pytest.raises(FileNotFoundError):
        image_settings(cfg, tmp_path / "cameras.yaml")
    cfg["policy_image"]["mask_radius_m"] = 0
    size, radius, models = image_settings(cfg, tmp_path / "cameras.yaml")
    assert size == (160, 120) and radius == 0 and models == {}


def test_process_clips_script_with_the_marker_gripper(tmp_path):
    """A rendered clip of the handheld gripper moving over the table becomes one human episode with images."""
    import cv2
    import yaml
    from test_human_video import _tool_images

    from handoff.data.episode import load_episodes
    from handoff.human_video.tool_track import ToolModel
    from handoff.sim.human import sim_cameras

    cams = sim_cameras(image_size=(1280, 960))
    (tmp_path / "cameras.yaml").write_text(yaml.safe_dump({c.name: c.to_dict() for c in cams}))
    model = ToolModel.from_yaml()
    session = tmp_path / "clips" / "demo"
    writer = ClipWriter(session / "clip_0000", tuple(c.name for c in cams), 15.0, (1280, 960))
    orientation = (
        cv2.Rodrigues(np.array([0.0, 0.0, 1.2]))[0]
        @ cv2.Rodrigues(np.array([0.0, -0.5, 0.0]))[0]
        @ cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]
    )
    for i in range(40):
        pose = np.eye(4)
        pose[:3, :3] = orientation
        pose[:3, 3] = [0.22 + 0.0015 * i, 0.02, 0.07]
        frames = [
            cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im for im in _tool_images(cams, model, pose, 0.04)
        ]
        writer.add(frames, i / 15.0)
    writer.close(wall_s=20.0)

    out = subprocess.run(
        [sys.executable, "scripts/process_clips.py", str(session), "--tracker", "tool", "--images"]
        + ["--cameras", str(tmp_path / "cameras.yaml"), "--out", str(tmp_path / "human")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    report = json.loads((tmp_path / "human" / "report.json").read_text())
    assert report["summary"]["usable"] == 1, report
    assert report["summary"]["seconds_per_usable_clip"] == 20.0
    (episode,) = load_episodes(tmp_path / "human")
    assert episode.embodiment == "human" and episode.source == "tool"
    assert set(episode.images) == {"front", "front2"} and episode.images["front"].shape == (len(episode), 120, 160, 3)
    assert abs(episode.ee[-1, 0] - episode.ee[0, 0] - 0.0015 * 39) < 0.01
