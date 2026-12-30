import cv2
import numpy as np
import pytest

from handoff.calib.cameras import CameraModel
from handoff.calib.synthetic import blank, render_plane
from handoff.human_video.filters import OneEuroFilter, fill_gaps, longest_valid_run, resample, smooth
from handoff.human_video.hand_track import (
    INDEX_TIP,
    THUMB_TIP,
    GripperPose,
    KeypointFile,
    StereoHandTracker,
    aperture_to_grip,
    hand_to_gripper,
    wrap_half_turn,
)
from handoff.human_video.to_dataset import Trajectory, convert, session_summary, unwrap_half_turn
from handoff.human_video.tool_track import TOOL_DICT, ToolModel, ToolTracker, detect_markers, marker_corners, rigid_fit
from handoff.human_video.triangulate import triangulate
from handoff.sim.human import TRACKERS, animate_hand, hand_keypoints, record_human_clips, sim_cameras, track_clip
from handoff.sim.kinematics import TASK_PITCH, EEController, level_jaw_yaw
from handoff.sim.scene import build_model


@pytest.fixture(scope="module")
def cams():
    return sim_cameras()


def test_triangulation_exact_and_noisy(cams):
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0.15, 0.35, 50), rng.uniform(-0.2, 0.2, 50), rng.uniform(0.0, 0.2, 50)])
    pix = [c.project(pts) for c in cams]
    est, err = triangulate(pix, cams)
    assert np.allclose(est, pts, atol=1e-6) and err.max() < 1e-4
    noisy = [p + rng.normal(0, 1.0, p.shape) for p in pix]
    est, err = triangulate(noisy, cams)
    assert np.linalg.norm(est - pts, axis=1).mean() < 0.004
    assert 0.2 < err.mean() < 2.0


def test_triangulation_needs_two_views(cams):
    pts = np.array([[0.25, 0.0, 0.05], [0.3, 0.1, 0.02]])
    pix = [c.project(pts) for c in cams]
    pix[1][0] = np.nan
    est, err = triangulate(pix, cams)
    assert np.isnan(est[0]).all() and np.isnan(err[0])
    assert np.allclose(est[1], pts[1], atol=1e-6)


def test_triangulation_with_lens_distortion(cams):
    cam1 = CameraModel("a", cams[0].camera_matrix, [-0.2, 0.05, 0.001, -0.001, 0.0], (640, 480), cams[0].base_T_camera)
    pts = np.array([[0.2, -0.1, 0.03], [0.3, 0.1, 0.1]])
    est, _ = triangulate([cam1.project(pts), cams[1].project(pts)], [cam1, cams[1]])
    assert np.allclose(est, pts, atol=1e-5)


def test_hand_to_gripper_and_grip_mapping():
    kp = hand_keypoints(np.array([0.25, -0.1, 0.05]), yaw=0.4, aperture=0.06)
    assert kp.shape == (21, 3) and np.isfinite(kp).all()
    pos, yaw, aperture = hand_to_gripper(kp)
    assert np.allclose(pos, [0.25, -0.1, 0.05]) and yaw == pytest.approx(0.4) and aperture == pytest.approx(0.06)
    assert np.linalg.norm(kp[INDEX_TIP] - kp[THUMB_TIP]) == pytest.approx(0.06)
    assert kp[0, 2] > kp[INDEX_TIP, 2]  # the wrist is above the fingertips
    assert aperture_to_grip(0.09) == 1.0 and aperture_to_grip(0.01) == 0.0
    assert aperture_to_grip(0.055) == pytest.approx(0.5)
    assert wrap_half_turn(np.pi / 2 + 0.1) == pytest.approx(-np.pi / 2 + 0.1)


def test_stereo_hand_tracker_and_missing_hand(cams):
    tracker = StereoHandTracker(cams, [None, None])
    kp = hand_keypoints(np.array([0.26, 0.02, 0.06]), yaw=-0.3, aperture=0.05)
    pose = tracker.pose_from_pixels([c.project(kp) for c in cams])
    assert pose.valid and np.allclose(pose.position, [0.26, 0.02, 0.06], atol=1e-6)
    assert pose.yaw == pytest.approx(-0.3, abs=1e-6) and pose.aperture == pytest.approx(0.05, abs=1e-6)
    assert not tracker.pose_from_pixels([cams[0].project(kp), None]).valid
    # one camera latching onto something else gives a large reprojection error and must be rejected
    wrong = cams[1].project(kp) + 60.0
    assert not tracker.pose_from_pixels([cams[0].project(kp), wrong]).valid
    with pytest.raises(ValueError):
        StereoHandTracker(cams[:1], [None])


def test_keypoint_file_backend(tmp_path):
    kp = np.random.default_rng(0).uniform(0, 400, (5, 21, 2))
    valid = np.array([True, True, False, True, True])
    np.savez(tmp_path / "cam.npz", keypoints=kp, valid=valid)
    det = KeypointFile(tmp_path / "cam.npz")
    assert np.allclose(det.detect(None, 1), kp[1]) and det.detect(None, 2) is None and det.detect(None, 9) is None


def test_one_euro_filter_reduces_jitter_without_lag_when_run_both_ways():
    rng = np.random.default_rng(0)
    t = np.arange(0, 4, 1 / 30)
    clean = np.column_stack([0.1 * np.sin(1.5 * t), 0.05 * t])
    noisy = clean + rng.normal(0, 0.004, clean.shape)
    out = smooth(noisy, 30.0, min_cutoff=2.5)
    assert np.abs(out - clean)[10:-10].mean() < 0.6 * np.abs(noisy - clean)[10:-10].mean()
    f = OneEuroFilter(30.0)
    assert np.allclose(f(np.array([1.0, 2.0])), [1.0, 2.0])
    f.reset()
    assert np.allclose(f(np.array([5.0])), [5.0])


def test_gap_filling_and_runs():
    x = np.arange(10, dtype=float)[:, None].repeat(2, 1)
    x[[3, 4, 7]] = np.nan
    filled, ok = fill_gaps(x, max_gap=1)
    assert ok.tolist() == [True] * 3 + [False] * 2 + [True] * 5 and filled[7, 0] == 7.0
    filled, ok = fill_gaps(x, max_gap=2)
    assert ok.all() and np.allclose(filled[:, 0], np.arange(10))
    assert longest_valid_run(np.array([True, False, True, True, True, False])) == (2, 5)
    assert longest_valid_run(np.array([False, False])) == (0, 0)
    grid, y = resample(np.array([0.0, 1.0]), np.array([[0.0], [2.0]]), 4.0)
    assert np.allclose(grid, [0, 0.25, 0.5, 0.75, 1.0]) and np.allclose(y[:, 0], [0, 0.5, 1, 1.5, 2])
    assert np.allclose(unwrap_half_turn(np.array([1.5, -1.5, -1.4])), [1.5, np.pi - 1.5, np.pi - 1.4])


def _trajectory(n=120, source="hand"):
    t = np.arange(n) / 30.0
    s = np.linspace(0, 1, n)[:, None]
    pos = np.array([0.22, -0.12, 0.10]) + s * np.array([0.05, 0.2, -0.04])
    return Trajectory(t, pos, np.array([level_jaw_yaw(p) + 0.2 for p in pos]), np.linspace(0.09, 0.02, n), source)


def test_convert_makes_a_human_episode():
    controller = EEController(build_model(), pitch=TASK_PITCH["place_in_bowl"])
    traj = _trajectory()
    env = np.tile(np.arange(6, dtype=float), (len(traj.t), 1))
    episode, report = convert(traj, controller=controller, env=env)
    assert report.accepted and report.dropout == 0.0 and report.unreachable == 0.0 and report.max_ik_error_mm < 4
    assert episode.embodiment == "human" and episode.source == "hand" and episode.joints is None
    assert abs(len(episode) - 120) <= 1 and episode.env.shape == (len(episode), 6)
    assert np.allclose(episode.ee[:, 3], 0.2, atol=0.02)  # yaw is stored relative to the level-jaw direction
    assert episode.ee[0, 4] == pytest.approx(1.0, abs=0.05) and episode.ee[-1, 4] == pytest.approx(0.0, abs=0.05)
    assert np.allclose(episode.action[:-3], episode.ee[3:])  # actions look 0.1 s ahead


def test_convert_rejects_bad_clips():
    controller = EEController(build_model(), pitch=TASK_PITCH["place_in_bowl"])
    lost = _trajectory()
    lost.position[::2] = np.nan
    episode, report = convert(lost)
    assert episode is None and not report.accepted and "tracking lost" in report.reasons[0]

    short = _trajectory(n=30)
    assert convert(short)[0] is None

    far = _trajectory()
    far.position[:, 0] += 0.4
    episode, report = convert(far, controller=controller)
    assert episode is None and report.unreachable > 0.9 and "reach" in report.reasons[0]

    gappy = _trajectory()
    gappy.position[40:44] = np.nan  # a short gap is bridged
    episode, report = convert(gappy, controller=controller)
    assert episode is not None and report.dropout == pytest.approx(4 / 120)

    summary = session_summary([report, convert(lost)[1]], seconds_per_clip=12.0)
    assert summary["clips"] == 2 and summary["usable"] == 1 and summary["seconds_per_usable_clip"] == 24.0


def test_synthetic_clip_goes_through_the_whole_pipeline(cams):
    rng = np.random.default_rng(3)
    clip = animate_hand(rng, zone=1, obj="cube")
    assert clip.keypoints.shape[1:] == (21, 3) and clip.env.shape == (len(clip.t), 6)
    assert np.allclose(clip.env[0, :3], clip.env[10, :3])  # the object rests until it is picked
    assert np.linalg.norm(clip.env[-1, :2] - clip.env[-1, 3:5]) < 0.01  # and ends in the bowl
    truth = np.stack([p.position for p in clip.truth])
    traj = track_clip(clip, cams, TRACKERS["mediapipe"], rng, "hand")
    ok = traj.valid
    assert 0.8 < ok.mean() < 1.0
    assert np.linalg.norm(traj.position[ok] - truth[ok], axis=1).mean() < 0.01
    exact = track_clip(clip, cams, TRACKERS["perfect"], rng, "hand")
    assert np.allclose(exact.position, truth, atol=1e-6)


def test_record_human_clips():
    episodes, reports, errors = record_human_clips(4, seed=0, tracker="hamer")
    assert len(episodes) == 4 and all(e.embodiment == "human" and e.env is not None for e in episodes)
    assert all(r.unreachable <= 0.1 for r in reports if r.accepted)
    assert np.nanmean([e["position_rmse_mm"] for e in errors]) < 6
    tool, _, tool_errors = record_human_clips(2, seed=0, tracker="tool")
    assert tool[0].source == "tool"
    assert np.nanmean([e["position_rmse_mm"] for e in tool_errors]) < np.nanmean(
        [e["position_rmse_mm"] for e in errors]
    )
    with pytest.raises(ValueError):
        record_human_clips(1, tracker="crystal_ball")


# ---------------------------------------------------------------------- handheld gripper
def _tool_images(cams, model, base_T_tool, aperture):
    """Render the tool's markers as flat squares into both cameras."""
    dictionary = cv2.aruco.getPredefinedDictionary(TOOL_DICT)
    markers = dict(model.body)
    x_axis = np.array([1.0, 0.0, 0.0])
    half = (model.jaw_closed_distance + aperture) / 2
    for marker_id, sign in zip(model.jaw_ids, (-1, 1), strict=True):
        markers[marker_id] = marker_corners(
            sign * half * x_axis + [0, 0.012, -0.02], [1, 0, 0], [0, 0, -1], model.jaw_marker_size
        )
    images = []
    for cam in cams:
        canvas = blank(cam, 170)
        for marker_id, corners in markers.items():
            tex = cv2.copyMakeBorder(
                cv2.aruco.generateImageMarker(dictionary, marker_id, 160),
                30,
                30,
                30,
                30,
                cv2.BORDER_CONSTANT,
                value=255,
            )
            size = np.linalg.norm(corners[1] - corners[0])
            scale = 220 / 160
            x = (corners[1] - corners[0]) / size
            y = (corners[3] - corners[0]) / size
            origin = corners[0] - (scale - 1) / 2 * size * (x + y)
            plane = np.eye(4)
            plane[:3, 0], plane[:3, 1], plane[:3, 2], plane[:3, 3] = x, y, np.cross(x, y), origin
            world = base_T_tool @ plane
            facing = (cam.base_T_camera[:3, 3] - world[:3, 3]) @ world[:3, 2]
            if facing < 0.02:  # only faces turned towards the camera are visible
                canvas = render_plane(canvas, tex, cam, world, (scale * size, scale * size))
        images.append(canvas)
    return images


def test_rigid_fit():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(8, 3))
    rot = cv2.Rodrigues(np.array([0.3, -0.2, 0.5]))[0]
    t, res = rigid_fit(src, src @ rot.T + [0.1, 0.2, 0.3])
    assert np.allclose(t[:3, :3], rot) and np.allclose(t[:3, 3], [0.1, 0.2, 0.3]) and res < 1e-9


def test_tool_tracker_on_rendered_markers():
    cams = sim_cameras(image_size=(1280, 960))
    model = ToolModel.from_yaml("configs/handheld_gripper.yaml")
    tracker = ToolTracker(cams, model)
    # tool pointing down and tilted towards the cameras, turned 1.2 rad about the vertical
    base_T_tool = np.eye(4)
    rot_down = cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]  # z of the tool points down
    tilt = cv2.Rodrigues(np.array([0.0, -0.5, 0.0]))[0]
    yaw = cv2.Rodrigues(np.array([0.0, 0.0, 1.2]))[0]
    base_T_tool[:3, :3] = yaw @ tilt @ rot_down
    base_T_tool[:3, 3] = [0.27, 0.02, 0.07]
    images = _tool_images(cams, model, base_T_tool, aperture=0.04)
    detections = [detect_markers(im) for im in images]
    assert all(len(d) >= 2 for d in detections)
    pose, how = tracker.tool_pose(detections)
    assert how == "stereo"
    assert np.linalg.norm(pose[:3, 3] - base_T_tool[:3, 3]) < 0.004
    result = tracker.track(images)
    assert result.valid and np.linalg.norm(result.position - base_T_tool[:3, 3]) < 0.004
    expected_yaw = wrap_half_turn(np.arctan2(base_T_tool[1, 0], base_T_tool[0, 0]))
    assert abs(wrap_half_turn(result.yaw - expected_yaw)) < 0.05
    if np.isfinite(result.aperture):
        assert abs(result.aperture - 0.04) < 0.004
    # one camera covered: fall back to a single-view pose, still in the right place to a few cm
    mono, how = tracker.tool_pose([detections[0], {}])
    assert how == "mono" and np.linalg.norm(mono[:3, 3] - base_T_tool[:3, 3]) < 0.03
    assert not tracker.pose_from_detections([{}, {}]).valid
    assert isinstance(GripperPose.invalid().valid, bool)
