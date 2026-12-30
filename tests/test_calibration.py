import cv2
import numpy as np
import pytest
import yaml

from handoff.calib.cameras import (
    CameraModel,
    board_image,
    board_pose_in_base,
    calibrate_intrinsics,
    camera_pose_in_base,
    detect_board,
    load_cameras,
    make_board,
    stereo_extrinsics,
    update_yaml,
    write_board_pdf,
)
from handoff.calib.synthetic import add_noise, blank, pose, render_plane

BOARD_SIZE = (5 * 0.035, 7 * 0.035)


@pytest.fixture(scope="module")
def board():
    return make_board()


@pytest.fixture(scope="module")
def texture(board):
    return board_image(board, px_per_mm=6)


def camera(name="front", pos=(0.66, -0.16, 0.36)):
    return CameraModel.from_lookat(name, pos, (0.25, 0.0, 0.03), 50.0, (640, 480))


def test_lookat_camera_projects_target_to_centre():
    cam = camera()
    px = cam.project(np.array([[0.25, 0.0, 0.03]]))[0]
    assert np.allclose(px, [319.5, 239.5], atol=1e-6)
    # +z in the world is up in the image (smaller v); a point nearer the camera's right appears at larger u
    assert cam.project(np.array([[0.25, 0.0, 0.13]]))[0, 1] < px[1]
    back = cam.normalise(cam.project(np.array([[0.3, 0.05, 0.0]])))
    p_cam = cam.camera_T_base[:3, :3] @ np.array([0.3, 0.05, 0.0]) + cam.camera_T_base[:3, 3]
    assert np.allclose(back[0], p_cam[:2] / p_cam[2], atol=1e-9)


def test_simulated_camera_matches_mujoco_render():
    """The pinhole model of the simulated camera must agree with what MuJoCo draws."""
    pytest.importorskip("OpenGL")
    from handoff.sim.env import SO101Env
    from handoff.sim.human import sim_cameras

    try:
        env = SO101Env(render_images=True, cameras=("front", "front2"))
        env.reset(seed=0, obj="ball")
        images = {c: env.render(c, 640, 480) for c in ("front", "front2")}
    except Exception as exc:
        pytest.skip(f"offscreen rendering unavailable: {exc}")
    for cam in sim_cameras(env.params):
        img = images[cam.name].astype(int)
        cyan = (img[..., 0] < 90) & (img[..., 1] > 120) & (img[..., 2] > 120)  # the ball is the only cyan thing
        assert cyan.sum() > 20
        v, u = np.nonzero(cyan)
        expected = cam.project(env.object_pos()[None])[0]
        assert abs(u.mean() - expected[0]) < 3 and abs(v.mean() - expected[1]) < 3
    env.close()


def test_intrinsics_from_synthetic_views(board, texture):
    rng = np.random.default_rng(0)
    cam = CameraModel("c", [[600, 0, 320], [0, 600, 240], [0, 0, 1]], np.zeros(5), (640, 480), np.eye(4))
    images = {}
    for i in range(12):
        rot = rng.uniform(-0.5, 0.5, 3)
        base_T_board = pose(rot, [rng.uniform(-0.12, -0.04), rng.uniform(-0.15, -0.09), rng.uniform(0.35, 0.5)])
        images[f"{i}.png"] = add_noise(render_plane(blank(cam), texture, cam, base_T_board, BOARD_SIZE), rng)
    res = calibrate_intrinsics(images, board)
    assert res.rms_px < 0.5 and len(res.per_image_px) >= 10
    assert abs(res.camera_matrix[0, 0] - 600) < 12 and abs(res.camera_matrix[1, 1] - 600) < 12
    assert abs(res.camera_matrix[0, 2] - 320) < 10 and abs(res.camera_matrix[1, 2] - 240) < 10
    assert res.worst(1)[0][1] == max(res.per_image_px.values())


def test_intrinsics_needs_enough_views(board):
    with pytest.raises(RuntimeError):
        calibrate_intrinsics({"a.png": np.full((480, 640), 128, np.uint8)}, board)


def test_extrinsics_from_board_on_table(board, texture):
    rng = np.random.default_rng(1)
    cam = camera()
    base_T_board = board_pose_in_base(0.34, -0.12, yaw_deg=90.0)
    image = add_noise(render_plane(blank(cam), texture, cam, base_T_board, BOARD_SIZE), rng)
    assert detect_board(image, board) is not None
    est, err = camera_pose_in_base(image, board, cam.camera_matrix, cam.dist_coeffs, base_T_board)
    assert err < 0.6
    assert np.linalg.norm(est[:3, 3] - cam.base_T_camera[:3, 3]) < 0.01
    angle = np.arccos(np.clip((np.trace(est[:3, :3].T @ cam.base_T_camera[:3, :3]) - 1) / 2, -1, 1))
    assert angle < np.radians(1.0)


def test_stereo_extrinsics(board, texture):
    rng = np.random.default_rng(2)
    cam1, cam2 = camera("front"), camera("front2", (0.66, 0.20, 0.34))
    pairs = []
    for _ in range(8):
        base_T_board = board_pose_in_base(rng.uniform(0.28, 0.36), rng.uniform(-0.16, -0.06), rng.uniform(70, 110))
        base_T_board = base_T_board @ pose(rng.uniform(-0.25, 0.25, 3), [0, 0, -rng.uniform(0.0, 0.05)])
        pairs.append(
            tuple(add_noise(render_plane(blank(c), texture, c, base_T_board, BOARD_SIZE), rng) for c in (cam1, cam2))
        )
    second_T_first, rms, n = stereo_extrinsics(
        pairs, board, (cam1.camera_matrix, cam1.dist_coeffs), (cam2.camera_matrix, cam2.dist_coeffs)
    )
    truth = cam2.camera_T_base @ cam1.base_T_camera
    assert n >= 5 and rms < 1.0
    assert np.linalg.norm(second_T_first[:3, 3] - truth[:3, 3]) < 0.006
    est_pose2 = cam1.base_T_camera @ np.linalg.inv(second_T_first)
    assert np.linalg.norm(est_pose2[:3, 3] - cam2.base_T_camera[:3, 3]) < 0.008


def test_yaml_roundtrip(tmp_path):
    cam = camera()
    path = tmp_path / "cameras.yaml"
    update_yaml(path, "front", {"image_size": [640, 480], "camera_matrix": cam.camera_matrix.tolist()})
    with pytest.raises(KeyError):
        load_cameras(path)  # no extrinsics yet
    update_yaml(path, "front", {"dist_coeffs": [0.0] * 5, "base_T_camera": cam.base_T_camera.tolist()})
    loaded = load_cameras(path)["front"]
    assert np.allclose(loaded.base_T_camera, cam.base_T_camera) and loaded.image_size == (640, 480)
    assert set(yaml.safe_load(path.read_text())["front"]) == {
        "image_size",
        "camera_matrix",
        "dist_coeffs",
        "base_T_camera",
    }


def test_board_pdf(tmp_path):
    out = tmp_path / "board.pdf"
    write_board_pdf(out)
    assert out.stat().st_size > 5000
    assert cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100) is not None
