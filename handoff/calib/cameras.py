"""Camera models and ChArUco calibration for the two fixed front cameras.

Sub-commands
    board       print-ready A4 PDF of the 5x7 ChArUco board
    intrinsics  one camera from a folder of board images
    extrinsics  pose of one camera in the robot base frame, from one image of the board lying at
                a tape-measured place on the table
    stereo      pose of the second camera relative to the first from simultaneous image pairs;
                the result is chained with the first camera's extrinsics

    python -m handoff.calib.cameras board --out calibration/charuco_5x7.pdf
    python -m handoff.calib.cameras intrinsics --camera front --images calibration/front
    python -m handoff.calib.cameras extrinsics --camera front --image board_on_table.jpg --board-x 0.30 --board-y -0.10
    python -m handoff.calib.cameras stereo --first front --second front2 --pairs calibration/pairs

Results go to ``configs/cameras.yaml``. Print the PDF at 100 % and check one square with a
caliper; pass ``--square-mm`` if it is not 35 mm.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

SQUARES_X, SQUARES_Y = 5, 7
SQUARE_MM, MARKER_MM = 35.0, 26.0
BOARD_DICT = cv2.aruco.DICT_5X5_100
WARN_PX = 0.5
DEFAULT_YAML = Path("configs/cameras.yaml")


@dataclass
class CameraModel:
    """Pinhole camera with OpenCV distortion and its pose in the robot base frame."""

    name: str
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5))
    image_size: tuple[int, int] = (640, 480)  # (width, height)
    base_T_camera: np.ndarray = field(default_factory=lambda: np.eye(4))

    def __post_init__(self) -> None:
        self.camera_matrix = np.asarray(self.camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64).ravel()
        self.base_T_camera = np.asarray(self.base_T_camera, dtype=np.float64).reshape(4, 4)

    @property
    def camera_T_base(self) -> np.ndarray:
        return np.linalg.inv(self.base_T_camera)

    @property
    def projection_matrix(self) -> np.ndarray:
        """3x4 matrix that maps base-frame points to *undistorted, normalised* image coordinates."""
        return self.camera_T_base[:3]

    def project(self, points_base: np.ndarray) -> np.ndarray:
        """Pixel coordinates (N, 2) of base-frame points (N, 3)."""
        t = self.camera_T_base
        rvec, _ = cv2.Rodrigues(t[:3, :3])
        px, _ = cv2.projectPoints(
            np.asarray(points_base, dtype=np.float64).reshape(-1, 1, 3),
            rvec,
            t[:3, 3],
            self.camera_matrix,
            self.dist_coeffs,
        )
        return px.reshape(-1, 2)

    def normalise(self, pixels: np.ndarray) -> np.ndarray:
        """Undistorted normalised coordinates (N, 2) of pixel coordinates (N, 2)."""
        px = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(px, self.camera_matrix, self.dist_coeffs).reshape(-1, 2)

    def in_view(self, pixels: np.ndarray, margin: float = 0.0) -> np.ndarray:
        w, h = self.image_size
        px = np.asarray(pixels)
        return (px[:, 0] >= margin) & (px[:, 0] < w - margin) & (px[:, 1] >= margin) & (px[:, 1] < h - margin)

    def to_dict(self) -> dict:
        return {
            "image_size": list(self.image_size),
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "base_T_camera": self.base_T_camera.tolist(),
        }

    @classmethod
    def from_dict(cls, name: str, d: dict) -> CameraModel:
        if "base_T_camera" not in d:
            raise KeyError(f"camera {name!r} has no extrinsics yet; run the 'extrinsics' or 'stereo' step")
        return cls(
            name, d["camera_matrix"], d.get("dist_coeffs", np.zeros(5)), tuple(d["image_size"]), d["base_T_camera"]
        )

    @classmethod
    def from_lookat(cls, name: str, pos, target, fovy_deg: float, image_size: tuple[int, int]) -> CameraModel:
        """Ideal camera at ``pos`` looking at ``target`` with world z up (matches the simulated cameras)."""
        pos, target = np.asarray(pos, float), np.asarray(target, float)
        fwd = target - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack([right, down, fwd])  # OpenCV camera axes: x right, y down, z forward
        pose[:3, 3] = pos
        w, h = image_size
        f = 0.5 * h / np.tan(np.radians(fovy_deg) / 2)
        k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        return cls(name, k, np.zeros(5), image_size, pose)


def load_cameras(path: Path | str = DEFAULT_YAML, names: tuple[str, ...] | None = None) -> dict[str, CameraModel]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    names = names or tuple(data)
    return {n: CameraModel.from_dict(n, data[n]) for n in names}


def update_yaml(path: Path, camera: str, entry: dict) -> None:
    data = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    data.setdefault(camera, {}).update(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


# ---------------------------------------------------------------------- board
def make_board(square_mm: float = SQUARE_MM, marker_mm: float = MARKER_MM) -> cv2.aruco.CharucoBoard:
    dictionary = cv2.aruco.getPredefinedDictionary(BOARD_DICT)
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), square_mm / 1000.0, marker_mm / 1000.0, dictionary)


def board_image(board: cv2.aruco.CharucoBoard, px_per_mm: float = 10.0, square_mm: float = SQUARE_MM) -> np.ndarray:
    size = (int(SQUARES_X * square_mm * px_per_mm), int(SQUARES_Y * square_mm * px_per_mm))
    return board.generateImage(size, marginSize=0, borderBits=1)


def write_board_pdf(out: Path, square_mm: float = SQUARE_MM, marker_mm: float = MARKER_MM) -> None:
    """A4 portrait PDF with the board at true scale, centred."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = board_image(make_board(square_mm, marker_mm), square_mm=square_mm)
    a4_w, a4_h = 210.0, 297.0
    w_mm, h_mm = SQUARES_X * square_mm, SQUARES_Y * square_mm
    fig = plt.figure(figsize=(a4_w / 25.4, a4_h / 25.4))
    ax = fig.add_axes([(a4_w - w_mm) / 2 / a4_w, (a4_h - h_mm) / 2 / a4_h, w_mm / a4_w, h_mm / a4_h])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.axis("off")
    label = f"ChArUco {SQUARES_X}x{SQUARES_Y}, DICT_5X5_100, square {square_mm:g} mm, marker {marker_mm:g} mm - print at 100%"
    fig.text(0.5, 0.03, label, ha="center", fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def detect_board(image: np.ndarray, board: cv2.aruco.CharucoBoard, min_corners: int = 6):
    """(object points Nx3, image points Nx2, corner ids N) of the detected chessboard corners, or None."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) < min_corners:
        return None
    obj, img = board.matchImagePoints(corners, ids)
    return obj.reshape(-1, 3).astype(np.float32), img.reshape(-1, 2).astype(np.float32), ids.ravel()


# ---------------------------------------------------------------------- intrinsics
@dataclass
class IntrinsicsResult:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    rms_px: float
    per_image_px: dict[str, float]

    def worst(self, n: int = 5) -> list[tuple[str, float]]:
        return sorted(self.per_image_px.items(), key=lambda kv: -kv[1])[:n]


def calibrate_intrinsics(images: dict[str, np.ndarray], board: cv2.aruco.CharucoBoard) -> IntrinsicsResult:
    obj_pts, img_pts, names, size = [], [], [], None
    for name, im in images.items():
        size = (im.shape[1], im.shape[0])
        det = detect_board(im, board)
        if det is None:
            print(f"  skipped {name}: board not found")
            continue
        obj_pts.append(det[0])
        img_pts.append(det[1])
        names.append(name)
    if len(obj_pts) < 5:
        raise RuntimeError(f"need at least 5 usable views, got {len(obj_pts)}")
    _, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    per_image, sq_sum, count = {}, 0.0, 0
    for name, o, i, r, t in zip(names, obj_pts, img_pts, rvecs, tvecs, strict=True):
        proj, _ = cv2.projectPoints(o, r, t, mtx, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - i, axis=1)
        per_image[name] = float(np.sqrt(np.mean(err**2)))
        sq_sum += float(np.sum(err**2))
        count += len(err)
    return IntrinsicsResult(mtx, dist.ravel(), size, float(np.sqrt(sq_sum / count)), per_image)


# ---------------------------------------------------------------------- extrinsics
def board_pose_in_base(x: float, y: float, yaw_deg: float = 0.0, z: float = 0.0) -> np.ndarray:
    """Pose of the board frame in the base frame for a board lying face-up on the table.

    ``x, y`` is where the board origin (first corner) lies, ``yaw_deg`` the direction of the
    5-square side. OpenCV's board z axis points into the board, i.e. down: R = Rz(yaw) Rx(pi).
    """
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    pose = np.eye(4)
    pose[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = (x, y, z)
    return pose


def camera_pose_in_base(
    image: np.ndarray, board: cv2.aruco.CharucoBoard, mtx: np.ndarray, dist: np.ndarray, base_T_board: np.ndarray
) -> tuple[np.ndarray, float]:
    """(4x4 pose of the camera in the base frame, reprojection RMS in px)."""
    det = detect_board(image, board)
    if det is None:
        raise RuntimeError("board not found in the extrinsics image")
    obj, img, _ = det
    ok, rvec, tvec = cv2.solvePnP(obj, img, mtx, dist)
    if not ok:
        raise RuntimeError("solvePnP failed")
    proj, _ = cv2.projectPoints(obj, rvec, tvec, mtx, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
    cam_T_board = np.eye(4)
    cam_T_board[:3, :3] = cv2.Rodrigues(rvec)[0]
    cam_T_board[:3, 3] = tvec.ravel()
    return base_T_board @ np.linalg.inv(cam_T_board), err


def stereo_extrinsics(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    board: cv2.aruco.CharucoBoard,
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
    min_common: int = 8,
) -> tuple[np.ndarray, float, int]:
    """Pose of the first camera in the second camera's frame from simultaneous board views.

    ``first`` / ``second`` are (camera matrix, distortion) of the two cameras; the intrinsics stay
    fixed. Returns (second_T_first 4x4, RMS reprojection error in px, number of pairs used).
    """
    obj_pts, pts1, pts2, size = [], [], [], None
    for im1, im2 in pairs:
        d1, d2 = detect_board(im1, board), detect_board(im2, board)
        if d1 is None or d2 is None:
            continue
        common = np.intersect1d(d1[2], d2[2])
        if len(common) < min_common:
            continue
        i1 = [int(np.flatnonzero(d1[2] == c)[0]) for c in common]
        i2 = [int(np.flatnonzero(d2[2] == c)[0]) for c in common]
        obj_pts.append(d1[0][i1])
        pts1.append(d1[1][i1])
        pts2.append(d2[1][i2])
        size = (im1.shape[1], im1.shape[0])
    if len(obj_pts) < 3:
        raise RuntimeError(f"need at least 3 pairs in which both cameras see the board, got {len(obj_pts)}")
    rms, *_, rot, trans, _, _ = cv2.stereoCalibrate(
        obj_pts, pts1, pts2, first[0], first[1], second[0], second[1], size, flags=cv2.CALIB_FIX_INTRINSIC
    )
    second_T_first = np.eye(4)
    second_T_first[:3, :3] = rot
    second_T_first[:3, 3] = trans.ravel()
    return second_T_first, float(rms), len(obj_pts)


def load_images(folder: Path) -> dict[str, np.ndarray]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    return {p.name: cv2.imread(str(p)) for p in files}


def load_pairs(folder: Path, first: str, second: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pairs named ``<first>_<id>.<ext>`` / ``<second>_<id>.<ext>`` in one folder."""
    images = load_images(folder)
    pairs = []
    for name, im in images.items():
        if name.startswith(first + "_"):
            other = second + name[len(first) :]
            if other in images:
                pairs.append((im, images[other]))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM)
    ap.add_argument("--marker-mm", type=float, default=MARKER_MM)
    ap.add_argument("--yaml", type=Path, default=DEFAULT_YAML)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board")
    b.add_argument("--out", type=Path, default=Path("calibration/charuco_5x7.pdf"))
    i = sub.add_parser("intrinsics")
    i.add_argument("--camera", required=True)
    i.add_argument("--images", type=Path, required=True)
    e = sub.add_parser("extrinsics")
    e.add_argument("--camera", required=True)
    e.add_argument("--image", type=Path, required=True)
    e.add_argument("--board-x", type=float, required=True, help="board origin in the base frame [m]")
    e.add_argument("--board-y", type=float, required=True)
    e.add_argument("--board-z", type=float, default=0.0)
    e.add_argument("--board-yaw-deg", type=float, default=0.0)
    s = sub.add_parser("stereo")
    s.add_argument("--first", required=True, help="camera that already has extrinsics")
    s.add_argument("--second", required=True)
    s.add_argument("--pairs", type=Path, required=True)
    args = ap.parse_args()
    board = make_board(args.square_mm, args.marker_mm)

    if args.cmd == "board":
        write_board_pdf(args.out, args.square_mm, args.marker_mm)
        print(f"wrote {args.out}")
        return
    if args.cmd == "intrinsics":
        res = calibrate_intrinsics(load_images(args.images), board)
        update_yaml(
            args.yaml,
            args.camera,
            {
                "image_size": list(res.image_size),
                "camera_matrix": res.camera_matrix.tolist(),
                "dist_coeffs": res.dist_coeffs.tolist(),
                "reprojection_error_px": round(res.rms_px, 4),
                "n_views": len(res.per_image_px),
            },
        )
        print(f"{args.camera}: reprojection error {res.rms_px:.3f} px over {len(res.per_image_px)} views")
        if res.rms_px > WARN_PX:
            print(f"WARNING: above {WARN_PX} px. Worst images: {res.worst(5)}")
        return
    data = yaml.safe_load(args.yaml.read_text())
    if args.cmd == "extrinsics":
        cam = data[args.camera]
        base_T_board = board_pose_in_base(args.board_x, args.board_y, args.board_yaw_deg, args.board_z)
        pose, err = camera_pose_in_base(
            cv2.imread(str(args.image)),
            board,
            np.array(cam["camera_matrix"]),
            np.array(cam["dist_coeffs"]),
            base_T_board,
        )
        update_yaml(args.yaml, args.camera, {"base_T_camera": pose.tolist(), "extrinsics_error_px": round(err, 4)})
        print(f"{args.camera}: position in base frame {np.round(pose[:3, 3], 4).tolist()} m, reprojection {err:.3f} px")
        return
    c1, c2 = data[args.first], data[args.second]
    second_T_first, rms, n = stereo_extrinsics(
        load_pairs(args.pairs, args.first, args.second),
        board,
        (np.array(c1["camera_matrix"]), np.array(c1["dist_coeffs"])),
        (np.array(c2["camera_matrix"]), np.array(c2["dist_coeffs"])),
    )
    pose = np.array(c1["base_T_camera"]) @ np.linalg.inv(second_T_first)
    baseline = float(np.linalg.norm(second_T_first[:3, 3]))
    update_yaml(
        args.yaml,
        args.second,
        {
            "base_T_camera": pose.tolist(),
            "stereo_error_px": round(rms, 4),
            "stereo_pairs": n,
            "baseline_m": round(baseline, 4),
        },
    )
    print(f"{args.second}: baseline {baseline:.3f} m, stereo reprojection {rms:.3f} px over {n} pairs")
    if rms > 2 * WARN_PX:
        print("WARNING: large stereo error; check that the pairs were taken at the same moment and nothing moved")


if __name__ == "__main__":
    main()
