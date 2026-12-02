"""Measured ground-plane models for the straight-road experiment (upright native pixels)."""

from dataclasses import dataclass

import cv2
import numpy as np

from calibration.camera import CalibratedPlane, mounting


def points2(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 2 or not np.isfinite(result).all():
        raise ValueError('坐标需要有限的 Nx2 数组')
    return result


def planar_project(matrix, points):
    uv = points2(points)
    projected = np.column_stack((uv, np.ones(len(uv)))) @ np.asarray(matrix).T
    if not np.isfinite(projected).all() or np.any(np.abs(projected[:, 2]) < 1e-10):
        raise ValueError('地面映射落在消失线上')
    return projected[:, :2] / projected[:, 2, None]


@dataclass(frozen=True)
class GroundMapping:
    matrix: np.ndarray
    intrinsic: dict | None = None

    def rectify_points(self, uv):
        uv = points2(uv)
        if not self.intrinsic:
            return uv
        k = np.asarray(self.intrinsic['K'], dtype=float)
        d = np.asarray(self.intrinsic['distortion'], dtype=float)
        return cv2.undistortPoints(uv[:, None, :], k, d, P=k)[:, 0, :]

    def project(self, uv):
        return planar_project(self.matrix, self.rectify_points(uv))

    def unproject(self, xy):
        if self.intrinsic:
            raise ValueError('反投影仅用于原始像素平面模型')
        return planar_project(np.linalg.inv(self.matrix), xy)


def fit_homography(uv, xy, intrinsic=None):
    pixels, body = points2(uv), points2(xy)
    if len(pixels) < 6 or pixels.shape != body.shape or np.linalg.matrix_rank(body - body.mean(axis=0)) != 2:
        raise ValueError('至少需要六个非共线的实测对应点')
    normalized = GroundMapping(np.eye(3), intrinsic).rectify_points(pixels)
    matrix, _ = cv2.findHomography(normalized, body, method=0)
    if matrix is None or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError('地面单应性退化')
    return GroundMapping(matrix, intrinsic)


def pose_mapping(uv, xy, intrinsic):
    """Fit the existing R1 pinhole/pose model to the same measured floor points."""
    config = {**intrinsic, 'size': (320, 240)}
    config['mount'] = mounting(config, {'raw_uv_px_opencv': points2(uv).tolist(), 'body_xy_m': points2(xy).tolist()})
    plane = CalibratedPlane.load(config)

    def project(pixels):
        raw = points2(pixels)
        ideal = cv2.undistortPoints(raw[:, None, :], plane.K, plane.distortion, P=plane.K)[:, 0, :]
        return plane.ground(ideal + .5, 0.)

    return project


def chessboard_points(image, front_x_m, center_y_m, *, square_m=.0192):
    """Align a flat 7×6 board with x forward, y left; x is the near row's coordinate."""
    if image.shape != (240, 320, 3):
        raise ValueError('地面标定只使用已转正原生 JPEG')
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    floor_row = 101
    floor = gray[floor_row:]
    expanded = cv2.resize(floor, None, fx=2, fy=4, interpolation=cv2.INTER_CUBIC)
    found, corners = cv2.findChessboardCornersSB(expanded, (7, 6),
                                             cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
    if not found:
        return None
    raw = (corners.reshape(-1, 2) + .5) / [2, 4] - .5 + [0, floor_row]
    rows = raw.reshape(6, 7, 2)
    # The operator places the board square to the vehicle, seven across the road.
    near_to_far = sorted(rows, key=lambda row: -float(row[:, 1].mean()))
    uv = np.vstack([row[np.argsort(row[:, 0])] for row in near_to_far])
    if np.min(np.abs(np.diff(np.mean(uv.reshape(6, 7, 2)[:, :, 1], axis=1)))) < 1.1:
        raise ValueError('地面棋盘纵向压缩过强，无法可靠定位行')
    cols, rows = np.rint(uv).astype(int).T
    if not ((2 <= cols) & (cols < 318) & (1 <= rows) & (rows < 239)).all():
        return None
    gray = gray.astype(np.int16)
    contrast = gray[rows-1, cols-2] + gray[rows+1, cols+2] - gray[rows-1, cols+2] - gray[rows+1, cols-2]
    checker = np.array([(-1)**(row+col) for row in range(6) for col in range(7)])
    signed = contrast * checker
    if max(np.mean(signed >= 16), np.mean(signed <= -16)) < .81:
        return None
    xy = [(front_x_m + depth * square_m, center_y_m + (3 - col) * square_m)
          for depth in range(6) for col in range(7)]
    return uv, np.asarray(xy)


def validate_mapping(project, uv, xy):
    errors_mm = 1000 * (project(uv) - points2(xy))
    radial = np.linalg.norm(errors_mm, axis=1)
    return {'n': len(radial), 'rms_mm': float(np.sqrt(np.mean(radial ** 2))),
            'p95_mm': float(np.percentile(radial, 95)), 'max_mm': float(radial.max()),
            'lateral_rms_mm': float(np.sqrt(np.mean(errors_mm[:, 1] ** 2))),
            'longitudinal_rms_mm': float(np.sqrt(np.mean(errors_mm[:, 0] ** 2))),
            'error_xy_mm': errors_mm.tolist()}
