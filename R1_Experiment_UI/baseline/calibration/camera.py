"""棋盘内参、车体平面外参及去畸变。"""
from dataclasses import dataclass
from math import atan

import cv2
import numpy as np

SIZE = (320, 240)

def intrinsics(images, columns, rows, square_mm):
    if min(columns, rows) < 3 or not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("棋盘内角点数和实测格长必须有效")
    obj = np.zeros((columns*rows, 3), np.float32)
    obj[:,:2] = np.mgrid[:columns,:rows].T.reshape(-1,2)*square_mm/1000
    objects, corners, accepted = [], [], []
    for index, rgb in enumerate(images):
        if rgb.shape != (240,320,3):
            raise ValueError("V10 需要原生 320×240 RGB")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ok, points = cv2.findChessboardCornersSB(gray,(columns,rows))
        if ok:
            objects.append(obj.copy())
            corners.append(points)
            accepted.append(index)
    if len(corners)<10:
        raise ValueError(f"至少需要 10 张检出的不同视角，已检出 {len(corners)}")
    if len({p.tobytes() for p in corners}) != len(corners):
        raise ValueError("棋盘输入有重复视角")
    rms, matrix, distortion, rotations, offsets = cv2.calibrateCamera(
        objects, corners, SIZE, None, None)
    residuals = []
    for obs,r,t in zip(corners,rotations,offsets,strict=True):
        pixels = cv2.projectPoints(obj,r,t,matrix,distortion)[0]
        residuals.append(float(np.sqrt(np.mean(np.sum((obs-pixels)**2,axis=2)))))
    return {"size":SIZE,"K":matrix.tolist(),"distortion":distortion.ravel().tolist(),
            "rms_px":rms,"per_view_rms_px":residuals,"accepted_indices":accepted,
            "board":{"inner_corners":[columns,rows],"square_mm":square_mm}}

def mounting(intrinsic, points):
    xy = np.asarray(points["body_xy_m"],dtype=float)
    uv = np.asarray(points["raw_uv_px_opencv"],dtype=float)
    if (len(xy) < 6 or xy.shape != uv.shape or xy.ndim != 2 or xy.shape[1] != 2
            or not np.isfinite(xy).all() or not np.isfinite(uv).all()
            or np.linalg.matrix_rank(xy-xy.mean(axis=0)) != 2
            or not ((uv>=0)&(uv<np.asarray(intrinsic["size"]))).all()):
        raise ValueError("外参需要至少 6 对分布于地面的实测点及图像点")
    xyz = np.column_stack((xy,np.zeros(len(xy))))
    k, d = np.asarray(intrinsic["K"]), np.asarray(intrinsic["distortion"])
    ok, r, t = cv2.solvePnP(xyz,uv,k,d,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("无法求解相机外参")
    rotation = cv2.Rodrigues(r)[0]
    origin = -rotation.T @ t.ravel()
    if origin[2]<=0 or rotation[2,0]<=0 or min((xyz@rotation.T+t.ravel())[:,2])<=0:
        raise ValueError("外参未满足车头朝前、光心在地面上方及正深度")
    predicted = cv2.projectPoints(xyz,r,t,k,d)[0][:,0]
    return {"R_body_to_camera":rotation.tolist(),"t_body_to_camera_m":t.ravel().tolist(),
            "camera_center_body_m":origin.tolist(),"rms_px":float(np.sqrt(np.mean(np.sum((uv-predicted)**2,axis=1)))),
            "correspondences":points}

@dataclass(frozen=True)
class CalibratedPlane:
    size: tuple
    K: np.ndarray
    distortion: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def load(cls, config):
        ext = config["mount"]
        result = cls(tuple(config["size"]),np.asarray(config["K"],dtype=float),
                     np.asarray(config["distortion"],dtype=float),
                     np.asarray(ext["R_body_to_camera"],dtype=float),
                     np.asarray(ext["t_body_to_camera_m"],dtype=float))
        if (result.size != SIZE or result.K.shape != (3,3) or result.rotation.shape != (3,3)
                or result.translation.shape != (3,) or result.distortion.shape not in ((4,), (5,), (8,), (12,), (14,))
                or not all(np.isfinite(a).all() for a in (result.K,result.rotation,result.translation,result.distortion))
                or not np.allclose(result.rotation.T@result.rotation,np.eye(3),atol=1e-6)
                or np.linalg.det(result.rotation)<=0 or min(result.focal)<=0 or result.origin[2]<=0
                or result.rotation[1,2]>=0 or result.rotation[2,0]<=0
                or not np.allclose(result.K[[1,2],[0,0]],0) or result.K[0,1]!=0
                or not np.allclose(result.K[2],[0,0,1])):
            raise ValueError("无效的 V10 相机标定")
        return result

    @property
    def principal(self):
        return self.K[:2,2]+.5

    @property
    def focal(self):
        return self.K[0,0],self.K[1,1]

    @property
    def pitch(self):
        return atan(self.rotation[2,2]/self.rotation[1,2])

    @property
    def origin(self):
        return -self.rotation.T @ self.translation

    def rectify(self, rgb):
        return cv2.undistort(rgb,self.K,self.distortion,None,self.K)

    def ground(self, pixels, z):
        uv = np.asarray(pixels,dtype=float)-.5
        rays = (np.column_stack((uv,np.ones(len(uv))))@np.linalg.inv(self.K).T)@self.rotation
        if np.any(rays[:,2]>=0) or z>=self.origin[2]:
            raise ValueError("地面无正向交点")
        return self.origin[:2] + ((z-self.origin[2])/rays[:,2])[:,None]*rays[:,:2]

    def projection(self, points, z):
        xy = np.asarray(points,dtype=float)
        camera = np.column_stack((xy,np.full(len(xy),z)))@self.rotation.T+self.translation
        with np.errstate(divide="ignore",invalid="ignore"):
            return (camera@self.K.T)[:,:2]/camera[:,2,None]+.5,camera[:,2]

    def inside(self, pixels):
        return np.all((0<pixels)&(pixels<self.size),axis=1)

