"""Single-frame color-edge refinement for the reviewed parking tape geometry."""

from dataclasses import dataclass

from math import atan2, cos, radians

from pathlib import Path

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from . import shadow_stream  # Reuse the frozen research modules and their import paths.

from .parking_vision import BoxEstimate, intersect, linear_fit

MIN_SIDE_ROWS = 12  # Same support requirement as the frozen detector.

CHROMA_FLOOR = 8.   # Software candidate. The archived red-patch floor chroma is about 3 levels.

MIN_SIDE_CONTRAST = 24.

@dataclass(frozen=True)
class Refinement:
    box: BoxEstimate | None
    reason: str | None
    evidence: dict

def chroma(rgb):
    r,g,b = rgb.astype(np.float64).transpose(2,0,1)
    return r-2*g+b

def inner_side(color,line,inward):
    """Fit the red-to-interior transition from sampled chroma, in pixel-corner coordinates."""
    first,last = line
    slope,offset = np.polyfit([first[1],last[1]],[first[0],last[0]],1)
    ys = np.arange(int(first[1]),int(last[1])+1)
    seed = np.polyval((slope,offset),ys+.5)
    xs = np.floor(seed).astype(int)[:,None]+inward*np.arange(-4,5)
    mask = (xs.min(axis=1)>=0)&(xs.max(axis=1)<color.shape[1])
    ys,xs,seed = ys[mask],xs[mask],seed[mask]
    values = color[ys[:,None],xs]
    exterior = np.max(values[:,:4],axis=1)
    interior = np.median(values[:,-2:],axis=1)
    threshold = .5*(exterior+interior)
    delta = values[:,:-1]-values[:,1:]
    centers = xs[:,:-1]+.5+.5*inward
    edges = ((values[:,:-1]>=threshold[:,None])&(values[:,1:]<threshold[:,None])
             &(np.abs(centers-seed[:,None])<=1.5)&(delta>0)).astype(bool)
    usable = (edges.sum(axis=1)==1)&(exterior-interior>=MIN_SIDE_CONTRAST)
    row,col = np.nonzero(edges[usable])
    selected = np.flatnonzero(usable)[row]
    if len(selected)<MIN_SIDE_ROWS or np.ptp(ys[selected])<MIN_SIDE_ROWS-1:
        raise ValueError('SUBPIXEL_SIDE_SUPPORT_INSUFFICIENT')
    edge_x = xs[selected,col]+.5+inward*(values[selected,col]-threshold[selected])/delta[selected,col]
    v = ys[selected]+.5
    fit = linear_fit(v,edge_x)
    ends = (float(v[0]),float(v[-1]))
    return fit,ends,len(v)

def red_crossbar(color,seed,camera,spec):
    """Fit the center of one thin red stripe, then recover its inner edge in ground coordinates."""
    corners = np.asarray(seed.corners_uv)
    ground = camera.ground(corners,spec.tape_z_m)
    tangent = ground[0]-ground[1]
    tangent /= np.linalg.norm(tangent)
    forward = np.array([tangent[1],-tangent[0]])
    outer,_ = camera.projection(ground+spec.tape_m*forward,spec.tape_z_m)
    inner_fit = np.polyfit(corners[:,0],corners[:,1],1)
    outer_fit = np.polyfit(outer[:,0],outer[:,1],1)
    span = np.ptp(corners[:,0])
    left = max(0,int(np.ceil(corners[0,0]+.1*span)))
    right = min(color.shape[1],int(np.floor(corners[1,0]-.1*span)))
    margin = 1.5  # Same pixel residual scale as the seed line fit.
    cols = np.arange(left,right)
    high,low = np.sort([np.polyval(inner_fit,cols+.5),np.polyval(outer_fit,cols+.5)],axis=0)
    start = np.floor(high-margin).astype(int)
    stop = np.ceil(low+margin).astype(int)
    in_image = (start>=1)&(stop<color.shape[0]-1)
    cols,start,stop = cols[in_image],start[in_image],stop[in_image]
    if not len(cols):
        raise ValueError('SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT')
    ys = start[:,None]+np.arange(max(stop-start))
    in_window = ys<stop[:,None]
    values = color[np.minimum(ys,color.shape[0]-1),cols[:,None]]
    background = np.maximum(0., .5*(color[start-1,cols]+color[stop,cols]))
    weights = values-background[:,None]
    positive = in_window&(weights>=CHROMA_FLOOR)
    components = np.sum(positive&~np.pad(positive[:,:-1],((0,0),(1,0))),axis=1)
    if np.any(components>1):
        raise ValueError('SUBPIXEL_MULTIPLE_CROSSBAR_PROFILES')
    weights[~positive] = 0.
    usable = ((components==1)&~positive[:,0]&~positive[np.arange(len(cols)),stop-start-1]
              &(np.max(weights,axis=1)>=MIN_SIDE_CONTRAST))
    cols,ys,weights = cols[usable]+.5,ys[usable],weights[usable]
    if len(cols)<.5*span or np.ptp(cols)<.5*span:
        raise ValueError('SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT')
    rows = np.sum((ys+.5)*weights,axis=1)/np.sum(weights,axis=1)
    return linear_fit(cols,rows),len(cols),float(np.median(rows))

def refine(rgb,seed,camera,spec):
    """Require a valid seed and fresh pixel support from all three edges. Never predict pixels."""
    if seed is None:
        return Refinement(None,'NO_FROZEN_GEOMETRY_SEED',{})
    if rgb.shape!=(camera.size[1],camera.size[0],3) or rgb.dtype!=np.uint8:
        return Refinement(None,'INVALID_RGB',{})
    try:
        color = chroma(rgb)
        sides = tuple(inner_side(color,line,inward) for line,inward in zip(seed.sides_uv,(1,-1),strict=True))
        crossbar,columns,median_v = red_crossbar(color,seed,camera,spec)
        mid_uv = np.array([intersect(side[0],crossbar) for side in sides])
        if not camera.inside(mid_uv).all():
            raise ValueError('SUBPIXEL_FAR_CORNER_CROPPED')
        far = camera.ground(mid_uv,spec.tape_z_m)
        left = far[0]-far[1]
        if not (width:=float(np.linalg.norm(left))) or abs(width-spec.width_m)>2*spec.tape_m:
            raise ValueError('SUBPIXEL_WIDTH_INCONSISTENT')
        forward = np.array([left[1],-left[0]])/width
        far_inner = far-(spec.tape_m/2)*forward
        corners,depth = camera.projection(far_inner,spec.tape_z_m)
        if np.any(depth<=0) or not camera.inside(corners).all():
            raise ValueError('SUBPIXEL_INNER_CORNER_CROPPED')
        segments = [np.column_stack((np.polyval(fit,ends),ends)) for fit,ends,_ in sides]
        for line in segments:
            a,b = camera.ground(line,spec.tape_z_m)
            if forward@(a-b)<np.linalg.norm(a-b)*cos(radians(8)):
                raise ValueError('SUBPIXEL_SIDES_AND_CROSSBAR_DISAGREE')
        center = far_inner.mean(axis=0)-spec.length_m/2*forward
        sensitivity = max(np.linalg.norm(camera.ground(corners+[0.,d],spec.tape_z_m).mean(axis=0)-far_inner.mean(axis=0))
                          for d in (-.5,.5))
        box = BoxEstimate(tuple(map(tuple,corners)),tuple(tuple(map(tuple,line)) for line in segments),tuple(center),
                          atan2(forward[1],forward[0]),width,float(sensitivity))
        return Refinement(box,None,{'crossbar_center_v_px':median_v,'crossbar_columns':columns,
                                    'side_rows':[side[2] for side in sides]})
    except (ValueError,FloatingPointError) as exc:
        return Refinement(None,str(exc),{})


