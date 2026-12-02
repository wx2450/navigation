from collections import deque

from dataclasses import dataclass

from hashlib import sha256

from pathlib import Path

import sys

from threading import get_ident

from time import perf_counter_ns

import numpy as np


def support_rows(image):
    """Mirror the frozen fit's image-only dual-side support rule for telemetry."""
    r,g,b = np.asarray(image,dtype=np.int16).transpose(2,0,1)
    red = (r>=80) & (r>=2*g) & (r>=2*b)
    boundaries = np.diff(red.astype(np.int8),axis=1,prepend=0,append=0)
    rows = np.flatnonzero(np.count_nonzero(boundaries,axis=1)==4)
    ys,xs = np.nonzero(boundaries[rows])
    assert len(ys)==4*len(rows)
    edges = xs.reshape(-1,4)
    rows = rows[edges[:,2]-edges[:,1]>=12]
    best = max(np.split(np.asarray(rows),np.flatnonzero(np.diff(rows)!=1)+1),key=len)
    return best.tolist()


