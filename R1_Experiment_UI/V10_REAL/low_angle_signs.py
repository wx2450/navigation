"""Find blue-tinted paper candidates in the supported road image region."""

import cv2
import numpy as np
from PIL import Image

from navigation.detect import describe
from navigation.recognize import Paper


def bright_paper(rgb):
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    return ((red >= 100) & (green >= 187) & (blue >= 202) & (blue >= red - 12)).astype(np.uint8)


def paired_ground_paper_bottoms(rgb):
    """Observe the position of both unclipped papers without interpreting their arrows."""
    height, width = rgb.shape[:2]
    ground_top = int(.44 * height)
    mask = bright_paper(rgb[ground_top:])
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=4)
    boxes = sorted(
        (x, y, w, h) for x, y, w, h, area in stats[1:].tolist()
        if area >= 100 and 16 <= w <= width // 2 and 7 <= h <= int(.42 * height)
        and x > 0 and y > 0 and x + w < width and ground_top + y + h < height
    )
    if len(boxes) != 2:
        return None
    left, right = boxes
    if not left[0] + left[2] <= width // 2 <= right[0]:
        return None
    bottoms = tuple(ground_top + y + h - 1 for _, y, _, h in boxes)
    if abs(bottoms[0] - bottoms[1]) <= 8 and .55 <= left[2] / right[2] <= 1.8:
        return bottoms
    return None


def read_components(rgb, mask, sign, *, max_width, max_height, ground_top=None):
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=4)
    image = Image.fromarray(rgb)
    result = []
    for index in range(1, count):
        x, y, component_width, component_height, area = (int(value) for value in stats[index])
        if area < 100 or not 16 <= component_width <= max_width or not 7 <= component_height <= max_height:
            continue
        right, bottom = x + component_width - 1, y + component_height - 1
        candidate = {'bbox': [x, y, right, bottom], 'pixel_area': area, 'reading': None}
        if ground_top is not None and (x == 0 or right == image.width - 1 or y <= ground_top or bottom == image.height - 1):
            result.append({**candidate, 'geometry_status': 'clipped_ground_candidate'})
            continue
        rows, cols = np.where(labels == index)
        geometry, diagnostic = describe(rows, cols, image.size, sign.config)
        candidate['geometry_status'] = diagnostic['status']
        if geometry is not None:
            reading = sign.reader.read(image, Paper(f'low-angle-{index}', *geometry))
            candidate.update(quad=reading['quad'], reading={key: reading[key] for key in ('paper_id', 'name', 'arrow', 'paired')})
        result.append(candidate)
    return sorted(result, key=lambda candidate: candidate['bbox'][0])


def candidates(rgb, lane, sign):
    height, width = rgb.shape[:2]
    top, bottom = (point[1] for point in lane['supported_center_segment'])
    half_span = .31 * lane['width_px']
    center = lane['center_x_px']
    columns = np.arange(width)
    mask = bright_paper(rgb)
    mask[:, (columns < center - half_span) | (columns > center + half_span)] = 0
    mask[:max(0, top - 18)] = 0
    mask[min(height, bottom + 14):] = 0
    return read_components(rgb, mask, sign, max_width=90, max_height=33)


def ground_candidates(rgb, sign):
    """Inspect the lower ground region when line overlap cannot locate a complete paper."""
    height, width = rgb.shape[:2]
    floor_start = int(height * .42)
    mask = bright_paper(rgb)
    mask[:floor_start] = 0
    return read_components(rgb, mask, sign, max_width=width // 2, max_height=int(height * .42), ground_top=floor_start)
