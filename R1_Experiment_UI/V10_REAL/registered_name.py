"""A diagnostic name-only comparison of independently segmented glyph shapes."""

import cv2
import numpy as np
from PIL import Image

from navigation.recognize import pixels, transform


def glyph_masks(patch):
    gray = np.asarray(patch)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, regions, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    pieces = []
    for index, (x,y,w,h,area) in enumerate(stats[1:], 1):
        if (area < 6 or x == 0 or y == 0 or x+w >= gray.shape[1] or y+h >= gray.shape[0]
                or h < 5):
            continue
        mask = (regions[y:y+h, x:x+w] == index).astype(np.float32)
        normalized = cv2.resize(mask, (16,24), interpolation=cv2.INTER_AREA).ravel()
        pieces.append((x, normalized / np.linalg.norm(normalized)))
    return [mask for _, mask in sorted(pieces, key=lambda row: row[0])] if len(pieces) == 2 else None


class RegisteredNames:
    def __init__(self, recognizer, sources):
        self.size = recognizer.size
        self.roi = pixels(recognizer.config['name']['roi'], self.size)
        self.templates = {name: glyph_masks(image.convert('L').resize(self.size).crop(self.roi))
                          for name,image in sources.items()}
        if len(self.templates) < 2 or not all(self.templates.values()):
            raise ValueError('每个实际名称模板需要两枚可分离字符')

    def read(self, rgb, candidate):
        reading = candidate.get('reading')
        name = reading['name'] if reading else None
        if (not name or not candidate.get('quad') or not name.get('critical_visible') or
                name.get('source_height_px',0) < 7 or (name.get('critical_paper_coverage') or 0) < .85):
            return {'name': 'UNKNOWN', 'reason': 'INSUFFICIENT_NATIVE_SUPPORT'}
        coefficients = tuple(transform(candidate['quad'], self.size).ravel()[:8])
        patch = rgb.convert('L').transform(self.size, Image.Transform.PERSPECTIVE, coefficients,
                                         Image.Resampling.BILINEAR).crop(self.roi)
        found = glyph_masks(patch)
        if not found:
            return {'name':'UNKNOWN','reason':'GLYPH_SEGMENTATION_FAILED'}
        scores = {name: float(np.mean([np.dot(a,b) for a,b in zip(found, reference)]))
                  for name,reference in self.templates.items()}
        best, other = sorted(scores, key=scores.get, reverse=True)[:2]
        margin = scores[best] - scores[other]
        confirmed = scores[best] >= .85 and margin >= .14
        return {'name':best if confirmed else 'UNKNOWN','scores':scores,'margin':margin,
                'reason':None if confirmed else 'SHAPE_SCORE_OR_MARGIN_LOW'}
