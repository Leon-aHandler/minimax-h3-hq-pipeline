"""Restricted-region OpenCV repair with a small motion-compensated blend."""
from __future__ import annotations

import numpy as np


def edge_gap(rgb, selected):
    """Mean channel gap along adjacent pixels straddling the mask, in 8-bit units."""
    total = count = 0
    for axis in (0, 1):
        edge = np.diff(selected, axis=axis)
        differences = np.diff(rgb.astype(np.int16), axis=axis)[edge]
        total += int(np.abs(differences).sum())
        count += differences.size
    return round(total / max(1, count), 3)


class SmallRepair:
    """Keep only the previous repaired crop, discard history on gaps and cuts."""

    def __init__(self, cv, linear, coded, radius, feather, max_area, temporal):
        self.cv = cv
        self.linear, self.coded = linear, coded
        self.radius, self.feather = radius, feather
        self.max_area, self.temporal = max_area, temporal
        self.previous = None
        self.stats = dict(method="OpenCV Telea CPU", max_area_ratio=max_area, peak_area_ratio=0,
                          frames_repaired=0, review_frames=[], samples=[], human_review_required=True)

    def stabilize(self, xy, repaired, selected):
        cv = self.cv
        if not self.previous or not self.temporal:
            return None
        # Only compare the overlapping part in the original frame's coordinates.
        x, y = xy
        (px, py), last, prev_mask = self.previous
        x0, y0 = max(x, px), max(y, py)
        x1 = min(x + repaired.shape[1], px + last.shape[1])
        y1 = min(y + repaired.shape[0], py + last.shape[0])
        if min(x1 - x0, y1 - y0) < 16:
            return None
        a = np.s_[y0-y:y1-y, x0-x:x1-x]
        b = np.s_[y0-py:y1-py, x0-px:x1-px]
        now, before = repaired[a], last[b]
        gray = cv.cvtColor(now, cv.COLOR_RGB2GRAY)
        prev = cv.cvtColor(before, cv.COLOR_RGB2GRAY)
        if cv.absdiff(gray, prev).mean() > 35:
            return None
        field = cv.calcOpticalFlowFarneback(gray, prev, None, .5, 3, 15, 3, 5, 1.2, 0)
        field += np.indices(gray.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)
        valid = cv.remap(prev_mask[b], field, None, cv.INTER_LINEAR) >= 250
        valid &= selected[a]
        if not valid.any():
            return None
        prior = cv.remap(before, field, None, cv.INTER_LINEAR)
        delta = cv.absdiff(now, prior).max(axis=2)
        # Gate disocclusion, changing highlights and inconsistent flow.
        weight = self.temporal * np.maximum(0, 1 - delta[valid].astype(np.float32) / 24)
        now[valid] = np.rint(now[valid] * (1 - weight[:, None]) + prior[valid] * weight[:, None])
        return round(float(delta[valid].mean()), 3)

    def apply(self, index, canvas, mask, opacity):
        cv = self.cv
        h, w = mask.shape
        binary = (mask >= 128).astype(np.uint8) * 255
        if not cv.countNonZero(binary) or not opacity:
            self.previous = None
            return
        if self.feather:
            diameter = 2 * self.feather + 1
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (diameter, diameter))
            binary = cv.dilate(binary, kernel)
        ratio = cv.countNonZero(binary) / (h * w)
        x, y, width, height = cv.boundingRect(binary)
        if ratio > self.max_area or width * height > w * h * .25:
            raise ValueError(f"Repair mask too large or scattered at F{index}: {ratio:.2%} coverage")
        if min(x, y, w-x-width, h-y-height) < self.radius + 1:
            raise ValueError(f"Insufficient context at the image edge for repair F{index}")
        pad = max(16, self.radius * 3)
        left, top = max(0, x-pad), max(0, y-pad)
        box = np.s_[top:y+height+pad, left:x+width+pad]
        target = canvas[box]
        matte = binary[box]
        selected = matte != 0
        # Telea works on a local 8-bit crop. Only masked pixels return to linear RGB.
        encoded = self.coded[np.rint(target * 65535).astype(np.uint16)]
        repaired = cv.inpaint(encoded, matte, self.radius, cv.INPAINT_TELEA)
        gap = self.stabilize((left, top), repaired, selected)
        self.previous = (left, top), repaired, matte.copy()
        alpha = float(opacity)
        if self.feather:
            dist = cv.distanceTransform(matte, cv.DIST_L2, cv.DIST_MASK_PRECISE)
            # Keep the specified core fully repaired even near convex corners.
            weight = np.minimum(1, dist[selected] / (self.feather + 1))
            weight[mask[box][selected] >= 128] = 1
            alpha = weight[:, None] * alpha
        target[selected] += (self.linear[repaired[selected]] - target[selected]) * alpha
        before = edge_gap(encoded, selected)
        encoded[selected] = self.coded[np.rint(target[selected] * 65535).astype(np.uint16)]
        after = edge_gap(encoded, selected)
        self.stats["frames_repaired"] += 1
        self.stats["peak_area_ratio"] = max(self.stats["peak_area_ratio"], ratio)
        self.stats["samples"].append(dict(frame=index, area_ratio=ratio, edge_before=before,
                                          edge_after=after, flow_residual=gap))
        if after > 32 or (gap is not None and gap > 24):
            self.stats["review_frames"].append(index)
