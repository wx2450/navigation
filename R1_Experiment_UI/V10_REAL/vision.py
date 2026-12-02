"""Run the baseline with its assets and a separately reported V10_REAL candidate."""
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns

import cv2
import lab_common
import numpy as np
from PIL import Image, ImageDraw
from calibration.camera import CalibratedPlane
from experiments.replay import frozen
from navigation.resources import inputs, read
from navigation.sensors import road_features
from vision_review import geometry, inspect, view
from V10_REAL.image_plane import search as image_plane_search, search_gray, search_short_border_pair
from V10_REAL.image_feedback import features as feedback_features
from V10_REAL.low_angle_signs import candidates as low_angle_candidates, ground_candidates, paired_ground_paper_bottoms
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG
from V10_REAL.scene_edges import far_opposite_band, inlet_tape_arms, red_parking_edges, transverse_band
from V10_REAL.junction_visual import inspect_junction, draw_junction
from V10_REAL.sign_exit import observe_papers
from V10_REAL.turn_edge import observe_turn_edges

ALGORITHM = 'V10_REAL-1.3'


def rotation_degrees(value):
    if type(value) is not int or value not in (0, 180):
        raise ValueError('Image rotation must be 0 or 180 degrees')
    return value


class Reader:
    def __init__(self, calibration=None, *, fallback=True, route_diagnostics=True, road_config=DEFAULT_ROAD_CONFIG):
        _, snapshot, _ = frozen()
        config = read(Path(calibration)) if calibration else None
        self.plane = CalibratedPlane.load(config) if config is not None else None
        self.calibration_rotation_deg = rotation_degrees(config.get('pre_rotation_deg', 0)) if self.plane else None
        self.calibration_id = lab_common.digest(calibration) if calibration else None
        if self.plane:
            snapshot.camera_plane = self.plane
        self.sign, _, self.ground, self.parking = inputs(snapshot)
        self.fallback = fallback
        self.route_diagnostics = route_diagnostics
        self.road_config = road_config

    def check_rotation(self, value):
        rotation = rotation_degrees(value)
        if self.calibration_rotation_deg is not None and self.calibration_rotation_deg != rotation:
            raise ValueError('Image rotation does not match the calibration orientation')
        return rotation

    def analyze(self, raw, target, *, stage_images=False, rotation_deg=0, image_feedback=False, road_follow=False,
                control_callback=None):
        began = perf_counter_ns()
        rotation = self.check_rotation(rotation_deg)
        with Image.open(BytesIO(raw), formats=('JPEG', 'BMP', 'PNG')) as source:
            if source.size != (320, 240):
                raise ValueError(f'EXPECTED_NATIVE_320x240_GOT_{source.size}')
            oriented = source.transpose(Image.Transpose.ROTATE_180) if rotation else source
            rgb = np.asarray(oriented.convert('RGB'))
        decode_ms = (perf_counter_ns() - began) / 1e6
        if road_follow:
            return self._follow_frame(rgb, target, rotation, decode_ms, began, control_callback)
        work, road, stripe, tapes, papers, queries, baseline_ms = inspect(rgb, self.ground, self.sign, self.plane)
        base = road['corridor']
        pair_usable = tapes and .27 <= tapes['width_m'] <= .33 and tapes['rms_m'] <= .003
        chosen = base
        choice = 'V10_REGULAR' if base else 'NO_ROAD'
        if self.fallback and pair_usable and not road['corridor_conflict'] and (not base or base['source'] == 'AMBER_SILHOUETTE'):
            chosen, choice = tapes, 'TWO_TAPE_CANDIDATE'
        cross = road_features(work)
        transverse = {'row_px': cross['transverse_row_px'], 'support': cross['transverse_support_fraction']} if cross else None
        parking = self.parking.inspect(Image.fromarray(work), target)
        projection = 'calibrated_projection' if self.plane else 'nominal_diagnostic_only'
        mosaic = view(work, self.ground, base, tapes, papers, queries, projection)
        drawing = ImageDraw.Draw(mosaic)
        ibvs_features = None
        if image_feedback:
            grayscale = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            pixel_lane = search_gray(grayscale)
            ibvs_features = feedback_features(grayscale, pixel_lane)
        else:
            pixel_lane = image_plane_search(work[:, :, ::-1])
        sign_candidates = []
        if self.fallback and any(query['direction'] == 'UNKNOWN' for query in queries.values()):
            if pixel_lane:
                sign_candidates = low_angle_candidates(work, pixel_lane, self.sign)
            if self.route_diagnostics and not any(candidate['reading'] for candidate in sign_candidates):
                sign_candidates = ground_candidates(work, self.sign) or sign_candidates
            for candidate in sign_candidates:
                drawing.rectangle(tuple(candidate['bbox']), outline='#f8c549')
                reading = candidate['reading']
                if reading and reading['arrow']['value'] != 'UNKNOWN':
                    x, y = candidate['bbox'][:2]
                    arrow = reading['arrow']['value']
                    name = reading['name']['value']
                    label = f'{name} {arrow}' if reading['paired'] else arrow
                    drawing.text((x, max(0, y - 12)), label, fill='#f8c549',
                                 stroke_width=1, stroke_fill='black')
        candidate_papers = [candidate['reading'] for candidate in sign_candidates if candidate['reading']]
        candidate_queries = {name: self.sign.reader.query(candidate_papers, name) for name in ('HM', 'GS')}
        pixel_transverse = transverse_band(work) if image_feedback or (self.fallback and self.route_diagnostics) else None
        pixel_parking = red_parking_edges(work) if image_feedback or (self.fallback and self.route_diagnostics) else None
        if pixel_transverse:
            row = pixel_transverse['row_px']
            drawing.line((0, row, work.shape[1] - 1, row), fill='#f17eff', width=1)
        if pixel_parking:
            for side in ('left', 'right', 'far_crossbar', 'near_crossbar'):
                if pixel_parking[side]:
                    drawing.line(pixel_parking[side], fill='#ff7676', width=2)
        if pixel_lane and not chosen:
            for side in ('left', 'right'):
                drawing.line(pixel_lane[side], fill='#36e6ff', width=2)
            drawing.line([tuple(p) for p in pixel_lane['supported_center_segment']], fill='#64f598', width=2)
            drawing.text((5, 49), 'PIXEL DIAGNOSTIC', fill='white', stroke_width=1, stroke_fill='black')
        if transverse and transverse['row_px'] is not None:
            row = transverse['row_px']
            drawing.line((0, row, 319, row), fill='#DF81FC', width=2)
        if parking.box:
            for side in parking.box.sides_uv:
                drawing.line(side, fill='#00e4fa', width=1)
            drawing.line(parking.box.corners_uv, fill='#00e4fa', width=2)
            for paper in parking.labels:
                drawing.polygon(paper.corners_uv, outline='#f8f439', width=2)
            drawing.text((5, 226), f'Parking {target}: {parking.observed or "UNKNOWN"}',
                         fill='white', stroke_width=1, stroke_fill='black')
        stream = BytesIO()
        mosaic.save(stream, format='PNG')
        stages = {}
        if stage_images:
            for name, arr in (('rectified', work), ('dark_mask', (work.max(axis=2) < 60).astype('uint8')*255),
                              ('road_mask', self.ground.masks(work).astype('uint8')*255)):
                image = BytesIO()
                Image.fromarray(arr).save(image, format='PNG')
                stages[name] = image.getvalue()
        reason = 'RGB_CORRIDOR_CONFLICT' if road['corridor_conflict'] else None if chosen else 'NO_ROAD_EVIDENCE'
        result = {'version': ALGORITHM, 'baseline': 'frozen-V10', 'target': target, 'projection': projection,
                             'pre_rotation_deg': rotation, 'image_plane': pixel_lane,
                             'calibration_sha256': self.calibration_id, 'v10_regular': geometry(base),
                             'black_edges': geometry(asdict(stripe)) if stripe else None, 'two_tapes': geometry(tapes),
                             'v10_real': geometry(chosen), 'selection': choice, 'road_failure': reason,
                             'junction': transverse, 'junction_kind': 'TRANSVERSE_CANDIDATE',
                             'parking': asdict(parking), 'signs': queries, 'papers': papers,
                             'low_angle_sign_candidates': sign_candidates,
                             'v10_real_sign_candidates': candidate_queries,
                             'pixel_transverse': pixel_transverse, 'pixel_parking': pixel_parking,
                             'decode_ms': decode_ms, 'baseline_ms': baseline_ms,
                             'processing_ms': (perf_counter_ns() - began) / 1e6,
                             'independent_geometry': None}
        if image_feedback:
            result['ibvs_features'] = ibvs_features
        return stream.getvalue(), result, stages

    def _follow_frame(self, rgb, target, rotation, decode_ms, began, control_callback=None):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        route = self.road_config.route
        t_inlet = route and route.is_west_t
        turn_measurements = {} if t_inlet and getattr(self.road_config, 'turn_edge_guidance', False) else None
        lane = search_gray(gray, measurements=turn_measurements) if turn_measurements is not None else search_gray(gray)
        cross = road_features(rgb)
        junction = {'row_px': cross['transverse_row_px'], 'support': cross['transverse_support_fraction']} if cross else None
        transverse = transverse_band(rgb, first_row=self.road_config.junction_detect_from_row_px if route else None,
                                     allow_partial=bool(t_inlet),
                                     thin_from_row=self.road_config.junction_approach_row_px if t_inlet and not lane else None)
        inlet_ends = transverse if transverse and transverse['kind'] == 'paired_tape_ends' else None
        if t_inlet and not lane and (not transverse or transverse['kind'] == 'paired_tape_ends'):
            lane = search_short_border_pair(gray, self.road_config.target_row_px)
        # The tracking pair is sampled around the follow row. Near inner corners
        # can lie below it, including when a strong opposite band is present.
        # Reuse the short-border measurement for corners without changing TRACK.
        corner_lane = (lane or search_short_border_pair(gray, self.road_config.target_row_px)) if t_inlet else None
        inlet_arms = inlet_tape_arms(gray, corner_lane) if t_inlet else {}
        opposite = far_opposite_band(rgb, gray) if t_inlet else None
        if opposite and (not transverse or transverse['kind'] == 'paired_tape_ends'):
            transverse = opposite
        paper_bottoms = paired_ground_paper_bottoms(rgb) if t_inlet else None
        turn_papers = observe_papers(rgb) if t_inlet and self.road_config.turn_position_mode == 'sign_exit' else None
        features = ({'reason':'SHORT_BORDER_TAPE_PAIR'} if lane and lane.get('source') == 'short_border_pair'
                    else feedback_features(gray, lane))
        junction_visual = inspect_junction(rgb, gray, lane, inlet_arms, transverse, opposite, self.road_config)
        red_edges = red_parking_edges(rgb)
        observation = {'version':'V10_REAL-R1-phase1', 'target':target, 'pre_rotation_deg':rotation,
                       'image_plane':lane, 'ibvs_features':features, 'junction':junction,
                       'pixel_transverse':transverse, 'pixel_opposite_tape':opposite,
                       'approach_paper_bottoms_px':paper_bottoms, 'turn_papers':turn_papers,
                       'inlet_arms':inlet_arms, 'inlet_paired_ends':inlet_ends,
                       'junction_corner_lane':corner_lane, 'junction_visual':junction_visual,
                       'pixel_parking':red_edges, 'decode_ms':decode_ms,
                       'control_ready_ms':(perf_counter_ns()-began)/1e6}
        if turn_measurements is not None:
            observation['turn_edges'] = observe_turn_edges(gray, turn_measurements['segments'], lane,
                inlet_arms, self.road_config,
                paper_boxes=(turn_papers or {}).get('remaining_candidates') or (turn_papers or {}).get('boxes'))
            observation['control_ready_ms'] = (perf_counter_ns()-began)/1e6
        if control_callback is not None:
            # Steering, junction, exit, motion and red-edge safety observations
            # are complete. Parking diagnostics and PNG must not delay DRIVE.
            control_callback(observation)
        parking = self.parking.inspect(Image.fromarray(rgb), target)
        overlay = Image.fromarray(rgb)
        draw = ImageDraw.Draw(overlay)
        if lane:
            for side in ('left','right'):
                draw.line(lane[side], fill='#36e6ff', width=2)
            draw.line([tuple(point) for point in lane['supported_center_segment']], fill='#64f598', width=2)
        ref = round(self.road_config.reference_x_px)
        target_row = self.road_config.target_row_px
        draw.line((ref, target_row-6, ref, target_row+6), fill='#ffbd40', width=2)
        sample = next((row for row in features.get('samples', ()) if row['row'] == target_row), None)
        if sample:
            x = round(sample['center'])
            draw.ellipse((x-2, target_row-2, x+2, target_row+2), fill='#64f598')
        if inlet_ends:
            row = inlet_ends['row_px']
            draw.line((0, row, 32, row), fill='#36e6ff')
            draw.line((287, row, 319, row), fill='#36e6ff')
        if transverse and transverse != inlet_ends:
            row = transverse['row_px']
            color = '#d3aeff' if transverse['kind'] == 'far_opposite_trace' else '#f17eff'
            draw.line((0, row, 319, row), fill=color)
        if opposite and opposite != transverse:
            row = opposite['row_px']
            draw.line((0, row, 319, row), fill='#d3aeff')
        for observed in inlet_arms.values():
            draw.line(observed['arm'], fill='#7effae', width=2)
            draw.line((observed['inlet_end'], observed['corner']), fill='#7effae')
            x, y = observed['corner']
            draw.ellipse((x-3, y-3, x+3, y+3), outline='#7effae')
        if red_edges:
            for line in red_edges.values():
                if isinstance(line, (list, tuple)) and len(line) == 2:
                    draw.line(line, fill='#ff7676', width=2)
        draw_junction(draw, junction_visual)
        if turn_papers:
            for box in turn_papers.get('boxes') or ():
                draw.rectangle(box, outline='#ffd35a', width=2)
        stream = BytesIO()
        overlay.save(stream, format='PNG', compress_level=1)
        return stream.getvalue(), {**observation, 'parking':asdict(parking),
                                   'processing_ms':(perf_counter_ns()-began)/1e6}, {}
