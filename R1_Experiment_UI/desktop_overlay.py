"""Display existing same-frame measurements without running navigation again."""
from math import isfinite

ROAD = '#36e6ff'
CENTER = '#64f598'
CANDIDATE = '#ffd35a'
SELECTED = '#ff58dc'
LEGEND = (('道路边', ROAD), ('道路中心', CENTER), ('候选/标牌', CANDIDATE), ('TURN采用黑边', SELECTED))


def _points(value, minimum=2):
    if not isinstance(value, (list, tuple)) or len(value) < minimum:
        return None
    if not all(isinstance(p, (list, tuple)) and len(p) == 2 and
               all(type(v) in (int, float) and isfinite(v) for v in p) for p in value):
        return None
    return [tuple(p) for p in value]


def _decision(entry):
    decision = entry.get('road_follow') or {}
    meta = entry.get('meta') or {}
    return decision if meta.get('frame_id') is not None and decision.get('frame_id') == meta['frame_id'] else {}


def _guidance(entry, decision):
    proof = decision.get('turn_edge_guidance') or {}
    meta = entry.get('meta') or {}
    matches = (meta.get('frame_id') is not None and meta.get('stream') is not None and
               proof.get('frame_id') == meta['frame_id'] and proof.get('stream') == meta['stream'] and
               proof.get('target_action') in ('left', 'right') and
               proof.get('target_action') == decision.get('junction_action'))
    if proof.get('valid') is True and (decision.get('command_source') != 'turn_visual' or not _points(proof.get('line')) or
            any(type(proof.get(key)) not in (int, float) or not isfinite(proof[key])
                for key in ('heading_error_px', 'yaw_rad_s'))):
        return {}
    return proof if matches and decision.get('state') == 'TURN' else {}


def annotate(image, entry, config):
    """Geometry already uses the oriented image coordinates; never rotate it again."""
    from PIL import ImageDraw
    vision = entry.get('vision') or {}
    if not vision or vision.get('error'):
        return
    draw = ImageDraw.Draw(image)
    def line(value, color, width=2):
        points = _points(value)
        if points:
            draw.line(points, fill=color, width=width)
    lane = vision.get('image_plane') or {}
    for side in ('left', 'right'):
        line(lane.get(side), ROAD)
    line(lane.get('supported_center_segment'), CENTER)
    for arm in (vision.get('inlet_arms') or {}).values():
        line(arm.get('arm'), CENTER)
        line([arm.get('inlet_end'), arm.get('corner')], CENTER)
    junction = vision.get('junction_visual') or {}
    for outlet in (junction.get('exits') or {}).values():
        color = CENTER if outlet.get('candidate') else CANDIDATE
        for key in ('near_boundary', 'far_boundary'):
            line(outlet.get(key), color)
        polygon = _points(outlet.get('open_polygon'), 3)
        if polygon:
            draw.polygon(polygon, outline=color)
        corner = outlet.get('corner')
        if _points([corner], 1):
            x, y = corner
            draw.ellipse((x-3, y-3, x+3, y+3), outline=color, width=2)
    for key in ('pixel_transverse', 'pixel_opposite_tape'):
        row = (vision.get(key) or {}).get('row_px')
        if type(row) in (int, float) and isfinite(row):
            line(((0, row), (image.width-1, row)), '#d3aeff', 1)
    for box in (vision.get('turn_papers') or {}).get('boxes') or ():
        if isinstance(box, (list, tuple)) and len(box) == 4 and all(type(v) in (int,float) and isfinite(v) for v in box):
            draw.rectangle(tuple(box), outline=CANDIDATE, width=2)
    for candidate in (vision.get('turn_edges') or {}).get('candidates') or ():
        line(candidate.get('line'), CANDIDATE, 1)
    decision = _decision(entry)
    row = decision.get('sample_row_px', config.get('target_row_px', 124))
    reference = decision.get('reference_x_px', config.get('reference_x_px', 157))
    line(((reference, row-6), (reference, row+6)), 'white', 1)
    target = decision.get('target_x_px')
    if type(target) in (int, float) and isfinite(target):
        draw.ellipse((target-2, row-2, target+2, row+2), fill=CENTER)
    guidance = _guidance(entry, decision)
    if guidance.get('valid') is True:
        line(guidance.get('line'), SELECTED, 3)


def diagnostic_lines(entry, config, status=None):
    vision = entry.get('vision') or {}
    if not vision:
        return ()
    if vision.get('error'):
        return ('本帧图像处理失败', str(vision['error'])[:70])
    decision = _decision(entry)
    if not decision:
        return ('等待本帧视觉判断', '候选不表示已采用，不从其他帧借用转向结果')
    pair = decision.get('reacquire_visual') or (vision.get('junction_visual') or {}).get('reacquire') or {}
    action = {'left':'左→北', 'right':'右→南'}.get(decision.get('junction_action'), '')
    sign = decision.get('sign_exit') or {}
    state = decision.get('state', '等待')
    state = {'ROAD_SUPPORT_MISSING':'缺可靠双边', 'STALE_FRAME':'图像过期'}.get(state, state)
    mode = '运行' if decision.get('trial_id') else '已暂停' if decision.get('resume_available') else '静止预览'
    remaining = ''
    deadline, stamp = decision.get('state_deadline_ns'), (status or {}).get('host_monotonic_ns')
    if type(deadline) is int and type(stamp) is int and decision.get('trial_id'):
        remaining = f' 剩余{max(0.,(deadline-stamp)/1e9):.1f}s'
    first = (f'{mode} F{decision["frame_id"]} · {state} {action}{remaining}'
             f' | 双边：{"有" if pair.get("dual_boundary") else "无"}'
             f' | 重获：{decision.get("reacquired_frames", 0)}/{config.get("reacquire_frames", 3)}'
             f' | 标牌退出：{sign.get("confirmation_frames", 0)}/{config.get("sign_exit_confirm_frames", 2)}')
    guidance = _guidance(entry, decision)
    if guidance.get('valid') is True:
        side = {'left':'左侧', 'right':'右侧'}.get(guidance.get('side'), '目标')
        offset = guidance.get('offset_error_px')
        lateral = (f' | 边距差 {offset:+.1f}px' if guidance.get('lateral_valid') and type(offset) in (int,float)
                   else ' | 当前仅航向引导')
        forward = guidance.get('forward_m_s')
        speed = f' | 前进建议 {100*forward:.2f}cm/s' if type(forward) in (int,float) else ''
        phase = ('转入' if guidance.get('heading_priority') else '对齐') if 'heading_priority' in guidance else ''
        second = (f'单边引导已采用{phase}：{side}黑边 | 航向 {guidance["heading_error_px"]:+.1f}px'
                  +lateral+speed+f' | 旋转建议 {guidance["yaw_rad_s"]:+.3f}rad/s')
    elif decision.get('state') == 'TURN':
        reasons = {'TURN_CONTEXT_REQUIRED':'等待正确转向方向及入口消失证据',
                   'CONFIRMED_HORIZON_REQUIRED':'缺少稳定的入口航向参考',
                   'EDGE_CONFIRMATION_PENDING':'黑边连续确认中',
                   'NO_ASSOCIATED_TURN_EDGE':'尚未连续关联到目标黑边',
                   'AMBIGUOUS_TURN_EDGE':'多条黑边有歧义', 'FRAME_GAP':'图像间隔超限',
                   'REPEATED_FRAME':'重复图像', 'STREAM_OR_TARGET_CHANGED':'图像流或方向改变'}
        reason = guidance.get('reason')
        second = '单边引导未采用：'+reasons.get(reason, reason or '等待可靠目标黑边')
        second += f' | 黑边候选 {len((vision.get("turn_edges") or {}).get("candidates") or ())}'
        reference = decision.get('turn_reference') or {}
        if reference:
            second += f' | 入口参考 {reference.get("observed_frames",0)}/{reference.get("minimum_frames",3)}'
    else:
        error = decision.get('error_px')
        second = (f'道路中心偏差：{error:+.1f}px' if type(error) in (float,int) else '本帧暂无可靠道路中心')
        handoff = decision.get('approach_handoff') or {}
        if decision.get('state') == 'APPROACH' and (handoff.get('admitted') or
                decision.get('approach_entry_source') == 'observed_inlet_connection_handoff'):
            second = '入口连接与线端变化已接管APPROACH | '+second
        if decision.get('reacquire_ready'):
            second += ' | 双黑线满足重获条件'
    return first, second
