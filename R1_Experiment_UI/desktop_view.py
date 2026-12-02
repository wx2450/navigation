"""Native Windows trial controls backed by the existing Lab, never a serial owner."""
from io import BytesIO
from threading import Event, Lock, Thread
from time import monotonic_ns

from PIL import Image, ImageDraw, ImageFont
from desktop_overlay import LEGEND, annotate, diagnostic_lines


def stopped_trial_notice(status):
    stopped = status.get('road_follow_last_stop') or {}
    state, reason = stopped.get('state'), stopped.get('detail') or stopped.get('reason')
    if not state:
        return ''
    config = status.get('road_follow_config') or {}
    if reason == 'APPROACH_VISUAL_PROGRESS_TIMEOUT':
        cause = '连续4秒未确认接近进展'
    elif reason == 'SCOPE_EXPIRED':
        cause = '55秒试次预算已用完'
    elif reason == 'ROAD_STATE_DEADLINE' or reason == state+'_TIMEOUT':
        seconds = config.get(state.lower()+'_timeout_s')
        cause = (f'{seconds:g}秒阶段预算已用完' if type(seconds) in (int,float) else '阶段预算已用完')
    else:
        cause = {'ROAD_SUPPORT_MISSING':'失去可靠道路双边', 'VISION_NOT_FRESH':'图像更新超期',
                 'DESKTOP_PAUSE':'人工暂停', 'OUTLET_NOT_VISIBLE':'未确认目标双黑边'}.get(reason, reason or '已停止')
    return f'上次{state}停止：{cause}；入口就绪后点击开始新试次'


def display_state(status):
    motion = status.get('motion') or {}
    source = status.get('source') or {}
    decision = status.get('road_follow') or {}
    if source.get('kind') == 'offline_replay':
        return '离线回放 · 无实车运动 | 视觉：' + decision.get('state', '等待')
    if not status.get('connected'):
        return '未连接 · 无运动授权' + (' | ' + status['stream_error'] if status.get('stream_error') else '')
    if not motion.get('scope') or not motion.get('owner'):
        return '未授权/停止请求：' + str(motion.get('reason') or '等待授权')
    pending = motion.get('pending')
    if pending and status.get('frame_fresh'):
        vx, vy, yaw = pending['speeds']
        return f'运动指令：{pending.get("road_state", decision.get("state", "等待"))} | 前进 {vx:.3f} m/s · 横移 {vy:.3f} · 转向 {yaw:.3f} rad/s'
    return '已授权 · 等待有效新图/运动指令'


def render(entry, status, size=(960, 800), notice=None):
    """Compose video + measured receive FPS + actual authority state, no controls."""
    canvas = Image.new('RGB', size, '#101820')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 20)
    except OSError:
        font = ImageFont.load_default()
    fps = status.get('host_receive_fps')
    fps_text = f'{fps:.2f}' if type(fps) in (int, float) else '--'
    fresh = bool(status.get('frame_fresh'))
    age = status.get('frame_age_ms')
    age_text = f' · 图龄 {age:.0f} ms' if type(age) in (int, float) else ''
    draw.text((14, 12), f'相机接收帧率：{fps_text} FPS{age_text}' + ('' if fresh else ' · 等待新图/画面过期'), font=font, fill='white')
    draw.text((14, 48), notice or display_state(status), font=font, fill='#ffcf68')
    if entry and status.get('connected'):
        image = Image.open(BytesIO(entry['raw'])).convert('RGB')
        if entry['meta'].get('pre_rotation_deg') == 180:
            image = image.transpose(Image.Transpose.ROTATE_180)
        config = status.get('road_follow_config') or {}
        annotate(image, entry, config)
        scale = min(size[0]/image.width, (size[1]-90)/image.height)
        image = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.NEAREST)
        canvas.paste(image, ((size[0]-image.width)//2, 90+(size[1]-90-image.height)//2))
        lines = diagnostic_lines(entry, config, status)
        if lines:
            try:
                detail_font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
            except OSError:
                detail_font = font
            draw.rectangle((0, 90, size[0], 166), fill='#101820')
            for index, label in enumerate(lines):
                draw.text((14, 93+index*24), label, font=detail_font, fill='white')
            x = 14
            for label, color in LEGEND:
                draw.text((x, 141), label, font=detail_font, fill=color)
                x += draw.textlength(label, font=detail_font)+25
    return canvas


class DesktopControls:
    """An explicit operator Start click confirms the displayed bounded trial."""
    def __init__(self, lab):
        self.lab = lab
        self.lock = Lock()
        self.busy = False
        self.cancel = Event()
        self.message = ''
        self.worker = None

    def availability(self, status):
        motion = status.get('motion') or {}
        with self.lock:
            busy, message = self.busy, self.message
        running = bool(motion.get('owner') or motion.get('pending'))
        if busy or running:
            return False, False, message if busy else ''
        if not status.get('road_follow_mode') or not status.get('usb_motion_mode'):
            return False, False, '当前不是USB道路试验模式'
        if not status.get('connected') or (status.get('usb') or {}).get('phase') != 'connected':
            error = status.get('stream_error') or (status.get('usb') or {}).get('error')
            return False, True, ('USB连接失败：'+str(error) if error else
                                 message or '等待USB连接；开始按钮不会自动重连')
        if (status.get('source') or {}).get('kind') != 'car_usb':
            return False, True, '离线回放不能启动实车'
        decision = status.get('road_follow') or {}
        if not status.get('frame_fresh'):
            return False, True, message or '等待相机有效新图'
        rejected = decision.get('resume_reject_reason')
        new_trial = decision.get('new_trial_available') is True
        if decision.get('pause_context_present') and not decision.get('resume_available') and not new_trial:
            if rejected == 'PAUSED_STAGE_EXPIRED':
                return False, True, '保留了暂停记录，但该阶段运动预算已用完；请从入口开始新试次'
            return False, True, '保留了暂停记录，但画面与暂停位置不匹配；请返回暂停位置或从入口新起步'
        if decision.get('state') != 'TRACK' and not decision.get('resume_available'):
            stopped_notice = stopped_trial_notice(status)
            if stopped_notice:
                return False, True, stopped_notice
            reason = motion.get('reason')
            if reason in ('ROAD_STATE_DEADLINE','SCOPE_EXPIRED'):
                return False, True, '阶段或试次时间已用完；请从西入口开始新试次'
            return False, True, message or '当前画面缺少可靠入口双线，回到入口后可开始新试次'
        if decision.get('resume_available'):
            cause = '图像更新超期' if decision.get('pause_reason') == 'VISION_NOT_FRESH' else '人工停止'
            notice = (message+'；点击开始重试' if message.startswith('暂不能开始：') else
                      f'已暂停（{cause}）· {decision.get("resume_state")}；点击开始继续，横移0')
            return True, True, notice
        if decision.get('start_road_valid') is False:
            return False, True, '入口双边尚未通过质量检查；需两条连续黑边，不能在交汇区新起步'
        if new_trial:
            return True, True, '入口已就绪；点击开始新试次'
        config = status.get('road_follow_config') or {}
        turn_forward = (status.get('road_follow_config') or {}).get('turn_forward_m_s', 0.)
        turn_yaw = (status.get('road_follow_config') or {}).get('turn_yaw_rad_s', .13)
        forward, yaw = config.get('forward_m_s', .02), config.get('normal_yaw_cap_rad_s', .13)
        limits = (f'开始即确认：直行≤{forward:.4g}m/s；TURN≤{turn_forward:.4g}m/s、{turn_yaw:.4g}rad/s；横移0，55秒'
                  if turn_forward > forward or turn_yaw > yaw else
                  f'开始即确认现场就绪：前进≤{forward:.4g}m/s、转向≤{yaw:.4g}rad/s、横移0、55秒')
        return True, True, (message+'；点击开始重试' if message.startswith('暂不能开始：') else
                            limits)

    def _submit(self, operation):
        with self.lock:
            if self.busy:
                return False
            self.busy = True
            cancel = self.cancel = Event()
            self.message = '正在准备…'
        def work():
            try:
                if cancel.is_set():
                    return
                operation(cancel)
            except Exception as error:
                with self.lock:
                    self.message = str(error)
            finally:
                with self.lock:
                    self.busy = False
        self.worker = Thread(target=work, name='r1-desktop-control', daemon=True)
        self.worker.start()
        return True

    def start(self):
        def begin(cancel):
            ready, _, reason = self.availability_for_start()
            if not ready:
                raise ValueError(reason)
            if cancel.is_set():
                return
            self.lab.begin_desktop_trial(cancel)
            if cancel.is_set():
                self.lab.motion.stop('DESKTOP_PAUSE', revoke=True)
            else:
                with self.lock:
                    self.message = ''
        return self._submit(begin)

    def availability_for_start(self):
        # Ignore the UI worker's busy flag, but recheck all backend prerequisites.
        status = self.lab.status()
        motion = status.get('motion') or {}
        if motion.get('owner') or motion.get('pending'):
            return False, False, '当前已有运动试次'
        # The backend prepares recording, grants only on this operator gesture,
        # obtains fresh zero feedback, then uses the existing trial entry.
        if (not status.get('connected') or (status.get('source') or {}).get('kind') != 'car_usb'
                or (status.get('usb') or {}).get('phase') != 'connected'):
            return False, False, '需要健康USB实拍；不会自动重连或启动'
        return True, True, ''

    def select(self, action):
        def choose(cancel):
            if not cancel.is_set():
                self.lab.select_road_direction(action)
            with self.lock:
                self.message = '' if not cancel.is_set() else '已请求停止'
        return self._submit(choose)

    def stop(self, *, pause=True):
        # Do not queue STOP behind a route/start worker or require fresh video.
        self.cancel.set()
        self.lab.motion.stop('DESKTOP_PAUSE' if pause else 'OPERATOR_STOP', revoke=True)
        with self.lock:
            self.message = '已暂停；等待新图后点击开始继续' if pause else '已请求停止'


def run_desktop(lab, *, visible=True, close_after_ms=None, on_ready=None):
    """Native Win32/GDI; cv2 in the bundled runtime has no HighGUI backend.

    Window close issues STOP and returns to serve's Lab.close. Start uses the
    existing authorization path; neither opening nor selecting a route grants motion.
    """
    import ctypes as c
    from ctypes import wintypes as w
    import os
    if os.name != 'nt':
        raise RuntimeError('桌面视频窗口需要 Windows')
    user, gdi, kernel = c.windll.user32, c.windll.gdi32, c.windll.kernel32
    LRESULT = c.c_ssize_t
    WNDPROC = c.WINFUNCTYPE(LRESULT, w.HWND, w.UINT, w.WPARAM, w.LPARAM)

    class WNDCLASS(c.Structure):
        _fields_ = [('style', w.UINT), ('proc', WNDPROC), ('cls_extra', c.c_int),
                    ('wnd_extra', c.c_int), ('instance', w.HINSTANCE), ('icon', w.HICON),
                    ('cursor', w.HANDLE), ('background', w.HBRUSH),
                    ('menu', w.LPCWSTR), ('name', w.LPCWSTR)]

    class BITMAPINFOHEADER(c.Structure):
        _fields_ = [('size', w.DWORD), ('width', w.LONG), ('height', w.LONG),
                    ('planes', w.WORD), ('bits', w.WORD), ('compression', w.DWORD),
                    ('image_size', w.DWORD), ('xppm', w.LONG), ('yppm', w.LONG),
                    ('used', w.DWORD), ('important', w.DWORD)]

    class PAINTSTRUCT(c.Structure):
        _fields_ = [('hdc', w.HDC), ('erase', w.BOOL), ('rect', w.RECT),
                    ('restore', w.BOOL), ('inc_update', w.BOOL), ('reserved', c.c_byte*32)]

    # Explicit pointer-sized signatures are required on 64-bit Windows.
    kernel.GetModuleHandleW.restype = w.HMODULE
    user.DefWindowProcW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    user.DefWindowProcW.restype = LRESULT
    user.CreateWindowExW.argtypes = [w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
                                    c.c_int, c.c_int, c.c_int, c.c_int,
                                    w.HWND, w.HMENU, w.HINSTANCE, c.c_void_p]
    user.CreateWindowExW.restype = w.HWND
    user.RegisterClassW.argtypes = [c.POINTER(WNDCLASS)]
    user.BeginPaint.argtypes = [w.HWND, c.POINTER(PAINTSTRUCT)]
    user.BeginPaint.restype = w.HDC
    user.EndPaint.argtypes = [w.HWND, c.POINTER(PAINTSTRUCT)]
    user.GetClientRect.argtypes = [w.HWND, c.POINTER(w.RECT)]
    user.InvalidateRect.argtypes = [w.HWND, c.c_void_p, w.BOOL]
    user.SetTimer.argtypes = [w.HWND, c.c_size_t, w.UINT, c.c_void_p]
    user.KillTimer.argtypes = [w.HWND, c.c_size_t]
    user.DestroyWindow.argtypes = [w.HWND]
    user.ShowWindow.argtypes = [w.HWND, c.c_int]
    user.GetMessageW.argtypes = [c.POINTER(w.MSG), w.HWND, w.UINT, w.UINT]
    user.TranslateMessage.argtypes = [c.POINTER(w.MSG)]
    user.DispatchMessageW.argtypes = [c.POINTER(w.MSG)]
    user.DispatchMessageW.restype = LRESULT
    user.SendMessageW.argtypes = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
    user.SendMessageW.restype = LRESULT
    user.EnableWindow.argtypes = [w.HWND, w.BOOL]
    gdi.GetStockObject.argtypes = [c.c_int]
    gdi.GetStockObject.restype = w.HANDLE
    gdi.PatBlt.argtypes = [w.HDC, c.c_int, c.c_int, c.c_int, c.c_int, w.DWORD]
    gdi.StretchDIBits.argtypes = [w.HDC, c.c_int, c.c_int, c.c_int, c.c_int,
                                 c.c_int, c.c_int, c.c_int, c.c_int,
                                 c.c_void_p, c.POINTER(BITMAPINFOHEADER), w.UINT, w.DWORD]
    bitmap = BITMAPINFOHEADER(40, 960, -800, 1, 32, 0, 960*800*4, 0, 0, 0, 0)
    pixels = render(None, {}).tobytes('raw', 'BGRX')
    failure = []
    last_render = 0
    opened_ns = monotonic_ns()
    controls = DesktopControls(lab)
    buttons = {}

    def refresh_buttons(status):
        start, direction, notice = controls.availability(status)
        user.EnableWindow(buttons[101], start)
        user.EnableWindow(buttons[103], direction)
        user.EnableWindow(buttons[104], direction)
        action = ((status.get('road_follow_config') or {}).get('route') or {}).get('action', 'left')
        user.SendMessageW(buttons[103], 0x00F1, int(action == 'left'), 0)
        user.SendMessageW(buttons[104], 0x00F1, int(action == 'right'), 0)
        return notice

    @WNDPROC
    def procedure(hwnd, message, wp, lp):
        nonlocal pixels, last_render
        try:
            if message == 0x0113:  # WM_TIMER
                stamp = monotonic_ns()
                if close_after_ms is not None and stamp-opened_ns >= close_after_ms*1_000_000:
                    user.DestroyWindow(hwnd)
                    return 0
                if stamp-last_render >= 50_000_000:
                    status = lab.status()
                    notice = refresh_buttons(status)
                    pixels = render(lab.get_frame(), status, notice=notice).tobytes('raw', 'BGRX')
                    last_render = stamp
                    user.InvalidateRect(hwnd, None, False)
                return 0
            if message == 0x000F:  # WM_PAINT
                ps, rect = PAINTSTRUCT(), w.RECT()
                dc = user.BeginPaint(hwnd, c.byref(ps))
                try:
                    user.GetClientRect(hwnd, c.byref(rect))
                    gdi.PatBlt(dc, 0, 0, rect.right, 54, 0x00000042)
                    copied = gdi.StretchDIBits(dc, 0, 54, rect.right, max(1, rect.bottom-54),
                                              0, 0, 960, 800, pixels, c.byref(bitmap), 0, 0x00CC0020)
                    if copied in (0, -1):
                        raise RuntimeError('原生视频绘制失败')
                finally:
                    user.EndPaint(hwnd, c.byref(ps))
                return 0
            if message == 0x0010:  # WM_CLOSE
                controls.stop(pause=False)
                user.DestroyWindow(hwnd)
                return 0
            if message == 0x0111 and (wp >> 16) == 0:  # WM_COMMAND/BN_CLICKED
                command = wp & 0xFFFF
                if command == 102:
                    controls.stop()
                elif command == 101:
                    controls.start()
                elif command in (103, 104):
                    controls.select('left' if command == 103 else 'right')
                return 0
            if message == 0x0002:  # WM_DESTROY
                user.KillTimer(hwnd, 1)
                user.PostQuitMessage(0)
                return 0
        except Exception as error:
            failure.append(error)
            user.DestroyWindow(hwnd)
            return 0
        return user.DefWindowProcW(hwnd, message, wp, lp)

    instance = kernel.GetModuleHandleW(None)
    name = f'R1ReadOnlyVideo_{id(lab)}'
    wc = WNDCLASS(0, procedure, 0, 0, instance, None, None, None, None, name)
    if not user.RegisterClassW(c.byref(wc)):
        raise c.WinError()
    hwnd = user.CreateWindowExW(0, name, 'R1 · T口转向实验', 0x02CF0000,
                                120, 80, 980, 850, None, None, instance, None)
    if not hwnd:
        raise c.WinError()
    try:
        for identity, title, x, width, style in (
                (101, '开始', 14, 100, 0), (102, '停止', 128, 100, 0),
                (103, '左转 → 北侧', 260, 180, 0x00020009),
                (104, '右转 → 南侧', 460, 180, 9)):
            child = user.CreateWindowExW(0, 'BUTTON', title, 0x50010000 | style,
                                          x, 8, width, 34, hwnd, identity, instance, None)
            if not child:
                raise c.WinError()
            buttons[identity] = child
            user.SendMessageW(child, 0x0030, gdi.GetStockObject(17), 1)
        refresh_buttons(lab.status())
        user.SetTimer(hwnd, 1, 50, None)
        user.SendMessageW(hwnd, 0x000F, 0, 0)
        user.ShowWindow(hwnd, 5 if visible else 0)
        if on_ready:
            on_ready(hwnd)
        msg = w.MSG()
        while True:
            result = user.GetMessageW(c.byref(msg), None, 0, 0)
            if result == -1:
                raise c.WinError()
            if result == 0:
                break
            user.TranslateMessage(c.byref(msg))
            user.DispatchMessageW(c.byref(msg))
        if failure:
            raise failure[0]
    finally:
        controls.stop(pause=False)
        if controls.worker:
            controls.worker.join(timeout=2)
        user.UnregisterClassW.argtypes = [w.LPCWSTR, w.HINSTANCE]
        user.UnregisterClassW(name, instance)
