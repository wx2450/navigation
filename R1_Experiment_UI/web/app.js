const element = id => document.getElementById(id);
const put = (id, text) => { element(id).textContent = text; };
const num = (value, unit = '') => value == null ? '—' : `${Math.round(value * 10) / 10}${unit}`;
const states = {offline_replay:'离线回放', car_wifi:'实车 Wi-Fi', car_usb:'原车 USB 相机', not_connected:'未连接',
  WAIT_CALIBRATION:'等待标定', WAIT_ROAD:'等待道路', JUNCTION_HOLD:'疑似路口，停车诊断',
  STALE_FRAME:'帧过期', APPROACH_DRY_RUN:'前进规划，仅诊断', PARKING_CANDIDATE_HOLD:'停车框候选',
  OUTSIDE_APPROACH_TUBE:'超出接近区', recording:'录制中', paused:'已暂停', saving:'保存中', idle:'空闲',
  manual:'人工', codex:'Codex', navigation:'导航', UNKNOWN:'未检出', LEFT:'向左', RIGHT:'向右', STRAIGHT:'直行',
  TRACK:'跟随黑线', APPROACH:'接近路口', TURN:'转向衔接', CROSS:'直行衔接', REACQUIRE:'重获出口道路',
  left:'左转', right:'右转', straight:'直行', RED_BOUNDARY:'接近红线边界',
  START_BEFORE_JUNCTION_REQUIRED:'请从路口前的入口直道起步', EXIT_TRACK_LIMIT:'出口跟随段达到时限',
  TURN_POSITION_REACHED:'候选转向位置停车', APPROACH_JUNCTION_EVIDENCE_LOST:'路口视觉证据丢失停车',
  APPROACH_VISUAL_PROGRESS_TIMEOUT:'路口接近进展超时停车',
  JUNCTION_STRUCTURE_UNCONFIRMED:'路口结构待确认', OUTLET_STRUCTURE_UNCONFIRMED:'目标出口结构待确认',
  NO_ROAD_EVIDENCE:'未检出道路', RGB_CORRIDOR_CONFLICT:'黑边与路面结果冲突'};
const label = value => states[value] || value || '—';
let session, status, shown = '', ownerToken = null, manualEnabled = false, sending = false;
let rawUrl, overlayUrl, localStopEpoch = 0;
let lastDeviceError = '';
let targetUpdating = false;
let benchTrialActive = false;
let groundKeyCommandSent = false;
let manualCaptureUiSession = null;
const keys = new Set();
const drivingKeys = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'q', 'e']);

async function get(path) {
  const response = await fetch(path, {cache:'no-store'});
  if (!response.ok) throw new Error(`请求失败 (${response.status})`);
  return response.json();
}

async function op(name, args={}) {
  if (!session) session = await get('/api/session');
  const response = await fetch('/api/ops/'+name, {method:'POST', headers:{'Content-Type':'application/json',
    'X-R1-Session':session.token}, body:JSON.stringify(args), keepalive:name === 'stop'});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function note(id, text, error=false) {
  put(id, text);
  element(id).classList.toggle('error', error);
}

function action(id, name, args=()=>({}), onSuccess=()=>{}) {
  element(id).onclick = async () => {
    const panel = ['devices','connect','connectUsb','connectUsbVideo','disconnect','demo'].includes(id) ? 'deviceNote' : 'recordNote';
    try {
      const reply = await op(name, args());
      note(panel, '');
      onSuccess(reply);
    } catch (error) { note(panel, error.message, true); }
  };
}

async function frameBlob(kind, id) {
  const response = await fetch(`/api/frame?kind=${kind}&id=${id}`);
  return response.ok ? URL.createObjectURL(await response.blob()) : null;
}

async function showFrame(frame, vision) {
  const identity = frame ? `${frame.session}-${frame.frame_id}` : '';
  if (identity === shown) return;
  const [raw, overlay] = frame ? await Promise.all([frameBlob('raw', frame.frame_id),
    vision?.error ? null : frameBlob('overlay', frame.frame_id)]) : [null, null];
  if (rawUrl) URL.revokeObjectURL(rawUrl);
  if (overlayUrl) URL.revokeObjectURL(overlayUrl);
  rawUrl = raw;
  overlayUrl = overlay;
  for (const [id, url] of [['raw',raw],['overlay',overlay]]) {
    if (url) element(id).src = url;
    element(id).hidden = !url;
    element(id+'Empty').hidden = !!url;
  }
  element('raw').classList.toggle('rotated', frame?.pre_rotation_deg === 180);
  const camera = frame?.camera_frame_id == null ? '' :
    ` · 相机帧 ${frame.camera_frame_id} · 相机时钟 ${frame.camera_ticks_ms} ms`;
  put('frameId', frame ? `帧 ${frame.frame_id}${camera}${frame.pre_rotation_deg ? ' · 已转正' : ''}` : '等待图像');
  shown = identity;
}

function render(s) {
  const manualUsb = !!s.usb_manual_capture_mode && s.source?.kind === 'car_usb' &&
    s.connected && s.usb.motion_mux && !s.source.stationary;
  const actual = s.source?.kind === 'car_wifi' || (s.ground_check_mode && !s.source && s.usb.xyz) || manualUsb;
  const roadLive = actual || (s.source?.kind === 'car_usb' && s.usb.motion_mux && !s.source.stationary);
  if (s.usb_manual_capture_mode) {
    element('mode').value = 'manual';
    element('mode').disabled = true;
    element('y').value = '0';
    element('y').disabled = true;
    const identity = s.session || 'usb-manual-capture';
    if (manualCaptureUiSession !== identity && !manualEnabled) {
      element('x').value = element('z').value = '100';
      manualCaptureUiSession = identity;
    }
    const direction = s.manual_capture?.turn_direction;
    const forwardKeys = s.manual_capture?.allow_reverse ? '↑/↓ 前后' : '↑ 前进';
    put('keyboardHelp', `${forwardKeys}，${direction === 'right' ? '→ 右转' : direction === 'left' ? '← 左转' : '←/→ 转向'}；松键停车，空格急停。横移关闭；录制由你开始、暂停和保存。`);
  }
  put('source', s.source ? `${label(s.source.kind)}${s.connected?' · 已接收':' · 无新帧'}` : '未连接');
  element('source').dataset.live = s.connected ? '1' : '0';
  put('usb', s.usb.phase === 'connected' ? `${s.usb.port}${s.usb.xyz ? ' · XYZ1' : ''}${s.usb.motion_mux ? ' · 运动图控' : s.usb_video ? ' · 同线图控' : ''}` :
    s.usb.phase === 'fault' ? '连接故障' : s.usb.phase === 'connecting' ? '正在连接' : '未连接');
  element('connectUsb').disabled = !!s.usb_motion_mode;
  put('armed', s.motion.scope ? s.motion.scope.phase : '未授权');
  put('owner', s.motion.owner ? label(s.motion.owner) : '无');
  put('fps', num(s.host_receive_fps, s.source?.kind === 'offline_replay' ? ' · 回放' : ''));
  put('interval', num(s.host_interval_ms?.p95, ' ms'));
  put('processing', num(s.vision?.processing_ms, ' ms'));
  const captureBound = s.usb_capture_age_bound_ms == null ? '' : ` · 采集上界 ${num(s.usb_capture_age_bound_ms, ' ms')}`;
  put('age', s.frame ? `${num(s.frame_age_ms, ' ms')}${captureBound}${s.frame_fresh?'':' · 过期'}` : '—');
  const v = s.vision || {};
  const road = v.v10_real;
  put('road', !road && v.image_plane ? '像素双边 / 局部中心候选' :
    `${v.black_edges || v.two_tapes ? '双边可见' : '双边缺失'} / ${road ? '有中心线' : '未检出'}`);
  put('geometry', road ? `${num(1000*road.diagnostic_vehicle_lateral_m, ' mm')} / ${num(road.diagnostic_vehicle_yaw_rad, ' rad')}${v.calibration_sha256 ? '' : ' · 名义投影'}` : '—');
  put('signs', `HM ${label(v.signs?.HM?.direction)} / GS ${label(v.signs?.GS?.direction)}`);
  const tape = v.pixel_transverse;
  const arms = [v.inlet_arms?.left && '左内角', v.inlet_arms?.right && '右内角'].filter(Boolean);
  const junction = tape?.kind === 'paired_tape_ends' ? '入口短边' :
    tape ? `横带第 ${tape.row_px} 行` : v.junction?.row_px != null ? '疑似横带' : '';
  put('features', `${[junction,...arms].filter(Boolean).join(' · ') || '—'} / ${v.parking?.box ? '有停车框候选' : '—'}`);
  if (!targetUpdating) element('target').value = s.target;
  const follow = s.road_follow;
  put('navigation', follow ? `${label(follow.state)}${follow.junction_action ? ' · '+label(follow.junction_action) : ''}` :
    s.navigation ? `${label(s.navigation.target)} · ${label(s.navigation.state)}` : '—');
  put('faults', `${v.error || label(v.road_failure)} / ${s.counts.vision_overflow}`);
  const deviceError = s.stream_error || s.usb.error;
  if (deviceError || lastDeviceError) note('deviceNote', deviceError || '', !!deviceError);
  lastDeviceError = deviceError;
  const r = s.recording;
  const elapsed = r.started ? Math.max(0, Math.floor((Date.now()-Date.parse(r.started.host_utc))/1000)) : 0;
  put('recordState', `${label(r.state)}${r.state === 'idle' ? '' : ` · ${elapsed} 秒 · ${r.frames} 帧`}`);
  element('record').disabled = r.state !== 'idle';
  element('pause').disabled = r.state !== 'recording';
  element('resume').disabled = r.state !== 'paused';
  element('save').disabled = !['recording','paused'].includes(r.state);
  const manualPermission = s.motion.scope?.modes.includes('manual') ||
    (s.usb_manual_capture_mode && s.manual_capture?.permission_ready && ['recording','paused'].includes(r.state));
  element('claim').disabled = !actual || !manualPermission || element('mode').value !== 'manual';
  const benchTrial = s.bench_mode && s.motion.scope?.phase === 'bench_operator_stop';
  element('benchStopPanel').hidden = !benchTrial;
  element('benchStopTrial').disabled = !benchTrial || !!s.motion.owner || benchTrialActive;
  element('roadFollowPanel').hidden = !s.road_follow_mode;
  element('roadFollowStart').disabled = !roadLive || !s.road_follow_mode || s.motion.scope?.phase !== 'road_follow' ||
    !!s.motion.owner || r.state !== 'recording' || !s.frame_fresh ||
    follow?.state !== 'TRACK';
  if (!benchTrial) benchTrialActive = false;
  if (manualEnabled && (!s.motion.scope || (s.motion.owner && s.motion.owner !== 'manual'))) disableManual();
  if (!manualEnabled) put('claim','取得人工控制权');
  if (r.error) note('recordNote', r.error, true);
}

async function refresh() {
  try {
    status = await get('/api/status');
    render(status);
    await showFrame(status.frame, status.vision);
  } catch (error) { note('deviceNote', `本地服务状态不可用。${error.message}`, true); }
  finally { window.setTimeout(refresh, 170); }
}

function disableManual() {
  ++localStopEpoch;
  manualEnabled = false;
  ownerToken = null;
  groundKeyCommandSent = false;
  keys.clear();
}

async function stop() {
  disableManual();
  try { await op('stop'); note('controlNote', '已提交停车请求'); }
  catch (error) { note('controlNote', error.message, true); }
}

function manualVector() {
  return [(keys.has('ArrowUp')-keys.has('ArrowDown'))*+element('x').value/100,
    (keys.has('q')-keys.has('e'))*+element('y').value/100,
    (keys.has('ArrowLeft')-keys.has('ArrowRight'))*+element('z').value/100];
}

async function manualTick() {
  if (!manualEnabled || sending || !status?.motion.scope || !document.hasFocus()) return;
  sending = true;
  const epoch = localStopEpoch;
  let token = ownerToken;
  const oneShot = status.motion.scope.phase === 'ground_check_manual';
  try {
    if (manualVector().some(Boolean) && !token) token = (await op('claim', {owner:'manual'})).control_token;
    if (!token) return;
    if (epoch !== localStopEpoch || !manualEnabled || !document.hasFocus()) {
      await op('release', {token});
      return;
    }
    const unit = manualVector();
    if (!unit.some(Boolean)) {
      ownerToken = null;
      groundKeyCommandSent = false;
      await op('release', {token});
      return;
    }
    if (oneShot && groundKeyCommandSent) return;
    ownerToken = token;
    const norm = Math.max(1, Math.hypot(...unit));
    const speeds = unit.map((v,i)=>v/norm*status.motion.scope.max_si[i]);
    if (oneShot) groundKeyCommandSent = true;
    const input = status.usb_manual_capture_mode ? {keys:[...keys], input_source:'keyboard'} : {};
    await op('motion',{token,speeds,duration:Math.min(oneShot ? .75 : .22,status.motion.scope.maximum_action_s), ...input});
  } catch (error) {
    if (epoch === localStopEpoch) disableManual();
    if (token) await op('release', {token}).catch(() => {});
    note('controlNote', error.message, true);
  }
  finally { sending = false; }
}

action('devices','devices',undefined, rows=>note('deviceNote',rows.length ? rows.map(d=>`${d.com} · ${d.vid_pid}`).join(', ') : '未识别到小车 USB 设备'));
action('connect','connect',()=>({url:element('url').value.trim()}));
action('connectUsbVideo','connect',()=>({usb_video:true,site_confirmed:element('safeSite').checked,
  motors_isolated:element('usbIsolated').checked}));
action('connectUsb','usb-connect',()=>({site_confirmed:element('safeSite').checked,xyz:element('xyz').checked}));
action('disconnect','disconnect');
action('demo','demo');
action('record','record-start',()=>({name:element('name').value,station:element('station').value,notes:element('notes').value}));
action('pause','record-pause');
action('resume','record-resume');
action('save','record-stop',undefined,result=>note('recordNote',`已保存 ${result.metrics.stored_frames} 帧。${result.path}`));
action('folder','open-recording-folder');
element('stop').onclick = stop;
element('roadFollowStart').onclick = async event => {
  event.currentTarget.disabled = true;
  try {
    await op('road-follow-start');
    note('roadFollowNote', '等待启动后的首张实拍新帧');
  } catch (error) { note('roadFollowNote', error.message, true); }
};
element('benchStopTrial').onclick = async event => {
  event.currentTarget.blur();
  event.currentTarget.disabled = true;
  benchTrialActive = true;
  try {
    await op('bench-stop-trial');
    note('benchStopNote', '点动已提交。请按空格或点「停止运动」。');
  } catch (error) {
    benchTrialActive = false;
    note('benchStopNote', error.message, true);
  }
};
element('claim').onclick = async () => {
  if (manualEnabled || sending) return;
  const epoch = localStopEpoch;
  sending = true;
  try {
    if (status?.usb_manual_capture_mode && !status.motion.scope) {
      await op('manual-enable');
      if (epoch !== localStopEpoch || !document.hasFocus()) {
        await op('stop');
        return;
      }
      status = await get('/api/status');
    }
    const token = (await op('claim', {owner:'manual'})).control_token;
    if (epoch !== localStopEpoch || !document.hasFocus()) {
      await op('release', {token});
      return;
    }
    ownerToken = token;
    manualEnabled = true;
    put('claim','已启用按键');
    note('controlNote','按键发送获准动作，松开停车');
  } catch (error) { note('controlNote',error.message,true); }
  finally { sending = false; }
};
element('target').onchange = async event => {
  const select = event.currentTarget;
  targetUpdating = select.disabled = true;
  try { await op('target', {target:select.value}); }
  catch (error) { note('recordNote', error.message, true); }
  finally { targetUpdating = select.disabled = false; }
};
element('mode').onchange = () => { if (manualEnabled) stop(); };
window.addEventListener('keydown', event => {
  if (event.code === 'Space' && (manualEnabled || !['TEXTAREA','INPUT','SELECT'].includes(event.target.tagName))) {
    event.preventDefault();
    if (!event.repeat) stop();
    return;
  }
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (!manualEnabled || !drivingKeys.has(key)) return;
  event.preventDefault();
  if (status?.usb_manual_capture_mode) {
    const direction = status.manual_capture?.turn_direction;
    if (['q', 'e'].includes(key) || (key === 'ArrowDown' && !status.manual_capture?.allow_reverse) ||
        (direction === 'left' && key === 'ArrowRight') || (direction === 'right' && key === 'ArrowLeft')) {
      note('controlNote', '该方向不在本次人工采景范围内');
      return;
    }
  }
  keys.add(key);
  if (!event.repeat) manualTick();
});
window.addEventListener('keyup', event => {
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (keys.delete(key)) manualTick();
});
window.addEventListener('blur',()=>{if(manualEnabled || ownerToken || benchTrialActive) stop();});
window.addEventListener('focusin',event=>{if(manualEnabled && ['TEXTAREA','INPUT','SELECT'].includes(event.target.tagName)) stop();});
window.addEventListener('pagehide',()=>{if(manualEnabled || ownerToken || benchTrialActive) stop();});
window.setInterval(manualTick,65);
refresh();
