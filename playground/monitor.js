import {meshStream} from './stream.js';
import {startFilterControls} from './filter-controls.js';
import {parameters} from './diff-ik.js';

const el = id => document.getElementById(id);
const calibrate = el('calibrate');
const leaveCalibration = el('leave-calibration');
const tuning = el('tuning');
const feed = el('feed');
const disparity = el('disparity');
const workspaceGain = el('workspaceGain');
const [, initialGain, minGain, maxGain, gainStep] = parameters.workspaceGain;
Object.assign(workspaceGain, {min: minGain, max: maxGain, step: gainStep, defaultValue: initialGain});
const gainReadout = document.querySelector('output[for="workspaceGain"]');
workspaceGain.oninput = () => { gainReadout.value = workspaceGain.value + ' ×'; };
workspaceGain.oninput();
const steps = {
  center: ['1 / 2', 'Center your palm', 'Center your hand flat, palm down, then press Space.'],
  palm: ['2 / 3', 'Hold your palm down', 'Relax your fingers and hold briefly.'],
  forward: ['2 / 2', 'Move forward', 'Move forward, then press Space.'],
};
let revision = 0, etag = '', imageUrl, lastImage = 0;
let calibrationOpen = location.pathname === '/calibrate';
leaveCalibration.hidden = !calibrationOpen;

function returnToWorkspace(message = '') {
  captureError = '';
  calibrationOpen = false;
  el('guide').hidden = leaveCalibration.hidden = true;
  el('calibration-result').textContent = message;
  el('calibration-result').hidden = !message;
  if (location.pathname === '/calibrate') {
    history.replaceState(history.state, '', '/playground' + location.search + location.hash);
  }
  document.querySelector('[role=tab][aria-selected=true]').focus();
}

function guide(state) {
  const step = steps[state.stage];
  const pitch = Number.isFinite(state.pitch_deg)
    ? (state.pitch_deg > 0 ? '+' : '') + state.pitch_deg.toFixed(1) + '°' : '';
  const source = state.pitch_source === 'stroke' ? 'stroke' : 'phone';
  el('pitch').textContent = pitch ? pitch + ' (' + source + ')' : '—';
  if (calibrationOpen && state.stage === 'ready') {
    returnToWorkspace('Workspace calibrated.');
  } else if (calibrationOpen && state.stage === 'idle' && !el('guide').hidden) {
    returnToWorkspace();
  }
  if (state.stage !== 'ready') el('calibration-result').hidden = true;
  const guiding = Boolean(calibrationOpen && step);
  el('guide').hidden = !guiding;
  calibrate.firstChild.textContent = guiding ? 'Restart ' : state.stage === 'ready' ? 'Recalibrate ' : 'Calibrate ';
  calibrate.title = guiding ? 'Restart workspace calibration (C)' : 'Start workspace calibration (C)';
  if (!guiding) return;
  el('step-count').textContent = step[0];
  el('step').textContent = step[1];
  el('instruction').textContent = state.message || step[2];
  const readings = [];
  if (Number.isFinite(state.depth_mm)) readings.push((state.depth_mm / 10).toFixed(1) + ' cm to rig');
  if (Number.isFinite(state.palm_tilt_deg)) readings.push(Math.round(state.palm_tilt_deg) + '° tilt');
  if (Number.isFinite(state.travel_mm)) readings.push((state.travel_mm / 10).toFixed(1) + ' cm stroke');
  if (state.stage === 'forward' && pitch) readings.push(pitch + ' camera pitch (' + source + ')');
  el('readings').textContent = readings.join(' · ');
  el('retry').hidden = !state.retry_reason;
  el('retry').textContent = state.retry_reason || '';
  el('capture').dataset.stage = state.stage;
  if (captureError) { el('retry').hidden = false; el('retry').textContent = captureError; }
}

function warn(message) {
  el('warning').hidden = !message;
  if (el('warning').textContent !== message) el('warning').textContent = message;
  const waiting = el('waiting');
  const cameraMessage = message || 'Waiting for camera';
  if (!waiting.hidden && waiting.textContent !== cameraMessage) waiting.textContent = cameraMessage;
}

function diagnostics(info = {}) {
  for (const [id, value, unit] of [
    ['camera-fps', info.incoming_camera_fps, 'fps'], ['control-rate', info.fit_control_hz, 'Hz'],
    ['fit', info.mean_error_mm, 'mm'], ['rtt', info.usb_rtt_ms, 'ms'], ['latency', info.capture_to_pose_ms, 'ms'],
  ]) {
    el(id).textContent = Number.isFinite(value) ? value.toFixed(1) + ' ' + unit : '—';
  }
  const held = Number.isFinite(info.held_depth_mm);
  const depth = held ? info.held_depth_mm : info.palm_depth_mm;
  el('depth').textContent = Number.isFinite(depth) ? (held ? 'Last depth ' : 'Depth ') + Math.round(depth) + ' mm' : '';
  warn(info.warning || '');
}

function noCamera(message) {
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = null;
  feed.removeAttribute('src');
  feed.hidden = true;
  feed.parentElement.classList.remove('live');
  el('waiting').hidden = false;
  diagnostics({warning: message});
}

let calibrationError = '';
calibrate.onclick = async () => {
  ++revision;
  calibrate.disabled = leaveCalibration.disabled = true;
  calibrationError = '';
  tuning.open = false;
  try {
    const response = await fetch('/calibration/start', {method: 'POST', signal: AbortSignal.timeout(3000)});
    if (!response.ok) throw Error();
    calibrationOpen = true;
    leaveCalibration.hidden = false;
    el('calibration-result').hidden = true;
    guide(await response.json());
    noCamera('');
    etag = '';
  } catch {
    calibrationError = 'Could not start calibration. Try again.';
    warn(calibrationError);
  } finally {
    calibrate.disabled = leaveCalibration.disabled = false;
    if (calibrationOpen && !el('guide').hidden) leaveCalibration.focus();
  }
};

leaveCalibration.onclick = async () => {
  const active = !el('guide').hidden;
  ++revision;
  returnToWorkspace();
  if (!active) return;
  calibrate.disabled = true;
  calibrationError = '';
  try {
    const response = await fetch('/calibration/cancel', {method: 'POST', signal: AbortSignal.timeout(3000)});
    if (!response.ok) throw Error();
    const state = await response.json();
    guide(state);
    if (state.stage === 'ready') {
      el('calibration-result').textContent = state.message;
      el('calibration-result').hidden = false;
    }
    etag = '';
  } catch {
    calibrationError = 'Back in workspace. The tracker could not confirm cancellation.';
    warn(calibrationError);
  } finally {
    calibrate.disabled = false;
  }
};

let captureError = '';
el('capture').onclick = async () => {
  const button = el('capture');
  if (button.disabled || !calibrationOpen) return;
  ++revision;
  button.disabled = true;
  captureError = '';
  try {
    const response = await fetch('/calibration/capture', {method: 'POST',
      headers: {'X-Capture-Stage': button.dataset.stage}, signal: AbortSignal.timeout(3000)});
    if (!response.ok) throw Error(response.status === 409 ? await response.text() : 'Capture failed. Try again.');
    ++revision;
    guide(await response.json());
  } catch (error) {
    captureError = error.message;
    el('retry').hidden = false;
    el('retry').textContent = captureError;
  } finally { button.disabled = false; }
};

disparity.onchange = () => { ++revision; etag = ''; };
document.addEventListener('pointerdown', event => {
  if (!tuning.contains(event.target)) tuning.open = false;
});
document.addEventListener('keydown', event => {
  if (event.code === 'Space' && !el('guide').hidden) {
    event.preventDefault();
    if (!event.repeat) el('capture').click();
    return;
  }
  if (event.key === 'Escape' && tuning.open) {
    tuning.open = false;
    tuning.querySelector('summary').focus();
  } else if (event.key === 'Escape' && calibrationOpen) {
    event.preventDefault();
    leaveCalibration.click();
  }
  if (event.defaultPrevented || event.repeat || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.isContentEditable || event.target.closest('input, select, textarea')) return;
  if (event.key.toLowerCase() === 'c') {
    event.preventDefault();
    if (!calibrate.disabled) calibrate.click();
  }
});

async function watchCamera() {
  for (;;) {
    const id = revision;
    try {
      const response = await fetch('/camera.jpg' + (disparity.checked ? '?disparity' : ''), {
        headers: {'If-None-Match': etag}, cache: 'no-store', signal: AbortSignal.timeout(2400),
      });
      if (![200, 204, 304].includes(response.status)) throw Error();
      const blob = response.status === 200 ? await response.blob() : null;
      if (id === revision && !calibrate.disabled) {
        const state = JSON.parse(response.headers.get('X-Calibration'));
        if (blob) {
          const info = JSON.parse(response.headers.get('X-Tracking'));
          if (imageUrl) URL.revokeObjectURL(imageUrl);
          feed.src = imageUrl = URL.createObjectURL(blob);
          feed.hidden = false;
          feed.parentElement.classList.add('live');
          el('waiting').hidden = true;
          etag = response.headers.get('ETag');
          lastImage = performance.now();
          diagnostics(info);
          guide(state);
        } else if (response.status === 204 || performance.now() - lastImage > 1500) {
          noCamera('Waiting for a fresh frame');
          guide(state);
        } else {
          guide(state);
        }
        if (calibrationError) warn(calibrationError);
      }
    } catch {
      if (id === revision && !calibrate.disabled) {
        etag = '';
        noCamera(calibrationError || 'Tracker disconnected');
      }
    }
    await new Promise(resolve => setTimeout(resolve, 80));
  }
}

watchCamera();
startFilterControls().catch(() => { el('filter-error').textContent = 'Filter controls unavailable. Reload to reconnect.'; });
if (location.pathname === '/calibrate') calibrate.focus();

const tabs = [...document.querySelectorAll('[role=tab]')];
const scenes = new Map();
let engine, session, current;

async function loadScene(name) {
  engine ??= import('./mujoco.js').then(module => module.default()).catch(error => {
    engine = null;
    throw error;
  });
  const module = name === 'arm' ? import('./arm-view.js') : import('./app.js');
  const [mj, view] = await Promise.all([engine, module]);
  if (name === 'arm') {
    const response = await fetch('/playground/arm-controls');
    if (!response.ok) throw new Error('Arm controls unavailable');
    const template = new DOMParser().parseFromString(await response.text(), 'text/html');
    el('arm-controls').replaceChildren(...template.querySelector('aside').children);
  }
  return view.start(mj, el(name + '-panel').querySelector('canvas'), workspaceGain);
}

async function follow(scene, signal) {
  while (!signal.aborted) {
    try {
      for await (const packet of meshStream(scene.endpoint, signal)) {
        if (!signal.aborted) scene.observe(packet);
      }
    } catch {
      if (signal.aborted) return;
      scene.disconnected();
      await new Promise(resolve => setTimeout(resolve, 300));
    }
  }
}

async function selectScene(name) {
  session?.abort();
  current?.setActive(false);
  current = null;
  session = new AbortController();
  const {signal} = session;
  for (const tab of tabs) {
    const selected = tab.id === name + '-tab';
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    el(tab.getAttribute('aria-controls')).hidden = !selected;
  }
  tuning.open = false;
  el('arm-tools').hidden = el('arm-controls').hidden = true;
  el('profile-tools').hidden = name !== 'hand';
  el('notice').hidden = false;
  el('message').textContent = name === 'arm' ? 'Opening robot arm…' : 'Opening hand view…';
  el('detail').textContent = el('metrics').textContent = '';
  el('status').classList.remove('live');
  el('status').textContent = 'Starting renderer';
  try {
    if (!scenes.has(name)) {
      scenes.set(name, loadScene(name).catch(error => { scenes.delete(name); throw error; }));
    }
    const scene = await scenes.get(name);
    if (signal.aborted) return;
    current = scene;
    el('notice').hidden = true;
    el('arm-tools').hidden = false;
    el('arm-controls').hidden = el('gripper').hidden = name !== 'arm';
    el('reset-blocks').disabled = false;
    el('reset-blocks').onclick = scene.resetBlocks;
    scene.setActive(true);
    follow(scene, signal);
  } catch (error) {
    if (signal.aborted) return;
    el('message').textContent = 'Couldn’t open the 3D view';
    el('detail').textContent = error.message;
    el('status').textContent = 'Renderer unavailable';
    console.error(error);
  }
}

const routeScene = () => location.pathname === '/playground/arm' ? 'arm' : 'hand';
function openTab(tab) {
  const name = tab.id === 'arm-tab' ? 'arm' : 'hand';
  if (name === routeScene() && current) return;
  if (name !== routeScene()) {
    history.pushState(null, '', (name === 'arm' ? '/playground/arm' : '/playground') + location.search);
  }
  selectScene(name);
}
for (const tab of tabs) {
  tab.onclick = () => openTab(tab);
  tab.onkeydown = event => {
    let next;
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') next = tabs.find(other => other !== tab);
    else if (event.key === 'Home') next = tabs[0];
    else if (event.key === 'End') next = tabs.at(-1);
    else return;
    event.preventDefault();
    next.focus();
    openTab(next);
  };
}
el('reset').onclick = () => current?.resetView();
window.addEventListener('popstate', () => selectScene(routeScene()));
selectScene(routeScene());
