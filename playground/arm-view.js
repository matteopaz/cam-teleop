import * as THREE from 'three';
import {OrbitControls} from './OrbitControls.js';
import loadMujoco from './mujoco.js';
import {meshStream} from './stream.js';
import {synchronize} from './profile.js';
import {ArmIK, defaults, parameters, palmInWorld, rotationError, rotationFromRows} from './diff-ik.js';

function tuning(settings) {
  const sliders = document.querySelector('#sliders');
  const widgets = [];
  for (const [title, keys] of [
    ['Pose tracking', ['positionGain', 'rotationGain', 'rotationScale', 'reach', 'feedforward']],
    ['Posture and limits', ['damping', 'posture', 'speed']],
    ['Timing', ['rate', 'timeout']],
  ]) {
    const group = document.createElement('fieldset');
    const legend = document.createElement('legend');
    legend.textContent = title;
    group.append(legend);
    for (const key of keys) {
      const [caption, , min, max, step, units] = parameters[key];
      const input = document.createElement('input'), label = document.createElement('label');
      const value = document.createElement('output');
      Object.assign(input, {id: key, type: 'range', min, max, step});
      label.className = 'range';
      label.htmlFor = key;
      value.setAttribute('for', key);
      label.append(caption, value);
      const show = () => {
        input.value = settings[key];
        value.textContent = input.value + ' ' + units;
      };
      input.oninput = () => { settings[key] = input.valueAsNumber; show(); };
      widgets.push(show);
      show();
      group.append(label, input);
    }
    sliders.append(group);
  }
  const strict = document.querySelector('#strict');
  strict.onchange = () => { settings.strict = strict.checked; };
  document.querySelector('#defaults').onclick = () => {
    Object.assign(settings, defaults, {strict: true});
    strict.checked = true;
    widgets.forEach(show => show());
  };
}

function robotMeshes(scene, mj, model) {
  const meshes = [];
  const types = mj.mjtGeom;
  for (let i = 0; i < model.ngeom; i++) {
    const [r, s, t] = model.geom_size.subarray(i*3, i*3+3);
    const type = model.geom_type[i];
    let geometry;
    if (type === types.mjGEOM_CAPSULE.value) geometry = new THREE.CapsuleGeometry(r, 2*s, 8, 24);
    else if (type === types.mjGEOM_CYLINDER.value) geometry = new THREE.CylinderGeometry(r, r, 2*s, 36);
    else geometry = new THREE.BoxGeometry(2*r, 2*s, 2*t);
    if (type !== types.mjGEOM_BOX.value) geometry.rotateX(Math.PI/2);
    const color = new THREE.Color().fromArray(model.geom_rgba, 4*i);
    const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({color, roughness: 0.45, metalness: 0.2}));
    meshes.push(mesh);
    scene.add(mesh);
  }
  return meshes;
}

export async function start() {
  const [mj, xml, clock] = await Promise.all([loadMujoco(),
    fetch('/playground/iiwa.xml').then(r => { if (!r.ok) throw new Error('Arm model unavailable'); return r.text(); }),
    synchronize()]);
  const arm = new ArmIK(mj, xml);
  const settings = {...defaults, strict: true};
  tuning(settings);
  const canvas = document.querySelector('canvas');
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x151c20);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
  camera.up.set(0, 0, 1);
  camera.position.set(1.25, -1.8, 1.28);
  const orbit = new OrbitControls(camera, canvas);
  orbit.target.set(.22, 0, .41);
  orbit.update();
  const grid = new THREE.GridHelper(3, 30, 0x536765, 0x344245);
  grid.rotation.x = Math.PI/2;
  scene.add(grid, new THREE.HemisphereLight(0xf9f8ec, 0x8299ad, 1.7));
  const key = new THREE.DirectionalLight(0xffead4, 2.5);
  key.position.set(-1,-2,3);
  scene.add(key);
  const meshes = robotMeshes(scene, mj, arm.model);
  const targetFrame = new THREE.AxesHelper(.095);
  const actualFrame = new THREE.AxesHelper(.05);
  scene.add(targetFrame, actualFrame);
  const source = document.querySelector('#source');
  const status = document.querySelector('#status'), metrics = document.querySelector('#metrics');
  const home = arm.pose();
  let goal = null, anchor = null, previous = null, velocity = null, lastCapture = -Infinity;
  let velocityUntil = -Infinity, message = 'Waiting for a supported hand pose';

  function hold(text) {
    goal = anchor = previous = velocity = null;
    lastCapture = -Infinity;
    message = text;
  }
  function testReach() {
    goal = {position: home.position.clone().add(new THREE.Vector3(-.11,.16,.06)),
      orientation: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,0,1), .35).multiply(home.orientation)};
    message = 'Test reach';
  }
  function reset() {
    hold('Waiting for a supported hand pose');
    arm.reset();
    if (source.value === 'reach') testReach();
  }
  source.onchange = () => {
    reset();
    document.querySelector('#hint').textContent = source.value === 'reach'
      ? 'Reset the arm to repeat the same reach with your current settings.'
      : 'Move your palm to move the target. Drag the view to orbit.';
  };
  document.querySelector('#reset-arm').onclick = reset;
  document.addEventListener('visibilitychange', () => {
    if (source.value === 'hand') hold('Waiting for a fresh hand pose');
  });

  function observe(packet) {
    if (source.value !== 'hand' || document.hidden) return;
    const now = performance.now(), capture = packet.capture_host_ms - clock.offset;
    if (packet.status !== 'tracking' || !Number.isFinite(capture) || now - capture > settings.timeout) {
      hold(packet.status === 'weak' ? 'Holding · weak stereo fit' : 'Holding · waiting for a fresh hand pose');
      return;
    }
    const hand = palmInWorld(packet);
    const frame = packet.frame + '/' + packet.generation;
    if (!anchor || anchor.frame !== frame || now - lastCapture > settings.timeout ||
        packet.sample_ms <= previous.sample_ms) {
      anchor = {frame, hand, tool: arm.pose()};
      previous = velocity = null;
    }
    goal = {position: hand.position.clone().sub(anchor.hand.position).multiplyScalar(settings.reach).add(anchor.tool.position),
      orientation: hand.orientation.clone().multiply(anchor.hand.orientation.clone().invert()).multiply(anchor.tool.orientation)};
    if (previous) {
      const span = packet.sample_ms - previous.sample_ms;
      velocity = {linear: hand.position.clone().sub(previous.position).multiplyScalar(1000 * settings.reach / span),
        angular: rotationError(hand.orientation, previous.orientation).multiplyScalar(1000 / span)};
      velocityUntil = now + span;
    }
    previous = {...hand, sample_ms: packet.sample_ms};
    lastCapture = capture;
    message = packet.frame === 'camera' ? 'Tracking hand · camera frame' : 'Tracking hand · calibrated frame';
  }

  let lastTick = performance.now();
  function tick() {
    const now = performance.now(), period = 1000 / settings.rate;
    if (source.value === 'hand' && goal && now - lastCapture > settings.timeout) hold('Holding · stale hand pose');
    if (goal && !document.hidden && now > lastTick) {
      try {
        arm.step(goal, settings, Math.min(now - lastTick, period) / 1000, now < velocityUntil ? velocity : null);
      } catch (error) { hold(error.message); }
    }
    lastTick = now;
    setTimeout(tick, Math.max(0, period - (performance.now() - now)));
  }
  tick();
  new ResizeObserver(() => {
    const {width,height} = canvas.getBoundingClientRect();
    if (!height || !width) return;
    renderer.setSize(width, height, false);
    camera.aspect = width/height;
    camera.updateProjectionMatrix();
  }).observe(canvas);
  renderer.setAnimationLoop(() => {
    const {geom_xpos: pos, geom_xmat: rot} = arm.data;
    meshes.forEach((mesh, i) => {
      mesh.position.fromArray(pos, 3*i);
      mesh.quaternion.copy(rotationFromRows(rot.subarray(9*i, 9*i+9)));
    });
    const tool = arm.pose();
    actualFrame.position.copy(tool.position);
    actualFrame.quaternion.copy(tool.orientation);
    targetFrame.visible = Boolean(goal);
    let tracking = '';
    if (goal) {
      targetFrame.position.copy(goal.position);
      targetFrame.quaternion.copy(goal.orientation);
      tracking = (1000 * tool.position.distanceTo(goal.position)).toFixed(1) + ' mm · ' +
        THREE.MathUtils.radToDeg(tool.orientation.angleTo(goal.orientation)).toFixed(1) + '° error · ';
    }
    status.textContent = message;
    metrics.textContent = tracking + 'w = ' + arm.volume.toFixed(4);
    renderer.render(scene, camera);
  });

  for (;;) {
    try {
      for await (const packet of meshStream('/playground/arm-targets')) observe(packet);
    } catch {
      if (source.value === 'hand') hold('Holding · tracker disconnected');
      await new Promise(resolve => setTimeout(resolve, 300));
    }
  }
}
