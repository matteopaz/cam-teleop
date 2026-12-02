import * as THREE from 'three';
import {OrbitControls} from './OrbitControls.js';
import {synchronize} from './profile.js';
import {ArmIK, loadPandaModel, defaults, parameters, palmInWorld, calibratedTarget, advanceHandTarget, clampTableTarget, rotationError, rotationFromRows} from './diff-ik.js';

function tuning(settings, workspaceGain) {
  const sliders = document.querySelector('#sliders');
  const widgets = [];
  function addSlider(key, container) {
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
    container.append(label, input);
  }
  for (const [title, keys] of [
    ['Hand mapping', ['wristGain']],
    ['Pose tracking', ['positionGain', 'rotationGain', 'rotationScale', 'feedforward']],
    ['Posture and limits', ['damping', 'posture', 'speed', 'acceleration']],
    ['Timing', ['rate', 'timeout']],
  ]) {
    const group = document.createElement('fieldset');
    const legend = document.createElement('legend');
    legend.textContent = title;
    group.append(legend);
    for (const key of keys) addSlider(key, group);
    sliders.append(group);
  }
  const strict = document.querySelector('#strict');
  strict.onchange = () => { settings.strict = strict.checked; };
  document.querySelector('#defaults').onclick = () => {
    Object.assign(settings, defaults, {strict: true});
    workspaceGain.value = workspaceGain.defaultValue;
    workspaceGain.dispatchEvent(new Event('input'));
    strict.checked = true;
    widgets.forEach(show => show());
  };
}

function robotMeshes(scene, model) {
  const meshes = [];
  const geometryCache = new Map(), materialCache = new Map();
  const {mesh_face: faces, mesh_facenormal: faceNormals, mesh_vert: vertices, mesh_normal: normals} = model;
  for (let geom = 0; geom < model.ngeom; geom++) {
    if (model.geom_group[geom] !== 2) continue; // Only authored visual meshes.
    const id = model.geom_dataid[geom], mat = model.geom_matid[geom];
    if (!geometryCache.has(id)) {
      const first = model.mesh_faceadr[id] * 3, count = model.mesh_facenum[id] * 3;
      const positions = new Float32Array(count * 3), shading = new Float32Array(count * 3);
      const vertexBase = model.mesh_vertadr[id], normalBase = model.mesh_normaladr[id];
      for (let j = 0; j < count; j++) {
        const v = (vertexBase + faces[first+j]) * 3, n = (normalBase + faceNormals[first+j]) * 3;
        positions.set(vertices.subarray(v, v+3), j*3);
        shading.set(normals.subarray(n, n+3), j*3);
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setAttribute('normal', new THREE.BufferAttribute(shading, 3));
      geometryCache.set(id, geometry);
    }
    if (!materialCache.has(mat)) {
      const color = new THREE.Color().fromArray(model.mat_rgba, mat*4).convertSRGBToLinear();
      materialCache.set(mat, new THREE.MeshStandardMaterial({color, roughness: .5, metalness: .12}));
    }
    const mesh = new THREE.Mesh(geometryCache.get(id), materialCache.get(mat));
    mesh.castShadow = true;
    meshes.push({geom, mesh});
    scene.add(mesh);
  }
  return meshes;
}

export function addTabletop(scene, arm, meshes, canvas, camera, orbit) {
  const {model, data} = arm;
  const blocks = [];
  for (let geom = 0; geom < model.ngeom; geom++) {
    if (model.geom_group[geom] !== 1) continue;
    const size = model.geom_size.subarray(geom * 3, geom * 3 + 3);
    const color = new THREE.Color().fromArray(model.geom_rgba, geom * 4).convertSRGBToLinear();
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size.map(s => s * 2)),
      new THREE.MeshStandardMaterial({color, roughness: .78}));
    mesh.castShadow = mesh.receiveShadow = true;
    scene.add(mesh);
    meshes.push({geom, mesh});
    const body = model.geom_bodyid[geom];
    if (model.body_dofnum[body] === 6) {
      mesh.userData.body = body;
      blocks.push(mesh);
    }
  }

  const ray = new THREE.Raycaster(), pointer = new THREE.Vector2();
  const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1));
  const target = new THREE.Vector3(), offset = new THREE.Vector3(), hit = new THREE.Vector3();
  let grabbed = null;
  function aim(event) {
    const rect = canvas.getBoundingClientRect();
    pointer.set((event.clientX - rect.left) / rect.width * 2 - 1, 1 - (event.clientY - rect.top) / rect.height * 2);
    ray.setFromCamera(pointer, camera);
  }
  function release() {
    if (!grabbed) return;
    const {body, pointerId} = grabbed;
    grabbed = null;
    data.xfrc_applied.fill(0, 6 * body, 6 * body + 6);
    if (canvas.hasPointerCapture(pointerId)) canvas.releasePointerCapture(pointerId);
    orbit.enabled = true;
    canvas.style.cursor = '';
  }
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || !event.isPrimary || grabbed) return;
    aim(event);
    const block = ray.intersectObjects(blocks, false)[0]?.object;
    if (!block) return;
    target.copy(block.position);
    target.z += .11;
    // Keep the block under the same screen point even in a low orbit.
    plane.constant = -(block.position.z + scene.position.z);
    if (!ray.ray.intersectPlane(plane, hit)) return;
    offset.copy(target).sub(scene.worldToLocal(hit));
    grabbed = {body: block.userData.body, pointerId: event.pointerId};
    event.stopImmediatePropagation();
    event.preventDefault();
    orbit.enabled = false;
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = 'grabbing';
  }, true);
  canvas.addEventListener('pointermove', event => {
    aim(event);
    if (!grabbed) {
      if (!event.buttons) canvas.style.cursor = ray.intersectObjects(blocks, false).length ? 'grab' : '';
      return;
    }
    if (grabbed.pointerId !== event.pointerId || !ray.ray.intersectPlane(plane, hit)) return;
    target.copy(scene.worldToLocal(hit)).add(offset);
    target.x = THREE.MathUtils.clamp(target.x, -1.4, 1.4);
    target.y = THREE.MathUtils.clamp(target.y, -1.4, 1.4);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(type, event => { if (grabbed?.pointerId === event.pointerId) release(); });
  }
  return {release, pull() {
    if (!grabbed) return;
    const {body} = grabbed, v = model.body_dofadr[body];
    // A damped spring pulls at the center of mass, leaving contacts to MuJoCo.
    for (let i = 0; i < 3; i++) {
      const error = target.getComponent(i) - data.xipos[3 * body + i];
      const accel = 225 * error - 23 * data.qvel[v + i] - model.opt.gravity[i];
      data.xfrc_applied[6 * body + i] = model.body_mass[body] * THREE.MathUtils.clamp(accel, -40, 40);
    }
  }};
}

async function pandaBytes() {
  const response = await fetch('/playground/panda.mjb.gz');
  if (!response.ok) throw new Error('Panda model unavailable');
  const decompressed = response.body.pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(decompressed).arrayBuffer());
}

let world;
export function tabletopWorld(mj) {
  world ??= pandaBytes().then(bytes => new ArmIK(mj, loadPandaModel(mj, bytes))).catch(error => {
    world = null;
    throw error;
  });
  return world;
}
export function syncMeshes(data, meshes) {
  const {geom_xpos: pos, geom_xmat: rot} = data;
  for (const {mesh, geom} of meshes) {
    mesh.position.fromArray(pos, 3 * geom);
    mesh.quaternion.copy(rotationFromRows(rot.subarray(9 * geom, 9 * geom + 9)));
  }
}

export async function start(mj, canvas, workspaceGain) {
  const [arm, clock] = await Promise.all([tabletopWorld(mj), synchronize()]);
  const settings = {...defaults, strict: true};
  tuning(settings, workspaceGain);
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x151c20);
  scene.fog = new THREE.Fog(0x151c20, 2.5, 6);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
  camera.up.set(0, 0, 1);
  camera.position.set(-.40, 0, 1.65);
  const orbit = new OrbitControls(camera, canvas);
  orbit.target.set(.48, 0, .34);
  orbit.update();
  orbit.saveState();
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(10, 10),
    new THREE.MeshStandardMaterial({color: 0x252e31, roughness: 1}));
  floor.receiveShadow = true;
  floor.position.z = -.002;
  scene.add(floor);
  const grid = new THREE.GridHelper(3, 30, 0x536765, 0x344245);
  grid.rotation.x = Math.PI/2;
  scene.add(grid, new THREE.HemisphereLight(0xf9f8ec, 0x8299ad, 1.7));
  const key = new THREE.DirectionalLight(0xffead4, 2.5);
  key.position.set(1,-1.4,2.6);
  key.target.position.set(.3,0,.2);
  key.castShadow = true;
  Object.assign(key.shadow.camera, {left: -1.2, right: 1.2, top: 1.2, bottom: -1.2, near: .1, far: 6});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.normalBias = .0015;
  scene.add(key, key.target);
  const meshes = robotMeshes(scene, arm.model);
  const tabletop = addTabletop(scene, arm, meshes, canvas, camera, orbit);
  const targetFrame = new THREE.AxesHelper(.095);
  const actualFrame = new THREE.AxesHelper(.05);
  scene.add(targetFrame, actualFrame);
  const source = document.querySelector('#source');
  const status = document.querySelector('#status'), metrics = document.querySelector('#metrics');
  const home = arm.pose();
  // Near edge of the Panda table, with 30% of its height as clearance.
  const zero = {position: new THREE.Vector3(.53 - .245, 0, .32 * 1.3), orientation: home.orientation};
  const jointHome = {joints: arm.model.key_qpos.slice(0, 7)};
  let recentering = false, recenterPending = false, centeredFrame = null;
  let goal = null, anchor = null, previous = null, velocity = null, lastReceived = -Infinity;
  let velocityUntil = -Infinity, message = 'Waiting for a fresh hand pose';
  let active = false, timer;
  const gripper = document.querySelector('#gripper');
  const gripActuator = mj.mj_name2id(arm.model, mj.mjtObj.mjOBJ_ACTUATOR.value, 'actuator8');
  function showGripper() {
    gripper.textContent = arm.data.ctrl[gripActuator] > 0 ? 'Close gripper' : 'Open gripper';
  }
  gripper.disabled = false;
  gripper.title = 'Open or close the fingers (Space or G)';
  gripper.onclick = () => {
    const end = arm.data.ctrl[gripActuator] > 0 ? 0 : 1;
    arm.data.ctrl[gripActuator] = arm.model.actuator_ctrlrange[2 * gripActuator + end];
    showGripper();
  };
  const recenter = document.querySelector('#recenter');
  recenter.disabled = source.value !== 'hand';
  recenter.onclick = () => {
    hold('Recentering to home joint angles');
    recentering = true;
    recenterPending = true;
  };
  document.addEventListener('keydown', event => {
    if (active && [' ', 'g', 'r'].includes(event.key.toLowerCase()) && !event.repeat && !event.defaultPrevented &&
        !event.metaKey && !event.ctrlKey && !event.altKey && !event.target.closest('input,select,textarea,[contenteditable]')) {
      event.preventDefault();
      if (event.key.toLowerCase() === 'r') recenter.click();
      else gripper.click();
    }
  });
  const resetBlocks = document.querySelector('#reset-blocks');
  resetBlocks.disabled = false;


  function hold(text) {
    goal = anchor = previous = velocity = null;
    lastReceived = -Infinity;
    message = text;
  }
  function testReach() {
    goal = {position: home.position.clone().add(new THREE.Vector3(-.11,.16,.06)),
      orientation: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,0,1), .35).multiply(home.orientation)};
    message = 'Test reach';
  }
  function reset() {
    hold('Waiting for a fresh hand pose');
    recenterPending = false;
    recentering = false;
    centeredFrame = null;
    recenter.disabled = source.value !== 'hand';
    arm.reset({armOnly: true});
    showGripper();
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
    tabletop.release();
    if (source.value === 'hand') hold('Waiting for a fresh hand pose');
  });

  function observe(packet) {
    if (recentering || source.value !== 'hand' || document.hidden) return;
    const now = performance.now(), published = packet.published_host_ms - clock.offset;
    if (packet.status !== 'tracking' || !Number.isFinite(published) || now - published > settings.timeout) {
      velocity = null;
      if (previous) previous.confidence = null;
      if (now - lastReceived > settings.timeout) hold('Holding · waiting for a fresh hand pose');
      return;
    }
    const hand = palmInWorld(packet);
    hand.confidence = packet.confidence;
    const frame = packet.frame + '/' + packet.generation;
    if (frame !== centeredFrame) centeredFrame = null;
    const centering = recenterPending;
    if (centering) {
      centeredFrame = frame;
      recenterPending = false;
    }
    const span = previous ? packet.sample_ms - previous.sample_ms : 0;
    if (anchor?.frame === frame && span === 0) return;
    if (!anchor || anchor.frame !== frame || now - lastReceived > settings.timeout ||
        span < 0 || span > settings.timeout) {
      goal = arm.pose();
      anchor = {frame, toolInPalm: hand.orientation.clone().invert().multiply(goal.orientation)};
      velocity = null;
    } else {
      velocity = advanceHandTarget(goal, hand, previous, anchor.toolInPalm, workspaceGain.valueAsNumber, span, settings.wristGain);
      velocityUntil = now + span;
    }
    if (packet.frame === 'workspace' && frame !== centeredFrame) {
      goal = calibratedTarget(zero, hand, workspaceGain.valueAsNumber, settings.wristGain);
      if (velocity) {
        const prior = calibratedTarget(zero, previous, workspaceGain.valueAsNumber, settings.wristGain);
        velocity.angular = rotationError(goal.orientation, prior.orientation).multiplyScalar(1000 / span);
      }
    }
    clampTableTarget(goal, velocity, arm.data.qpos[7], arm.data.qpos[8]);
    previous = {...hand, sample_ms: packet.sample_ms};
    lastReceived = now;
    const label = {camera: 'camera frame', gravity_aligned: 'phone tilt',
      stroke_preview: 'measuring forward', workspace: 'calibrated frame'};
    message = 'Tracking hand · ' + label[packet.frame];
  }

  let lastTick = performance.now();
  function tick() {
    const now = performance.now(), period = 1000 / settings.rate;
    if (source.value === 'hand' && goal && now - lastReceived > settings.timeout) hold('Holding · stale hand pose');
    if (!document.hidden && now > lastTick) {
      try {
        tabletop.pull();
        arm.step(recentering ? jointHome : goal, settings, Math.min(now - lastTick, 50) / 1000, now < velocityUntil ? velocity : null);
        if (recentering && jointHome.joints.every((q, i) =>
          Math.abs(q - arm.data.qpos[i]) < .005 && Math.abs(arm.data.qvel[i]) < .02)) {
          recentering = false;
          hold('Centered · waiting for a fresh hand pose');
        }
      } catch (error) { recentering = false; hold(error.message); }
    }
    lastTick = now;
    timer = setTimeout(tick, Math.max(0, period - (performance.now() - now)));
  }
  new ResizeObserver(() => {
    const {width,height} = canvas.getBoundingClientRect();
    if (!height || !width) return;
    renderer.setSize(width, height, false);
    const monitor = document.querySelector('aside').getBoundingClientRect();
    const inset = monitor.left > width / 2 ? width - monitor.left : 0;
    camera.zoom = Math.min(1, (width - inset) / height);
    camera.setViewOffset(width, height, inset / 2, 0, width, height);
    camera.updateProjectionMatrix();
  }).observe(canvas);
  function render() {
    syncMeshes(arm.data, meshes);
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
    status.classList.toggle('live', Boolean(goal));
    metrics.textContent = tracking + 'w = ' + arm.volume.toFixed(4);
    renderer.render(scene, camera);
  }
  return {
    resetBlocks() { tabletop.release(); arm.resetBlocks(); },
    endpoint: '/playground/arm-targets', observe, resetView: () => orbit.reset(),
    disconnected() { if (!recentering && source.value === 'hand') hold('Holding · tracker disconnected'); },
    setActive(value) {
      active = value;
      clearTimeout(timer);
      tabletop.release();
      if (source.value === 'hand') hold('Waiting for a fresh hand pose');
      if (active) { lastTick = performance.now(); tick(); }
      renderer.setAnimationLoop(active ? render : null);
    },
  };
}
