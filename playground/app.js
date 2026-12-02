import * as THREE from 'three';
import {OrbitControls} from './OrbitControls.js';
import {FittedHand, placeHand} from './hand.js';

import {addTabletop, tabletopWorld, syncMeshes} from './arm-view.js';
import {defaults, workspaceToPanda} from './diff-ik.js';

const states = {
  waiting: ['Waiting for tracking', 'Waiting for a camera frame', ''],
  no_right_hand: ['Searching', 'Show your right hand', 'Keep it in view of both rear cameras.'],
  no_stereo_fit: ['Searching', 'Finding stereo depth', ''],
  no_pitch: ['Waiting for pitch', 'Waiting for phone motion', 'Workspace tracking resumes with the next synchronized motion sample.'],
  disconnected: ['Disconnected', 'Waiting for the tracker', 'Reconnecting automatically.'],
  tracking: ['Tracking', '', ''],
  weak_stereo: ['Weak stereo fit', '', ''],
  held: ['Holding last depth', '', ''],
  unlocated: ['Display anchor · 400 mm', '', ''],
  outside: ['Tracking', 'Hand outside the view', 'Use Reset view to center the hand.'],
};

export async function start(mj, canvas, workspaceGain) {
  let active = false;
  const context = canvas.getContext('webgl2', {alpha: false, antialias: true});
  const renderer = new THREE.WebGLRenderer({canvas, context});
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x151c20);
  scene.fog = new THREE.FogExp2(0x151c20, 1.7);

  const camera = new THREE.PerspectiveCamera(65, 1, 0.003, 6);
  camera.up.set(0, 0, 1);
  // Start facing the hand until its gesture defines the workspace viewpoint.
  camera.position.set(0, 0.60, 0);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.40, 0);
  controls.minDistance = 0.04;
  controls.update();
  controls.saveState();

  const grid = new THREE.GridHelper(3, 60, 0x526363, 0x354448);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = -.44;
  scene.add(grid);
  const axes = new THREE.AxesHelper(.10);
  axes.visible = false;
  scene.add(axes);
  const fill = new THREE.HemisphereLight(0xfff5e8, 0xa6c4d0, 1.7);
  fill.position.set(0, 0, 1);
  scene.add(fill);
  const key = new THREE.DirectionalLight(0xffebcd, 2.1);
  key.position.set(-0.7, 0.9, 1);
  const rim = new THREE.DirectionalLight(0xb8d9ee, 1.2);
  rim.position.set(0.6, -0.8, 0.35);
  scene.add(key, rim);

  const skin = new THREE.MeshStandardMaterial({color: 0xd19b7c, roughness: 0.8, fog: false, side: THREE.DoubleSide});
  const surface = new THREE.Mesh(new THREE.BufferGeometry(), skin);
  surface.visible = false;
  scene.add(surface);
  let hand, placement;
  let state = 'waiting';
  let workspaceView = false;
  const frustum = new THREE.Frustum();
  const projection = new THREE.Matrix4();
  const notice = document.querySelector('#notice');
  const message = document.querySelector('#message');
  const detail = document.querySelector('#detail');
  const status = document.querySelector('#status');
  let needsHome = true;
  let manualView = false;
  controls.addEventListener('start', () => { manualView = true; });

  const world = await tabletopWorld(mj);
  const bench = new THREE.Group();
  bench.quaternion.copy(workspaceToPanda).invert();
  scene.add(bench);
  const meshes = [];
  const tabletop = addTabletop(bench, world, meshes, canvas, camera, controls);
  const benchCenter = new THREE.Vector3(0, .4, -.12);
  const modelCenter = new THREE.Vector3(.53, 0, .32).applyQuaternion(bench.quaternion);
  const handToBench = new THREE.Matrix4(), contact = new THREE.Vector3();
  bench.position.copy(benchCenter).sub(modelCenter);
  let benchFrame, lastTick, lastContact = -Infinity;

  function home() {
    controls.target.copy(benchCenter);
    if (surface.visible) controls.target.lerp(surface.geometry.boundingSphere.center, .3);
    const distance = .85 / Math.min(1, camera.aspect);
    camera.position.copy(controls.target).addScaledVector(
      new THREE.Vector3(.32, workspaceView ? -.84 : .84, .7).normalize(), distance);
    controls.update();
    controls.saveState();
  }
  home();

  function parkHand() {
    for (let i = 2; i < world.data.mocap_pos.length; i += 3) world.data.mocap_pos[i] = -3;
  }
  function animate(now) {
    if (!active) return;
    if (now - lastContact > 250) parkHand();
    tabletop.pull();
    world.step(null, defaults, Math.min(.035, Math.max(0, now - lastTick) / 1000));
    lastTick = now;
    syncMeshes(world.data, meshes);
    render();
  }
  function render() {
    if (!active) return;
    // Keep the full orbit and the observed hand inside the far clip plane.
    const bounds = surface.visible && surface.geometry.boundingSphere;
    const far = Math.max(6, camera.position.length() + 4,
      bounds ? camera.position.distanceTo(bounds.center) + bounds.radius + 1 : 0);
    if (far !== camera.far) {
      camera.far = far;
      camera.updateProjectionMatrix();
    }
    camera.updateMatrixWorld();
    projection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    frustum.setFromProjectionMatrix(projection);
    const outside = surface.visible && surface.geometry.boundingBox && !frustum.intersectsBox(surface.geometry.boundingBox);
    const [label] = states[state];
    const [, title, hint] = states[outside ? 'outside' : state];
    if (status.textContent !== label) status.textContent = label;
    status.classList.toggle('live', surface.visible);
    notice.hidden = !title;
    if (message.textContent !== title) message.textContent = title;
    if (detail.textContent !== hint) detail.textContent = hint;
    renderer.render(scene, camera);
    renderer.getContext().flush();
  }

  controls.addEventListener('change', render);
  function resetView() {
    manualView = false;
    home();
  }
  new ResizeObserver(() => {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (!manualView) home();
    render();
  }).observe(canvas);

  function display(packet) {
    surface.visible = packet.status === 'tracking';
    state = surface.visible && packet.placement && packet.placement !== 'stereo' ? packet.placement : packet.status;
    if (surface.visible) {
      const gestureFrame = packet.frame === 'calibrated_workspace' || packet.frame === 'stroke_preview';
      if (gestureFrame !== workspaceView) {
        workspaceView = gestureFrame;
        axes.visible = gestureFrame;
        needsHome = true;
        manualView = false;
      }
      const vertices = packet.vertices_mm;
      if (!hand?.matches(vertices, packet.triangles)) {
        hand?.dispose();
        placement = null;
        hand = new FittedHand(mj, vertices, packet.triangles, packet.frame);
        surface.geometry.dispose();
        surface.geometry = new THREE.BufferGeometry();
        surface.geometry.setIndex(new THREE.BufferAttribute(packet.triangles, 1));
        surface.geometry.setAttribute('position', new THREE.BufferAttribute(
          new Float32Array(vertices.length), 3).setUsage(THREE.DynamicDrawUsage));
      }
      const positions = surface.geometry.getAttribute('position');
      positions.array.set(hand.pose(vertices, packet.frame));
      placement = placeHand(positions.array, packet, workspaceGain.valueAsNumber, placement);
      positions.needsUpdate = true;
      surface.geometry.computeVertexNormals();
      surface.geometry.computeBoundingBox();
      surface.geometry.computeBoundingSphere();
      const frame = packet.frame + '/' + (packet.generation ?? '');
      if (benchFrame !== frame) {
        benchFrame = frame;
        benchCenter.copy(surface.geometry.boundingSphere.center);
        benchCenter.z -= .12;
        bench.position.copy(benchCenter).sub(modelCenter);
        grid.position.z = bench.position.z;
      }
      if (packet.placement === 'stereo') {
        bench.updateWorldMatrix(true, false);
        handToBench.copy(bench.matrixWorld).invert();
        const samples = world.data.mocap_pos;
        for (let i = 0; i < samples.length / 3; i++) {
          const v = Math.floor(i * positions.count / (samples.length / 3)) * 3;
          contact.fromArray(positions.array, v).applyMatrix4(handToBench).toArray(samples, 3 * i);
        }
        lastContact = performance.now();
      } else parkHand();
      if (needsHome || (!manualView && !frustum.intersectsBox(surface.geometry.boundingBox))) home();
      needsHome = false;
    } else {
      parkHand();
      if (placement) placement.located = false;
      needsHome = !manualView;
    }
    render();
  }

  const profiler = new URLSearchParams(location.search).has('profile')
    ? await (await import('./profile.js')).startProfile() : null;
  const endpoint = profiler ? '/playground/stream?profile' : '/playground/stream';
  return {
    endpoint, resetView,
    resetBlocks() { tabletop.release(); world.resetBlocks(); },
    setActive(value) {
      active = value;
      tabletop.release();
      parkHand();
      lastTick = performance.now();
      renderer.setAnimationLoop(active ? animate : null);
      if (active) display({status: 'waiting'});
    },
    observe(packet) {
      const received = performance.now();
      display(packet);
      profiler?.(packet, received, surface.visible && notice.hidden);
    },
    disconnected() { display({status: 'disconnected'}); },
  };
}
