import * as THREE from 'three';
import {OrbitControls} from './OrbitControls.js';
import loadMujoco from './mujoco.js';
import {FittedHand} from './hand.js';
import {meshStream} from './stream.js';

const states = {
  waiting: ['Waiting for tracking', 'Waiting for a camera frame', ''],
  no_right_hand: ['Searching', 'Show your right hand', 'Keep it in view of both rear cameras.'],
  no_stereo_fit: ['Searching', 'Finding stereo depth', ''],
  no_pitch: ['Waiting for pitch', 'Waiting for phone motion', 'Workspace tracking resumes with the next synchronized motion sample.'],
  disconnected: ['Disconnected', 'Waiting for the tracker', 'Reconnecting automatically.'],
  tracking: ['Tracking', '', ''],
  weak_stereo: ['Weak stereo fit', '', ''],
  held: ['Last stereo placement', '', ''],
  unlocated: ['Waiting for stereo depth', '', ''],
  outside: ['Tracking', 'Hand outside the view', 'Move your hand closer to the physical camera or zoom out.'],
};

export async function start() {
  const mj = await loadMujoco();
  const canvas = document.querySelector('canvas');
  const context = canvas.getContext('webgl2', {alpha: false, antialias: true});
  const renderer = new THREE.WebGLRenderer({canvas, context});
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x151c20);
  scene.fog = new THREE.FogExp2(0x151c20, 1.7);

  const camera = new THREE.PerspectiveCamera(65, 1, 0.003, 6);
  camera.up.set(0, 0, 1);
  // The wide lens is the world origin, looking along +Y. Look back along -Y.
  camera.position.set(0, 0.60, 0);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.40, 0);
  controls.minDistance = 0.04;
  controls.update();
  controls.saveState();

  const grid = new THREE.GridHelper(3, 60, 0x526363, 0x354448);
  grid.rotation.x = Math.PI / 2;
  grid.position.z = -0.18;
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
  let hand;
  let state = 'waiting';
  let workspaceView = false;
  const frustum = new THREE.Frustum();
  const projection = new THREE.Matrix4();
  const notice = document.querySelector('#notice');
  const message = document.querySelector('#message');
  const detail = document.querySelector('#detail');
  const status = document.querySelector('#status');
  const depth = document.querySelector('#depth');

  function render() {
    // Preserve the fixed home view and permit manual inspection at any measured depth.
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
    status.textContent = label;
    status.classList.toggle('live', surface.visible);
    notice.hidden = !title;
    message.textContent = title;
    detail.textContent = hint;
    renderer.render(scene, camera);
    renderer.getContext().flush();
  }

  controls.addEventListener('change', render);
  document.querySelector('#reset').addEventListener('click', () => controls.reset());
  new ResizeObserver(() => {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    render();
  }).observe(canvas);

  function display(packet) {
    surface.visible = packet.status === 'tracking';
    state = surface.visible && packet.placement && packet.placement !== 'stereo' ? packet.placement : packet.status;
    const depthLabel = state === 'unlocated' ? 'Display anchor' : state === 'held' ? 'Last depth' : 'Palm depth';
    depth.textContent = surface.visible ? `${depthLabel} ${Math.round(packet.palm_depth_mm)} mm` : '';
    if (surface.visible) {
      const calibrated = packet.frame === 'calibrated_workspace';
      if (calibrated !== workspaceView) {
        workspaceView = calibrated;
        axes.visible = calibrated;
        camera.position.set(0, calibrated ? -.48 : .60, calibrated ? .22 : 0);
        controls.target.set(0, calibrated ? 0 : .40, 0);
        controls.update();
        controls.saveState();
      }
      const vertices = packet.vertices_mm;
      if (!hand?.matches(vertices, packet.triangles)) {
        hand?.dispose();
        hand = new FittedHand(mj, vertices, packet.triangles, packet.frame);
        surface.geometry.dispose();
        surface.geometry = new THREE.BufferGeometry();
        surface.geometry.setIndex(new THREE.BufferAttribute(packet.triangles, 1));
        surface.geometry.setAttribute('position', new THREE.BufferAttribute(
          new Float32Array(vertices.length), 3).setUsage(THREE.DynamicDrawUsage));
      }
      const positions = surface.geometry.getAttribute('position');
      positions.array.set(hand.pose(vertices, packet.frame));
      positions.needsUpdate = true;
      surface.geometry.computeVertexNormals();
      surface.geometry.computeBoundingBox();
      surface.geometry.computeBoundingSphere();
    }
    render();
  }

  const profiler = new URLSearchParams(location.search).has('profile')
    ? await (await import('./profile.js')).startProfile() : null;
  const endpoint = profiler ? '/playground/stream?profile' : '/playground/stream';
  for (;;) {
    try {
      for await (const packet of meshStream(endpoint)) {
        const received = performance.now();
        display(packet);
        profiler?.(packet, received, surface.visible && notice.hidden);
      }
    } catch {
      display({status: 'disconnected'});
      await new Promise(resolve => setTimeout(resolve, 300));
    }
  }
}
