import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import loadMujoco from '@mujoco/mujoco';
import {Vector3} from 'three';
import {ArmIK, defaults, palmInWorld} from './diff-ik.js';

const mj = await loadMujoco();
const xml = await readFile(new URL('./iiwa.xml', import.meta.url), 'utf8');
const dt = .01;
function run(fn) {
  const arm = new ArmIK(mj, xml);
  try { fn(arm); } finally { arm.dispose(); }
}

test('native and calibrated palms use the same axes as the hand playground', () => {
  const packet = {position: [100, 200, 300], orientation: [[1,0,0],[0,1,0],[0,0,1]]};
  for (const [frame, expected, normal] of [
    ['camera', [.1,.3,-.2], [0,1,0]], ['workspace', [.1,.2,.3], [0,0,1]],
  ]) {
    const pose = palmInWorld({...packet, frame});
    assert.ok(pose.position.distanceTo(new Vector3(...expected)) < 1e-12);
    assert.ok(new Vector3(0,0,1).applyQuaternion(pose.orientation).distanceTo(new Vector3(...normal)) < 1e-12);
  }
});

test('a zero posture weight holds still, and weighted ascent increases the actual volume', () => run(arm => {
  const target = arm.pose(), start = arm.volume;
  arm.step(target, {...defaults, posture: 0}, dt);
  assert.ok(arm.velocity.GetView().every(x => Math.abs(x) < 1e-12));
  arm.step(target, {...defaults, strict: false, posture: .15}, dt);
  assert.ok(arm.volume > start);
}));

test('tracking-first posture motion preserves the bounded primary twist', () => run(arm => {
  const target = arm.pose();
  target.position.y += .06;
  const j = arm.jac.slice(), speed = .2;
  arm.step(target, {...defaults, posture: 0, speed}, dt);
  const baseline = arm.velocity.GetView().slice();
  arm.reset();
  arm.step(target, {...defaults, strict: true, posture: .15, speed}, dt);
  const dq = arm.velocity.GetView();
  assert.ok(dq.every(x => Math.abs(x) <= speed + 1e-10));
  for (let r = 0; r < 6; r++) {
    const diff = dq.reduce((s, v, i) => s + j[7*r+i] * (v - baseline[i]), 0);
    assert.ok(Math.abs(diff) < 1e-10);
  }
  arm.reset();
  const volume = arm.volume;
  arm.step(arm.pose(), {...defaults, strict: true, posture: .15}, dt);
  assert.ok(arm.volume > volume);
  assert.ok(arm.velocity.GetView().some(x => Math.abs(x) > .001));
}));

test('tracks a reach and enforces velocity and position bounds at a singularity and joint stop', () => run(arm => {
  const target = arm.pose();
  target.position.y += .14;
  for (let n = 0; n < 150; n++) arm.step(target, {...defaults, strict: true}, dt);
  assert.ok(arm.pose().position.distanceTo(target.position) < .0001);
  assert.ok(arm.pose().orientation.angleTo(target.orientation) < .001);
  const limits = arm.model.jnt_range;
  arm.data.qpos.fill(0);
  arm.data.qpos[0] = limits[1];
  arm.refresh();
  assert.ok(arm.volume < 1e-12);
  for (const strict of [false, true]) {
    const before = arm.data.qpos.slice();
    arm.step(target, {...defaults, speed: .1, strict}, dt);
    for (const [i, q] of arm.data.qpos.entries()) {
      assert.ok(Number.isFinite(q) && q >= limits[i*2] && q <= limits[i*2+1]);
      assert.ok(Math.abs(q-before[i]) <= .001 + 1e-12);
    }
  }
}));
