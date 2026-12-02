import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gunzipSync} from 'node:zlib';
import loadMujoco from '@mujoco/mujoco';
import {Quaternion, Vector3} from 'three';
import {ArmIK, defaults, loadPandaModel, palmInWorld, calibratedTarget, advanceHandTarget, clampTableTarget} from './diff-ik.js';

const mj = await loadMujoco();
const packed = gunzipSync(await readFile(new URL('./panda/panda.mjb.gz', import.meta.url)));
const arm = new ArmIK(mj, loadPandaModel(mj, packed));
const dt = .01;
test.after(() => arm.dispose());

function setup() {
  arm.reset();
  arm.data.qpos.set([.3, -.6, .7, -1.9, .6, 1.8, .3]);
  mj.mj_forward(arm.model, arm.data);
  arm.refresh();
}

test('workspace forward points from the Panda base toward the table, right points to its right', () => {
  const packet = {position: [100, 200, 300], orientation: [[1,0,0],[0,1,0],[0,0,1]]};
  for (const [frame, expected, normal] of [
    ['camera', [.3,-.1,-.2], [1,0,0]], ['gravity_aligned', [.2,-.1,.3], [0,0,1]],
    ['stroke_preview', [.2,-.1,.3], [0,0,1]], ['workspace', [.2,-.1,.3], [0,0,1]],
  ]) {
    const pose = palmInWorld({...packet, frame});
    assert.ok(new Vector3(1,0,0).applyQuaternion(pose.orientation).distanceTo(new Vector3(0,-1,0)) < 1e-12);
    assert.ok(pose.position.distanceTo(new Vector3(...expected)) < 1e-12);
    assert.ok(new Vector3(0,0,1).applyQuaternion(pose.orientation).distanceTo(new Vector3(...normal)) < 1e-12);
  }
});

test('first calibrated sample uses its displacement from the captured origin', () => {
  const home = arm.pose();
  const hand = palmInWorld({frame: 'workspace', position: [30, 100, -20],
    orientation: [[-1,0,0],[0,1,0],[0,0,-1]]});
  const goal = calibratedTarget(home, hand, 2);
  assert.ok(goal.position.distanceTo(home.position.clone().add(new Vector3(.2,-.06,-.04))) < 1e-10);
  assert.ok(goal.orientation.angleTo(home.orientation) < 1e-7);
});

test('relative wrist rotation follows the robot axes at unity gain while palm travel uses the current gain', () => {
  const read = (position, orientation, confidence = 'supported') => ({
    ...palmInWorld({frame: 'workspace', position, orientation}), confidence,
  });
  const a = read([15, -10, 30], [[1,0,0],[0,0,-1],[0,1,0]]);  // Start with a rolled wrist.
  const b = read([35, 20, 70], [[0,1,0],[0,0,-1],[-1,0,0]]); // Rotate +90° about workspace forward.
  const start = new Vector3(.45, .1, .35);
  const tool = new Quaternion().setFromAxisAngle(new Vector3(0,1,0), .7);
  const goal = {position: start.clone(), orientation: tool.clone()};
  const toolInPalm = a.orientation.clone().invert().multiply(tool);
  const velocity = advanceHandTarget(goal, b, a, toolInPalm, 2, 100);
  assert.ok(goal.position.distanceTo(start.clone().add(new Vector3(.06,-.04,.08))) < 1e-12);
  const expected = new Quaternion().setFromAxisAngle(new Vector3(1,0,0), Math.PI / 2).multiply(tool);
  assert.ok(goal.orientation.angleTo(expected) < 1e-7);
  assert.ok(velocity.linear.distanceTo(new Vector3(.6,-.4,.8)) < 1e-12);
  assert.ok(velocity.angular.distanceTo(new Vector3(Math.PI * 5,0,0)) < 1e-10);

  b.confidence = 'weak';
  const returning = advanceHandTarget(goal, a, b, toolInPalm, .5, 100);
  assert.equal(returning, null, 'a velocity estimated from a weak sample cannot drive feedforward');
  assert.ok(goal.position.distanceTo(start.clone().add(new Vector3(.045,-.03,.06))) < 1e-12);
  assert.ok(goal.orientation.angleTo(tool) < 1e-7);
});

test('Panda actuator forces advance physical joints and hold against gravity', () => {
  arm.reset();
  const {model, data} = arm;
  assert.equal(model.nv, 7 + 2 + 4 * 6); // Arm, fingers and four free blocks.
  assert.equal(model.nu, 8);
  assert.ok(model.nmesh > 50);
  assert.deepEqual(Array.from(data.ctrl), Array.from(model.key_ctrl));
  const target = arm.pose(), home = target.position.clone();
  for (let n = 0; n < 50; n++) arm.step(null, defaults, dt);
  assert.ok(arm.pose().position.distanceTo(home) < .0005);
  assert.ok(Math.abs(data.actuator_force[1]) > 5);
  target.position.y += .14;
  const before = data.qpos.slice(), time = data.time;
  arm.solve(target, defaults, dt);
  assert.deepEqual(data.qpos, before);
  assert.equal(data.time, time);
  arm.step(target, defaults, dt);
  assert.ok(Math.abs(data.time - time - dt) < 1e-9);
  assert.ok(arm.pose().position.distanceTo(home) < .005);
  for (let n = 0; n < 170; n++) {
    arm.step(target, {...defaults, strict: true}, dt);
    const forces = data.actuator_force, limits = model.actuator_forcerange;
    for (let i = 0; i < model.nu; i++) {
      assert.ok(forces[i] >= limits[2*i]-1e-7 && forces[i] <= limits[2*i+1]+1e-7);
    }
  }
  assert.ok(arm.pose().position.distanceTo(target.position) < .001);
  assert.ok(arm.pose().orientation.angleTo(target.orientation) < .01);
  assert.ok(Math.abs(data.qpos[7] - data.qpos[8]) < .0001);
  assert.ok(data.qpos[7] > .035);
});

test('weighted ascent commands increasing manipulability; tracking first preserves the bounded twist', () => {
  setup();
  const target = arm.pose(), start = arm.volume;
  arm.solve(target, {...defaults, posture: 0}, dt);
  assert.ok(arm.velocity.GetView().every(x => Math.abs(x) < 1e-12));
  for (let n = 0; n < 30; n++) arm.step(target, {...defaults, strict: false, posture: .12}, dt);
  assert.ok(arm.volume > start);
  setup();
  const j = arm.jac.slice(), speed = .2;
  target.position.y += .06;
  arm.solve(target, {...defaults, posture: 0, speed}, dt);
  const baseline = arm.velocity.GetView().slice();
  arm.solve(target, {...defaults, strict: true, posture: .15, speed}, dt);
  const dq = arm.velocity.GetView();
  assert.ok(dq.every(x => Math.abs(x) <= speed + 1e-9));
  for (let r = 0; r < 6; r++) {
    const diff = dq.reduce((s, v, i) => s + j[7*r+i] * (v - baseline[i]), 0);
    assert.ok(Math.abs(diff) < 1e-9);
  }
});

test('an unreachable target produces physical contacts and holding keeps the physics clock running', () => {
  arm.reset();
  const target = arm.pose();
  target.position.set(.43, .1, -.07);
  for (let n = 0; n < 300; n++) arm.step(target, {...defaults, strict: true}, dt);
  const contacts = arm.data.contact;
  assert.ok(Array.from({length: arm.data.ncon}, (_, i) => {
    const {geom1, geom2} = contacts.get(i);
    return arm.model.geom_group[geom1] === 3 || arm.model.geom_group[geom2] === 3;
  }).some(Boolean), 'the arm itself must be in contact');
  assert.ok(arm.pose().position.z > 0);
  const time = arm.data.time;
  for (let n = 0; n < 100; n++) arm.step(null, defaults, dt);
  assert.ok(Math.abs(arm.data.time - time - 1) < 1e-9);
  assert.ok(arm.data.qvel.subarray(0, 7).every(v => Math.abs(v) < .02));
});

test('Panda fingers lift and release a tabletop block and each reset affects only its own objects', () => {
  arm.reset();
  const {model, data} = arm;
  const blue = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, 'blue');
  const q = model.jnt_qposadr[model.body_jntadr[blue]];
  const initial = model.qpos0.slice(q, q + 3);
  const target = arm.pose();
  const settle = () => {
    for (let n = 0; n < 120; n++) arm.step(target, {...defaults, strict: true}, dt);
  };
  target.position.fromArray(initial);
  settle();
  data.ctrl[7] = 0;
  settle();
  target.position.z += .10;
  settle();
  assert.ok(data.qpos[q + 2] > initial[2] + .08);
  data.ctrl[7] = 255;
  settle();
  assert.ok(Math.abs(data.qpos[q + 2] - initial[2]) < .001);
  data.qpos[q] += .07;
  arm.reset({armOnly: true});
  assert.ok(Math.abs(data.qpos[q] - initial[0]) > .06);
  const joints = data.qpos.slice(0, 9);
  arm.resetBlocks();
  assert.deepEqual(data.qpos.slice(0, 9), joints);
  assert.deepEqual(data.qpos.slice(q, q + 3), initial);
});

test('default tuning settles three unloaded reaches within 2 mm and 1 degree', () => {
  const cases = [[-.11,.16,.06,.35], [.13,-.09,-.07,-.45], [-.13,-.10,.12,.6]];
  const settleTimes = [];
  for (const [x,y,z,yaw] of cases) {
    arm.reset();
    const target = arm.pose();
    target.position.add(new Vector3(x,y,z));
    target.orientation.premultiply(new Quaternion().setFromAxisAngle(new Vector3(0,0,1), yaw));
    let lastOutside = 0;
    for (let n = 0; n < 160; n++) {
      arm.step(target, {...defaults, strict: true}, dt);
      const tool = arm.pose();
      if (tool.position.distanceTo(target.position) > .002 ||
          tool.orientation.angleTo(target.orientation) > Math.PI/180) lastOutside = (n + 1) * dt;
    }
    settleTimes.push(lastOutside + dt);
  }
  assert.ok(settleTimes.every(t => t < .65), settleTimes.join(', '));
  assert.ok(settleTimes.reduce((sum,t) => sum + t, 0) / cases.length < .48);
});

test('recenter servos all seven joints back to the initial keyframe', () => {
  setup();
  const joints = arm.model.key_qpos.slice(0, 7);
  const settled = () => joints.every((q, i) =>
    Math.abs(q - arm.data.qpos[i]) < .005 && Math.abs(arm.data.qvel[i]) < .02);
  arm.step({joints}, defaults, dt);
  assert.equal(settled(), false);
  for (let i = 0; i < 500 && !settled(); i++) arm.step({joints}, defaults, dt);
  assert.ok(settled());
});

test('tilted open finger rests on table, slides, and lifts on the next relative sample', () => {
  const orientation = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), Math.PI / 2);
  const goal = {orientation, position: new Vector3(.5, 0, .3)};
  const velocity = {linear: new Vector3(.1, 0, -.2)};
  clampTableTarget(goal, velocity, .04, .04);
  assert.ok(Math.abs(goal.position.z - .3715) < 1e-9);
  assert.deepEqual(velocity.linear.toArray(), [.1, 0, 0]);
  const rest = goal.position.z;
  const hand = z => ({position: new Vector3(0, 0, z), orientation, confidence: 'supported'});
  for (const [before, after] of [[0, -.05], [-.05, -.045]]) {
    const v = advanceHandTarget(goal, hand(after), hand(before), new Quaternion(), 1, 10);
    clampTableTarget(goal, v, .04, .04);
  }
  assert.ok(Math.abs(goal.position.z - rest - .005) < 1e-9);
  goal.position.set(0, 0, .2);
  clampTableTarget(goal, null, .04, .04);
  assert.equal(goal.position.z, .2);
});

test('default hand gains map 10 cm to 18 cm and 20 degrees to 30 degrees', () => {
  const home = {position: new Vector3(), orientation: new Quaternion()};
  const neutral = palmInWorld({frame: 'workspace', position: [0,0,0],
    orientation: [[-1,0,0],[0,1,0],[0,0,-1]]});
  const axis = new Vector3(0,0,1);
  const turn = new Quaternion().setFromAxisAngle(axis, Math.PI / 9);
  const hand = {position: new Vector3(.1,0,0), orientation: turn.multiply(neutral.orientation.clone()),
    confidence: 'supported'};
  const relative = {position: new Vector3(), orientation: new Quaternion()};
  neutral.confidence = 'supported';
  const velocity = advanceHandTarget(relative, hand, neutral, neutral.orientation.clone().invert(),
    defaults.workspaceGain, 100, defaults.wristGain);
  const absolute = calibratedTarget(home, hand, defaults.workspaceGain, defaults.wristGain);
  for (const target of [relative, absolute]) {
    assert.ok(Math.abs(target.position.x - .18) < 1e-10);
    assert.ok(target.orientation.angleTo(new Quaternion().setFromAxisAngle(axis, Math.PI / 6)) < 1e-7);
  }
  assert.ok(Math.abs(velocity.angular.z - Math.PI / .6) < 1e-10);
});
