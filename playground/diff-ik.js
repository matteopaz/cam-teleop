import {Matrix3, Matrix4, Quaternion, Vector3} from 'three';

export const parameters = {
  positionGain: ['Position gain', 16, 0, 30, 0.1, 's⁻¹'],
  rotationGain: ['Rotation gain', 15, 0, 30, 0.1, 's⁻¹'],
  rotationScale: ['Rotation weight', 0.25, 0.01, 1, 0.01, 'm/rad'],
  damping: ['Damping λ', 0.035, 0.001, 0.3, 0.001, ''],
  posture: ['Manipulability weight C', 0.015, 0, 0.2, 0.001, ''],
  speed: ['Joint speed limit', 1.9, 0.1, 2.6, 0.05, 'rad/s'],
  acceleration: ['Joint acceleration limit', 1, 0.1, 1, 0.05, '× Panda'],
  workspaceGain: ['Hand position gain', 1.8, 0.1, 4, 0.05, '×'],
  wristGain: ['Hand rotation gain', 1.5, 0, 4, 0.05, '×'],
  feedforward: ['Hand velocity feedforward', 0.6, 0, 1, 0.01, ''],
  rate: ['Control rate', 100, 20, 200, 1, 'Hz'],
  timeout: ['Tracking timeout', 500, 50, 1000, 10, 'ms'],
};
export const defaults = Object.fromEntries(Object.entries(parameters).map(([key, spec]) => [key, spec[1]]));

export function rotationFromRows(rows) {
  return new Quaternion().setFromRotationMatrix(new Matrix4().setFromMatrix3(
    new Matrix3().fromArray(rows).transpose())).normalize();
}

// The native camera axes are right/down/forward; the playground is right/forward/up.
const cameraToWorld = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -Math.PI / 2);

// The table is in front of the Panda along model +X. From its base,
// workspace right (+X) is model -Y, forward (+Y) is model +X, and up is +Z.
export const workspaceToPanda = new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), -Math.PI / 2);

export function palmInWorld(packet) {
  const position = new Vector3().fromArray(packet.position).multiplyScalar(.001);
  const orientation = rotationFromRows(packet.orientation.flat());
  if (packet.frame === 'camera') {
    position.applyQuaternion(cameraToWorld);
    orientation.premultiply(cameraToWorld);
  }
  position.applyQuaternion(workspaceToPanda);
  orientation.premultiply(workspaceToPanda);
  return {position, orientation};
}

// A flat right palm pointing forward has its normal down and thumb toward -X.
const neutralPalm = workspaceToPanda.clone().multiply(new Quaternion(0, 1, 0, 0));

export function calibratedTarget(home, hand, gain, wristGain = 1) {
  return {position: home.position.clone().addScaledVector(hand.position, gain),
    orientation: scaledRotation(hand.orientation, neutralPalm, wristGain).multiply(home.orientation)};
}

// World-frame shortest rotation taking the current orientation to the target.
export function rotationError(target, current) {
  const r = target.clone().multiply(current.clone().invert()).normalize();
  if (r.w < 0) r.set(-r.x, -r.y, -r.z, -r.w);
  const v = new Vector3(r.x, r.y, r.z);
  const sine = v.length();
  return v.multiplyScalar(sine ? 2 * Math.atan2(sine, r.w) / sine : 0);
}

function scaledRotation(target, origin, gain) {
  return new Quaternion().slerp(target.clone().multiply(origin.clone().invert()).normalize(), gain);
}

// Integrate the scaled world-frame wrist increment from the last hand sample.
export function advanceHandTarget(goal, hand, previous, toolInPalm, gain, spanMs, wristGain = 1) {
  const translation = hand.position.clone().sub(previous.position).multiplyScalar(gain);
  goal.position.add(translation);
  goal.orientation.premultiply(scaledRotation(hand.orientation, previous.orientation, wristGain)).normalize();
  if (hand.confidence !== 'supported' || previous.confidence !== 'supported') return null;
  return {linear: translation.multiplyScalar(1000 / spanMs),
    angular: rotationError(hand.orientation, previous.orientation).multiplyScalar(wristGain * 1000 / spanMs)};
}

// Conservative bounds of each Panda fingertip pad cluster in the TCP frame
// (panda.xml). Check the finite tabletop footprint separately for each finger.
export function clampTableTarget(goal, velocity, leftOpening, rightOpening) {
  const corner = new Vector3();
  let lift = -Infinity;
  for (const [side, opening] of [[1, leftOpening], [-1, rightOpening]]) {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity;
    for (const x of [-.0085, .0085]) {
      for (const y of [0, .0095]) {
        for (const z of [-.0056, .0114]) {
          corner.set(x, side * (opening + y), z).applyQuaternion(goal.orientation).add(goal.position);
          minX = Math.min(minX, corner.x);
          maxX = Math.max(maxX, corner.x);
          minY = Math.min(minY, corner.y);
          maxY = Math.max(maxY, corner.y);
          minZ = Math.min(minZ, corner.z);
        }
      }
    }
    if (maxX >= .285 && minX <= .775 && maxY >= -.34 && minY <= .34) {
      lift = Math.max(lift, .322 - minZ); // 2 mm above the tabletop.
    }
  }
  if (lift >= -1e-9) {
    goal.position.z += Math.max(0, lift);
    if (velocity) velocity.linear.z = Math.max(0, velocity.linear.z);
  }
}

function determinant6(a) {
  let det = 1;
  for (let k = 0; k < 6; k++) {
    let pivot = k;
    for (let i = k + 1; i < 6; i++) {
      if (Math.abs(a[i * 6 + k]) > Math.abs(a[pivot * 6 + k])) pivot = i;
    }
    if (a[pivot * 6 + k] === 0) return 0;
    if (pivot !== k) {
      for (let j = k; j < 6; j++) {
        const p = pivot * 6 + j, q = k * 6 + j;
        [a[p], a[q]] = [a[q], a[p]];
      }
      det = -det;
    }
    const diagonal = a[k * 6 + k];
    det *= diagonal;
    for (let i = k + 1; i < 6; i++) {
      const multiple = a[i * 6 + k] / diagonal;
      for (let j = k + 1; j < 6; j++) a[i * 6 + j] -= multiple * a[k * 6 + j];
    }
  }
  return det;
}

// For a 6×7 Jacobian its signed maximal minors form a null vector. Their
// Euclidean norm is sqrt(det(J Jᵀ)) by Cauchy–Binet, even at rank loss.
function cofactors(jac, minor, out) {
  for (let omit = 0; omit < 7; omit++) {
    let k = 0;
    for (let row = 0; row < 6; row++) {
      for (let col = 0; col < 7; col++) {
        if (col !== omit) minor[k++] = jac[row * 7 + col];
      }
    }
    out[omit] = (omit % 2 ? -1 : 1) * determinant6(minor);
  }
  return Math.hypot(...out);
}

// Nominal Panda limits in rad/s and rad/s² (libfranka 0.9.2 rate_limiting.h).
const maxSpeed = [2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61];
const maxAccel = [15, 7.5, 10, 12.5, 15, 20, 20];

export function loadPandaModel(mj, bytes) {
  const file = '/camteleop-panda.mjb';
  const vfs = new mj.MjVFS();
  mj.FS.writeFile(file, bytes);
  try {
    return mj.MjModel.from_binary_path(file, vfs);
  } finally {
    mj.FS.unlink(file);
    vfs.delete();
  }
}

export class ArmIK {
  constructor(mj, model) {
    this.mj = mj;
    this.model = model;
    this.data = new mj.MjData(this.model);
    this.probe = new mj.MjData(model);
    this.linear = new mj.DoubleBuffer(3 * model.nv);
    this.angular = new mj.DoubleBuffer(3 * model.nv);
    this.tcp = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE.value, 'tcp');
    this.h = model.opt.timestep;
    this.reference = new Float64Array(7);
    this.servoVelocity = new Float64Array(7);
    this.velocity = new mj.DoubleBuffer(7);
    this.work = new mj.DoubleBuffer(7 * (7 + 7));
    this.index = new mj.IntBuffer(7);
    this.jac = new Float64Array(42);
    this.minor = new Float64Array(36);
    this.null = new Float64Array(7);
    this.probeJac = new Float64Array(42);
    this.probeNull = new Float64Array(7);
    this.reset();
  }

  reset({armOnly = false} = {}) {
    if (armOnly) {
      // The seven hinge joints and two finger slides precede the free blocks.
      this.data.qpos.set(this.model.key_qpos.subarray(0, 9));
      this.data.qvel.fill(0, 0, 9);
      this.data.qacc_warmstart.fill(0, 0, 9);
      this.data.ctrl.set(this.model.key_ctrl);
    } else {
      this.mj.mj_resetDataKeyframe(this.model, this.data, 0);
    }
    this.mj.mj_forward(this.model, this.data);
    this.reference.set(this.data.qpos.subarray(0, 7));
    this.servoVelocity.fill(0);
    this.remainder = 0;
    this.holding = true;
    this.velocity.GetView().fill(0);
    this.refresh();
  }

  resetBlocks() {
    const {model, data} = this;
    for (let j = 0; j < model.njnt; j++) {
      if (model.jnt_type[j] !== this.mj.mjtJoint.mjJNT_FREE.value) continue;
      const q = model.jnt_qposadr[j], v = model.jnt_dofadr[j], body = model.jnt_bodyid[j];
      data.qpos.set(model.qpos0.subarray(q, q + 7), q);
      data.qvel.fill(0, v, v + 6);
      data.qacc_warmstart.fill(0, v, v + 6);
      data.xfrc_applied.fill(0, body * 6, body * 6 + 6);
    }
    this.mj.mj_forward(model, data);
  }

  measureJacobian(data, jac, nullVector) {
    const nv = this.model.nv;
    this.mj.mj_kinematics(this.model, data);
    this.mj.mj_comPos(this.model, data);
    this.mj.mj_jacSite(this.model, data, this.linear, this.angular, this.tcp);
    for (const [offset, buffer] of [[0, this.linear], [21, this.angular]]) {
      const block = buffer.GetView();
      for (let r = 0; r < 3; r++) {
        jac.set(block.subarray(r * nv, r * nv + 7), offset + r * 7);
      }
    }
    return cofactors(jac, this.minor, nullVector);
  }

  refresh() {
    this.volume = this.measureJacobian(this.data, this.jac, this.null);
  }

  manipulabilitySlope(direction) {
    const q = this.data.qpos, probe = this.probe.qpos;
    const h = Math.cbrt(Number.EPSILON);
    probe.set(q);
    for (let i = 0; i < 7; i++) probe[i] = q[i] + h * direction[i];
    const plus = this.measureJacobian(this.probe, this.probeJac, this.probeNull);
    for (let i = 0; i < 7; i++) probe[i] = q[i] - h * direction[i];
    const minus = this.measureJacobian(this.probe, this.probeJac, this.probeNull);
    return (plus - minus) / (2 * h);
  }

  pose() {
    return {position: new Vector3().fromArray(this.data.site_xpos, this.tcp * 3),
      orientation: rotationFromRows(this.data.site_xmat.subarray(this.tcp * 9, this.tcp * 9 + 9))};
  }

  solve(goal, settings, dt, feedforward) {
    const {position, orientation} = this.pose();
    const linear = goal.position.clone().sub(position).multiplyScalar(settings.positionGain);
    const angular = rotationError(goal.orientation, orientation).multiplyScalar(settings.rotationGain);
    if (feedforward) {
      linear.addScaledVector(feedforward.linear, settings.feedforward);
      angular.addScaledVector(feedforward.angular, settings.feedforward);
    }
    const twist = [...linear.toArray(), ...angular.toArray()];
    const q = this.data.qpos;
    const basis = !settings.strict && settings.posture > 0 ? new Float64Array(7) : null;
    const hessian = Array(49).fill(0), cost = Array(7).fill(0);
    const low = [], high = [];
    const limits = this.model.jnt_range;
    const damp2 = settings.damping ** 2;
    for (let i = 0; i < 7; i++) {
      for (let r = 0; r < 6; r++) {
        const weighted = this.jac[7 * r + i] * (r < 3 ? 1 : settings.rotationScale ** 2);
        cost[i] -= weighted * twist[r];
        for (let j = 0; j < 7; j++) hessian[i * 7 + j] += weighted * this.jac[r * 7 + j];
      }
      hessian[i * 7 + i] += damp2;
      if (basis) {
        basis[i] = 1;
        cost[i] -= 0.5 * settings.posture * this.manipulabilitySlope(basis);
        basis[i] = 0;
      }
      const cap = Math.min(settings.speed, maxSpeed[i]);
      const accel = maxAccel[i] * settings.acceleration;
      const lowerRoom = Math.max(0, q[i] - limits[2 * i]);
      const upperRoom = Math.max(0, limits[2 * i + 1] - q[i]);
      const minVel = -Math.min(cap, lowerRoom / dt, Math.sqrt(2 * accel * lowerRoom));
      const maxVel = Math.min(cap, upperRoom / dt, Math.sqrt(2 * accel * upperRoom));
      // Choose a twist the simulated servos can accelerate toward this tick.
      // A newly tightened slider can put the last reference outside its bounds.
      const previous = Math.max(minVel, Math.min(maxVel, this.servoVelocity[i]));
      low.push(Math.max(minVel, previous - accel * dt));
      high.push(Math.min(maxVel, previous + accel * dt));
    }
    const free = this.mj.mju_boxQP(this.velocity, this.work, this.index, hessian, cost, low, high);
    if (free < 0) throw new Error('Joint velocity solve failed');
    const dq = this.velocity.GetView();
    if (settings.strict && settings.posture > 0 && this.volume > 1e-12) {
      // Fix the primary solution's achieved twist. On this full-row-rank
      // seven-axis arm the remaining feasible set is a bounded line.
      const n = this.null.map(v => v / this.volume);
      // Only the directional derivative along the remaining degree of freedom
      // enters the secondary objective. Two Jacobian probes suffice.
      let preferred = 0.5 * settings.posture * this.manipulabilitySlope(n) / damp2;
      let lo = -Infinity, hi = Infinity;
      for (let i = 0; i < 7; i++) {
        preferred -= n[i] * dq[i];
        if (Math.abs(n[i]) < 1e-14) continue;
        const a = (low[i] - dq[i]) / n[i], b = (high[i] - dq[i]) / n[i];
        lo = Math.max(lo, Math.min(a, b));
        hi = Math.min(hi, Math.max(a, b));
      }
      const amount = Math.min(hi, Math.max(lo, preferred));
      for (let i = 0; i < 7; i++) dq[i] += n[i] * amount;
    }
  }

  step(goal, settings, dt, feedforward) {
    if (!(dt > 0)) return;
    if (goal?.joints) {
      const velocity = this.velocity.GetView();
      for (let i = 0; i < 7; i++) {
        const error = goal.joints[i] - this.data.qpos[i];
        const cap = Math.min(settings.speed, maxSpeed[i]);
        velocity[i] = Math.max(-cap, Math.min(cap, 4 * error));
      }
    } else if (goal) this.solve(goal, settings, dt, feedforward);
    else this.velocity.GetView().fill(0);

    // Re-anchor to measured joints every control cycle. On tracking loss latch
    // the measured pose once and let the position servos physically brake.
    if (goal || !this.holding) this.reference.set(this.data.qpos.subarray(0, 7));
    this.holding = !goal;
    if (this.holding) this.servoVelocity.fill(0);
    const commanded = this.velocity.GetView();
    const {actuator_gainprm: gain, actuator_biasprm: bias, actuator_ctrlrange: bounds} = this.model;
    const stride = gain.length / this.model.nu;
    this.remainder += dt;
    while (this.remainder + 1e-12 >= this.h) {
      for (let i = 0; i < 7; i++) {
        const limit = maxAccel[i] * settings.acceleration * this.h;
        const delta = commanded[i] - this.servoVelocity[i];
        this.servoVelocity[i] += Math.max(-limit, Math.min(limit, delta));
        this.reference[i] += this.h * this.servoVelocity[i];
        // The stock affine actuator implements Kp*(ctrl-q) - Kd*qdot.
        // Encode desired velocity and bias compensation in its reference;
        // MuJoCo applies the model's actuator force and position limits.
        const kp = gain[i * stride], kd = -bias[i * stride + 2];
        const ctrl = this.reference[i] + (kd * this.servoVelocity[i] + this.data.qfrc_bias[i]) / kp;
        this.data.ctrl[i] = Math.max(bounds[2*i], Math.min(bounds[2*i+1], ctrl));
      }
      this.mj.mj_step(this.model, this.data);
      this.remainder -= this.h;
    }
    this.refresh();
  }

  dispose() {
    for (const buffer of [this.linear, this.angular, this.velocity, this.work, this.index, this.probe, this.data, this.model]) {
      buffer.delete();
    }
  }
}
