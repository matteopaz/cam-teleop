import {Matrix3, Matrix4, Quaternion, Vector3} from 'three';

export const parameters = {
  positionGain: ['Position gain', 8, 0, 30, 0.1, 's⁻¹'],
  rotationGain: ['Rotation gain', 6, 0, 30, 0.1, 's⁻¹'],
  rotationScale: ['Rotation weight', 0.22, 0.01, 1, 0.01, 'm/rad'],
  damping: ['Damping λ', 0.06, 0.001, 0.3, 0.001, ''],
  posture: ['Manipulability weight C', 0.02, 0, 0.2, 0.001, ''],
  speed: ['Joint speed limit', 1.5, 0.1, 3, 0.05, 'rad/s'],
  reach: ['Hand translation scale', 1, 0.1, 4, 0.05, '×'],
  feedforward: ['Hand velocity feedforward', 0, 0, 1, 0.01, ''],
  rate: ['Control rate', 100, 20, 200, 1, 'Hz'],
  timeout: ['Hold after sample age', 250, 50, 1000, 10, 'ms'],
};
export const defaults = Object.fromEntries(Object.entries(parameters).map(([key, spec]) => [key, spec[1]]));

export function rotationFromRows(rows) {
  return new Quaternion().setFromRotationMatrix(new Matrix4().setFromMatrix3(
    new Matrix3().fromArray(rows).transpose())).normalize();
}

// The native camera axes are right/down/forward; the playground is right/forward/up.
const cameraToWorld = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -Math.PI / 2);

export function palmInWorld(packet) {
  const position = new Vector3().fromArray(packet.position).multiplyScalar(.001);
  const orientation = rotationFromRows(packet.orientation.flat());
  if (packet.frame === 'camera') {
    position.applyQuaternion(cameraToWorld);
    orientation.premultiply(cameraToWorld);
  }
  return {position, orientation};
}

// World-frame shortest rotation taking the current orientation to the target.
export function rotationError(target, current) {
  const r = target.clone().multiply(current.clone().invert()).normalize();
  if (r.w < 0) r.set(-r.x, -r.y, -r.z, -r.w);
  const v = new Vector3(r.x, r.y, r.z);
  const sine = v.length();
  return v.multiplyScalar(sine ? 2 * Math.atan2(sine, r.w) / sine : 0);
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

export class ArmIK {
  constructor(mj, xml) {
    this.mj = mj;
    this.model = mj.MjModel.from_xml_string(xml);
    this.data = new mj.MjData(this.model);
    this.linear = new mj.DoubleBuffer(21);
    this.angular = new mj.DoubleBuffer(21);
    this.velocity = new mj.DoubleBuffer(7);
    this.work = new mj.DoubleBuffer(7 * (7 + 7));
    this.index = new mj.IntBuffer(7);
    this.jac = new Float64Array(42);
    this.minor = new Float64Array(36);
    this.null = new Float64Array(7);
    this.reset();
  }

  reset() {
    this.data.qpos.set(this.model.key_qpos);
    this.velocity.GetView().fill(0);
    this.refresh();
  }

  refresh() {
    this.mj.mj_kinematics(this.model, this.data);
    this.mj.mj_comPos(this.model, this.data);
    this.mj.mj_jacSite(this.model, this.data, this.linear, this.angular, 0);
    this.jac.set(this.linear.GetView());
    this.jac.set(this.angular.GetView(), 21);
    this.volume = cofactors(this.jac, this.minor, this.null);
  }

  pose() {
    return {position: new Vector3().fromArray(this.data.site_xpos),
      orientation: rotationFromRows(this.data.site_xmat)};
  }

  step(goal, settings, dt, feedforward) {
    const {position, orientation} = this.pose();
    const linear = goal.position.clone().sub(position).multiplyScalar(settings.positionGain);
    const angular = rotationError(goal.orientation, orientation).multiplyScalar(settings.rotationGain);
    if (feedforward) {
      linear.addScaledVector(feedforward.linear, settings.feedforward);
      angular.addScaledVector(feedforward.angular, settings.feedforward);
    }
    const twist = [...linear.toArray(), ...angular.toArray()];
    const gradient = new Float64Array(7);
    const q = this.data.qpos;
    if (settings.posture > 0) {
      // Central differences of w, using a numerical step in radians.
      const h = Math.cbrt(Number.EPSILON);
      for (let i = 0; i < 7; i++) {
        const original = q[i];
        q[i] = original + h;
        this.refresh();
        const plus = this.volume;
        q[i] = original - h;
        this.refresh();
        gradient[i] = (plus - this.volume) / (2 * h);
        q[i] = original;
      }
      this.refresh();
    }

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
      if (!settings.strict) cost[i] -= 0.5 * settings.posture * gradient[i];
      low.push(Math.max(-settings.speed, (limits[2 * i] - q[i]) / dt));
      high.push(Math.min(settings.speed, (limits[2 * i + 1] - q[i]) / dt));
    }
    const free = this.mj.mju_boxQP(this.velocity, this.work, this.index, hessian, cost, low, high);
    if (free < 0) throw new Error('Joint velocity solve failed');
    const dq = this.velocity.GetView();
    if (settings.strict && settings.posture > 0 && this.volume > 1e-12) {
      // Fix the primary solution's achieved twist. On this full-row-rank
      // seven-axis arm the remaining feasible set is a bounded line.
      const n = this.null.map(v => v / this.volume);
      let preferred = 0, lo = -Infinity, hi = Infinity;
      for (let i = 0; i < 7; i++) {
        preferred += n[i] * (0.5 * settings.posture * gradient[i] / damp2 - dq[i]);
        if (Math.abs(n[i]) < 1e-14) continue;
        const a = (low[i] - dq[i]) / n[i], b = (high[i] - dq[i]) / n[i];
        lo = Math.max(lo, Math.min(a, b));
        hi = Math.min(hi, Math.max(a, b));
      }
      const amount = Math.min(hi, Math.max(lo, preferred));
      for (let i = 0; i < 7; i++) dq[i] += n[i] * amount;
    }
    for (let i = 0; i < 7; i++) {
      q[i] = Math.max(limits[2*i], Math.min(limits[2*i+1], q[i] + dt * dq[i]));
    }
    this.refresh();
  }

  dispose() {
    for (const buffer of [this.linear, this.angular, this.velocity, this.work, this.index, this.data, this.model]) {
      buffer.delete();
    }
  }
}
