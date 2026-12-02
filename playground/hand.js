// The tracker uses camera millimetres (right, down, forward). MuJoCo is Z-up.
function vertexCount(vertices) {
  return ArrayBuffer.isView(vertices) ? vertices.length / 3 : vertices.length;
}

function writeWorldPositions(vertices, positions, frame) {
  if (frame === 'calibrated_workspace' || frame === 'stroke_preview' || frame === 'gravity_aligned') {
    const values = ArrayBuffer.isView(vertices) ? vertices : vertices.flat();
    for (let i = 0; i < values.length; i++) positions[i] = values[i] / 1000;
    return;
  }
  if (ArrayBuffer.isView(vertices)) {
    for (let i = 0; i < vertices.length; i += 3) {
      positions[i] = vertices[i] / 1000;
      positions[i + 1] = vertices[i + 2] / 1000;
      positions[i + 2] = -vertices[i + 1] / 1000;
    }
    return;
  }
  for (let i = 0; i < vertices.length; i++) {
    const [x, y, z] = vertices[i];
    positions[3 * i] = x / 1000;
    positions[3 * i + 1] = z / 1000;
    positions[3 * i + 2] = -y / 1000;
  }
}

// Shift the whole surface by the extra palm travel. Finger motion stays at its measured scale.
export function placeHand(positions, packet, gain, previous) {
  const {frame, generation} = packet;
  const located = packet.placement !== 'unlocated';
  const sameFrame = previous && previous.frame === frame && previous.generation === generation;
  const continuous = located && previous?.located && sameFrame;
  let palm = [0, 0, 0];
  if (packet.palm_mm) {
    writeWorldPositions([packet.palm_mm], palm, frame);
  } else if (continuous && packet.placement === 'held') {
    palm = previous.palm;
  } else {
    // Already-running preview servers can still send the mesh without its palm center.
    for (let i = 0; i < positions.length; i += 3) {
      palm[0] += positions[i];
      palm[1] += positions[i + 1];
      palm[2] += positions[i + 2];
    }
    for (let axis = 0; axis < 3; axis++) palm[axis] /= positions.length / 3;
  }
  const offset = sameFrame ? previous.offset : [0, 0, 0];
  if (continuous) {
    for (let axis = 0; axis < 3; axis++) offset[axis] += (gain - 1) * (palm[axis] - previous.palm[axis]);
  }
  if (located) {
    for (let i = 0; i < positions.length; i += 3) {
      positions[i] += offset[0];
      positions[i + 1] += offset[1];
      positions[i + 2] += offset[2];
    }
  }
  return {palm, frame, generation, located, offset};
}

export class FittedHand {
  constructor(mj, vertices, triangles, frame) {
    this.mj = mj;
    this.triangles = triangles;
    const count = vertexCount(vertices);
    const positions = new Float64Array(count * 3);
    writeWorldPositions(vertices, positions, frame);
    const names = Array.from({length: count}, (_, i) => 'v' + i);
    const bodies = names.map((name, i) => {
      const position = positions.subarray(3 * i, 3 * i + 3).join(' ');
      return `<body name="${name}" mocap="true" pos="${position}"/>`;
    });
    // A flex vertex at each mocap origin preserves the fitted surface exactly.
    // Compile once per topology. All subsequent changes go into mjData.
    this.model = mj.MjModel.from_xml_string(`<mujoco model="fitted right hand">
      <option gravity="0 0 0"><flag contact="disable"/></option>
      <worldbody>${bodies.join('')}</worldbody>
      <deformable><flex name="skin" dim="2" body="${names.join(' ')}"
        element="${triangles.join(' ')}"><contact contype="0" conaffinity="0" selfcollide="none"/>
      </flex></deformable>
    </mujoco>`);
    this.data = new mj.MjData(this.model);
  }

  matches(vertices, triangles) {
    if (vertexCount(vertices) !== this.model.nflexvert) return false;
    if (triangles === this.triangles) return true;
    const elements = this.model.flex_elem;
    return elements.length === triangles.length &&
      triangles.every((v, i) => elements[i] === v);
  }

  pose(vertices, frame) {
    writeWorldPositions(vertices, this.data.mocap_pos, frame);
    this.mj.mj_forward(this.model, this.data);
    return this.data.flexvert_xpos;
  }

  dispose() {
    this.data.delete();
    this.model.delete();
  }
}
