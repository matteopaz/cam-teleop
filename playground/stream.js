// Each connection starts with its own topology. Keep only the last complete
// pose in each network read when a backgrounded tab resumes.
export async function* meshStream(url, signal) {
  const response = await fetch(url, {cache: 'no-store', signal});
  if (!response.ok || !response.body) throw new Error('Tracker unavailable');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let triangles;
  let tail = new Uint8Array(0);
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) throw new Error('Tracker disconnected');
      let bytes = value;
      if (tail.length) {
        bytes = new Uint8Array(tail.length + value.length);
        bytes.set(tail);
        bytes.set(value, tail.length);
      }
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      let offset = 0, latest;
      while (offset + 4 <= bytes.length) {
        const size = view.getUint32(offset, true);
        if (size > 32 * 1024 * 1024) throw new Error('Invalid mesh length');
        const end = offset + 4 + size;
        if (end > bytes.length) break;
        if (size) {
          const metaSize = view.getUint32(offset + 4, true);
          const floats = view.getUint32(offset + 8, true);
          const meta = offset + 12;
          const vertices = meta + metaSize;
          const indices = vertices + floats * 4;
          if (indices > end || floats % 3 || metaSize % 4 || size % 4) throw new Error('Invalid mesh layout');
          latest = JSON.parse(decoder.decode(bytes.subarray(meta, vertices)));
          if (indices < end) {
            triangles = new Uint32Array(bytes.slice(indices, end).buffer);
          }
          if (floats) {
            latest.vertices_mm = new Float32Array(bytes.slice(vertices, indices).buffer);
            latest.triangles = triangles;
          }
        }
        offset = end;
      }
      tail = bytes.subarray(offset);
      if (latest) yield latest;
    }
  } finally {
    await reader.cancel();
  }
}
