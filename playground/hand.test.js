import test from 'node:test';
import assert from 'node:assert/strict';
import loadMujoco from '@mujoco/mujoco';
import {FittedHand} from './hand.js';
import {meshStream} from './stream.js';
import {summarizePresentations} from './profile.js';

test('each fit replaces the whole surface in Z-up meters with no simulation step', async () => {
  const mj = await loadMujoco();
  const original = [[10, 20, 400], [30, 20, 400], [10, 50, 400]];
  const bent = [[-20, 10, 350], [0, 10, 350], [-20, 25, 325]];
  const triangles = [0, 1, 2];
  const hand = new FittedHand(mj, original, triangles);
  try {
    assert.equal(hand.matches(bent, triangles), true);
    assert.equal(hand.matches(bent, [0, 2, 1]), false);
    for (const vertices of [original, bent, original]) {
      assert.deepEqual(Array.from(hand.pose(vertices)),
        vertices.flatMap(([x, y, z]) => [x / 1000, z / 1000, -y / 1000]));
      assert.equal(hand.data.time, 0);
      const packed = Float32Array.from(vertices.flat());
      assert.equal(hand.matches(packed, triangles), true);
      assert.deepEqual(Array.from(hand.pose(packed)),
        vertices.flatMap(([x, y, z]) => [x / 1000, z / 1000, -y / 1000]));
    }
    for (const vertices of [bent, Float32Array.from(bent.flat())]) {
      assert.deepEqual(Array.from(hand.pose(vertices, 'calibrated_workspace')),
        bent.flat().map(value => value / 1000));
    }
  } finally {
    hand.dispose();
  }
});

test('frame parsing tolerates splits and keeps topology when skipping an older pose', async () => {
  function frame(sequence, faces) {
    const head = Buffer.from(JSON.stringify({sequence}));
    const padded = Math.ceil(head.length / 4) * 4;
    const bytes = Buffer.alloc(12 + padded + 12 + faces.length * 4, 32);
    bytes.writeUInt32LE(bytes.length - 4, 0);
    bytes.writeUInt32LE(padded, 4);
    bytes.writeUInt32LE(3, 8);
    head.copy(bytes, 12);
    for (let i = 0; i < 3; i++) bytes.writeFloatLE(sequence + i, 12 + padded + i * 4);
    faces.forEach((v, i) => bytes.writeUInt32LE(v, 24 + padded + i * 4));
    return bytes;
  }
  const wire = Buffer.concat([frame(1, [0, 1, 2]), frame(2, [])]);
  const saved = globalThis.fetch;
  globalThis.fetch = async () => new Response(new ReadableStream({start(output) {
    output.enqueue(wire.subarray(0, 3));
    output.enqueue(wire.subarray(3));
    output.close();
  }}));
  try {
    const stream = meshStream('/test');
    const {value} = await stream.next();
    assert.equal(value.sequence, 2);
    assert.deepEqual([...value.triangles], [0, 1, 2]);
    assert.deepEqual([...value.vertices_mm], [2, 3, 4]);
    await stream.return();
  } finally {
    globalThis.fetch = saved;
  }
});

test('end-to-end profile counts distinct fresh mesh presentations', () => {
  const row = (sequence, paint, placement = 'stereo') => ({
    sequence, browser_paint_local: paint, browser_paint: 200 + paint, placement, mesh_in_view: true,
    host: {published: 190 + paint, pair_ready: 180 + paint}, stages: {recorded_capture_to_pair_ready_ms: 50},
  });
  const measured = summarizePresentations([row(1, 20), row(2, 20), row(3, 40), row(4, 60, 'held')]);
  assert.equal(measured.fresh_mesh_presentations, 2);
  assert.equal(measured.fresh_mesh_hz, 25);
  assert.equal(measured.capture_to_paint_ms, null);
  assert.deepEqual(measured.reconstructed_capture_to_paint_ms, {p50: 70, p95: 70});
});
