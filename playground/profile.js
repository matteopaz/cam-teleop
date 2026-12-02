// All host timestamps are monotonic milliseconds on the Mac. Browser times are
// converted using the midpoint of a bracketed loopback clock read.
export async function synchronize() {
  let best;
  for (let i = 0; i < 8; i++) {
    const before = performance.now();
    const remote = await (await fetch('/playground/clock')).json();
    const after = performance.now();
    const half = (after - before) / 2;
    if (!best || half < best.half) best = {half, offset: remote - before - half};
  }
  return best;
}

// Multiple updates can be submitted during one refresh. The last marker with
// a given presentation timestamp is the one that can represent a visible fit.
export function summarizePresentations(frames) {
  const presentations = new Map();
  for (const row of frames) {
    if (row.browser_paint) presentations.set(row.browser_paint_local ?? row.browser_paint, row);
  }
  const visible = [...presentations.values()];
  let previous;
  const fresh = visible.filter(row => {
    const tracked = row.mesh_in_view && ['stereo', 'weak_stereo'].includes(row.placement);
    const unique = tracked && row.sequence !== previous;
    previous = tracked ? row.sequence : undefined;
    return unique;
  });
  const time = row => row.browser_paint_local ?? row.browser_paint;
  const span = visible.length > 1 ? time(visible.at(-1)) - time(visible[0]) : 0;
  const percentiles = values => {
    values = values.filter(Number.isFinite).sort((a, b) => a - b);
    if (!values.length) return null;
    const quantile = p => {
      const i = (values.length - 1) * p;
      const a = Math.floor(i), b = Math.ceil(i);
      return values[a] + (values[b] - values[a]) * (i - a);
    };
    return {p50: quantile(.5), p95: quantile(.95)};
  };
  return {
    visible_span_seconds: span / 1000,
    fresh_mesh_presentations: fresh.length,
    supported_stereo_presentations: fresh.filter(r => r.placement === 'stereo').length,
    weak_stereo_presentations: fresh.filter(r => r.placement === 'weak_stereo').length,
    fresh_mesh_hz: span > 0 ? 1000 * (fresh.length - Number(fresh[0] === visible[0])) / span : null,
    published_to_paint_ms: percentiles(fresh.map(r => r.browser_paint - r.host.published)),
    pair_ready_to_paint_ms: percentiles(fresh.map(r => r.browser_paint - r.host.pair_ready)),
    capture_to_paint_ms: percentiles(fresh.map(r => r.browser_paint - r.host.capture)),
    reconstructed_capture_to_paint_ms: percentiles(fresh.map(r =>
      r.browser_paint - r.host.pair_ready + r.stages.recorded_capture_to_pair_ready_ms)),
  };
}

export async function startProfile() {
  let clock = await synchronize();
  const interval = setInterval(async () => {
    try { clock = await synchronize(); } catch { /* Keep the previous local calibration. */ }
  }, 15000);
  window.addEventListener('pagehide', () => clearInterval(interval), {once: true});

  const holder = document.createElement('span');
  const save = document.createElement('button');
  save.textContent = 'Save profile';
  document.querySelector('#profile-tools').append(holder, save);
  const records = new Map();
  if (PerformanceObserver.supportedEntryTypes.includes('element')) {
    new PerformanceObserver(list => {
      for (const entry of list.getEntries()) {
        const row = records.get(entry.identifier);
        if (!row) continue;
        const t = entry.presentationTime || entry.renderTime;
        if (t > 0) {
          row.browser_paint_local = t;
          row.browser_paint = row.browser_offset + t;
          row.paint_source = entry.presentationTime ? 'presentationTime' : 'renderTime';
        }
      }
    }).observe({type: 'element', buffered: true});
  }
  save.onclick = () => {
    const frames = [...records.values()];
    const data = {user_agent: navigator.userAgent, summary: summarizePresentations(frames), frames};
    const url = URL.createObjectURL(new Blob([JSON.stringify(data)], {type: 'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'camteleop-latency.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  };

  let frame = 0;
  return (packet, received, inView) => {
    if (!packet.profile || document.visibilityState !== 'visible') return;
    const key = 'pose-' + ++frame;
    const row = {sequence: packet.sequence, placement: packet.placement || packet.status,
      mesh_in_view: inView, ...packet.profile, browser_offset: clock.offset,
      browser_clock_half_rtt: clock.half, browser_received: received + clock.offset,
      render_submitted: performance.now() + clock.offset};
    records.set(key, row);
    if (records.size > 4000) records.delete(records.keys().next().value);
    const label = document.createElement('span');
    label.style.display = 'inline-block';
    label.setAttribute('elementtiming', key);
    label.textContent = 'Frame ' + packet.sequence;
    holder.replaceChildren(label);
    requestAnimationFrame(() => { row.next_animation_frame = performance.now() + row.browser_offset; });
  };
}
