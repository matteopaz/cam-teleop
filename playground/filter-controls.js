export async function startFilterControls() {
  const endpoint = '/one-euro';
  const enabled = document.querySelector('#filter-enabled');
  const reset = document.querySelector('#filter-defaults');
  const controls = document.querySelector('#filter-parameters');
  const error = document.querySelector('#filter-error');
  const response = await fetch(endpoint, {cache: 'no-store'});
  if (!response.ok) throw new Error('Tracker unavailable');
  const {settings, parameters} = await response.json();
  let pending = {};
  let sending = false;

  // At most one write in flight. Coalesce intermediate slider positions without
  // losing changes to the other slider or a rapid raw/filtered toggle.
  async function save(changes) {
    Object.assign(pending, changes);
    if (sending) return;
    sending = true;
    try {
      while (Object.keys(pending).length) {
        const patch = pending;
        pending = {};
        const result = await fetch(endpoint, {method: 'POST',
          headers: {'Content-Type': 'application/json'}, body: JSON.stringify(patch)});
        if (!result.ok) throw new Error('Update failed');
      }
      error.textContent = '';
    } catch {
      error.textContent = 'Update failed. Reload to read tracker settings.';
    } finally {
      sending = false;
    }
  }

  // Logarithmic spacing keeps the strongest smoothing settings easy to select.
  // Zero is a separate speed-response stop for a fixed cutoff at all speeds.
  const scales = {};
  function show(key, number) {
    const input = document.getElementById(key);
    const isCutoff = key === 'min_cutoff';
    const output = document.getElementById(isCutoff ? 'cutoff-value' : 'beta-value');
    const {low, high, first} = scales[key];
    const position = number > 0 ? first + (1000 - first) * Math.log(number / low) / Math.log(high / low) : 0;
    input.value = Math.round(position);
    output.value = number + (isCutoff ? ' Hz' : '');
    input.setAttribute('aria-valuetext', output.value);
  }
  for (const key of ['min_cutoff', 'beta']) {
    const input = document.getElementById(key);
    const [, min, high] = parameters[key];
    const first = min === 0 ? 1 : 0;
    const low = first ? .01 : min;
    scales[key] = {low, high, first};
    input.min = 0;
    input.max = 1000;
    input.step = 1;
    show(key, settings[key]);
    input.addEventListener('input', () => {
      const position = input.valueAsNumber;
      const raw = position < first ? 0 : low * (high / low) ** ((position - first) / (1000 - first));
      const number = Math.min(high, Number(raw.toPrecision(4)));
      show(key, number);
      save({[key]: number});
    });
  }

  const updateEnabled = () => { controls.disabled = !enabled.checked; };
  enabled.checked = settings.enabled;
  updateEnabled();
  enabled.disabled = reset.disabled = false;
  enabled.addEventListener('change', () => {
    updateEnabled();
    save({enabled: enabled.checked});
  });
  reset.addEventListener('click', () => {
    const patch = {};
    for (const [key, [initial]] of Object.entries(parameters)) {
      patch[key] = initial;
      show(key, initial);
    }
    save(patch);
  });
}
