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

  function show(key, number) {
    const isCutoff = key === 'min_cutoff';
    const input = document.getElementById(key);
    const output = document.getElementById(isCutoff ? 'cutoff-value' : 'beta-value');
    input.value = number;
    output.value = Number(number).toFixed(1) + (isCutoff ? ' Hz' : '');
  }
  for (const key of ['min_cutoff', 'beta']) {
    const input = document.getElementById(key);
    const [, min, max] = parameters[key];
    input.min = min;
    input.max = max;
    show(key, settings[key]);
    input.addEventListener('input', () => {
      show(key, input.valueAsNumber);
      save({[key]: input.valueAsNumber});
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
