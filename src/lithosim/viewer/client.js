// Run manager of the served viewer: talks to the local LithoSim service.
const PRESETS = {
  default: {},
  hot: { f_mirror: 'silica', f_control: 'hold_cd', f_wafers: 4, f_c_stage: false, f_c_noise: false },
  contacts: { f_kind: 'contacts', f_pitch: 48, f_shape: 'annular', f_wafers: 2, f_trials: 4 },
  still: { f_c_stage: false, f_c_thermal: false, f_c_noise: false, f_wafers: 1 },
  defocus: { f_focus: 30 },
};
const DEFAULTS = {
  f_kind: 'line_space', f_pitch: 32, f_shape: 'dipole_x', f_na: 0.33, f_focus: 0, f_mirror: 'ule', f_tzc: 0,
  f_bandwidth: 150, f_control: 'fixed', f_c_stage: true, f_c_thermal: true, f_c_noise: true, f_wafers: 3, f_trials: 0, f_seed: 1,
};

export function connect(api, root) {
  const $ = (id) => root.querySelector('#' + id);
  let run = null, ws = null, paused = false;
  $('runpanel').style.display = 'block';
  const status = (t) => { $('status').textContent = t; root.dataset.status = t; };
  const busy = (b) => { $('run_start').disabled = b; $('run_pause').disabled = !b; $('run_cancel').disabled = !b; };
  const put = (v) => { for (const [k, x] of Object.entries(v)) { const e = $(k); if (e.type === 'checkbox') e.checked = x; else e.value = x; } };
  $('f_preset').addEventListener('change', (e) => put({ ...DEFAULTS, ...PRESETS[e.target.value] }));

  function config() {
    const pitch = +$('f_pitch').value, shape = $('f_shape').value, contacts = $('f_kind').value === 'contacts';
    const il = { shape, sigma: shape === 'dipole_x' || shape === 'quadrupole' ? 0.7 : 0.8 };
    if (shape === 'annular') il.sigma_in = 0.4;
    const mirror = $('f_mirror').value === 'silica'
      ? { material: 'fused silica' }
      : { material_overrides: { t_zc: `${295.15 + +$('f_tzc').value} K` } };
    const pattern = { kind: $('f_kind').value, pitch: `${pitch} nm`, cd: `${pitch / 2} nm` };
    if (contacts) pattern.n_pitches = 2;
    return {
      seed: +$('f_seed').value,
      lot: { wafers: +$('f_wafers').value },
      pattern,
      illumination: il,
      optics: { na: +$('f_na').value },
      stage: { wafer: { bandwidth: +$('f_bandwidth').value } },
      thermal: { mirror },
      dose: { control: $('f_control').value },
      resist: { stochastic: +$('f_trials').value },
      couplings: { stage: $('f_c_stage').checked, thermal: $('f_c_thermal').checked, dose_noise: $('f_c_noise').checked },
      inputs: { focus_offset: `${+$('f_focus').value} nm` },
    };
  }
  async function load(id) {
    const r = await fetch(`/runs/${id}/scene`);
    if (r.ok) api.setScene(await r.json(), true);
  }
  async function history(current) {
    const j = await (await fetch('/runs')).json();
    const done = j.runs.filter((r) => r.status === 'done').reverse();
    const sel = $('f_history');
    sel.replaceChildren();
    for (const r of done) {
      const o = document.createElement('option');
      o.value = r.run_id;
      o.textContent = `${new Date(r.created * 1000).toLocaleTimeString()} · ${r.run_id}`;
      sel.append(o);
    }
    if (current) sel.value = current;
    $('history').style.display = done.length > 1 ? 'block' : 'none';
  }
  $('f_history').addEventListener('change', (e) => load(e.target.value));
  $('run_start').addEventListener('click', async () => {
    const r = await fetch('/runs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(config()) });
    const j = await r.json();
    if (!r.ok) { status('rejected: ' + j.error); return; }
    run = j.run_id; paused = false; busy(true); $('run_progress').value = 0; status('queued');
    $('run_pause').textContent = 'Pause';
    ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/runs/${run}/events`);
    ws.onmessage = async (m) => {
      const e = JSON.parse(m.data);
      if (e.fraction != null) $('run_progress').value = e.fraction;
      if (e.kind === 'setup') status(`setting up: ${e.phase}`);
      else if (e.kind === 'phase') status(`wafer ${e.wafer + 1}: ${e.phase} · machine time ${e.t_sim.toFixed(1)} s`);
      else if (e.kind === 'wafer') status(`wafer ${e.wafer + 1} done · machine time ${e.t_sim.toFixed(1)} s`);
      else if (e.kind === 'state') {
        status(e.status + (e.error ? ': ' + e.error : ''));
        if (['done', 'failed', 'cancelled'].includes(e.status)) {
          busy(false);
          if (e.status === 'done') { await load(run); await history(run); }
        }
      }
    };
  });
  $('run_pause').addEventListener('click', async () => {
    paused = !paused;
    await fetch(`/runs/${run}/${paused ? 'pause' : 'resume'}`, { method: 'POST' });
    $('run_pause').textContent = paused ? 'Resume' : 'Pause';
  });
  $('run_cancel').addEventListener('click', () => fetch(`/runs/${run}/cancel`, { method: 'POST' }));
  history();
  return { load };
}
