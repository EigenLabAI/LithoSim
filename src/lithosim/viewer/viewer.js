// LithoSim viewer: draws a "lithosim-scene/1" description with Three.js.
// It holds no physics. Everything it shows comes from the scene; the only thing it
// computes is linear interpolation of stage poses between the stored samples.

const CMAPS = {
  viridis: ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'],
  magma: ['#000004', '#3b0f70', '#8c2981', '#de4968', '#fe9f6d', '#fcfdbf'],
  inferno: ['#000004', '#420a68', '#932667', '#dd513a', '#fca50a', '#fcffa4'],
  coolwarm: ['#3b4cc0', '#8db0fe', '#dddddd', '#f49a7b', '#b40426'],
  gray: ['#15181d', '#f2f2f2'],
};
const EXPLODE = {
  source: [-1.1, 0, -0.1], illuminator: [-0.45, -0.7, 0.35], 'reticle stage': [0, 0, 0.9],
  projection: [0, 0, 0], 'wafer stage': [0, -0.9, -0.1], frame: [0, 0, -0.7], optics: [0, 0, 0],
  enclosure: [0, 1.6, 0], handler: [1.2, 0, 0], cabinets: [0, 1.0, 0.9],
};
// transparent placeholder boxes of the scene that the detailed machinery replaces
const REPLACED = new Set(['optics_housing', 'illuminator_housing', 'vessel', 'base', 'wafer_chamber']);
const VIEWS = {
  machine: [[3.4, 2.5, 7.6], [-0.6, 0.55, 0]],
  optics: [[1.5, 1.55, 2.7], [-0.45, 0.9, 0]],
  source: [[-1.0, 0.7, 2.6], [-2.3, -0.25, 0]],
  wafer: [[1.25, 0.55, 1.6], [0.2, 0.0, 0]],
  reticle: [[0.9, 1.9, 1.5], [0.0, 1.55, 0]],
};

function hex(c) { const n = parseInt(c.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function ramp(name, t) {
  const s = CMAPS[name] || CMAPS.viridis, x = Math.min(Math.max(t, 0), 1) * (s.length - 1);
  const i = Math.min(Math.floor(x), s.length - 2), f = x - i, a = hex(s[i]), b = hex(s[i + 1]);
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
function floats(b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Float32Array(u.buffer);
}
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}
function nice(x) {
  const a = Math.abs(x);
  if (a === 0) return '0';
  if (a >= 1000 || a < 0.01) return x.toExponential(2);
  return x.toPrecision(3);
}

export function start(THREE, OrbitControls, root, options = {}) {
  const $ = (id) => root.querySelector('#' + id);
  const view = $('view');
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.localClippingEnabled = true;
  view.append(renderer.domElement);
  const BG = '#e7eaee';
  const scene3 = new THREE.Scene();
  scene3.background = new THREE.Color(BG);
  scene3.fog = new THREE.Fog(BG, 14, 30);
  if (options.RoomEnvironment) {
    // image-based lighting from a procedural studio: gives the metal its reflections
    const pm = new THREE.PMREMGenerator(renderer);
    scene3.environment = pm.fromScene(new options.RoomEnvironment(), 0.04).texture;
    scene3.environmentIntensity = 0.75;
  }
  const camera = new THREE.PerspectiveCamera(36, 1, 0.02, 80);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.zoomToCursor = true;
  controls.minDistance = 0.12;
  controls.maxDistance = 16;
  controls.maxPolarAngle = Math.PI * 0.52;
  let flight = null;
  function goTo(name, instant = false) {
    const [p0, t] = VIEWS[name] || VIEWS.machine;
    // a narrow view (an embedded frame, a phone) needs the camera further back
    const w = view.clientWidth || 800, h = view.clientHeight || 600, k = Math.max(1, 1.5 / (w / h));
    const p = p0.map((v, i) => t[i] + (v - t[i]) * k);
    if (instant) { camera.position.set(...p); controls.target.set(...t); flight = null; return; }
    flight = { p0: camera.position.clone(), t0: controls.target.clone(), p1: new THREE.Vector3(...p), t1: new THREE.Vector3(...t), s: 0 };
  }
  const home = () => goTo('machine', true);
  home();
  function zoom(factor) {
    const d = camera.position.clone().sub(controls.target);
    const len = Math.min(Math.max(d.length() * factor, controls.minDistance), controls.maxDistance);
    camera.position.copy(controls.target).add(d.setLength(len));
  }
  scene3.add(new THREE.HemisphereLight('#ffffff', '#b9bfc8', 0.55));
  const sun = new THREE.DirectionalLight('#ffffff', 2.2);
  sun.position.set(3.5, 7, 6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -5, right: 5, top: 4, bottom: -3, near: 0.5, far: 22 });
  sun.shadow.bias = -0.0004;
  sun.shadow.normalBias = 0.02;
  scene3.add(sun);
  const fill = new THREE.DirectionalLight('#dfe7ff', 0.6);
  fill.position.set(-4, 2, 5);
  scene3.add(fill);
  const floor = new THREE.Mesh(new THREE.CircleGeometry(40, 64), new THREE.MeshStandardMaterial({ color: BG, roughness: 0.55, metalness: 0.0 }));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -1.0;
  floor.receiveShadow = true;
  scene3.add(floor);
  let world = null, data = null, previous = null, selected = null, machinery = null, outline = null;
  const state = { t: 0, playing: false, speed: 0.25, explode: 0, byFidelity: false, last: performance.now() };
  const meshes = [], movers = [], groups = {}, rayLines = [], beamMeshes = [], extraPick = [];
  const clip = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 10);
  const greyMat = new THREE.MeshStandardMaterial({ color: '#8a8f98', metalness: 0.2, roughness: 0.7, side: THREE.DoubleSide });

  function resize() {
    const w = view.clientWidth || 800, h = view.clientHeight || 600;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(view);

  const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);
  function orient(mesh, from, to) {
    mesh.quaternion.setFromUnitVectors(from, V(to).normalize());
  }
  function material(o) {
    const optic = o.kind === 'mirror' || o.kind === 'lathe';
    const m = new THREE.MeshStandardMaterial({
      color: o.color || '#9aa3b2', metalness: optic ? 1.0 : o.kind === 'disc' ? 0.9 : 0.55,
      roughness: optic ? 0.07 : o.kind === 'disc' ? 0.16 : 0.42, side: THREE.DoubleSide,
      transparent: o.opacity != null, opacity: o.opacity ?? 1, depthWrite: o.opacity == null,
    });
    if (o.emissive) { m.emissive = new THREE.Color(o.color); m.emissiveIntensity = 1.6; }
    return m;
  }
  function build(o) {
    const Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);
    let mesh, g;
    if (REPLACED.has(o.id)) return null;
    if (o.kind === 'sphere') {
      mesh = new THREE.Mesh(new THREE.SphereGeometry(o.radius, 24, 16), material(o));
    } else if (o.kind === 'lathe') {
      g = new THREE.LatheGeometry(o.profile.map((p) => new THREE.Vector2(p[0], p[1])), 64);
      mesh = new THREE.Mesh(g, material(o));
      const R = o.rotation, m = new THREE.Matrix4();
      // lathe axis is local y; in the source frame the axis is z: (x, y, z)_l -> (x_l, -z_l, y_l)
      const fix = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1);
      m.set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1).multiply(fix);
      mesh.quaternion.setFromRotationMatrix(m);
    } else if (o.kind === 'cylinder' || o.kind === 'disc' || o.kind === 'mirror') {
      const h = o.kind === 'cylinder' ? o.height : o.kind === 'disc' ? o.thickness : 0.022;
      mesh = new THREE.Mesh(new THREE.CylinderGeometry(o.radius, o.radius, h, 48, 1, o.kind === 'cylinder'), material(o));
      orient(mesh, Y, o.axis || o.normal);
      if (o.kind === 'mirror') mesh.userData.back = V(o.normal).normalize().multiplyScalar(-0.011);
    } else if (o.kind === 'ring') {
      mesh = new THREE.Mesh(new THREE.TorusGeometry(o.radius, 0.006, 10, 40), material(o));
      orient(mesh, Z, o.axis);
    } else if (o.kind === 'box' || o.kind === 'plate') {
      mesh = new THREE.Mesh(new THREE.BoxGeometry(o.size[0], o.size[1], o.size[2]), material(o));
    } else if (o.kind === 'rect') {
      mesh = new THREE.Mesh(new THREE.PlaneGeometry(o.size[0], o.size[1]), new THREE.MeshBasicMaterial({ color: o.color, side: THREE.DoubleSide, transparent: true, opacity: 0.9 }));
    } else if (o.kind === 'beam') {
      const a = V(o.points[0]), b = V(o.points[1]), d = b.clone().sub(a);
      mesh = new THREE.Mesh(new THREE.CylinderGeometry(o.radius, o.radius, d.length(), 16), new THREE.MeshBasicMaterial({ color: o.color, transparent: true, opacity: 0.75 }));
      orient(mesh, Y, d.toArray());
      o = { ...o, position: a.add(d.multiplyScalar(0.5)).toArray() };
    } else if (o.kind === 'polyline') {
      g = new THREE.BufferGeometry().setFromPoints(o.points.map(V));
      mesh = new THREE.Line(g, new THREE.LineBasicMaterial({ color: o.color }));
      o = { ...o, position: [0, 0, 0] };
    } else return null;
    const p = V(o.position);
    if (o.offset) p.add(V(o.offset));
    if (mesh.userData.back) p.add(mesh.userData.back);
    mesh.position.copy(p);
    mesh.userData = { ...mesh.userData, id: o.id, base: p.clone(), obj: o, baseColor: o.color || '#9aa3b2' };
    return mesh;
  }

  function setScene(s, keepCamera = false) {
    if (data) previous = { summary: data.summary, lot: data.timeline.lot };
    data = s;
    if (world) scene3.remove(world);
    meshes.length = movers.length = rayLines.length = 0;
    for (const k of Object.keys(groups)) delete groups[k];
    world = new THREE.Group();
    const M = s.frames.machine_to_viewer.flat();
    world.matrixAutoUpdate = false;
    world.matrix.set(...M);
    scene3.add(world);
    const group = (name) => {
      if (!groups[name]) { groups[name] = new THREE.Group(); world.add(groups[name]); }
      return groups[name];
    };
    for (const o of s.objects) {
      const m = build(o);
      if (!m) continue;
      group(o.group).add(m);
      meshes.push(m);
      if (o.moves) movers.push(m);
    }
    for (const r of s.rays) {
      const g = new THREE.BufferGeometry().setFromPoints(r.points.map(V));
      const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: '#8f5cff', transparent: true, opacity: 0.18 + 0.6 * r.weight }));
      group(r.group).add(l);
      rayLines.push(l);
    }
    beamMeshes.length = extraPick.length = 0;
    machinery = null;
    if (outline) { scene3.remove(outline); outline = null; }
    buildBeam(s, group);
    if (options.buildMachine) {
      machinery = options.buildMachine(THREE, s.objects);
      for (const part of machinery.parts) {
        group(part.userData.obj.group).add(part);
        part.traverse((n) => { if (n.isMesh) { n.userData.part = part; n.userData.mat = n.material; extraPick.push(n); } });
      }
    }
    world.traverse((n) => {
      if (!n.material) return;
      if (!n.material.isShaderMaterial) n.material.clippingPlanes = [clip];
      if (n.isMesh && n.material.isMeshStandardMaterial && !n.material.transparent) { n.castShadow = true; n.receiveShadow = true; }
    });
    const tl = s.timeline.stage;
    state.t = tl ? tl.t[0] : 0;
    $('time').max = tl ? tl.t.length - 1 : 0;
    $('time').value = 0;
    $('play').disabled = !tl;
    if (!keepCamera) home();
    select(null);
    panels();
    apply();
    resize();
    root.dataset.ready = '1';
    root.dataset.objects = String(meshes.length);
  }

  // The beam envelope: soft violet tubes around the schematic chief ray. Brightest where
  // the line of sight passes through the middle of the tube, which reads as a volume.
  function buildBeam(s, group) {
    const cr = s.objects.find((o) => o.id === 'chief_ray');
    if (!cr) return;
    const pts = cr.points.map(V), n = pts.length;
    const width = (i) => {
      if (i === 0) return 0.012;
      if (i === n - 1) return 0.006;
      const near = s.objects.filter((o) => o.kind === 'mirror').find((o) => V(o.position).distanceTo(pts[i]) < 0.02);
      return near ? near.radius * 0.72 : 0.05;
    };
    const mat = (op, core) => new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
      uniforms: { uOp: { value: op }, uA: { value: new THREE.Color('#6a2cf0') }, uB: { value: new THREE.Color(core) } },
      vertexShader: 'varying vec3 vN; varying vec3 vV; void main(){ vec4 mv = modelViewMatrix * vec4(position,1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }',
      fragmentShader: 'uniform float uOp; uniform vec3 uA; uniform vec3 uB; varying vec3 vN; varying vec3 vV; void main(){ float f = pow(abs(dot(normalize(vN), normalize(vV))), 1.6); gl_FragColor = vec4(mix(uA, uB, f), uOp * (0.12 + 0.88 * f)); }',
    });
    const inner = mat(0.62, '#e6d8ff'), halo = mat(0.2, '#a987ff');
    const obj = {
      id: 'beam', name: 'EUV beam envelope', group: 'optics', fidelity: 'schematic',
      description: 'Envelope drawn around the schematic chief ray from the intermediate focus to the wafer. ' +
        'Its direction obeys the law of reflection at every mirror; its width is illustrative.',
      facts: { Wavelength: '13.5 nm', Segments: String(n - 1), 'Width': 'illustrative' },
    };
    for (let i = 0; i < n - 1; i++) {
      const d = pts[i + 1].clone().sub(pts[i]), mid = pts[i].clone().addScaledVector(d, 0.5);
      for (const [k, m] of [[1, inner], [1.45, halo]]) {
        const mesh = new THREE.Mesh(new THREE.CylinderGeometry(width(i + 1) * k, width(i) * k, d.length(), 28, 1, true), m);
        mesh.position.copy(mid);
        orient(mesh, new THREE.Vector3(0, 1, 0), d.toArray());
        mesh.renderOrder = 5;
        mesh.userData = { id: 'beam', obj, beam: true };
        group('optics').add(mesh);
        beamMeshes.push(mesh);
      }
    }
    // coloured spill light on the hardware around the optics, and the plasma
    for (const i of [2, 5, 8, 10]) {
      if (!pts[i]) continue;
      const l = new THREE.PointLight('#8a4dff', 0.5, 1.6, 2);
      l.position.copy(pts[i]);
      group('optics').add(l);
    }
    const pl = s.objects.find((o) => o.id === 'plasma');
    if (pl) {
      const l = new THREE.PointLight('#c9a8ff', 1.4, 2.2, 2);
      l.position.copy(V(pl.position));
      group('source').add(l);
      const c = el('canvas'); c.width = c.height = 128;
      const x = c.getContext('2d'), gr = x.createRadialGradient(64, 64, 0, 64, 64, 64);
      gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.2, 'rgba(214,190,255,.85)'); gr.addColorStop(1, 'rgba(120,70,255,0)');
      x.fillStyle = gr; x.fillRect(0, 0, 128, 128);
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false }));
      sp.scale.set(0.42, 0.42, 1);
      sp.position.copy(V(pl.position));
      group('source').add(sp);
    }
  }

  const same = (m) => selected && m.userData.id === selected.id;
  function apply() {
    // exploded view, colour mode, housings, rays
    for (const [name, g] of Object.entries(groups)) {
      const d = EXPLODE[name] || [0, 0, 0];
      g.position.set(d[0] * state.explode, d[1] * state.explode, d[2] * state.explode);
    }
    const housings = $('housings').checked, rays = $('rays').checked;
    for (const m of meshes) {
      const o = m.userData.obj;
      if (o.id === 'chief_ray') m.visible = false; // drawn as the beam envelope
      const leg = data.legend.find((l) => l.fidelity === o.fidelity);
      const col = state.byFidelity && leg ? leg.color : m.userData.baseColor;
      if (m.material.color) m.material.color.set(col);
      if (m.material.emissive && !o.emissive) {
        m.material.emissive.set(same(m) ? '#2f7bff' : '#000000');
        m.material.emissiveIntensity = same(m) ? 0.9 : 1;
      }
    }
    if (machinery) for (const part of machinery.parts) {
      part.visible = housings;
      part.traverse((n) => { if (n.isMesh) n.material = state.byFidelity ? greyMat : n.userData.mat; });
    }
    for (const b of beamMeshes) b.visible = rays;
    for (const l of rayLines) l.visible = rays;
    clip.constant = $('section').checked ? 0 : 10;
    if (outline) { scene3.remove(outline); outline = null; }
    if (selected && selected.part && selected.part.visible) {
      world.updateMatrixWorld(true);
      outline = new THREE.Box3Helper(new THREE.Box3().setFromObject(selected.part), '#2f7bff');
      scene3.add(outline);
    }
    pose();
  }

  function pose() {
    const tl = data && data.timeline.stage;
    let dw = [0, 0, 0], dm = [0, 0, 0], gate = 0, err = null;
    if (tl) {
      const x = Math.min(Math.max(+$('time').value, 0), tl.t.length - 1);
      const i = Math.min(Math.floor(x), tl.t.length - 2), f = x - i;
      const mix = (a, b) => a.map((v, k) => v + (b[k] - v) * f);
      dw = mix(tl.wafer[i], tl.wafer[i + 1]);
      dm = mix(tl.mask[i], tl.mask[i + 1]);
      err = mix(tl.error_nm[i], tl.error_nm[i + 1]);
      gate = tl.gate[i];
      state.t = tl.t[i] + (tl.t[i + 1] - tl.t[i]) * f;
    }
    for (const m of movers) {
      const d = m.userData.obj.moves === 'wafer' ? dw : dm;
      m.position.set(m.userData.base.x + d[0], m.userData.base.y + d[1], m.userData.base.z + d[2]);
    }
    const slit = meshes.find((m) => m.userData.id === 'slit');
    if (slit) slit.material.opacity = gate ? 0.95 : 0.2;
    $('clock').textContent = tl
      ? `machine time ${(state.t * 1e3).toFixed(1)} ms · slit ${gate ? 'open' : 'closed'}` +
        (err ? ` · stage error x ${err[0].toFixed(2)} nm, y ${err[1].toFixed(2)} nm` : '')
      : 'no stage record in this run';
    charts();
  }

  function select(mesh) {
    // a scene object (one mesh), the beam, or an assembly of the decorative machinery
    const part = mesh && (mesh.userData.part || (mesh.userData.obj && mesh.isGroup ? mesh : null));
    const o = mesh ? (part ? part.userData.obj : mesh.userData.obj) : null;
    selected = o ? { id: o.id, part } : null;
    const box = $('info');
    box.replaceChildren();
    if (!mesh) {
      delete root.dataset.selected;
      box.append(el('p', { class: 'hint', text: 'Click a part of the machine to see what it is and what the engines computed for it. Double-click to fly to it.' }));
      if (data) apply();
      return;
    }
    const leg = data.legend.find((l) => l.fidelity === o.fidelity);
    box.append(
      el('h3', { text: o.name }),
      el('span', { class: 'badge', style: `background:${leg.color}`, title: leg.meaning, text: o.fidelity }),
      el('span', { class: 'module', text: ' ' + o.group }),
      el('p', { text: o.description }),
    );
    const t = el('table');
    for (const [k, v] of Object.entries(o.facts)) t.append(el('tr', {}, el('td', { text: k }), el('td', { text: v })));
    box.append(t);
    root.dataset.selected = o.id;
    apply();
  }

  // ------------------------------------------------------------- side panels
  function drawMap(canvas, m) {
    const [h, w] = m.shape, a = floats(m.data), [lo, hi] = m.range;
    const off = el('canvas'); off.width = w; off.height = h;
    const ctx = off.getContext('2d'), img = ctx.createImageData(w, h);
    for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
      const v = a[(h - 1 - i) * w + j], c = ramp(m.cmap, (v - lo) / (hi - lo || 1)), k = 4 * (i * w + j);
      img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const c2 = canvas.getContext('2d');
    c2.imageSmoothingEnabled = w < 100;
    c2.drawImage(off, 0, 0, canvas.width, canvas.height);
    // scale bar: a round length close to a quarter of the width
    const span = m.extent[1] - m.extent[0], target = span / 4, p = Math.pow(10, Math.floor(Math.log10(target)));
    const len = [1, 2, 5, 10].map((k) => k * p).reduce((b, v) => (Math.abs(v - target) < Math.abs(b - target) ? v : b));
    const px = (len / span) * canvas.width;
    c2.fillStyle = 'rgba(0,0,0,.55)'; c2.fillRect(6, canvas.height - 22, px + 8, 18);
    c2.fillStyle = '#fff'; c2.fillRect(10, canvas.height - 9, px, 2);
    c2.font = '10px system-ui'; c2.fillText(`${nice(len)} ${m.unit}`, 10, canvas.height - 12);
  }
  function panels() {
    const maps = $('maps');
    maps.replaceChildren();
    for (const [key, m] of Object.entries(data.maps)) {
      const c = el('canvas', { width: 150, height: 150, 'data-map': key });
      const leg = data.legend.find((l) => l.fidelity === m.fidelity);
      maps.append(el('figure', { title: m.note || '' }, c,
        el('figcaption', {}, el('b', { text: m.title }), el('br'),
          el('span', { class: 'badge', style: `background:${leg.color}`, text: m.fidelity }),
          el('span', { text: ` ${nice(m.range[0])} … ${nice(m.range[1])}` }))));
      drawMap(c, m);
    }
    const sum = $('summary');
    sum.replaceChildren();
    const t = el('table');
    t.append(el('tr', {}, el('th', { text: '' }), el('th', { text: 'this run' }), previous ? el('th', { text: 'previous run' }) : null));
    for (const [k, v] of Object.entries(data.summary)) {
      t.append(el('tr', {}, el('td', { text: k }), el('td', { text: v }), previous ? el('td', { class: 'prev', text: previous.summary[k] ?? '' }) : null));
    }
    sum.append(t);
    if (data.flags.length) sum.append(el('p', { class: 'flag', text: 'Flags: ' + data.flags.join('; ') }));
    const leg = $('legend');
    leg.replaceChildren();
    for (const l of data.legend) leg.append(el('div', {}, el('span', { class: 'badge', style: `background:${l.color}`, text: l.fidelity }), el('span', { text: ' ' + l.meaning })));
    const led = $('ledger');
    led.replaceChildren();
    const max = data.ledger[0].in_W, lt = el('table');
    for (const r of data.ledger) {
      const bar = el('div', { class: 'bar', style: `width:${Math.max(100 * Math.log10(1 + 1e4 * r.in_W / max) / 4, 1)}%` });
      lt.append(el('tr', { title: `lost here: ${nice(r.lost_W)} W (${r.lost_to}); from the ${r.engine} engine` },
        el('td', { text: r.element }), el('td', { class: 'num', text: nice(r.in_W) + ' W' }), el('td', { class: 'barcell' }, bar)));
    }
    led.append(lt);
  }
  function plot(canvas, series, cursor, labels) {
    const c = canvas.getContext('2d'), W = canvas.width, H = canvas.height;
    c.clearRect(0, 0, W, H);
    c.fillStyle = '#171b21'; c.fillRect(0, 0, W, H);
    const xs = series.flatMap((s) => s.x), ys = series.flatMap((s) => s.y);
    if (!xs.length) return;
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const X = (x) => 34 + (W - 42) * (x - x0) / (x1 - x0 || 1), Y = (y) => H - 16 - (H - 30) * (y - y0) / (y1 - y0 || 1);
    c.strokeStyle = '#3a414c'; c.strokeRect(34, 14, W - 42, H - 30);
    c.fillStyle = '#9aa3b2'; c.font = '10px system-ui';
    c.fillText(nice(y1), 2, 20); c.fillText(nice(y0), 2, H - 16); c.fillText(labels.x, W - 70, H - 3); c.fillText(labels.y, 36, 10);
    for (const s of series) {
      c.strokeStyle = s.color; c.setLineDash(s.dash || []); c.lineWidth = 1.5; c.beginPath();
      s.x.forEach((x, i) => (i ? c.lineTo(X(x), Y(s.y[i])) : c.moveTo(X(x), Y(s.y[i]))));
      c.stroke();
      if (s.x.length < 40) for (let i = 0; i < s.x.length; i++) { c.fillStyle = s.color; c.fillRect(X(s.x[i]) - 2, Y(s.y[i]) - 2, 4, 4); }
    }
    c.setLineDash([]);
    if (labels.band) { c.fillStyle = 'rgba(244,194,13,.18)'; c.fillRect(X(labels.band[0]), 14, X(labels.band[1]) - X(labels.band[0]), H - 30); }
    if (cursor != null) { c.strokeStyle = '#fff'; c.beginPath(); c.moveTo(X(cursor), 14); c.lineTo(X(cursor), H - 16); c.stroke(); }
  }
  function charts() {
    const tl = data.timeline.stage, lot = data.timeline.lot;
    if (tl) plot($('chart_stage'), [
      { x: tl.t, y: tl.error_nm.map((e) => e[0]), color: '#5aa9ff' },
      { x: tl.t, y: tl.error_nm.map((e) => e[1]), color: '#ff9f5a' },
    ], state.t, { x: 'time [s]', y: 'wafer stage error [nm]: x blue, y orange; band = exposure of the site', band: tl.window });
    if (lot) {
      const s = [{ x: lot.wafer.map((w) => w + 1), y: lot.cd_nm, color: '#7be08a' }];
      if (previous && previous.lot) s.push({ x: previous.lot.wafer.map((w) => w + 1), y: previous.lot.cd_nm, color: '#7be08a', dash: [4, 3] });
      plot($('chart_lot'), s, null, { x: 'wafer', y: 'printed CD [nm]' + (previous ? ' (dashed: previous run)' : '') });
    }
  }

  // ------------------------------------------------------------- interaction
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
  let down = null;
  renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    select(pick(e));
  });
  function pick(e) {
    const r = renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const shown = (m) => { for (let n = m; n; n = n.parent) if (!n.visible) return false; return true; };
    const pool = [...meshes.filter((m) => m.isMesh), ...extraPick, ...beamMeshes].filter(shown);
    const hits = ray.intersectObjects(pool, false).filter((h) => clip.distanceToPoint(h.point) >= 0);
    // a simulated or schematic part wins over the beam drawn around it
    const hit = hits.find((h) => !h.object.userData.beam) || hits[0];
    return hit ? hit.object : null;
  }
  renderer.domElement.addEventListener('dblclick', (e) => {
    const m = pick(e);
    if (!m) return;
    const b = new THREE.Box3().setFromObject(m.userData.part || m), c = b.getCenter(new THREE.Vector3());
    const size = Math.max(b.getSize(new THREE.Vector3()).length(), 0.25);
    const dir = camera.position.clone().sub(controls.target).normalize();
    flight = { p0: camera.position.clone(), t0: controls.target.clone(), p1: c.clone().addScaledVector(dir, size * 1.6), t1: c, s: 0 };
  });
  $('zoom_in').addEventListener('click', () => zoom(0.75));
  $('zoom_out').addEventListener('click', () => zoom(1 / 0.75));
  $('viewsel').addEventListener('change', (e) => goTo(e.target.value));
  $('explode').addEventListener('input', (e) => { state.explode = +e.target.value; apply(); });
  for (const id of ['housings', 'rays', 'section']) $(id).addEventListener('change', apply);
  $('fidelity').addEventListener('change', (e) => { state.byFidelity = e.target.checked; apply(); });
  $('time').addEventListener('input', pose);
  $('play').addEventListener('click', () => { state.playing = !state.playing; $('play').textContent = state.playing ? 'Pause' : 'Play'; });
  $('speed').addEventListener('change', (e) => { state.speed = +e.target.value; });
  $('reset').addEventListener('click', () => { $('viewsel').value = 'machine'; goTo('machine'); });

  function frame(now) {
    const dt = (now - state.last) / 1000;
    state.last = now;
    const tl = data && data.timeline.stage;
    if (state.playing && tl) {
      // advance in machine time, independent of the frame rate
      const span = tl.t[tl.t.length - 1] - tl.t[0], n = tl.t.length - 1;
      let x = +$('time').value + (dt * state.speed / span) * n;
      if (x >= n) x = 0;
      $('time').value = x;
      pose();
    }
    if (flight) {
      flight.s = Math.min(flight.s + dt / 0.7, 1);
      const k = flight.s * flight.s * (3 - 2 * flight.s);
      camera.position.lerpVectors(flight.p0, flight.p1, k);
      controls.target.lerpVectors(flight.t0, flight.t1, k);
      if (flight.s >= 1) flight = null;
    }
    controls.update();
    renderer.render(scene3, camera);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  const api = {
    setScene,
    select: (id) => select(meshes.find((m) => m.userData.id === id) || beamMeshes.find((m) => m.userData.id === id)
      || (machinery && machinery.parts.find((p) => p.userData.obj.id === id)) || null),
    ids: () => [...new Set([...meshes.map((m) => m.userData.id), ...beamMeshes.map((m) => m.userData.id),
      ...(machinery ? machinery.parts.map((p) => p.userData.obj.id) : [])])],
    view: goTo, zoom, camera, controls,
  };
  window.lithosimViewer = api;
  return api;
}
