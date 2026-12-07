// Decorative machinery of the LithoSim viewer.
//
// Everything built here is DECORATIVE: frame, enclosure, vessels, mounts, cabinets,
// pipework, the wafer handler. None of it comes from an engine and none of it is a
// drawing of any real product; it is an original layout wrapped around the simulated
// and schematic parts of the scene so that the machine reads as a machine. Each
// assembly declares that in the facts the viewer shows when it is clicked.
//
// Coordinates are the machine frame of the scene (metres, z up, the open cut face
// towards -y). `objects` are the scene's own objects: mirror mounts are placed from
// their positions and normals, the source vessel from the collector's frame.

export function buildMachine(THREE, objects) {
  const V = (x, y, z) => new THREE.Vector3(x, y, z);
  const Y = V(0, 1, 0);
  const std = (color, metalness, roughness, extra = {}) =>
    new THREE.MeshStandardMaterial({ color, metalness, roughness, ...extra });
  const M = {
    white: std('#eef1f5', 0.05, 0.42),
    navy: std('#17213a', 0.35, 0.5),
    steel: std('#b4bcc8', 0.92, 0.3),
    dark: std('#444c58', 0.75, 0.48),
    wall: std('#2c323b', 0.55, 0.62, { side: THREE.DoubleSide }),
    cast: std('#8d96a3', 0.45, 0.6),
    black: std('#16191e', 0.4, 0.55),
    copper: std('#c2763f', 1.0, 0.32),
    granite: std('#3a3f47', 0.2, 0.35),
    label: std('#f2c230', 0.1, 0.6),
    foup: std('#e88a2a', 0.0, 0.25, { transparent: true, opacity: 0.55 }),
    hoseBlue: std('#2f6fd0', 0.1, 0.5),
    hoseBlack: std('#1b1d21', 0.2, 0.6),
    hoseYellow: std('#d9b21c', 0.1, 0.55),
    hoseGreen: std('#2e9b6b', 0.1, 0.55),
    led: new THREE.MeshBasicMaterial({ color: '#58e08a' }),
    ledBlue: new THREE.MeshBasicMaterial({ color: '#5aa9ff' }),
    wafer: std('#2b3440', 0.9, 0.18),
  };
  const parts = [];
  const root = new THREE.Group();

  function assembly(id, name, group, description, facts = {}) {
    const g = new THREE.Group();
    g.userData.obj = {
      id, name, group, fidelity: 'decorative', description, housing: true,
      facts: { Drawn: 'for orientation only', 'From an engine': 'no', ...facts },
    };
    root.add(g);
    parts.push(g);
    return g;
  }
  function put(g, geom, mat, pos, quat) {
    const m = new THREE.Mesh(geom, mat);
    m.position.copy(pos);
    if (quat) m.quaternion.copy(quat);
    g.add(m);
    return m;
  }
  const box = (g, mat, x, y, z, sx, sy, sz) => put(g, new THREE.BoxGeometry(sx, sy, sz), mat, V(x, y, z));
  const along = (axis) => new THREE.Quaternion().setFromUnitVectors(Y, axis.clone().normalize());
  function rod(g, mat, a, b, r, seg = 14) {
    const d = b.clone().sub(a);
    return put(g, new THREE.CylinderGeometry(r, r, d.length(), seg), mat, a.clone().addScaledVector(d, 0.5), along(d));
  }
  function basis(ex, ey, ez) {
    return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(ex, ey, ez));
  }
  function hose(g, mat, pts, r = 0.014) {
    const c = new THREE.CatmullRomCurve3(pts.map((p) => V(...p)), false, 'catmullrom', 0.35);
    return put(g, new THREE.TubeGeometry(c, Math.max(pts.length * 10, 24), r, 8), mat, V(0, 0, 0));
  }
  function rack(g, x, y, z, sx, sy, sz, rows, cols, seed = 1) {
    // an electronics cabinet seen from the front (-y): body and a grid of modules
    box(g, M.black, x, y, z, sx, sy, sz);
    const w = (sx - 0.04) / cols, h = (sz - 0.04) / rows, yf = y - sy / 2 - 0.006;
    let k = seed;
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
      k = (k * 16807) % 2147483647;
      const cx = x - sx / 2 + 0.02 + w * (j + 0.5), cz = z - sz / 2 + 0.02 + h * (i + 0.5);
      box(g, k % 3 ? M.dark : M.cast, cx, yf, cz, w * 0.92, 0.012, h * 0.86);
      box(g, k % 5 ? M.led : M.ledBlue, cx - w * 0.32, yf - 0.008, cz + h * 0.25, 0.009, 0.004, 0.009);
      if (k % 6 === 0) box(g, M.label, cx + w * 0.25, yf - 0.008, cz - h * 0.2, 0.022, 0.004, 0.014);
    }
  }

  const X0 = -3.5, X1 = 2.3, Y0 = -0.95, Y1 = 1.0, Z0 = -0.95, Z1 = 2.25;

  // ------------------------------------------------------------- enclosure
  {
    const g = assembly('enclosure', 'Enclosure and frame', 'enclosure',
      'Outer frame and panels, drawn cut open along the front so that the inside is visible.',
      { 'Outer size (drawn)': `${(X1 - X0).toFixed(1)} × ${(Y1 - Y0).toFixed(1)} × ${(Z1 - Z0).toFixed(1)} m` });
    const cx = (X0 + X1) / 2, cz = (Z0 + Z1) / 2;
    box(g, M.white, cx, Y1 + 0.02, cz, X1 - X0, 0.04, Z1 - Z0); // back wall
    box(g, M.white, X0 - 0.02, (Y0 + Y1) / 2, cz, 0.04, Y1 - Y0, Z1 - Z0); // source end
    box(g, M.white, X1 + 0.02, 0.5, cz, 0.04, 1.0, Z1 - Z0); // handler end, back half only
    box(g, M.white, cx, 0.62, Z1 + 0.02, X1 - X0, 0.76, 0.04); // roof strip at the back
    const t = 0.07;
    for (const z of [Z0, Z1]) for (const y of [Y0, Y1]) box(g, M.navy, cx, y, z, X1 - X0 + t, t, t);
    for (const z of [Z0, Z1]) for (const x of [X0, X1]) box(g, M.navy, x, (Y0 + Y1) / 2, z, t, Y1 - Y0 + t, t);
    for (const x of [X0, X1]) for (const y of [Y0, Y1]) box(g, M.navy, x, y, cz, t, t, Z1 - Z0 + t);
    for (const x of [-1.32, 1.08]) { // bay posts at the back, and the roof beams above them
      box(g, M.navy, x, Y1, cz, t, t, Z1 - Z0);
      box(g, M.navy, x, (Y0 + Y1) / 2, Z1, t, Y1 - Y0, t);
    }
    box(g, M.granite, cx, (Y0 + Y1) / 2, Z0 - 0.03, X1 - X0 + 0.3, Y1 - Y0 + 0.3, 0.06); // plinth
    const seam = std('#c9ced6', 0.1, 0.6);
    for (let x = X0 + 0.725; x < X1 - 0.1; x += 0.725) box(g, seam, x, Y1 - 0.002, cz, 0.012, 0.006, Z1 - Z0 - 0.1);
    for (const z of [-0.2, 0.62, 1.44]) box(g, seam, cx, Y1 - 0.002, z, X1 - X0 - 0.1, 0.006, 0.012);
    for (const z of [-0.2, 0.62, 1.44]) box(g, seam, X0 + 0.002, (Y0 + Y1) / 2, z, 0.006, Y1 - Y0 - 0.1, 0.012);
    for (let x = X0 + 0.3; x < X1; x += 0.3) box(g, M.dark, x, (Y0 + Y1) / 2, Z0 + 0.004, 0.008, Y1 - Y0 - 0.1, 0.008); // floor grating
  }

  // ------------------------------------------------- base frame and cabinets
  {
    const g = assembly('base_frame', 'Base frame and service cabinets', 'frame',
      'Machine base under the wafer stage with a row of service cabinets along the front.');
    box(g, M.cast, 0.25, 0.05, -0.6, 2.5, 1.7, 0.66);
    box(g, M.granite, 0.25, 0.0, -0.21, 2.3, 1.5, 0.1); // stage base with the magnet plate
    for (let i = 0; i < 12; i++) for (let j = 0; j < 7; j++) {
      if ((i + j) % 2) continue;
      box(g, M.dark, -0.8 + 0.19 * i, -0.6 + 0.2 * j, -0.157, 0.17, 0.18, 0.006);
    }
    for (let i = 0; i < 5; i++) {
      const x = -0.75 + 0.5 * i;
      box(g, M.white, x, -0.812, -0.6, 0.46, 0.03, 0.58);
      box(g, M.dark, x + 0.17, -0.832, -0.52, 0.02, 0.012, 0.16); // handle
      box(g, M.label, x - 0.14, -0.83, -0.4, 0.06, 0.006, 0.05); // caution label
      box(g, M.label, x - 0.14, -0.83, -0.78, 0.06, 0.006, 0.05);
    }
    for (const x of [-0.95, 1.45]) for (const y of [-0.72, 0.82]) rod(g, M.dark, V(x, y, Z0), V(x, y, -0.93), 0.09, 18);
  }

  // ---------------------------------------------------------- source vessel
  {
    const col = objects.find((o) => o.id === 'collector');
    const ves = objects.find((o) => o.id === 'vessel') || { position: [-2.31, 0, -0.36], axis: [0.5, 0, 0.866], radius: 0.42, height: 1.15 };
    const plasma = V(...(col ? col.position : [-2.4, 0, -0.516]));
    const ax = V(...ves.axis).normalize(), c = V(...ves.position), R = ves.radius, H = ves.height;
    const back = V(0, 1, 0), ex = ax.clone().cross(back).normalize(); // up-left of the axis
    const g = assembly('source_vessel', 'Source vessel', 'source',
      'Vacuum vessel around the tin plasma and the collector, drawn with its front half removed. ' +
      'The plasma, the collector and its rays inside are simulated; the vessel is not.',
      { 'Drawn radius': `${R.toFixed(2)} m`, 'Drawn length': `${H.toFixed(2)} m` });
    const q = basis(ex, ax, back);
    put(g, new THREE.CylinderGeometry(R, R, H, 56, 1, true, -Math.PI / 2, Math.PI), M.wall, c, q);
    put(g, new THREE.CylinderGeometry(R + 0.025, R + 0.025, H, 56, 1, true, -Math.PI / 2, Math.PI), M.steel, c, q);
    const qt = basis(ex.clone().negate(), back, ax); // half tori on the back side
    for (const s of [-0.5, 0.5]) {
      put(g, new THREE.TorusGeometry(R + 0.03, 0.035, 12, 40, Math.PI), M.steel, c.clone().addScaledVector(ax, s * H), qt);
    }
    for (const s of [-0.2, 0.16]) { // field coils
      put(g, new THREE.TorusGeometry(R + 0.12, 0.075, 14, 44, Math.PI), M.copper, c.clone().addScaledVector(ax, s * H), qt);
      put(g, new THREE.TorusGeometry(R + 0.12, 0.09, 14, 44, Math.PI * 0.16), M.dark, c.clone().addScaledVector(ax, s * H), qt);
    }
    const lower = c.clone().addScaledVector(ax, -H / 2);
    put(g, new THREE.CircleGeometry(R, 40, 0, Math.PI), M.wall, lower, basis(ex.clone().negate(), back, ax));
    // turbomolecular pumps on the back and top
    for (const [s, dir] of [[0.28, ex.clone().add(back).normalize()], [-0.05, back.clone()], [0.3, back.clone().sub(ex).normalize()]]) {
      const p0 = c.clone().addScaledVector(ax, s * H).addScaledVector(dir, R);
      rod(g, M.steel, p0, p0.clone().addScaledVector(dir, 0.1), 0.085, 24);
      rod(g, M.dark, p0.clone().addScaledVector(dir, 0.1), p0.clone().addScaledVector(dir, 0.34), 0.11, 24);
      rod(g, M.steel, p0.clone().addScaledVector(dir, 0.34), p0.clone().addScaledVector(dir, 0.37), 0.12, 24);
    }
    // droplet generator from above, tin catcher below, both in the plane of the cut
    rod(g, M.steel, plasma.clone().addScaledVector(ex, 0.16), plasma.clone().addScaledVector(ex, 0.62), 0.022);
    rod(g, M.dark, plasma.clone().addScaledVector(ex, 0.62), plasma.clone().addScaledVector(ex, 0.86), 0.06, 20);
    rod(g, M.steel, plasma.clone().addScaledVector(ex, -0.2), plasma.clone().addScaledVector(ex, -0.5), 0.035);
    rod(g, M.dark, plasma.clone().addScaledVector(ex, -0.5), plasma.clone().addScaledVector(ex, -0.62), 0.07, 20);
    // intermediate-focus aperture at the top of the vessel
    const top = c.clone().addScaledVector(ax, H / 2);
    put(g, new THREE.CylinderGeometry(0.1, R * 0.8, 0.2, 40, 1, true, -Math.PI / 2, Math.PI), M.steel, top.clone().addScaledVector(ax, 0.1), q);
    // cradle
    for (const s of [-0.3, 0.3]) {
      const p = c.clone().addScaledVector(ax, s * H);
      rod(g, M.navy, V(p.x, 0.55, p.z - 0.2), V(p.x - 0.1, 0.62, Z0), 0.04);
      rod(g, M.navy, V(p.x, 0.55, p.z - 0.2), V(p.x + 0.25, 0.62, Z0), 0.04);
    }
    const las = objects.find((o) => o.id === 'laser');
    if (las) {
      const a = V(...las.points[0]), b = V(...las.points[1]), d = b.clone().sub(a).normalize();
      const g2 = assembly('laser_delivery', 'Drive-laser beam delivery', 'source',
        'Duct that brings the drive laser to the vessel. The laser pulse itself is an input of the source engine.');
      const end = a.clone().addScaledVector(d, 0.12);
      put(g2, new THREE.CylinderGeometry(0.06, 0.06, 0.5, 24, 1, true, -Math.PI / 2, Math.PI), M.steel,
        end.clone().addScaledVector(d, -0.25), basis(d.clone().cross(back).normalize(), d, back));
      box(g2, M.dark, a.x - 0.25, 0.3, Z0 + 0.14, 0.7, 0.5, 0.28);
      box(g2, M.white, -3.05, 0.45, Z0 + 0.45, 0.7, 0.8, 0.9);
      rack(g2, -3.05, 0.45, Z0 + 0.45, 0.6, 0.82, 0.8, 7, 4, 7);
    }
  }

  // ------------------------------------------- mirror cells, optics modules
  function cells(g, ids, yWall) {
    for (const o of objects) {
      if (o.kind !== 'mirror' || !ids(o.id)) continue;
      const n = V(...o.normal).normalize(), p = V(...o.position), r = o.radius;
      const cc = p.clone().addScaledVector(n, -0.058);
      put(g, new THREE.CylinderGeometry(r * 1.22, r * 1.12, 0.07, 40), M.dark, cc, along(n));
      put(g, new THREE.TorusGeometry(r * 1.08, 0.012, 10, 44), M.steel, p.clone().addScaledVector(n, -0.012), new THREE.Quaternion().setFromUnitVectors(V(0, 0, 1), n));
      const foot = cc.clone().addScaledVector(n, -0.05);
      rod(g, M.steel, cc, foot, 0.035);
      rod(g, M.cast, foot, V(foot.x, yWall, foot.z), 0.028);
      rod(g, M.steel, V(foot.x, yWall - 0.03, foot.z), V(foot.x, yWall, foot.z), 0.07, 20);
      for (let k = 0; k < 3; k++) { // three actuators around the cell
        const a = (k * 2 * Math.PI) / 3 + 0.5;
        const u = V(1, 0, 0).cross(n).normalize(), w = n.clone().cross(u);
        const e = cc.clone().addScaledVector(u, Math.cos(a) * r * 1.2).addScaledVector(w, Math.sin(a) * r * 1.2);
        rod(g, M.copper, e.clone().addScaledVector(n, -0.03), e.clone().addScaledVector(n, 0.03), 0.014);
      }
    }
  }
  {
    const g = assembly('illuminator_module', 'Illuminator module', 'illuminator',
      'Vessel wall and mirror cells of the illuminator. The mirrors are placed schematically; ' +
      'their number and reflectance enter the energy ledger as assumed values.');
    box(g, M.wall, -0.98, 0.32, 0.98, 1.3, 0.05, 1.5);
    box(g, M.dark, -1.63, 0.1, 0.98, 0.05, 0.44, 1.5);
    box(g, M.dark, -0.98, 0.1, 0.24, 1.3, 0.44, 0.04);
    for (const x of [-1.4, -0.98, -0.56]) box(g, M.dark, x, 0.285, 0.98, 0.04, 0.03, 1.5); // ribs
    cells(g, (id) => id.startsWith('illuminator'), 0.3);
  }
  {
    const g = assembly('projection_module', 'Projection optics box', 'projection',
      'Vessel wall and mirror cells of the projection optics. Mirror 1 is the heated mirror of the ' +
      'thermal engine; the other five are placed schematically.');
    box(g, M.wall, 0.02, 0.42, 0.72, 0.9, 0.05, 1.5);
    box(g, M.dark, 0.46, 0.3, 0.72, 0.05, 0.24, 1.5);
    box(g, M.dark, -0.3, 0.33, 0.72, 0.04, 0.16, 1.5);
    for (const z of [0.2, 0.72, 1.24]) box(g, M.dark, 0.02, 0.385, z, 0.9, 0.03, 0.04);
    cells(g, (id) => id.startsWith('projection'), 0.4);
  }
  {
    const g = assembly('metrology_frame', 'Metrology frame', 'frame',
      'Stiff frame that carries the optics and the position sensors, on four vibration isolators.');
    box(g, M.cast, 0.1, 0.62, 0.02, 1.9, 0.6, 0.08);
    box(g, M.cast, 0.1, 0.88, 0.75, 1.9, 0.08, 1.5);
    for (const x of [-0.78, 0.98]) for (const y of [0.4, 0.86]) {
      rod(g, M.steel, V(x, y, -0.16), V(x, y, -0.02), 0.07, 20);
      rod(g, M.black, V(x, y, -0.1), V(x, y, -0.06), 0.085, 20);
    }
    rod(g, M.dark, V(0.62, 0.36, 0.02), V(0.62, 0.0, 0.1), 0.03); // alignment sensor arm
    rod(g, M.steel, V(0.62, 0.0, 0.03), V(0.62, 0.0, 0.16), 0.045, 20);
  }

  {
    const g = assembly('vacuum_system', 'Vacuum pumps and supports', 'frame',
      'Pedestal under the illuminator with its pumps, and the tin and gas supply of the source bay. ' +
      'The vacuum engine models the chambers as a network of volumes and conductances, not this hardware.');
    for (const x of [-1.55, -0.45]) for (const y of [-0.05, 0.28]) rod(g, M.navy, V(x, y, 0.22), V(x, y, Z0), 0.04);
    box(g, M.navy, -1.0, 0.28, -0.3, 1.16, 0.05, 0.05);
    rod(g, M.navy, V(-1.55, 0.28, 0.2), V(-0.45, 0.28, Z0 + 0.05), 0.022);
    rod(g, M.navy, V(-0.45, 0.28, 0.2), V(-1.55, 0.28, Z0 + 0.05), 0.022);
    for (const x of [-1.3, -0.72]) { // turbo pumps hanging under the vessel
      rod(g, M.steel, V(x, 0.1, 0.22), V(x, 0.1, 0.12), 0.12, 28);
      rod(g, M.dark, V(x, 0.1, 0.12), V(x, 0.1, -0.2), 0.15, 28);
      rod(g, M.steel, V(x, 0.1, -0.2), V(x, 0.1, -0.24), 0.16, 28);
      for (let k = 0; k < 8; k++) rod(g, M.black, V(x, 0.1, 0.08 - 0.035 * k), V(x, 0.1, 0.07 - 0.035 * k), 0.156, 28);
      hose(g, M.steel, [[x, 0.1, -0.24], [x, 0.2, -0.4], [x + 0.05, 0.5, -0.55], [x + 0.05, 0.7, -0.7]], 0.035);
    }
    box(g, M.dark, -1.0, 0.72, -0.7, 0.9, 0.4, 0.44); // roughing pumps
    box(g, M.label, -1.25, 0.515, -0.6, 0.08, 0.006, 0.06);
    // tin and gas supply of the source bay
    box(g, M.white, -3.1, -0.55, -0.55, 0.56, 0.6, 0.76);
    box(g, M.black, -2.815, -0.55, -0.4, 0.008, 0.36, 0.3);
    box(g, M.label, -2.812, -0.72, -0.78, 0.008, 0.07, 0.06);
    for (const y of [-0.72, -0.55, -0.38]) rod(g, M.steel, V(-3.1, y, -0.17), V(-3.1, y, 0.25), 0.055, 20);
    for (const y of [-0.72, -0.55, -0.38]) rod(g, M.dark, V(-3.1, y, 0.25), V(-3.1, y, 0.31), 0.02, 12);
    hose(g, M.hoseGreen, [[-3.1, -0.55, 0.31], [-3.0, -0.3, 0.5], [-2.8, 0.1, 0.45], [-2.7, 0.3, 0.2]], 0.012);
    hose(g, M.hoseYellow, [[-3.1, -0.38, 0.31], [-3.0, -0.1, 0.42], [-2.85, 0.2, 0.3], [-2.75, 0.35, 0.0]], 0.012);
    // beam transport between the intermediate focus and the illuminator
    put(g, new THREE.CylinderGeometry(0.11, 0.11, 0.26, 36, 1, true, -Math.PI / 2, Math.PI), M.steel, V(-1.72, 0.0, 0.662),
      basis(V(-0.866, 0, 0.5), V(0.5, 0, 0.866), V(0, 1, 0)));
    for (const sft of [-0.1, 0, 0.1]) put(g, new THREE.TorusGeometry(0.115, 0.012, 8, 30, Math.PI), M.dark,
      V(-1.72 + 0.5 * sft, 0.0, 0.662 + 0.866 * sft), basis(V(0.866, 0, -0.5), V(0, 1, 0), V(0.5, 0, 0.866)));
  }

  // ------------------------------------------------------------ reticle side
  {
    const g = assembly('reticle_module', 'Reticle stage module', 'reticle stage',
      'Long-stroke frame, balance masses and reticle handler. The reticle and its short-stroke ' +
      'stage below are simulated by the stage engine.');
    box(g, M.cast, 0.0, 0.12, 1.86, 1.0, 1.5, 0.1);
    for (const x of [-0.24, 0.24]) {
      box(g, M.dark, x, 0.05, 1.755, 0.07, 1.36, 0.09);
      box(g, M.copper, x, 0.05, 1.7, 0.05, 1.3, 0.016); // motor coils
    }
    for (const y of [-0.52, 0.66]) box(g, M.granite, 0.0, y, 1.99, 0.7, 0.3, 0.16);
    box(g, M.white, 0.85, 0.35, 1.72, 0.6, 0.9, 0.4);
    box(g, M.black, 0.85, -0.105, 1.74, 0.4, 0.012, 0.2);
    box(g, M.foup, 0.85, -0.02, 1.68, 0.22, 0.2, 0.08);
  }

  // -------------------------------------------------------------- wafer side
  {
    const g = assembly('wafer_module', 'Wafer stage module', 'wafer stage',
      'Second chuck at the measurement position and the cable carriers. The exposing stage and its ' +
      'wafer under the optics are simulated by the stage engine.');
    box(g, M.dark, 0.72, 0.0, -0.045, 0.4, 0.4, 0.08);
    put(g, new THREE.CylinderGeometry(0.15, 0.15, 0.002, 48), M.wafer, V(0.72, 0, -0.004), along(V(0, 0, 1)));
    for (const x of [-0.42, 1.14]) box(g, M.black, x, 0.3, -0.12, 0.08, 0.7, 0.06);
    hose(g, M.hoseBlack, [[0.2, 0.2, -0.06], [0.3, 0.5, -0.02], [0.35, 0.78, -0.1], [0.3, 0.86, -0.3]], 0.022);
    hose(g, M.hoseBlack, [[0.9, 0.2, -0.06], [1.0, 0.5, -0.02], [1.05, 0.78, -0.1], [1.0, 0.86, -0.3]], 0.022);
  }
  {
    const g = assembly('wafer_handler', 'Wafer handler', 'handler',
      'Load ports, load lock and the robot that brings wafers in. Its timing enters the model only ' +
      'as the overhead between wafers.');
    box(g, M.cast, 1.72, 0.1, -0.6, 1.0, 1.6, 0.66);
    box(g, M.steel, 1.22, 0.0, 0.0, 0.2, 0.62, 0.3); // load lock
    box(g, M.black, 1.115, 0.0, 0.0, 0.012, 0.42, 0.05);
    // robot: base, two links, wrist, fork with a wafer
    const j0 = V(1.72, -0.1, -0.27), j1 = V(1.72, -0.1, 0.05), j2 = V(1.5, -0.38, 0.4), j3 = V(1.62, -0.05, 0.22);
    rod(g, M.white, j0, j1, 0.11, 28);
    put(g, new THREE.SphereGeometry(0.1, 24, 16), M.white, j1);
    rod(g, M.white, j1, j2, 0.07, 22);
    put(g, new THREE.SphereGeometry(0.085, 24, 16), M.dark, j2);
    rod(g, M.white, j2, j3, 0.055, 22);
    put(g, new THREE.SphereGeometry(0.06, 20, 14), M.dark, j3);
    box(g, M.steel, 1.47, -0.05, 0.2, 0.3, 0.08, 0.012);
    put(g, new THREE.CylinderGeometry(0.15, 0.15, 0.002, 48), M.wafer, V(1.36, -0.05, 0.21), along(V(0, 0, 1)));
    for (const y of [-0.55, 0.0]) { // load ports with wafer pods
      box(g, M.white, 2.08, y, -0.12, 0.36, 0.44, 0.3);
      box(g, M.foup, 2.08, y, 0.2, 0.32, 0.38, 0.32);
      for (let k = 0; k < 9; k++) put(g, new THREE.CylinderGeometry(0.14, 0.14, 0.002, 32), M.wafer, V(2.08, y, 0.07 + 0.028 * k), along(V(0, 0, 1)));
    }
    box(g, M.white, 1.72, 0.72, 0.45, 0.9, 0.5, 1.4);
    rack(g, 1.72, 0.72, 0.45, 0.8, 0.52, 1.3, 11, 5, 3);
  }

  // ---------------------------------------------------------------- cabinets
  {
    const g = assembly('cabinets', 'Electronics and vacuum cabinets', 'cabinets',
      'Control electronics, power amplifiers and vacuum controllers along the back and the top.');
    rack(g, -2.45, 0.7, 1.72, 1.9, 0.5, 0.9, 7, 12, 11);
    rack(g, 1.68, 0.7, 1.75, 1.1, 0.5, 0.85, 7, 7, 5);
    box(g, M.white, -2.45, 0.7, 1.22, 1.9, 0.5, 0.06);
    // gas panel with valves
    box(g, M.steel, -1.9, 0.955, 0.6, 0.7, 0.03, 0.8);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) {
      const x = -2.15 + 0.17 * i, z = 0.35 + 0.25 * j;
      rod(g, M.dark, V(x, 0.94, z), V(x, 0.88, z), 0.03, 16);
      rod(g, (i + j) % 2 ? M.hoseBlue : M.label, V(x, 0.88, z), V(x, 0.86, z), 0.04, 16);
    }
  }
  {
    const g = assembly('services', 'Cooling water, gas and cable routing', 'cabinets',
      'Hoses and cable bundles, routed by eye. Mirror cooling enters the thermal engine as a boundary ' +
      'condition, not as a pipe network.');
    hose(g, M.hoseBlue, [[-0.6, 0.9, 1.4], [-0.6, 0.6, 1.62], [-0.9, 0.38, 1.66], [-1.2, 0.36, 1.5]], 0.016);
    hose(g, M.hoseBlue, [[-0.5, 0.9, 1.34], [-0.48, 0.62, 1.58], [-0.3, 0.5, 1.5], [-0.2, 0.47, 1.3]], 0.016);
    hose(g, M.hoseYellow, [[0.7, 0.9, 1.5], [0.62, 0.7, 1.6], [0.52, 0.5, 1.5], [0.5, 0.42, 1.2], [0.5, 0.42, 0.6]], 0.013);
    hose(g, M.hoseGreen, [[0.76, 0.9, 1.44], [0.7, 0.72, 1.52], [0.6, 0.52, 1.42], [0.56, 0.44, 1.0]], 0.011);
    hose(g, M.hoseBlack, [[-1.5, 0.92, 1.9], [-0.8, 0.86, 2.08], [0.0, 0.8, 2.12], [0.9, 0.86, 2.08], [1.4, 0.92, 1.95]], 0.03);
    hose(g, M.hoseBlack, [[-1.5, 0.9, 1.8], [-0.8, 0.78, 2.0], [0.0, 0.7, 2.06], [0.3, 0.6, 1.95]], 0.022);
    hose(g, M.hoseBlue, [[-2.6, 0.92, 0.9], [-2.5, 0.8, 0.5], [-2.3, 0.6, 0.2], [-2.25, 0.5, -0.05]], 0.02);
    hose(g, M.hoseBlue, [[-2.75, 0.92, 0.9], [-2.7, 0.8, 0.3], [-2.6, 0.62, -0.2], [-2.5, 0.5, -0.4]], 0.02);
    hose(g, M.hoseYellow, [[-1.7, 0.92, 1.1], [-1.75, 0.7, 0.9], [-1.85, 0.4, 0.62], [-1.9, 0.2, 0.5]], 0.012);
    for (const x of [-1.25, 1.02]) rod(g, M.steel, V(x, 0.93, Z0 + 0.1), V(x, 0.93, 1.3), 0.03);
    rod(g, M.steel, V(-1.25, 0.93, 1.3), V(1.02, 0.93, 1.3), 0.03);
  }
  return { root, parts };
}
