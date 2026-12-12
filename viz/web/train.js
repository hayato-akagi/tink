// Tendon strands on the drums (cad/build_preselect.py, orf/preselect_mech.tendon_spec): each strand
// is a tube along its path; white beads ride on it and move by r_drum x drum angle, so one sees
// whether the drum (and the joint) turns. Units: mm, part frame. Usage:
//   const T = Tendons(spec, parent, THREE, matHook); T.update(drumDeg)  // drumDeg(j) = drum angle [deg], module frame
// A path with `wrap` (design 2) is anchored in the drum: its hole and crimp sleeve (spec.sleeve) turn with it.
window.Tendons = function (spec, parent, THREE, matHook) {
  const mods = [], BEADS = [];
  const beadGeo = new THREE.SphereGeometry(spec.r * 1.7, 10, 8);
  const bMat = new THREE.MeshStandardMaterial({color:0xffffff, roughness:.4});
  const rMat = new THREE.MeshStandardMaterial({color:0xe2541b, roughness:.4});
  const tMat = new THREE.MeshStandardMaterial({color:0x14237a, roughness:.6});
  const sMat = new THREE.MeshStandardMaterial({color:0xb8bcc4, metalness:.6, roughness:.35});   // crimp sleeve
  if (matHook) [bMat, rMat, tMat, sMat].forEach(matHook);
  spec.angs.forEach((a, j) => {
    const g = new THREE.Group(), ar = a * Math.PI / 180;
    g.position.set(spec.Rm * Math.cos(ar), spec.Rm * Math.sin(ar), 0); g.rotation.z = ar; parent.add(g);
    const strands = spec.paths.map(p => {
      if (p.wrap) return wrapStrand(p, g);
      const pts = p.pts.map(q => new THREE.Vector3(q[0], q[1], q[2]));
      const path = new THREE.CurvePath();
      for (let i = 0; i + 1 < pts.length; i++) if (pts[i].distanceTo(pts[i + 1]) > 1e-6) path.add(new THREE.LineCurve3(pts[i], pts[i + 1]));
      g.add(new THREE.Mesh(new THREE.TubeGeometry(path, Math.min(400, pts.length * 4), spec.r, 6, false), tMat));
      const cum = [0]; for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + pts[i].distanceTo(pts[i - 1]));
      const L = cum[cum.length - 1], n = Math.floor(L / spec.bead_pitch), beads = [];
      for (let k = 0; k < n; k++) { const m = new THREE.Mesh(beadGeo, k % 4 ? bMat : rMat); g.add(m); beads.push(m); BEADS.push(m); }
      return {pts, cum, L, beads, sign:p.sign};
    });
    mods.push({g, strands});
  });
  // a strand anchored in the drum (p.wrap): the hole and the crimp sleeve turn with the drum, the wrap
  // gets shorter or longer (w = w0 - sign x angle), the rest (pulley, to the wrist) stays
  function tube(pts) {
    const path = new THREE.CurvePath();
    for (let i = 0; i + 1 < pts.length; i++) if (pts[i].distanceTo(pts[i + 1]) > 1e-6) path.add(new THREE.LineCurve3(pts[i], pts[i + 1]));
    return new THREE.TubeGeometry(path, Math.min(400, pts.length * 3), spec.r, 6, false);
  }
  function wrapStrand(p, g) {
    const W = p.wrap, rest = p.pts.slice(W.n_arc).map(q => new THREE.Vector3(q[0], q[1], q[2]));
    const turn = new THREE.Group(); g.add(turn);
    turn.add(new THREE.Mesh(tube(W.hole.map(q => new THREE.Vector3(q[0], q[1], q[2]))), tMat));
    if (spec.sleeve) {
      const q = W.hole[W.hole.length - 2], c = new THREE.Mesh(new THREE.CylinderGeometry(spec.sleeve.r, spec.sleeve.r, spec.sleeve.h, 20), sMat);
      c.rotation.x = Math.PI / 2; c.position.set(q[0], q[1], q[2] + spec.sleeve.h / 2); turn.add(c);
    }
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), tMat); g.add(mesh);
    const s = {wrap:W, rest, turn, mesh, beads:[], sign:p.sign, pts:[], cum:[0], L:0};
    const L0 = W.R * W.w0 + rest.reduce((a, v, i) => i ? a + v.distanceTo(rest[i - 1]) : 0, 0) + W.R * Math.PI;
    const n = Math.floor(L0 / spec.bead_pitch);
    for (let k = 0; k < n; k++) { const m = new THREE.Mesh(beadGeo, k % 4 ? bMat : rMat); g.add(m); s.beads.push(m); BEADS.push(m); }
    setWrap(s, 0);
    return s;
  }
  function setWrap(s, th) {                 // th: drum angle [rad]
    const W = s.wrap, w = Math.max(0, W.w0 - s.sign * th), m = Math.max(2, Math.ceil(w / 0.1));
    const arc = [];
    for (let i = 0; i <= m; i++) { const a = W.a_end - s.sign * w * (1 - i / m); arc.push(new THREE.Vector3(W.R * Math.cos(a), W.R * Math.sin(a), W.z)); }
    s.pts = arc.concat(s.rest);
    s.cum = [0]; for (let i = 1; i < s.pts.length; i++) s.cum.push(s.cum[i - 1] + s.pts[i].distanceTo(s.pts[i - 1]));
    s.L = s.cum[s.cum.length - 1];
    s.mesh.geometry.dispose(); s.mesh.geometry = tube(s.pts);
    s.turn.rotation.z = th;
  }
  function at(s, t) {                       // point at arclength t
    let i = 1; while (i < s.cum.length - 1 && s.cum[i] < t) i++;
    const u = (t - s.cum[i - 1]) / Math.max(1e-9, s.cum[i] - s.cum[i - 1]);
    return s.pts[i - 1].clone().lerp(s.pts[i], Math.max(0, Math.min(1, u)));
  }
  function update(drumDeg) {
    mods.forEach((m, j) => {
      const d = drumDeg(j) * Math.PI / 180 * spec.r_drum;            // mm of strand moved
      for (const s of m.strands) {
        const P = spec.bead_pitch;
        if (s.wrap) {                         // beads counted from the wrist end: paid out (+) moves them toward it
          setWrap(s, drumDeg(j) * Math.PI / 180);
          const off = ((-s.sign * d) % P + P) % P;
          s.beads.forEach((b, k) => { const t = s.L - (k * P + off); b.visible = t >= 0; if (b.visible) b.position.copy(at(s, t)); });
          continue;
        }
        const off = ((s.sign * d) % P + P) % P;
        s.beads.forEach((b, k) => { const t = k * P + off; b.visible = t <= s.L; if (b.visible) b.position.copy(at(s, t)); });
      }
    });
  }
  return {update, groups:mods.map(m => m.g), beads:BEADS};
};
