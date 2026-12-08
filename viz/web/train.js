// Tendon strands on the drums (cad/build_preselect.py, orf/preselect_mech.tendon_spec): each strand
// is a tube along its path; white beads ride on it and move by r_drum x drum angle, so one sees
// whether the drum (and the joint) turns. Units: mm, part frame. Usage:
//   const T = Tendons(spec, parent, THREE, matHook); T.update(drumDeg)  // drumDeg(j) = drum angle [deg], module frame
window.Tendons = function (spec, parent, THREE, matHook) {
  const mods = [], BEADS = [];
  const beadGeo = new THREE.SphereGeometry(spec.r * 1.7, 10, 8);
  const bMat = new THREE.MeshStandardMaterial({color:0xffffff, roughness:.4});
  const rMat = new THREE.MeshStandardMaterial({color:0xe2541b, roughness:.4});
  const tMat = new THREE.MeshStandardMaterial({color:0x14237a, roughness:.6});
  if (matHook) [bMat, rMat, tMat].forEach(matHook);
  spec.angs.forEach((a, j) => {
    const g = new THREE.Group(), ar = a * Math.PI / 180;
    g.position.set(spec.Rm * Math.cos(ar), spec.Rm * Math.sin(ar), 0); g.rotation.z = ar; parent.add(g);
    const strands = spec.paths.map(p => {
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
  function at(s, t) {                       // point at arclength t
    let i = 1; while (i < s.cum.length - 1 && s.cum[i] < t) i++;
    const u = (t - s.cum[i - 1]) / Math.max(1e-9, s.cum[i] - s.cum[i - 1]);
    return s.pts[i - 1].clone().lerp(s.pts[i], Math.max(0, Math.min(1, u)));
  }
  function update(drumDeg) {
    mods.forEach((m, j) => {
      const d = drumDeg(j) * Math.PI / 180 * spec.r_drum;            // mm of strand moved
      for (const s of m.strands) {
        const P = spec.bead_pitch, off = ((s.sign * d) % P + P) % P;
        s.beads.forEach((b, k) => { const t = k * P + off; b.visible = t <= s.L; if (b.visible) b.position.copy(at(s, t)); });
      }
    });
  }
  return {update, groups:mods.map(m => m.g), beads:BEADS};
};
