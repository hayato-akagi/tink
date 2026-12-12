// The parts page of parts.html and v2.html: every part as a card with a picture, one large 3D view of
// the chosen part (drag to turn, wheel to zoom), and the bought parts with their links.
//   Catalog({root, groups:[{name, parts:[{name, label, file, count, size, note, kind, stl}]}], bought, thin, kinds})
// kind: 'print' | 'steel' (bought sheet or wire, cut to shape) | 'bought' (used as bought) | 'ref' (drawn only for reference)
// Meshes: {pos: base64 float32 triangles}, as the pages load them. Needs THREE and THREE.OrbitControls.
(function () {
  if (!document.getElementById('catcss')) {
    const st = document.createElement('style'); st.id = 'catcss';
    st.textContent = `
[hidden]{display:none!important}
.catpage{padding:12px max(3vw,16px) 28px;border-top:1px solid var(--line)}
.cat{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:18px;align-items:start}
@media(max-width:960px){.cat{grid-template-columns:minmax(0,1fr)}.cat-view{position:static!important;order:-1}}
.cat-view{position:sticky;top:8px}
.cat-stage{position:relative;height:min(56vh,560px);background:var(--scene);border-radius:6px;overflow:hidden}
.cat-stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none}
.cat-load{position:absolute;left:10px;top:8px;color:var(--mute);font-size:12px}
.cat-info h3{font-size:16px;margin:10px 0 4px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.cat-info table{width:auto}.cat-info th{padding-right:14px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(132px,1fr));gap:8px}
.card{display:flex;flex-direction:column;align-items:stretch;gap:3px;padding:6px;min-height:0;height:auto;text-align:left;font-weight:500;background:var(--bg)}
.card[aria-pressed=true]{background:var(--panel);color:var(--ink);border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink)}
.card .thumb{display:block;aspect-ratio:4/3;background:#f3f4f6;border-radius:4px;overflow:hidden}
.card img{width:100%;height:100%;object-fit:contain;display:block}
.card img:not([src]){visibility:hidden}
.cname{font-weight:700;font-size:13px;line-height:1.3}
.cmeta{font-size:12px;color:var(--mute)}
.kind{display:inline-block;font:700 11px/1.5 system-ui,sans-serif;padding:0 6px;border-radius:3px;color:#fff;background:#6b7c95}
.kind.k-steel{background:#5f646d}.kind.k-bought{background:#9a6f12}.kind.k-ref{background:#8a8a8a}
.buyh{margin-top:26px}
tr.grp th{color:inherit;font-size:13px;padding-top:12px;border-bottom:2px solid var(--line)}
table.buy td:nth-child(5){white-space:nowrap}
.tblwrap{overflow-x:auto}
.tabs{display:flex;gap:4px;margin-top:10px}
.tabs a{font:700 14px system-ui,sans-serif;color:var(--ink);text-decoration:none;padding:7px 14px;border:1px solid var(--line);border-bottom:0;border-radius:6px 6px 0 0;background:var(--panel)}
.tabs a[aria-current=page]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tabs a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}`;
    document.head.appendChild(st);
  }
})();
window.Catalog = function (opt) {
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
  const f32 = b64 => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); };
  const KIND = {print:['印刷', 'k-print'], steel:['鋼（買って切る）', 'k-steel'], bought:['購入品', 'k-bought'], ref:['参考（簡略）', 'k-ref']};
  const COL = {print:0x8fa3bf, steel:0xb8bcc4, bought:0xc9a25a, ref:0x9a9a9a};
  const root = opt.root, all = opt.groups.flatMap(g => g.parts);
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  root.innerHTML = `
    <div class="cat">
      <div class="cat-list" id="catList">${opt.groups.map(g => `
        <h2>${esc(g.name)}</h2>
        <div class="cards">${g.parts.map(p => `
          <button class="card" data-n="${esc(p.name)}" aria-pressed="false">
            <span class="thumb"><img alt="" data-n="${esc(p.name)}"></span>
            <span class="cname">${esc(p.label)}</span>
            <span class="cmeta"><span class="kind ${KIND[p.kind || 'print'][1]}">${KIND[p.kind || 'print'][0]}</span> × ${p.count}</span>
          </button>`).join('')}</div>`).join('')}
      </div>
      <div class="cat-view">
        <div class="cat-stage"><canvas></canvas><div class="cat-load">読み込み中…</div></div>
        <div class="cat-info" aria-live="polite"></div>
      </div>
    </div>
    ${opt.bought ? `
    <h2 class="buyh">購入品（印刷しない部品）</h2>
    <p class="note">リンクの種類：<b>製品</b> = その品のページ、<b>データシート</b> = 仕様の資料、<b>候補</b> = 仕様の近い市販品の一例（寸法を確かめて選ぶ）、<b>検索</b> = 通販サイトの検索結果（品は決めていない）。価格は 1個あたりの概算から出した合計で、確かめていません（2026-12 閲覧）。</p>
    <div class="tblwrap"><table class="buy"><thead><tr><th>部品</th><th>仕様</th><th>数</th><th>概算</th><th>リンク</th><th>メモ</th></tr></thead><tbody></tbody></table></div>
    <p class="note buysum"></p>` : ''}`;

  if (opt.bought) {
    let tot = 0;
    root.querySelector('table.buy tbody').innerHTML = opt.bought.map(g => `<tr class="grp"><th colspan="6">${esc(g.name)}</th></tr>` + g.items.map(it => {
      tot += (it.price_jpy || 0) * (it.qty || 0);
      const a = it.link ? `<a href="${esc(it.link)}" target="_blank" rel="noopener">${esc(it.link_kind || 'リンク')}</a>` : '—';
      return `<tr><td>${esc(it.name)}</td><td>${esc(it.spec)}</td><td class="r">${it.qty}</td><td class="r">${it.price_jpy ? '¥' + (it.price_jpy * it.qty).toLocaleString() : '—'}</td><td>${a}</td><td>${esc(it.note || '')}</td></tr>`;
    }).join('')).join('');
    root.querySelector('.buysum').textContent = `概算の合計 約 ¥${tot.toLocaleString()}（フィラメントと送料は含まない）。`;
  }

  // ---- 3D
  const geos = {};
  async function geo(p) {
    if (geos[p.name]) return geos[p.name];
    const js = await (await fetch(p.file)).json();
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(f32(js.pos), 3));
    g.computeVertexNormals();
    g.computeBoundingBox();
    const c = new THREE.Vector3(); g.boundingBox.getCenter(c); g.translate(-c.x, -c.y, -c.z); g.computeBoundingBox();
    return (geos[p.name] = g);
  }
  function scene3(bg) {
    const s = new THREE.Scene();
    s.background = new THREE.Color(bg);
    s.add(new THREE.HemisphereLight(0xffffff, 0x60646c, 0.85));
    const d = new THREE.DirectionalLight(0xffffff, 0.75); d.position.set(1, -1.4, 2); s.add(d);
    const d2 = new THREE.DirectionalLight(0xffffff, 0.3); d2.position.set(-1, 1, -0.5); s.add(d2);
    return s;
  }
  function body(p, g) {
    const k = p.kind || 'print';
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({color:COL[k], metalness:k === 'steel' ? 0.55 : 0.05, roughness:k === 'steel' ? 0.35 : 0.65, side:THREE.DoubleSide}));
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(g, 28), new THREE.LineBasicMaterial({color:0x1b1d22, transparent:true, opacity:0.35}));
    const o = new THREE.Group(); o.add(m, e); return o;
  }
  function fit(cam, g, ctl) {
    const s = new THREE.Vector3(); g.boundingBox.getSize(s);
    const r = Math.max(1, s.length() / 2);
    const dist = r / Math.sin(cam.fov * Math.PI / 360) * 1.08;
    cam.position.set(0.62, -0.95, 0.72).normalize().multiplyScalar(dist);
    cam.near = dist / 100; cam.far = dist * 10; cam.up.set(0, 0, 1); cam.lookAt(0, 0, 0); cam.updateProjectionMatrix();
    if (ctl) { ctl.target.set(0, 0, 0); ctl.update(); }
  }

  const canvas = root.querySelector('canvas'), stage = root.querySelector('.cat-stage');
  let R;
  try { R = new THREE.WebGLRenderer({canvas, antialias:true, preserveDrawingBuffer:true}); }
  catch (e) {                                 // no WebGL: the list, the notes and the bought parts still work
    root.querySelector('.cat-load').textContent = 'このブラウザでは 3D を表示できません（WebGL が使えません）。';
    root.querySelectorAll('.thumb').forEach(t => t.remove());
    const sel = n => { const p = all.find(x => x.name === n); if (!p) return;
      root.querySelectorAll('.card').forEach(c => c.setAttribute('aria-pressed', c.dataset.n === n)); info(p); };
    root.querySelectorAll('.card').forEach(c => c.onclick = () => sel(c.dataset.n));
    sel(all[0].name);
    return {select:sel};
  }
  R.setPixelRatio(Math.min(2, devicePixelRatio));
  const S = scene3(css('--scene') || '#e9ebee');
  const cam = new THREE.PerspectiveCamera(30, 1, 0.1, 1000);
  const ctl = new THREE.OrbitControls(cam, canvas);
  ctl.enableDamping = true;
  let cur = null, curName = null, thumbs = false;
  function size() {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    R.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  }
  new ResizeObserver(size).observe(stage);

  async function makeThumbs() {                // the same renderer, one part at a time, kept as pictures
    thumbs = true;
    const keep = [R.getSize(new THREE.Vector2()), cam.aspect];
    for (const p of all) {
      try {
        const g = await geo(p), o = body(p, g);
        const s = scene3('#f3f4f6'); s.add(o);
        const c = new THREE.PerspectiveCamera(30, 4 / 3, 0.1, 1000); fit(c, g);
        R.setSize(240, 180, false); R.render(s, c);
        root.querySelectorAll(`img[data-n="${CSS.escape(p.name)}"]`).forEach(im => im.src = canvas.toDataURL('image/png'));
        o.children.forEach(x => x.material.dispose());
      } catch (e) { console.warn('thumb', p.name, e); }
      await new Promise(r => setTimeout(r, 0));
    }
    thumbs = false;
    size();
    if (curName) select(curName);
  }

  function info(p) {
    const th = opt.thin && opt.thin[p.name];
    const rows = [['数', `${p.count}`], ['大きさ', p.size ? p.size.map(x => x.toFixed(1)).join(' × ') + ' mm' : '—'],
      ['種類', KIND[p.kind || 'print'][0]]];
    if (th) rows.push(['いちばん薄い所', th.ok ? `基準以上（${opt.thinLimit} mm 以上）` : `${th.worst.toFixed(2)} mm（基準 ${opt.thinLimit} mm 未満）`]);
    rows.push(['ファイル', `<button type="button" class="stlbtn">STL を保存</button> <span class="note">表示と同じ網目（${esc(p.name)}.stl）</span>`]);
    root.querySelector('.cat-info').innerHTML = `<h3>${esc(p.label)} <span class="kind ${KIND[p.kind || 'print'][1]}">${KIND[p.kind || 'print'][0]}</span></h3>
      <table>${rows.map(([a, b]) => `<tr><th>${a}</th><td>${b}</td></tr>`).join('')}</table><p class="note big">${esc(p.note || '')}</p>`;
    root.querySelector('.stlbtn').onclick = () => saveStl(p);
  }
  async function saveStl(p) {               // binary STL from the page's own mesh (mm, the part's frame)
    const js = await (await fetch(p.file)).json(), v = f32(js.pos), n = v.length / 9;
    const buf = new ArrayBuffer(84 + 50 * n), dv = new DataView(buf);
    dv.setUint32(80, n, true);
    for (let i = 0; i < n; i++) {
      const o = 84 + 50 * i, a = v.subarray(9 * i, 9 * i + 9);
      const ux = a[3] - a[0], uy = a[4] - a[1], uz = a[5] - a[2], wx = a[6] - a[0], wy = a[7] - a[1], wz = a[8] - a[2];
      let nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx; const l = Math.hypot(nx, ny, nz) || 1;
      dv.setFloat32(o, nx / l, true); dv.setFloat32(o + 4, ny / l, true); dv.setFloat32(o + 8, nz / l, true);
      for (let k = 0; k < 9; k++) dv.setFloat32(o + 12 + 4 * k, a[k], true);
    }
    const url = URL.createObjectURL(new Blob([buf], {type:'model/stl'})), el = document.createElement('a');
    el.href = url; el.download = p.name + '.stl'; document.body.appendChild(el); el.click(); el.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
  async function select(n) {
    const p = all.find(x => x.name === n); if (!p) return;
    curName = n;
    root.querySelectorAll('.card').forEach(c => c.setAttribute('aria-pressed', c.dataset.n === n));
    info(p);
    if (thumbs) return;                                     // shown when the pictures are done
    root.querySelector('.cat-load').hidden = false;
    const g = await geo(p);
    if (curName !== n) return;
    if (cur) { S.remove(cur); cur.children.forEach(x => x.material.dispose()); }
    cur = body(p, g); S.add(cur);
    fit(cam, g, ctl);
    root.querySelector('.cat-load').hidden = true;
  }
  root.querySelectorAll('.card').forEach(c => c.onclick = () => select(c.dataset.n));
  (function loop() { requestAnimationFrame(loop); if (!thumbs && root.offsetParent !== null) { ctl.update(); R.render(S, cam); } })();
  size();
  select(all[0].name);
  makeThumbs();
  return {select};
};
