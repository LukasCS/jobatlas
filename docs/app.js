import { createEmbedder, topK } from './embed.js';

const EXAMPLES = ['games plus security', 'protect the company from hackers', 'build iPhone and Android apps',
  'find bugs before customers do', 'charts and reports for managers', 'teach computers to predict outcomes'];
const COLORS = ['#ff6b6b', '#ffa94d', '#ffd43b', '#a9e34b', '#51cf66', '#38d9a9', '#3bc9db', '#4dabf7', '#748ffc',
  '#9775fa', '#da77f2', '#f783ac'];
const $ = (id) => document.getElementById(id);
const canvas = $('map'), ctx = canvas.getContext('2d');
const state = { meta: null, vectors: null, embedder: null, hits: [], query: null, selected: null };

async function load() {
  const get = (f) => fetch(`data/${f}`).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r; });
  const [meta, vec, tok, t8, sc] = await Promise.all([
    get('postings.json').then((r) => r.json()), get('vectors.f32').then((r) => r.arrayBuffer()),
    get('tokenizer.json').then((r) => r.json()), get('tokens.i8').then((r) => r.arrayBuffer()),
    get('token_scales.f32').then((r) => r.arrayBuffer())]);
  state.meta = meta;
  state.vectors = new Float32Array(vec);
  state.embedder = createEmbedder({ vocab: tok.vocab, merges: tok.merges, dim: meta.dim,
    table: new Int8Array(t8), scales: new Float32Array(sc) });
}

// ---- map ----
const PAD = 60;
const px = (p) => [PAD + p.x * (canvas.width - 2 * PAD), PAD + (1 - p.y) * (canvas.height - 2 * PAD)];

function draw() {
  const { meta, hits } = state;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const hitSet = new Map(hits.map((h, n) => [h.i, n]));
  const dim = hits.length > 0;
  for (const p of meta.postings) {
    const [x, y] = px(p);
    ctx.globalAlpha = dim && !hitSet.has(p.i) ? 0.18 : 0.9;
    ctx.fillStyle = COLORS[p.region % COLORS.length];
    ctx.beginPath(); ctx.arc(x, y, 6.5, 0, 7); ctx.fill();
  }
  ctx.globalAlpha = 1;
  if (!dim) {
    ctx.font = '600 28px system-ui, sans-serif'; ctx.textAlign = 'center';
    for (const r of meta.regions) {
      let [x, y] = px(r);
      const label = r.name.split(' · ').slice(0, 2).join(' · ');
      const half = ctx.measureText(label).width / 2 + 8; // keep the whole label inside the map
      x = Math.min(Math.max(x, half), canvas.width - half);
      ctx.lineWidth = 7; ctx.strokeStyle = '#0f1420dd'; ctx.strokeText(label, x, y);
      ctx.fillStyle = '#ffffff'; ctx.fillText(label, x, y);
    }
  }
  ctx.font = '700 24px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  [...hits].reverse().forEach((h) => {
    const n = hitSet.get(h.i);
    const [x, y] = px(meta.postings[h.i]);
    ctx.fillStyle = n === state.selected ? '#ffffff' : '#ffcc4d';
    ctx.beginPath(); ctx.arc(x, y, 18, 0, 7); ctx.fill();
    ctx.fillStyle = '#1b1300'; ctx.fillText(String(n + 1), x, y + 1);
  });
  if (state.query) { // the question, placed at the mean of its five closest postings
    const near = hits.slice(0, 5).map((h) => meta.postings[h.i]);
    if (near.length) {
      const q = { x: near.reduce((s, p) => s + p.x, 0) / near.length, y: near.reduce((s, p) => s + p.y, 0) / near.length };
      const [x, y] = px(q);
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 3; ctx.setLineDash([6, 5]);
      ctx.beginPath(); ctx.arc(x, y, 34, 0, 7); ctx.stroke(); ctx.setLineDash([]);
      ctx.font = '600 28px system-ui, sans-serif'; ctx.lineWidth = 7; ctx.strokeStyle = '#0f1420dd';
      ctx.strokeText(`“${state.query}”`, x, y - 56); ctx.fillStyle = '#ffffff';
      ctx.fillText(`“${state.query}”`, x, y - 56);
    }
  }
  ctx.textBaseline = 'alphabetic';
}

function nearestDot(ev) {
  const r = canvas.getBoundingClientRect();
  const mx = (ev.clientX - r.left) * canvas.width / r.width, my = (ev.clientY - r.top) * canvas.height / r.height;
  let best = null, bd = 18 * 18;
  for (const p of state.meta.postings) {
    const [x, y] = px(p), d = (x - mx) ** 2 + (y - my) ** 2;
    if (d < bd) { bd = d; best = p; }
  }
  return best;
}

canvas.addEventListener('mousemove', (ev) => {
  if (!state.meta) return;
  const p = nearestDot(ev), tip = $('tip');
  if (!p) { tip.hidden = true; return; }
  tip.hidden = false;
  tip.textContent = `${p.title} · ${p.company} (${p.country}) — ${state.meta.regions[p.region].name}`;
  const r = canvas.parentElement.getBoundingClientRect();
  tip.style.left = `${Math.min(ev.clientX - r.left + 12, r.width - 330)}px`;
  tip.style.top = `${ev.clientY - r.top + 12}px`;
});
canvas.addEventListener('mouseleave', () => { $('tip').hidden = true; });
canvas.addEventListener('click', (ev) => {
  const p = state.meta && nearestDot(ev);
  if (p) window.open(p.url, '_blank', 'noopener');
});

// ---- search ----
function filters() {
  const country = $('country').value, remote = $('remote').value, seniority = $('seniority').value;
  const minSalary = Number($('salary').value) || 0;
  return (i) => {
    const p = state.meta.postings[i];
    return (!country || p.country === country) && (!remote || p.remote === remote)
      && (!seniority || p.seniority === seniority) && (!minSalary || (p.salary && p.salary >= minSalary));
  };
}

function search(q) {
  q = q.trim();
  if (!q) { state.hits = []; state.query = null; showRegions(); draw(); return; }
  const t0 = performance.now();
  const v = state.embedder.embed(q);
  const top = topK(v, state.vectors, state.meta.dim, 10, filters());
  const ms = performance.now() - t0;
  state.hits = top.map(([score, i]) => ({ score, i }));
  state.query = q; state.selected = null;
  const n = state.meta.postings.filter((_, i) => filters()(i)).length;
  $('status').textContent = `Compared with ${n} postings in ${ms.toFixed(1)} ms in this browser.`;
  $('results-title').textContent = state.hits.length ? `Closest postings to “${q}”` : `No posting matches the filters`;
  const list = $('results');
  list.replaceChildren(...state.hits.map((h, n) => {
    const p = state.meta.postings[h.i], li = document.createElement('li');
    li.dataset.i = p.i;
    const pay = p.salary ? ` · ${p.salary.toLocaleString('en-US')} USD/month` : '';
    li.innerHTML = `<a class="t"></a> <span class="s">${h.score.toFixed(3)}</span><div class="m"></div><div class="g"></div>`;
    const a = li.querySelector('a'); a.href = p.url; a.textContent = p.title; a.target = '_blank'; a.rel = 'noopener';
    li.querySelector('.m').textContent = `${p.company} · ${p.country} · ${p.remote} · ${p.seniority}${pay}`;
    li.querySelector('.g').textContent = p.tags.slice(0, 6).join(', ');
    li.addEventListener('mouseenter', () => { state.selected = n; draw(); });
    return li;
  }));
  history.replaceState(null, '', `#q=${encodeURIComponent(q)}`);
  draw();
}

function showRegions() {
  $('results-title').textContent = 'Regions of the map';
  $('results').replaceChildren(...state.meta.regions.slice().sort((a, b) => b.size - a.size).map((r) => {
    const li = document.createElement('li');
    li.innerHTML = `<span class="sw"></span><span class="t"></span> <span class="m"></span>`;
    li.querySelector('.sw').style.background = COLORS[r.id % COLORS.length];
    li.querySelector('.t').textContent = r.name;
    li.querySelector('.m').textContent = `${r.size} postings`;
    return li;
  }));
}

async function main() {
  try {
    await load();
  } catch (e) {
    $('status').textContent = `Could not load the data: ${e.message}`;
    return;
  }
  const countries = [...new Set(state.meta.postings.map((p) => p.country))].sort();
  for (const c of countries) $('country').append(new Option(c, c));
  for (const ex of EXAMPLES) {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = ex;
    b.addEventListener('click', () => { $('q').value = ex; search(ex); });
    $('examples').append(b);
  }
  $('search').addEventListener('submit', (ev) => { ev.preventDefault(); search($('q').value); });
  for (const id of ['country', 'remote', 'seniority', 'salary']) $(id).addEventListener('change', () => search($('q').value));
  $('q').disabled = false; $('go').disabled = false;
  $('status').textContent = `Ready: ${state.meta.count} postings, ${state.meta.regions.length} regions, model ${state.meta.model}.`;
  document.body.dataset.ready = '1';
  showRegions();
  const m = location.hash.match(/^#q=(.*)$/);
  if (m) { $('q').value = decodeURIComponent(m[1]); search($('q').value); } else draw();
}

main();
