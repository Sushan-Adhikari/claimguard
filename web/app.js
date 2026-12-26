import { predict, readForest, toModel } from './forest.js';

const $ = id => document.getElementById(id);
const [app, bin] = await Promise.all([fetch('data/app.json').then(r => r.json()), fetch('data/forest.bin').then(r => r.arrayBuffer())]);
const forest = readForest(bin), { providers, features } = app;
const paid = features.findIndex(f => f.id === 'total_paid'), totalFraud = providers.filter(p => p.fraud).length;
const pct = v => `${Math.round(v * 100)}%`;

// a fixed shuffle, so the random order is the same on every visit
let seed = 0;
const noise = providers.map(() => { // mulberry32
  let t = (seed = (seed + 0x6d2b79f5) | 0);
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return (t ^ (t >>> 14)) >>> 0;
});
const index = providers.map((_, i) => i);
const orders = {
  model: [...index].sort((a, b) => providers[b].score - providers[a].score),
  paid: [...index].sort((a, b) => providers[b].x[paid] - providers[a].x[paid]),
  random: [...index].sort((a, b) => noise[a] - noise[b]),
};

const canvas = $('grid'), ctx = canvas.getContext('2d');
let cols = 60, size = 10, chosen = orders.model[0];

function draw() {
  const n = +$('budget').value, order = orders[document.querySelector('[name=rank]:checked').value];
  const caught = order.slice(0, n).filter(i => providers[i].fraud).length;
  $('budgetOut').textContent = n;
  $('caught').textContent = `Checking ${n} providers finds ${caught} of the ${totalFraud} fraudulent ones (${pct(caught / totalFraud)}). ${pct(caught / n)} of your checks find fraud.`;
  const width = canvas.clientWidth, dpr = devicePixelRatio || 1;
  cols = width < 500 ? 36 : 60;
  size = width / cols;
  const height = Math.ceil(order.length / cols) * size;
  canvas.style.height = `${height}px`;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  ctx.scale(dpr, dpr);
  order.forEach((i, k) => {
    const x = (k % cols) * size, y = Math.floor(k / cols) * size, s = size - 2;
    const f = providers[i].fraud;
    if (k < n) { ctx.fillStyle = f ? '#c8321f' : '#cfc7c3'; ctx.fillRect(x, y, s, s); }
    else { ctx.strokeStyle = f ? '#c8321f' : '#ddd6d3'; ctx.strokeRect(x + 0.5, y + 0.5, s - 1, s - 1); }
    if (i === chosen) { ctx.strokeStyle = '#000'; ctx.lineWidth = 2; ctx.strokeRect(x, y, s, s); ctx.lineWidth = 1; }
  });
}

const fmt = v => (Math.abs(v) >= 100 ? Math.round(v) : +v.toFixed(2));
function show(i) {
  chosen = i;
  const p = providers[i];
  $('inputs').innerHTML = features.map((f, k) => `<label class="cell"><span>${f.label}</span><input type="number" step="any" min="0" data-k="${k}" value="${fmt(p.x[k])}"></label>`).join('');
  score(p.x, `Provider ${p.id}, labelled ${p.fraud ? 'fraud' : 'not fraud'}`);
  draw();
}
function score(x, who) {
  const r = predict(forest, toModel(x, features));
  $('who').textContent = who;
  $('score').textContent = pct(r.p);
  const rank = providers.filter(p => p.score > r.p).length;
  $('verdict').textContent = `Model score. The average is ${pct(r.base)}. ${rank < 54 ? 'This would be in the first 54 checks.' : `${rank} providers would be checked before this one.`}`;
  const top = r.push.map((v, k) => [k, v]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6), max = Math.max(0.05, ...top.map(t => Math.abs(t[1])));
  $('why').innerHTML = top.map(([k, v]) => `<div class="why"><span>${features[k].label}, ${v >= 0 ? 'up' : 'down'} ${(Math.abs(v) * 100).toFixed(1)} points</span><div class="bar"><i class="${v >= 0 ? 'up' : 'down'}" style="width:${(Math.abs(v) / max) * 50}%"></i></div></div>`).join('');
}

$('inputs').addEventListener('input', () => {
  const x = [...providers[chosen].x];
  for (const el of $('inputs').querySelectorAll('input')) {
    const k = +el.dataset.k, v = parseFloat(el.value);
    if (Number.isFinite(v) && v >= 0 && +el.value !== fmt(x[k])) x[k] = v;
  }
  score(x, `Provider ${providers[chosen].id}, with your changes`);
});
$('budget').addEventListener('input', draw);
document.querySelectorAll('[name=rank]').forEach(r => r.addEventListener('change', draw));
canvas.addEventListener('click', e => {
  const b = canvas.getBoundingClientRect(), k = Math.floor((e.clientY - b.top) / size) * cols + Math.floor((e.clientX - b.left) / size);
  const i = orders[document.querySelector('[name=rank]:checked').value][k];
  if (i !== undefined) { show(i); $('provider').scrollIntoView(); }
});
new ResizeObserver(draw).observe(canvas.parentElement);

const names = { 'Logistic regression': 1, 'Decision tree': 1, 'Random forest': 1 };
$('leakTable').tBodies[0].innerHTML = Object.entries(app.leakage.models).filter(([n]) => names[n]).map(([n, m]) =>
  `<tr><td>${n}</td><td class="${m.random.accuracy.mean > 0.99 ? 'hot' : ''}">${(m.random.accuracy.mean * 100).toFixed(1)}%</td><td>${(m.by_provider.accuracy.mean * 100).toFixed(1)}%</td></tr>`).join('');
$('testTable').tBodies[0].innerHTML = Object.entries(app.results.test_results).map(([n, r]) =>
  `<tr><td>${n}${n === app.results.chosen ? ' (used above)' : ''}</td><td>${r.pr_auc.toFixed(3)} (${r.pr_auc_ci.map(v => v.toFixed(2)).join(' to ')})</td><td>${pct(r.budgets['0.05'].recall)}</td></tr>`).join('');
show(orders.model[0]);
