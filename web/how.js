import { path, predict, readForest, toModel } from './forest.js';

const $ = id => document.getElementById(id), pct = v => `${v > 0 && v < 0.01 ? (v * 100).toFixed(1) : Math.round(v * 100)}%`, money = v => `$${Math.round(v).toLocaleString('en')}`;
const [app, how, bin] = await Promise.all([fetch('data/app.json').then(r => r.json()), fetch('data/how.json').then(r => r.json()), fetch('data/forest.bin').then(r => r.arrayBuffer())]);
const forest = readForest(bin), { features, providers, results } = app;

$('features').innerHTML = features.map(f => `<li>${f.label}${f.log ? ' (log)' : ''}</li>`).join('');

// fraud by how much was paid
const note = $('tenths').nextElementSibling, words = note.textContent;
$('tenths').innerHTML = how.tenths.map((t, i) => `<button type="button" aria-label="Tenth ${i + 1}, ${money(t.from)} to ${money(t.to)}: ${t.fraud} of ${t.providers} labelled as fraud">${pct(t.fraud / t.providers)}<i style="height:${t.fraud / t.providers * 130}%"></i></button>`).join('');
[...$('tenths').children].forEach((b, i) => {
  const t = how.tenths[i], say = () => { note.textContent = `${i ? `Tenth ${i + 1}` : 'The smallest tenth'}: ${money(t.from)} to ${money(t.to)} paid. ${t.fraud} of ${t.providers} providers are labelled as fraud.`; };
  b.onpointerenter = b.onfocus = b.onclick = say;
  b.onpointerleave = b.onblur = () => { note.textContent = words; };
});

// one provider through one tree
const byScore = [...providers].sort((a, b) => b.score - a.score), closest = s => byScore.reduce((a, b) => (Math.abs(b.score - s) < Math.abs(a.score - s) ? b : a));
const picks = [['High score', byScore[0]], ['In between', closest(0.5)], ['Low score', closest(0.03)]];
let who = picks[1][1], tree = 0;
$('picks').innerHTML = picks.map(([name], i) => `<label><input type="radio" name="pick" value="${i}"${i === 1 ? ' checked' : ''}> ${name}</label>`).join('');

const isMoney = k => features[k].label.includes('($)'), isShare = k => features[k].label.startsWith('Share');
const label = k => features[k].label.replace(' ($)', '').replace(' (days)', '');
const value = (k, v) => (isMoney(k) ? money(v) : isShare(k) ? `${(v * 100).toFixed(1)}%` : Math.abs(v) >= 100 ? Math.round(v).toLocaleString('en') : `${+v.toFixed(2)}`);
const unlog = (k, v) => (features[k].log ? Math.expm1(v) : v);

function showPath() {
  const { steps, leaf } = path(forest, tree, toModel(who.x, features));
  $('tree-no').value = $('tree-out').textContent = tree + 1;
  $('path').innerHTML = steps.map(s => `<li><b>${label(s.feature)}: ${value(s.feature, unlog(s.feature, s.threshold))} or less?</b> ${s.yes ? 'Yes' : 'No'}, it is ${value(s.feature, who.x[s.feature])}.<small>Before the question: ${pct(s.share)} fraud</small></li>`).join('') + `<li><b>This tree says ${pct(leaf)}.</b></li>`;
  $('trees').querySelector('.on')?.classList.remove('on');
  $('trees').children[tree].classList.add('on');
}
function showProvider() {
  const x = toModel(who.x, features);
  $('forest-who').textContent = `Average of all trees for ${who.id}, labelled ${who.fraud ? 'fraud' : 'not fraud'}`;
  $('forest-score').textContent = pct(predict(forest, x).p);
  $('trees').innerHTML = Array.from({ length: forest.trees }, (_, t) => { const p = path(forest, t, x).leaf; return `<button type="button" tabindex="-1" title="Tree ${t + 1}: ${pct(p)}" aria-label="Tree ${t + 1}: ${pct(p)}" style="--p:${p.toFixed(3)}"></button>`; }).join('');
  showPath();
}
$('tree-no').addEventListener('input', e => { tree = e.target.value - 1; showPath(); });
$('trees').addEventListener('click', e => { const i = [...$('trees').children].indexOf(e.target); if (i >= 0) { tree = i; showPath(); } });
$('picks').addEventListener('change', e => { who = picks[e.target.value][1]; showProvider(); });
showProvider();

// how the models compared
const cv = Object.entries(results.cv), top = cv.reduce((a, b) => (b[1].pr_auc > a[1].pr_auc ? b : a))[1], LOW = 0.65, HIGH = 0.74, at = v => (v - LOW) / (HIGH - LOW) * 100;
$('cv').innerHTML = cv.map(([n, r]) => `<div class="${n === results.chosen ? 'chosen' : ''}"><b>${n === 'Biggest billers first' ? 'Most money first' : n}</b><div class="lane"><i class="zone" style="left:${at(top.pr_auc - top.pr_auc_se)}%;right:${100 - at(top.pr_auc + top.pr_auc_se)}%"></i><i class="se" style="left:${at(r.pr_auc - r.pr_auc_se)}%;width:${at(LOW + 2 * r.pr_auc_se)}%"></i><i class="dot" style="left:${at(r.pr_auc)}%"></i></div><span>${r.pr_auc.toFixed(3)}</span></div>`).join('');
