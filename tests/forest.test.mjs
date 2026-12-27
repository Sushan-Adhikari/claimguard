import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { path, predict, readForest, toModel } from '../web/forest.js';

const file = n => readFileSync(new URL(`../web/data/${n}`, import.meta.url));
const app = JSON.parse(file('app.json')), b = file('forest.bin');
const forest = readForest(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));

test('the browser model gives the scikit-learn score for every held-out provider', () => {
  let worst = 0;
  for (const p of app.providers) worst = Math.max(worst, Math.abs(predict(forest, toModel(p.x, app.features)).p - p.score));
  console.log(`largest difference over ${app.providers.length} providers: ${worst.toExponential(2)}`);
  assert.ok(worst < 1e-6);
});

test('feature contributions add up to the score', () => {
  for (const p of app.providers.slice(0, 100)) {
    const r = predict(forest, toModel(p.x, app.features));
    assert.ok(Math.abs(r.base + r.push.reduce((a, c) => a + c, 0) - r.p) < 1e-6);
  }
});

test('the average of the 400 paths is the score', () => {
  for (const p of app.providers.slice(0, 20)) {
    const x = toModel(p.x, app.features);
    let sum = 0;
    for (let t = 0; t < forest.trees; t++) sum += path(forest, t, x).leaf;
    assert.ok(Math.abs(sum / forest.trees - p.score) < 1e-6);
  }
});
