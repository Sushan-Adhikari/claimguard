// Runs the scikit-learn random forest exported by src/export.py.
export function readForest(buffer) {
  const v = new DataView(buffer), trees = v.getUint32(0, true), n = v.getUint32(4, true);
  let o = 8;
  const take = (T, len) => { const a = new T(buffer.slice(o, o + len * T.BYTES_PER_ELEMENT)); o += len * T.BYTES_PER_ELEMENT; return a; };
  return { trees, sizes: take(Uint32Array, trees), threshold: take(Float32Array, n), value: take(Float32Array, n), right: take(Uint16Array, n), feature: take(Int8Array, n) };
}

// Probability of fraud, and how much each feature moved it from the average.
// Every split changes the running estimate; that change is credited to the feature it split on.
export function predict(f, x) {
  const push = new Float64Array(x.length), z = Float32Array.from(x);
  let sum = 0, base = 0, start = 0;
  for (let t = 0; t < f.trees; t++) {
    let i = 0;
    base += f.value[start];
    while (f.feature[start + i] >= 0) {
      const k = f.feature[start + i];
      const next = z[k] <= f.threshold[start + i] ? i + 1 : f.right[start + i];
      push[k] += f.value[start + next] - f.value[start + i];
      i = next;
    }
    sum += f.value[start + i];
    start += f.sizes[t];
  }
  return { p: sum / f.trees, base: base / f.trees, push: Array.from(push, v => v / f.trees) };
}

export const toModel = (raw, features) => raw.map((v, i) => (features[i].log ? Math.log1p(v) : v));

/** The questions one tree asks about x, in order, with the share of fraud among the training providers left at each point. */
export function path(f, tree, x) {
  const z = Float32Array.from(x), steps = [];
  let start = 0, i = 0;
  for (let t = 0; t < tree; t++) start += f.sizes[t];
  while (f.feature[start + i] >= 0) {
    const n = start + i, yes = z[f.feature[n]] <= f.threshold[n];
    steps.push({ feature: f.feature[n], threshold: f.threshold[n], yes, share: f.value[n] });
    i = yes ? i + 1 : f.right[n];
  }
  return { steps, leaf: f.value[start + i] };
}
