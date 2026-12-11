/** Audit the separately received member-1 handoff. Never executes attached code. */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const submission = path.join(root, 'submissions/member1_20261211');
const final = path.join(root, 'results/final');

// ZIP central-directory sizes are authoritative, including .npy ZIP64 local headers.
function unzip(buffer) {
  let end = -1;
  for (let p = buffer.length - 22; p >= Math.max(0, buffer.length - 65557); p--) {
    if (buffer.readUInt32LE(p) === 0x06054b50) { end = p; break; }
  }
  assert.notEqual(end, -1, 'ZIP end record missing');
  let offset = buffer.readUInt32LE(end + 16);
  const count = buffer.readUInt16LE(end + 10), files = new Map();
  for (let i = 0; i < count; i++) {
    assert.equal(buffer.readUInt32LE(offset), 0x02014b50);
    const method = buffer.readUInt16LE(offset + 10);
    const size = buffer.readUInt32LE(offset + 20);
    const nameLength = buffer.readUInt16LE(offset + 28);
    const extraLength = buffer.readUInt16LE(offset + 30), commentLength = buffer.readUInt16LE(offset + 32);
    const local = buffer.readUInt32LE(offset + 42);
    const name = buffer.subarray(offset + 46, offset + 46 + nameLength).toString('utf8');
    const start = local + 30 + buffer.readUInt16LE(local + 26) + buffer.readUInt16LE(local + 28);
    const compressed = buffer.subarray(start, start + size);
    assert.ok(method === 0 || method === 8, 'Unsupported ZIP method');
    files.set(name, method === 8 ? zlib.inflateRawSync(compressed) : compressed);
    offset += 46 + nameLength + extraLength + commentLength;
  }
  return files;
}

function npy(buffer) {
  assert.equal(buffer.subarray(1, 6).toString(), 'NUMPY');
  const version = buffer[6], headerOffset = version === 1 ? 10 : 12;
  const length = version === 1 ? buffer.readUInt16LE(8) : buffer.readUInt32LE(8);
  const header = buffer.subarray(headerOffset, headerOffset + length).toString();
  const dtype = header.match(/'descr':\s*'([^']+)'/)[1];
  const shape = header.match(/'shape':\s*\(([^)]*)\)/)[1].split(',').map(s => s.trim()).filter(Boolean).map(Number);
  assert.equal(shape.length, 1, 'Only one-dimensional index arrays are accepted');
  assert.ok(['<i8', '<i4', '|u1'].includes(dtype), 'Unexpected dtype ' + dtype);
  const bytes = dtype === '<i8' ? 8 : dtype === '<i4' ? 4 : 1;
  const start = headerOffset + length;
  assert.equal(buffer.length, start + shape[0] * bytes);
  return Array.from({ length: shape[0] }, (_, i) => {
    const p = start + i * bytes;
    return dtype === '<i8' ? Number(buffer.readBigInt64LE(p)) : dtype === '<i4' ? buffer.readInt32LE(p) : buffer[p];
  });
}
function npz(filename) {
  return Object.fromEntries([...unzip(fs.readFileSync(filename))].map(([k, v]) => [k.replace(/\.npy$/, ''), npy(v)]));
}
function csv(filename) {
  const text = fs.readFileSync(filename, 'utf8').replace(/^\uFEFF/, '');
  const rows = []; let row = [], value = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '"') { if (quoted && text[i + 1] === '"') { value += '"'; i++; } else quoted = !quoted; }
    else if (c === ',' && !quoted) { row.push(value); value = ''; }
    else if (c === '\n' && !quoted) { row.push(value.replace(/\r$/, '')); if (row.some(Boolean)) rows.push(row); row = []; value = ''; }
    else value += c;
  }
  if (value || row.length) { row.push(value); rows.push(row); }
  return rows.slice(1).map(r => Object.fromEntries(rows[0].map((k, i) => [k, r[i]])));
}
function same(a, b) { return a.length === b.length && a.every((v, i) => v === b[i]); }
function sameSet(a, b) { return same([...a].sort((x, y) => x - y), [...b].sort((x, y) => x - y)); }
function walk(folder) {
  return fs.readdirSync(folder, { withFileTypes: true }).flatMap(e => e.isDirectory() ? walk(path.join(folder, e.name)) : [path.join(folder, e.name)]);
}

const bundledDigits = path.join(root, 'datasets/digits.csv.gz');
const digitsFile = fs.existsSync(bundledDigits) ? bundledDigits : path.join(root, '../digits.csv.gz');
const digitRows = zlib.gunzipSync(fs.readFileSync(digitsFile)).toString().trim().split(/\r?\n/);
assert.equal(digitRows.length, 1797);
const digitLabels = digitRows.map(r => Number(r.split(',').at(-1)));
const fashionLabels = [...zlib.gunzipSync(fs.readFileSync(path.join(root, 'datasets/fashion/train-labels-idx1-ubyte.gz'))).subarray(8)];
const fashionTestLabels = [...zlib.gunzipSync(fs.readFileSync(path.join(root, 'datasets/fashion/t10k-labels-idx1-ubyte.gz'))).subarray(8)];
const commonDigits = npz(path.join(final, 'task2/indices.npz'));
const commonFashion = npz(path.join(final, 'task3/indices.npz'));
assert.ok(same(npz(path.join(submission, 'datasets/digits_indices.npz')).train, commonDigits.train));
const validations = csv(path.join(final, 'ratios/validation.csv'));
const tests = csv(path.join(final, 'ratios/test_results.csv'));
const comparisons = [];
const missingModels = [];
const specs = [
  ['digits', 'digits_split_comparison', 'digits_split_comparison_final.csv', ['A_5_3_2', 'B_6_2_2', 'C_7_1_2'], ['0.375', '0.25', '0.125']],
  ['fashion', 'fashion_split_comparison_official', 'fashion_split_comparison_final.csv', ['A_6000_4000', 'B_7000_3000', 'C_8000_2000'], ['0.4', '0.3', '0.2']],
];
for (const [dataset, folder, table, ids, fractions] of specs) {
  const directory = path.join(submission, 'results/member1', folder);
  const rows = csv(path.join(directory, table));
  const expected = dataset === 'digits' ? commonDigits : commonFashion;
  for (let i = 0; i < ids.length; i++) {
    const row = rows.find(r => r.split_id === ids[i]); assert.ok(row);
    const modelPath = path.join(directory, row.model_file);
    if (!fs.existsSync(modelPath)) missingModels.push(path.relative(submission, modelPath).split(path.sep).join('/'));
    const a = npz(path.join(directory, row.indices_file));
    const tag = `${dataset}_val${fractions[i]}`;
    const b = npz(path.join(final, 'ratios', tag, 'indices.npz'));
    assert.equal(new Set(a.train).size, a.train.length);
    assert.equal(new Set(a.val).size, a.val.length);
    assert.equal(new Set([...a.train, ...a.val]).size, a.train.length + a.val.length);
    assert.ok(sameSet([...a.train, ...a.val], [...expected.train, ...expected.val]));
    assert.ok(same(a.test, expected.test));
    if (dataset === 'digits') assert.equal(new Set([...a.train, ...a.val, ...a.test]).size, 1797);
    for (const key of ['train', 'val', 'test']) {
      const labels = dataset === 'digits' ? digitLabels : key === 'test' ? fashionTestLabels : fashionLabels;
      assert.ok(a[key].every(index => Number.isSafeInteger(index) && index >= 0 && index < labels.length));
      const counts = Array(10).fill(0); a[key].forEach(index => counts[labels[index]]++);
      const column = key === 'val' ? 'validation_class_counts' : key + '_class_counts';
      assert.deepEqual(counts, Array.from({length: 10}, (_, k) => JSON.parse(row[column])[String(k)]));
    }
    assert.ok(Math.abs(Number(row.test_correct) / a.test.length - Number(row.test_accuracy)) < 1e-12);
    const v = validations.find(r => r.model === tag), t = tests.find(r => r.model === tag);
    const trainSet = new Set(a.train);
    comparisons.push({ dataset, split: ids[i], n_train: a.train.length, n_validation: a.val.length, n_test: a.test.length,
      train_set_equal: sameSet(a.train, b.train), train_order_equal: same(a.train, b.train),
      validation_set_equal: sameSet(a.val, b.val), validation_order_equal: same(a.val, b.val),
      test_order_equal: same(a.test, b.test), training_overlap: b.train.filter(x => trainSet.has(x)).length,
      submitted_validation_accuracy: Number(row.validation_accuracy), integrated_validation_accuracy: Number(v.accuracy),
      submitted_test_accuracy: Number(row.test_accuracy), integrated_test_accuracy: Number(t.accuracy),
      submitted_macro_f1: Number(row.test_macro_f1), integrated_macro_f1: Number(t.macro_f1),
      submitted_fit_seconds: Number(row.fit_seconds), integrated_fit_seconds: Number(v.fit_seconds) });
  }
}
const predictions = csv(path.join(submission, 'results/member1/digits_split_comparison/task1_baseline_6_2_2/D0_validation/predictions.csv'));
assert.equal(predictions.length, 360);
assert.ok(predictions.every((r, i) => Number(r.true) === digitLabels[commonDigits.val[i]]));
assert.equal(predictions.filter(r => r.true !== r.predicted).length, 5);
const files = walk(submission);
const result = { received: '2026-12-11', member: '李逸俊', content_files: files.length,
  source_execution: false, formal_results_overwritten: false,
  missing_model_files: missingModels,
  archive_contains_models: files.some(p => /\.(joblib|pkl|model)$/.test(p)),
  word_report_scope: 'Validation draft; final-test CSVs are present but not incorporated into the submitted Word report.',
  baseline_prediction_identity_verified: true, comparisons,
  submitted_files: files.map(filename => ({ path: path.relative(submission, filename).split(path.sep).join('/'),
    sha256: crypto.createHash('sha256').update(fs.readFileSync(filename)).digest('hex') })) };
fs.writeFileSync(path.join(root, 'docs/member1_receipt_audit.json'), JSON.stringify(result, null, 2), 'utf8');
const headers = Object.keys(comparisons[0]);
fs.writeFileSync(path.join(root, 'docs/member1_result_comparison.csv'), headers.join(',') + '\n' + comparisons.map(r => headers.map(k => r[k]).join(',')).join('\n') + '\n');
console.log(JSON.stringify({ files: result.content_files, archive_contains_models: result.archive_contains_models, comparisons }, null, 2));
