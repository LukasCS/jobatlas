// The browser embedder (docs/embed.js) against the Python one (tests/fixtures/reference.json).
// Needs docs/data from `python -m jobatlas site`.  Run: node --test tests/js
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createEmbedder } from '../../docs/embed.js';

const root = new URL('../../', import.meta.url);
const read = (p) => readFileSync(new URL(p, root));
const tok = JSON.parse(read('docs/data/tokenizer.json'));
const t8 = read('docs/data/tokens.i8');
const sc = read('docs/data/token_scales.f32');
const embedder = createEmbedder({
  vocab: tok.vocab, merges: tok.merges, dim: 256,
  table: new Int8Array(t8.buffer, t8.byteOffset, t8.byteLength),
  scales: new Float32Array(sc.buffer.slice(sc.byteOffset, sc.byteOffset + sc.byteLength)),
});
const ref = JSON.parse(read('tests/fixtures/reference.json'));

test('token ids equal the Python tokenizer for every text', () => {
  const wrong = ref.tokens.filter((r) => JSON.stringify(embedder.tokenize(r.text)) !== JSON.stringify(r.ids));
  console.log(`token ids identical for ${ref.tokens.length - wrong.length} of ${ref.tokens.length} texts`);
  assert.deepEqual(wrong.map((r) => r.text), []);
});

test('vectors point the same way as the Python vectors (int8 table)', () => {
  let worst = 1;
  for (const r of ref.vectors) {
    const v = embedder.embed(r.text);
    let dot = 0;
    for (let j = 0; j < 256; j++) dot += v[j] * r.v[j];
    worst = Math.min(worst, dot);
  }
  console.log(`lowest cosine between browser and Python vectors: ${worst.toFixed(5)} over ${ref.vectors.length} texts`);
  assert.ok(worst > 0.999, `lowest cosine ${worst}`);
});
