// Embeds a question in the browser the same way jobatlas/embed.py does: the WordLlama tokenizer (BPE with byte
// fallback), the mean of the tokens' rows of the table, scaled to length 1. The table arrives as int8 with one
// float scale per row. Used by app.js in the page and by tests/js/embed.test.mjs in Node.

export function createEmbedder({ vocab, merges, table, scales, dim }) {
  const ids = new Map(vocab.map((t, i) => [t, i]));
  const rank = new Map(merges.map((m, i) => [m, i]));

  function tokenize(text) {
    if (text === '') return []; // the Prepend normalizer leaves an empty text empty
    // normalizer of the tokenizer: prepend "▁", every space becomes "▁"; there is no pre-tokenizer.
    const s = '▁' + text.replaceAll(' ', '▁');
    let symbols = [];
    for (const ch of s) {
      if (ids.has(ch)) symbols.push(ch);
      else for (const b of new TextEncoder().encode(ch)) symbols.push(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`);
    }
    // merges: always the pair with the lowest rank, the leftmost one if two have it.
    for (;;) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < symbols.length - 1; i++) {
        const r = rank.get(symbols[i] + ' ' + symbols[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; best = i; }
      }
      if (best < 0) break;
      symbols.splice(best, 2, symbols[best] + symbols[best + 1]);
    }
    return symbols.map((t) => ids.get(t) ?? 0);
  }

  function embed(text) {
    const v = new Float32Array(dim);
    const tokenIds = tokenize(text);
    if (!tokenIds.length) return v;
    for (const id of tokenIds) {
      const s = scales[id], off = id * dim;
      for (let j = 0; j < dim; j++) v[j] += table[off + j] * s;
    }
    let n = 0;
    for (let j = 0; j < dim; j++) n += v[j] * v[j];
    n = Math.sqrt(n) || 1;
    for (let j = 0; j < dim; j++) v[j] /= n;
    return v;
  }

  return { tokenize, embed };
}

export function topK(query, vectors, dim, k, keep = () => true) {
  const n = vectors.length / dim, scores = [];
  for (let i = 0; i < n; i++) {
    if (!keep(i)) continue;
    let s = 0;
    const off = i * dim;
    for (let j = 0; j < dim; j++) s += query[j] * vectors[off + j];
    scores.push([s, i]);
  }
  scores.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  return scores.slice(0, k);
}
