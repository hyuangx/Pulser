/**
 * Pulser V6.1mom — Zero-Dependency Pure-JS ByteLevel BPE Tokenizer
 * Parses HuggingFace tokenizers `tokenizer.json` (65,536 bilingual CN/EN/Code vocab).
 * 100% browser-native, zero WASM/CDN dependencies. Apache-2.0 License.
 */

export class PulserBPETokenizer {
  constructor(tokJson) {
    const model = tokJson.model;
    this.vocab = model.vocab; // token_str -> id
    this.idToToken = new Array(Object.keys(this.vocab).length);
    for (const [tok, id] of Object.entries(this.vocab)) {
      this.idToToken[id] = tok;
    }

    // Special tokens (sorted longest-first for greedy matching)
    this.specialToId = new Map();
    const specialList = [];
    for (const st of tokJson.added_tokens || []) {
      this.specialToId.set(st.content, st.id);
      this.idToToken[st.id] = st.content;
      specialList.push(st.content);
    }
    specialList.sort((a, b) => b.length - a.length);
    const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    this.specialRe = specialList.length
      ? new RegExp('(' + specialList.map(esc).join('|') + ')', 'g')
      : null;

    // BPE merge ranks: "a\u0000b" -> rank
    this.mergeRanks = new Map();
    const merges = model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(' ', '\u0000');
      this.mergeRanks.set(key, i);
    }

    // GPT-2 / ByteLevel byte <-> unicode char bijection
    this.byteToChar = new Array(256);
    this.charToByte = new Map();
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    for (let i = 0; i < 256; i++) {
      const ch = String.fromCharCode(cs[i]);
      this.byteToChar[bs[i]] = ch;
      this.charToByte.set(ch, bs[i]);
    }

    // Exact Qwen/GPT-4 pre-tokenizer regex (ES2022 Unicode property escapes)
    this.splitRe =
      /'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder('utf-8', { fatal: false });
    this.bpeCache = new Map();

    this.eosId = this.specialToId.get('<|endoftext|>') ?? 0;
    this.padId = this.specialToId.get('<|pad|>') ?? 1;
    this.imStartId = this.specialToId.get('<|im_start|>') ?? 2;
    this.imEndId = this.specialToId.get('<|im_end|>') ?? 3;
  }

  _bpe(token) {
    const cached = this.bpeCache.get(token);
    if (cached !== undefined) return cached;
    let word = Array.from(token);
    if (word.length <= 1) {
      this.bpeCache.set(token, word);
      return word;
    }
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.mergeRanks.get(`${word[i]}\u0000${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const first = word[bestIdx];
      const second = word[bestIdx + 1];
      const merged = first + second;
      const next = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(merged);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }
    if (this.bpeCache.size < 32768) this.bpeCache.set(token, word);
    return word;
  }

  encode(text) {
    if (!text) return [];
    const ids = [];
    const parts = this.specialRe ? text.split(this.specialRe) : [text];
    for (const part of parts) {
      if (!part) continue;
      const sid = this.specialToId.get(part);
      if (sid !== undefined) {
        ids.push(sid);
        continue;
      }
      const matches = part.match(this.splitRe);
      if (!matches) continue;
      for (const piece of matches) {
        const bytes = this.encoder.encode(piece);
        let mapped = '';
        for (let i = 0; i < bytes.length; i++) {
          mapped += this.byteToChar[bytes[i]];
        }
        const bpeTokens = this._bpe(mapped);
        for (const bt of bpeTokens) {
          const id = this.vocab[bt];
          if (id !== undefined) ids.push(id);
        }
      }
    }
    return ids;
  }

  decode(ids, { skipSpecial = true } = {}) {
    const outChunks = [];
    let byteBuf = [];
    const flushBytes = () => {
      if (byteBuf.length > 0) {
        outChunks.push(this.decoder.decode(new Uint8Array(byteBuf)));
        byteBuf = [];
      }
    };
    for (const id of ids) {
      const tok = this.idToToken[id];
      if (tok === undefined) continue;
      if (this.specialToId.has(tok)) {
        if (!skipSpecial) {
          flushBytes();
          outChunks.push(tok);
        }
        continue;
      }
      for (const ch of tok) {
        const b = this.charToByte.get(ch);
        if (b !== undefined) byteBuf.push(b);
      }
    }
    flushBytes();
    return outChunks.join('');
  }

  /** Streaming UTF-8 decoder: returns safe text + pending byte count for multi-byte CJK chars. */
  createStreamDecoder() {
    const dec = new TextDecoder('utf-8', { fatal: false });
    return {
      push: (id) => {
        const tok = this.idToToken[id];
        if (tok === undefined || this.specialToId.has(tok)) return '';
        const bytes = [];
        for (const ch of tok) {
          const b = this.charToByte.get(ch);
          if (b !== undefined) bytes.push(b);
        }
        return dec.decode(new Uint8Array(bytes), { stream: true });
      },
      flush: () => dec.decode(new Uint8Array(0), { stream: false }),
    };
  }
}
