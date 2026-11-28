import * as fs from 'node:fs';
import * as path from 'node:path';
import * as zlib from 'node:zlib';

const PNG_SIGNATURE = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const MAX_OUTPUT_BYTES = 4194304;
const CRC_TABLE: number[] = buildCrcTable();

type Candidate = {
  name: string;
  colorType: number;
  bpp: number;
  rows: Buffer;
  plte: Buffer | null;
  trns: Buffer | null;
};

type ColorInfo = {
  count: number;
  first: number;
  r: number;
  g: number;
  b: number;
  a: number;
};

type Analysis = {
  allAlpha255: boolean;
  allGrey: boolean;
  palette: ColorInfo[] | null;
  paletteIndex: Map<number, number> | null;
  alphaBinary: boolean;
  transparentRgb: { r: number; g: number; b: number } | null;
  opaqueUsesTransparentRgb: boolean;
};

function buildCrcTable(): number[] {
  const table: number[] = [];
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
}

function crc32(buf: Buffer): number {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc = CRC_TABLE[(crc ^ buf[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function chunk(type: string, data: Buffer): Buffer {
  const typeBuf = Buffer.from(type, 'ascii');
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  typeBuf.copy(out, 4);
  data.copy(out, 8);
  out.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 8 + data.length);
  return out;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function predictor(filter: number, left: number, up: number, upLeft: number): number {
  if (filter === 1) return left;
  if (filter === 2) return up;
  if (filter === 3) return (left + up) >> 1;
  if (filter === 4) return paeth(left, up, upLeft);
  return 0;
}

function unfilter(raw: Buffer, width: number, height: number, bpp: number): Buffer {
  const stride = width * bpp;
  const out = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const rawRow = y * (stride + 1);
    const filter = raw[rawRow];
    const outRow = y * stride;
    const prevRow = (y - 1) * stride;
    if (filter === 0) {
      out.set(raw.subarray(rawRow + 1, rawRow + 1 + stride), outRow);
      continue;
    }
    for (let x = 0; x < stride; x++) {
      const left = x >= bpp ? out[outRow + x - bpp] : 0;
      const up = y > 0 ? out[prevRow + x] : 0;
      const upLeft = y > 0 && x >= bpp ? out[prevRow + x - bpp] : 0;
      out[outRow + x] = (raw[rawRow + 1 + x] + predictor(filter, left, up, upLeft)) & 0xff;
    }
  }
  return out;
}

function parsePng(input: Buffer): { width: number; height: number; pixels: Buffer } {
  if (input.length < 8 || PNG_SIGNATURE.compare(input.subarray(0, 8)) !== 0) {
    throw new Error('bad png signature');
  }
  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = -1;
  let interlace = 0;
  const idatParts: Buffer[] = [];
  while (offset + 8 <= input.length) {
    const length = input.readUInt32BE(offset);
    const type = input.toString('ascii', offset + 4, offset + 8);
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd + 4 > input.length) throw new Error('truncated chunk');
    const data = input.subarray(dataStart, dataEnd);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
      interlace = data[12];
    } else if (type === 'IDAT') {
      idatParts.push(Buffer.from(data));
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4;
  }
  if (width <= 0 || height <= 0 || bitDepth !== 8 || colorType !== 6 || interlace !== 0) {
    throw new Error('unsupported png');
  }
  const raw = zlib.inflateSync(Buffer.concat(idatParts));
  const stride = width * 4;
  if (raw.length < height * (stride + 1)) throw new Error('short image data');
  return { width, height, pixels: unfilter(raw, width, height, 4) };
}

function colorKey(r: number, g: number, b: number, a: number): number {
  return ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
}

function analyze(pixels: Buffer, width: number, height: number): Analysis {
  let allAlpha255 = true;
  let allGrey = true;
  let alphaBinary = true;
  let transparentRgb: { r: number; g: number; b: number } | null = null;
  let transparentMultiple = false;
  let colorMap: Map<number, ColorInfo> | null = new Map();
  const total = width * height;
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const r = pixels[o];
    const g = pixels[o + 1];
    const b = pixels[o + 2];
    const a = pixels[o + 3];
    if (a !== 255) allAlpha255 = false;
    if (a !== 0 && a !== 255) alphaBinary = false;
    if (a === 0) {
      if (transparentRgb === null) {
        transparentRgb = { r, g, b };
      } else if (transparentRgb.r !== r || transparentRgb.g !== g || transparentRgb.b !== b) {
        transparentMultiple = true;
      }
    }
    if (r !== g || g !== b) allGrey = false;
    if (colorMap !== null) {
      const key = colorKey(r, g, b, a);
      const existing = colorMap.get(key);
      if (existing !== undefined) {
        existing.count++;
      } else if (colorMap.size >= 256) {
        colorMap = null;
      } else {
        colorMap.set(key, { count: 1, first: i, r, g, b, a });
      }
    }
  }
  if (transparentMultiple) transparentRgb = null;
  let opaqueUsesTransparentRgb = false;
  if (transparentRgb !== null && alphaBinary) {
    for (let i = 0; i < total; i++) {
      const o = i * 4;
      if (
        pixels[o + 3] === 255 &&
        pixels[o] === transparentRgb.r &&
        pixels[o + 1] === transparentRgb.g &&
        pixels[o + 2] === transparentRgb.b
      ) {
        opaqueUsesTransparentRgb = true;
        break;
      }
    }
  }
  if (colorMap === null) {
    return { allAlpha255, allGrey, palette: null, paletteIndex: null, alphaBinary, transparentRgb, opaqueUsesTransparentRgb };
  }
  const palette = Array.from(colorMap.values()).sort((x, y) => y.count - x.count || x.first - y.first);
  const paletteIndex = new Map<number, number>();
  for (let i = 0; i < palette.length; i++) {
    const c = palette[i];
    paletteIndex.set(colorKey(c.r, c.g, c.b, c.a), i);
  }
  return { allAlpha255, allGrey, palette, paletteIndex, alphaBinary, transparentRgb, opaqueUsesTransparentRgb };
}

function buildCandidates(pixels: Buffer, width: number, height: number, analysis: Analysis): Candidate[] {
  const total = width * height;
  const candidates: Candidate[] = [];
  if (analysis.palette !== null && analysis.paletteIndex !== null) {
    const rows = Buffer.alloc(total);
    for (let i = 0; i < total; i++) {
      const o = i * 4;
      rows[i] = analysis.paletteIndex.get(colorKey(pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3])) ?? 0;
    }
    const plte = Buffer.alloc(analysis.palette.length * 3);
    for (let i = 0; i < analysis.palette.length; i++) {
      plte[i * 3] = analysis.palette[i].r;
      plte[i * 3 + 1] = analysis.palette[i].g;
      plte[i * 3 + 2] = analysis.palette[i].b;
    }
    let trnsLen = analysis.palette.length;
    while (trnsLen > 0 && analysis.palette[trnsLen - 1].a === 255) trnsLen--;
    const trns = trnsLen > 0 ? Buffer.from(analysis.palette.slice(0, trnsLen).map((c) => c.a)) : null;
    candidates.push({ name: 'palette', colorType: 3, bpp: 1, rows, plte, trns });
  }
  const canTrns =
    !analysis.allAlpha255 &&
    analysis.alphaBinary &&
    analysis.transparentRgb !== null &&
    !analysis.opaqueUsesTransparentRgb;
  if (analysis.allGrey && analysis.allAlpha255) {
    const rows = Buffer.alloc(total);
    for (let i = 0; i < total; i++) rows[i] = pixels[i * 4];
    candidates.push({ name: 'grey', colorType: 0, bpp: 1, rows, plte: null, trns: null });
  }
  if (analysis.allGrey && canTrns && analysis.transparentRgb !== null) {
    const rows = Buffer.alloc(total);
    for (let i = 0; i < total; i++) rows[i] = pixels[i * 4];
    const trns = Buffer.alloc(2);
    trns.writeUInt16BE(analysis.transparentRgb.r, 0);
    candidates.push({ name: 'grey-trns', colorType: 0, bpp: 1, rows, plte: null, trns });
  } else if (analysis.allGrey && !analysis.allAlpha255) {
    const rows = Buffer.alloc(total * 2);
    for (let i = 0; i < total; i++) {
      rows[i * 2] = pixels[i * 4];
      rows[i * 2 + 1] = pixels[i * 4 + 3];
    }
    candidates.push({ name: 'grey-alpha', colorType: 4, bpp: 2, rows, plte: null, trns: null });
  }
  if (analysis.palette === null) {
    if (analysis.allAlpha255) {
      const rows = Buffer.alloc(total * 3);
      for (let i = 0; i < total; i++) {
        rows[i * 3] = pixels[i * 4];
        rows[i * 3 + 1] = pixels[i * 4 + 1];
        rows[i * 3 + 2] = pixels[i * 4 + 2];
      }
      candidates.push({ name: 'rgb', colorType: 2, bpp: 3, rows, plte: null, trns: null });
    } else if (canTrns && analysis.transparentRgb !== null) {
      const rows = Buffer.alloc(total * 3);
      for (let i = 0; i < total; i++) {
        rows[i * 3] = pixels[i * 4];
        rows[i * 3 + 1] = pixels[i * 4 + 1];
        rows[i * 3 + 2] = pixels[i * 4 + 2];
      }
      const trns = Buffer.alloc(6);
      trns.writeUInt16BE(analysis.transparentRgb.r, 0);
      trns.writeUInt16BE(analysis.transparentRgb.g, 2);
      trns.writeUInt16BE(analysis.transparentRgb.b, 4);
      candidates.push({ name: 'rgb-trns', colorType: 2, bpp: 3, rows, plte: null, trns });
    } else {
      candidates.push({ name: 'rgba', colorType: 6, bpp: 4, rows: pixels, plte: null, trns: null });
    }
  }
  return candidates;
}

function filteredByte(filter: number, raw: number, left: number, up: number, upLeft: number): number {
  return (raw - predictor(filter, left, up, upLeft)) & 0xff;
}

function filterRows(rows: Buffer, width: number, height: number, bpp: number, strategy: string): Buffer {
  const stride = width * bpp;
  const out = Buffer.alloc(height * (stride + 1));
  const fixed = strategy === 'paeth' ? 4 : strategy === 'up' ? 2 : strategy === 'sub' ? 1 : 0;
  for (let y = 0; y < height; y++) {
    const outPos = y * (stride + 1);
    const rowOff = y * stride;
    const prevOff = (y - 1) * stride;
    let filter = fixed;
    if (strategy === 'adaptive') {
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      let s4 = 0;
      for (let x = 0; x < stride; x++) {
        const raw = rows[rowOff + x];
        const a = x >= bpp ? rows[rowOff + x - bpp] : 0;
        const b = y > 0 ? rows[prevOff + x] : 0;
        const c = y > 0 && x >= bpp ? rows[prevOff + x - bpp] : 0;
        const v0 = raw;
        const v1 = (raw - a) & 0xff;
        const v2 = (raw - b) & 0xff;
        const v3 = (raw - ((a + b) >> 1)) & 0xff;
        const p = a + b - c;
        const pa = p >= a ? p - a : a - p;
        const pb = p >= b ? p - b : b - p;
        const pc = p >= c ? p - c : c - p;
        const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        const v4 = (raw - pred) & 0xff;
        s0 += v0 < 128 ? v0 : 256 - v0;
        s1 += v1 < 128 ? v1 : 256 - v1;
        s2 += v2 < 128 ? v2 : 256 - v2;
        s3 += v3 < 128 ? v3 : 256 - v3;
        s4 += v4 < 128 ? v4 : 256 - v4;
      }
      filter = 0;
      let best = s0;
      if (s1 < best) { best = s1; filter = 1; }
      if (s2 < best) { best = s2; filter = 2; }
      if (s3 < best) { best = s3; filter = 3; }
      if (s4 < best) { filter = 4; }
    }
    out[outPos] = filter;
    const dest = outPos + 1;
    if (filter === 0) {
      out.set(rows.subarray(rowOff, rowOff + stride), dest);
    } else if (filter === 1) {
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? rows[rowOff + x - bpp] : 0;
        out[dest + x] = (rows[rowOff + x] - a) & 0xff;
      }
    } else if (filter === 2) {
      if (y === 0) {
        out.set(rows.subarray(rowOff, rowOff + stride), dest);
      } else {
        for (let x = 0; x < stride; x++) {
          out[dest + x] = (rows[rowOff + x] - rows[prevOff + x]) & 0xff;
        }
      }
    } else if (filter === 3) {
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? rows[rowOff + x - bpp] : 0;
        const b = y > 0 ? rows[prevOff + x] : 0;
        out[dest + x] = (rows[rowOff + x] - ((a + b) >> 1)) & 0xff;
      }
    } else {
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? rows[rowOff + x - bpp] : 0;
        const b = y > 0 ? rows[prevOff + x] : 0;
        const c = y > 0 && x >= bpp ? rows[prevOff + x - bpp] : 0;
        const p = a + b - c;
        const pa = p >= a ? p - a : a - p;
        const pb = p >= b ? p - b : b - p;
        const pc = p >= c ? p - c : c - p;
        const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        out[dest + x] = (rows[rowOff + x] - pred) & 0xff;
      }
    }
  }
  return out;
}

function ihdr(width: number, height: number, colorType: number): Buffer {
  const data = Buffer.alloc(13);
  data.writeUInt32BE(width, 0);
  data.writeUInt32BE(height, 4);
  data[8] = 8;
  data[9] = colorType;
  data[10] = 0;
  data[11] = 0;
  data[12] = 0;
  return data;
}

function pngSize(candidate: Candidate, idatLength: number): number {
  let size = PNG_SIGNATURE.length + 25 + 12 + idatLength + 12;
  if (candidate.plte !== null) size += 12 + candidate.plte.length;
  if (candidate.trns !== null) size += 12 + candidate.trns.length;
  return size;
}

function buildPng(candidate: Candidate, width: number, height: number, idat: Buffer): Buffer {
  const parts: Buffer[] = [PNG_SIGNATURE, chunk('IHDR', ihdr(width, height, candidate.colorType))];
  if (candidate.plte !== null) parts.push(chunk('PLTE', candidate.plte));
  if (candidate.trns !== null) parts.push(chunk('tRNS', candidate.trns));
  parts.push(chunk('IDAT', idat));
  parts.push(chunk('IEND', Buffer.alloc(0)));
  return Buffer.concat(parts);
}

function encodeCandidate(candidate: Candidate, width: number, height: number): Buffer {
  const filterStrategies =
    candidate.bpp <= 2 ? ['adaptive', 'paeth', 'up', 'none', 'sub'] : ['adaptive', 'paeth', 'up', 'none'];
  let bestIdat: Buffer | null = null;
  let bestSize = Number.POSITIVE_INFINITY;
  const screened: { name: string; filtered: Buffer; size: number; order: number }[] = [];
  for (let order = 0; order < filterStrategies.length; order++) {
    const filterStrategy = filterStrategies[order];
    const filtered = filterRows(candidate.rows, width, height, candidate.bpp, filterStrategy);
    const idat = zlib.deflateSync(filtered, { level: 6, memLevel: 8 });
    const size = pngSize(candidate, idat.length);
    screened.push({ name: filterStrategy, filtered, size, order });
    if (size < bestSize) {
      bestSize = size;
      bestIdat = idat;
    }
  }
  screened.sort((x, y) => x.size - y.size || x.order - y.order);
  const finalists = screened.slice(0, candidate.bpp <= 2 ? 2 : 1);
  for (const finalist of finalists) {
    for (const strategy of [zlib.constants.Z_DEFAULT_STRATEGY, zlib.constants.Z_FILTERED]) {
      const idat = zlib.deflateSync(finalist.filtered, { level: 9, memLevel: 8, strategy });
      const size = pngSize(candidate, idat.length);
      if (size < bestSize) {
        bestSize = size;
        bestIdat = idat;
      }
    }
  }
  if (bestIdat === null) throw new Error('no encoding produced');
  return buildPng(candidate, width, height, bestIdat);
}

function encodeImage(pixels: Buffer, width: number, height: number): Buffer {
  const analysis = analyze(pixels, width, height);
  const candidates = buildCandidates(pixels, width, height, analysis);
  let best: Buffer | null = null;
  for (const candidate of candidates) {
    const encoded = encodeCandidate(candidate, width, height);
    if (best === null || encoded.length < best.length) best = encoded;
  }
  if (best === null) throw new Error('no candidate produced');
  return best;
}

function fallbackEncode(pixels: Buffer, width: number, height: number): Buffer {
  const candidate: Candidate = { name: 'rgba-fallback', colorType: 6, bpp: 4, rows: pixels, plte: null, trns: null };
  const filtered = filterRows(candidate.rows, width, height, candidate.bpp, 'paeth');
  const idat = zlib.deflateSync(filtered, { level: 6 });
  return buildPng(candidate, width, height, idat);
}

function processInstance(inputPath: string, outputPath: string): void {
  const input = fs.readFileSync(inputPath);
  let output: Buffer;
  try {
    const parsed = parsePng(input);
    try {
      output = encodeImage(parsed.pixels, parsed.width, parsed.height);
    } catch {
      output = fallbackEncode(parsed.pixels, parsed.width, parsed.height);
    }
  } catch {
    output = input;
  }
  if (output.length > MAX_OUTPUT_BYTES && input.length <= MAX_OUTPUT_BYTES) {
    output = input;
  }
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, output);
}

function main(): void {
  const inputDir = process.argv[2] ?? '/input';
  const outputDir = process.argv[3] ?? '/output';
  const ids = fs
    .readdirSync(inputDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();
  for (const id of ids) {
    const inputPath = path.join(inputDir, id, 'image.png');
    if (!fs.existsSync(inputPath)) continue;
    processInstance(inputPath, path.join(outputDir, id, 'image.png'));
  }
}

main();
