// أداة لمرة واحدة لتحميل أغلفة الكتب الحقيقية محلياً في public/covers/ مع بديل SVG أنيق عند تعذر العثور على غلاف.
// الاستخدام: node tools/fetch_covers.js [--force]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { BOOKS } from '../public/js/data.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const COVERS_DIR = path.resolve(here, '..', 'public', 'covers');
const MANIFEST_PATH = path.resolve(here, '..', 'public', 'js', 'covers-manifest.js');
const FORCE = process.argv.includes('--force');

const sleep = ms => new Promise(r => setTimeout(r, ms));
const escXml = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function detectRaster(buf) {
  if (!buf || buf.length < 4500) return null;
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4E && buf[3] === 0x47) {
    const w = buf.length >= 24 ? buf.readUInt32BE(16) : 0;
    const h = buf.length >= 24 ? buf.readUInt32BE(20) : 0;
    if ((w && w < 80) || (h && h < 100)) return null;
    return { ext: 'png', w, h };
  }
  if (buf[0] === 0xFF && buf[1] === 0xD8 && buf[2] === 0xFF) {
    let i = 2, w = 0, h = 0;
    while (i + 9 < buf.length) {
      if (buf[i] !== 0xFF) { i++; continue; }
      const m = buf[i + 1];
      if (m === 0xD8 || m === 0xD9 || m === 0x01 || (m >= 0xD0 && m <= 0xD7)) { i += 2; continue; }
      const segLen = buf.readUInt16BE(i + 2);
      if ((m >= 0xC0 && m <= 0xC3) && i + 8 < buf.length) {
        h = buf.readUInt16BE(i + 5);
        w = buf.readUInt16BE(i + 7);
        break;
      }
      if (segLen < 2) break;
      i += 2 + segLen;
    }
    if ((w && w < 80) || (h && h < 100)) return null;
    return { ext: 'jpg', w, h };
  }
  if (buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'WEBP') {
    return { ext: 'webp', w: 0, h: 0 };
  }
  return null;
}

async function fetchWithTimeout(url, expectJson = false, timeoutMs = 5500) {
  try {
    const r = await fetch(url, {
      signal: AbortSignal.timeout(timeoutMs),
      headers: { 'User-Agent': 'BookstoreResearchCatalog/1.0 (+local-asset-prefetch)' },
    });
    if (!r.ok) return null;
    if (expectJson) return await r.json();
    return Buffer.from(await r.arrayBuffer());
  } catch {
    return null;
  }
}

function googleCoverUrls(json) {
  const urls = [];
  for (const item of json?.items || []) {
    const links = item?.volumeInfo?.imageLinks;
    if (!links) continue;
    for (const k of ['large', 'medium', 'thumbnail', 'smallThumbnail']) {
      if (!links[k]) continue;
      const u = String(links[k]).replace(/^http:\/\//i, 'https://').replace(/&edge=curl/gi, '');
      urls.push(u);
    }
  }
  return [...new Set(urls)];
}

async function downloadCoverFor(book) {
  const tryImageUrl = async (url, source, timeoutMs = 5500) => {
    const buf = await fetchWithTimeout(url, false, timeoutMs);
    const info = detectRaster(buf);
    return info ? { buf, ...info, source } : null;
  };

  if (book.isbn) {
    // 1. Google Books direct cover by primary ISBN (zoom=1, fallback zoom=5)
    for (const z of [1, 5]) {
      const gbDirect = await tryImageUrl(
        `https://books.google.com/books/content?vid=ISBN${encodeURIComponent(book.isbn)}&printsec=frontcover&img=1&zoom=${z}`,
        'googlebooks-direct',
        5000,
      );
      if (gbDirect) return gbDirect;
    }

    // 2. Open Library direct by ISBN
    const olIsbn = await tryImageUrl(`https://covers.openlibrary.org/b/isbn/${encodeURIComponent(book.isbn)}-M.jpg?default=false`, 'openlibrary-isbn', 5000);
    if (olIsbn) return olIsbn;
  }

  // 3. Open Library Search -> alternate ISBNs on Google Books + Open Library cover_i
  if (book.query) {
    const olSearch = await fetchWithTimeout(
      `https://openlibrary.org/search.json?q=${encodeURIComponent(book.query)}&limit=5&fields=cover_i,isbn`,
      true,
      5500,
    );
    const triedIsbns = new Set([book.isbn]);
    for (const doc of olSearch?.docs || []) {
      for (const altIsbn of (doc.isbn || []).slice(0, 3)) {
        if (!altIsbn || triedIsbns.has(altIsbn)) continue;
        triedIsbns.add(altIsbn);
        const gbAlt = await tryImageUrl(
          `https://books.google.com/books/content?vid=ISBN${encodeURIComponent(altIsbn)}&printsec=frontcover&img=1&zoom=1`,
          'googlebooks-alt-isbn',
          4500,
        );
        if (gbAlt) return gbAlt;
      }
      if (doc.cover_i) {
        const olId = await tryImageUrl(`https://covers.openlibrary.org/b/id/${doc.cover_i}-M.jpg?default=false`, 'openlibrary-search', 5000);
        if (olId) return olId;
      }
    }

    // 4. Google Books JSON Search as final raster attempt
    const gbQueryJson = await fetchWithTimeout(
      `https://www.googleapis.com/books/v1/volumes?q=${encodeURIComponent(book.query)}&maxResults=3&fields=items(volumeInfo/imageLinks)`,
      true,
      4500,
    );
    for (const u of googleCoverUrls(gbQueryJson)) {
      const hit = await tryImageUrl(u, 'googlebooks-search', 4500);
      if (hit) return hit;
    }
  }
  return null;
}

function wrapArabic(text, maxChars = 15, maxLines = 3) {
  const words = String(text).split(/\s+/).filter(Boolean);
  const lines = [];
  let cur = '';
  for (const w of words) {
    const nxt = cur ? `${cur} ${w}` : w;
    if (nxt.length <= maxChars || !cur) cur = nxt;
    else { lines.push(cur); cur = w; }
  }
  if (cur) lines.push(cur);
  if (lines.length <= maxLines) return lines;
  const trimmed = lines.slice(0, maxLines);
  trimmed[maxLines - 1] = trimmed[maxLines - 1].slice(0, Math.max(4, maxChars - 1)) + '…';
  return trimmed;
}

function categoryMotif(cat) {
  switch (cat) {
    case 'روايات':
      return '<circle cx="150" cy="96" r="24" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="2"/><path d="M136 96c8-16 24-16 28 0-10 8-20 8-28 0z" fill="rgba(255,255,255,.22)"/>';
    case 'تاريخ وسيرة':
      return '<path d="M126 112h48M132 112V86m12 26V86m12 26V86m12 26V86M124 86l26-14 26 14z" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="2"/>';
    case 'تطوير الذات':
      return '<circle cx="150" cy="96" r="22" fill="none" stroke="rgba(255,255,255,.32)" stroke-width="2"/><circle cx="150" cy="96" r="10" fill="none" stroke="rgba(255,255,255,.45)" stroke-width="2"/><circle cx="150" cy="96" r="3" fill="rgba(255,255,255,.7)"/>';
    case 'برمجة وتقنية':
      return '<rect x="122" y="76" width="56" height="40" rx="6" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="2"/><path d="M138 90l-7 6 7 6m24-12l7 6-7 6m-9-14l-6 16" fill="none" stroke="rgba(255,255,255,.55)" stroke-width="2"/>';
    case 'علوم':
      return '<ellipse cx="150" cy="96" rx="28" ry="11" fill="none" stroke="rgba(255,255,255,.32)" stroke-width="1.8" transform="rotate(30 150 96)"/><ellipse cx="150" cy="96" rx="28" ry="11" fill="none" stroke="rgba(255,255,255,.32)" stroke-width="1.8" transform="rotate(-30 150 96)"/><circle cx="150" cy="96" r="4" fill="rgba(255,255,255,.7)"/>';
    case 'أدب وشعر':
      return '<path d="M132 114c10-20 22-30 38-36-4 14-14 24-30 30l-8 6z" fill="rgba(255,255,255,.28)" stroke="rgba(255,255,255,.45)" stroke-width="1.5"/>';
    case 'اقتصاد وأعمال':
      return '<path d="M126 112V98m16 14V88m16 24V94m16 18V78" stroke="rgba(255,255,255,.45)" stroke-width="5" stroke-linecap="round"/>';
    case 'فلسفة وفكر':
      return '<circle cx="150" cy="92" r="20" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="2"/><path d="M142 112h16M145 117h10" stroke="rgba(255,255,255,.45)" stroke-width="2"/>';
    case 'سفر وجغرافيا':
      return '<circle cx="150" cy="96" r="24" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="1.8"/><path d="M126 96h48M150 72c8 10 8 38 0 48m0-48c-8 10-8 38 0 48" fill="none" stroke="rgba(255,255,255,.3)" stroke-width="1.5"/>';
    default:
      return '<path d="M130 100c0 12 40 12 40 0H130z" fill="rgba(255,255,255,.25)" stroke="rgba(255,255,255,.4)" stroke-width="1.8"/><path d="M144 82c4-8 12-8 12 0" fill="none" stroke="rgba(255,255,255,.45)" stroke-width="1.8"/>';
  }
}

function buildFallbackSvg(book) {
  const h1 = book.hue;
  const h2 = (book.hue + 28) % 360;
  const titleLines = wrapArabic(book.title, 15, 3);
  const startY = titleLines.length === 1 ? 210 : titleLines.length === 2 ? 196 : 182;
  const titleSvg = titleLines.map((ln, idx) =>
    `<text x="145" y="${startY + idx * 32}" text-anchor="middle" font-family="Segoe UI, Tahoma, Arial, sans-serif" font-size="22" font-weight="700" fill="#ffffff">${escXml(ln)}</text>`
  ).join('\n  ');

  return `<svg xmlns="http://www.w3.org/2000/svg" width="300" height="400" viewBox="0 0 300 400" direction="rtl">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="hsl(${h1}, 52%, 28%)"/>
      <stop offset="100%" stop-color="hsl(${h2}, 48%, 17%)"/>
    </linearGradient>
    <linearGradient id="spine" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="rgba(0,0,0,0)"/>
      <stop offset="65%" stop-color="rgba(0,0,0,.18)"/>
      <stop offset="100%" stop-color="rgba(0,0,0,.38)"/>
    </linearGradient>
  </defs>
  <rect width="300" height="400" fill="url(#bg)"/>
  <rect x="284" y="0" width="16" height="400" fill="url(#spine)"/>
  <rect x="16" y="16" width="260" height="368" rx="6" fill="none" stroke="rgba(255,255,255,.26)" stroke-width="1.2"/>
  <text x="146" y="48" text-anchor="middle" font-family="Segoe UI, Tahoma, Arial, sans-serif" font-size="12" fill="rgba(255,255,255,.78)">${escXml(book.category)}</text>
  ${categoryMotif(book.category)}
  ${titleSvg}
  <line x1="95" y1="286" x2="197" y2="286" stroke="rgba(255,255,255,.35)" stroke-width="1.2"/>
  <text x="146" y="314" text-anchor="middle" font-family="Segoe UI, Tahoma, Arial, sans-serif" font-size="15" fill="rgba(255,255,255,.92)">${escXml(book.author)}</text>
  <text x="146" y="362" text-anchor="middle" font-family="Segoe UI, Tahoma, Arial, sans-serif" font-size="11" fill="rgba(255,255,255,.65)">${escXml(book.publisher)} · مكتبة الورّاق</text>
</svg>\n`;
}

function removeOtherExts(id, keepExt) {
  for (const ext of ['jpg', 'jpeg', 'png', 'webp', 'svg']) {
    if (ext === keepExt) continue;
    const p = path.join(COVERS_DIR, `${id}.${ext}`);
    if (fs.existsSync(p)) fs.unlinkSync(p);
  }
}

function existingRasterFor(id) {
  for (const ext of ['jpg', 'png', 'webp']) {
    const p = path.join(COVERS_DIR, `${id}.${ext}`);
    if (fs.existsSync(p) && fs.statSync(p).size >= 4500) return ext;
  }
  return null;
}

fs.mkdirSync(COVERS_DIR, { recursive: true });

const results = new Array(BOOKS.length);
let cursor = 0;

async function worker() {
  while (cursor < BOOKS.length) {
    const idx = cursor++;
    const book = BOOKS[idx];
    const cachedExt = !FORCE ? existingRasterFor(book.id) : null;
    if (cachedExt) {
      results[idx] = { id: book.id, ext: cachedExt, source: 'cached-raster' };
      continue;
    }
    const dl = await downloadCoverFor(book);
    if (dl) {
      fs.writeFileSync(path.join(COVERS_DIR, `${book.id}.${dl.ext}`), dl.buf);
      removeOtherExts(book.id, dl.ext);
      results[idx] = { id: book.id, ext: dl.ext, source: dl.source, bytes: dl.buf.length };
    } else {
      const svg = buildFallbackSvg(book);
      fs.writeFileSync(path.join(COVERS_DIR, `${book.id}.svg`), svg, 'utf8');
      removeOtherExts(book.id, 'svg');
      results[idx] = { id: book.id, ext: 'svg', source: 'svg-fallback', bytes: Buffer.byteLength(svg) };
    }
    await sleep(120);
  }
}

await Promise.all(Array.from({ length: 6 }, () => worker()));

const manifest = Object.fromEntries(results.map(r => [r.id, `/covers/${r.id}.${r.ext}`]));
fs.writeFileSync(
  MANIFEST_PATH,
  `// يُحدَّث تلقائياً بواسطة tools/fetch_covers.js بعد تحميل الأغلفة محلياً.\nexport const COVERS = ${JSON.stringify(manifest, null, 2)};\n`,
  'utf8',
);

const bySource = {};
for (const r of results) bySource[r.source] = (bySource[r.source] || 0) + 1;
const rasterCount = results.filter(r => r.ext !== 'svg').length;
const svgCount = results.filter(r => r.ext === 'svg').length;
const missing = results.filter(r => !fs.existsSync(path.join(COVERS_DIR, `${r.id}.${r.ext}`))).length;

console.log(`Total books: ${BOOKS.length}`);
console.log(`Real downloaded raster covers: ${rasterCount}`);
console.log(`Local illustrated SVG fallbacks: ${svgCount}`);
console.log(`Missing files on disk: ${missing}`);
console.log('By source:', bySource);
