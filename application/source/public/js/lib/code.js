// Participant code derived from the anonymous participant UUID. Pure and synchronous, so it is stable for one UUID.
const ALPHABET = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789'; // no 0/O/1/I/L
export function codeFromUuid(uuid) {
  // two 32-bit FNV-1a style hashes with different seeds
  let h1 = 0x811c9dc5, h2 = 0x01000193;
  for (let i = 0; i < uuid.length; i++) {
    const c = uuid.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ c, 0x85ebca6b) >>> 0; h2 = (h2 ^ (h2 >>> 13)) >>> 0;
  }
  let out = '';
  let n = (BigInt(h1) << 32n) | BigInt(h2);
  for (let i = 0; i < 6; i++) { out += ALPHABET[Number(n % 31n)]; n /= 31n; }
  return out;
}
