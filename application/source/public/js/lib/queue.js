// Pure chunk-splitting and sequential drain queue (no DOM dependencies).
const encoder = new TextEncoder();
const WRAPPER_PROBE_ID = '00000000-0000-0000-0000-000000000000';

export const utf8Bytes = str => encoder.encode(str).length;

export function chunkPayloadBytes(chunk) {
  return utf8Bytes(JSON.stringify({
    sid: WRAPPER_PROBE_ID,
    seq: chunk.seq ?? 999999,
    tStart: chunk.tStart ?? 0,
    data: chunk.data,
  }));
}

export function estimateBufBytes(samples, events) {
  return utf8Bytes(JSON.stringify({ s: samples, e: events })) + 140;
}

function minTime(samples, events) {
  let min = Infinity;
  for (const s of samples) if (typeof s?.t === 'number' && s.t < min) min = s.t;
  for (const e of events) if (typeof e?.t === 'number' && e.t < min) min = e.t;
  return min === Infinity ? 0 : min;
}

/**
 * Splits samples and events into chunks whose serialized API payload stays within maxBytes.
 */
export function splitIntoChunks(samples, events, maxBytes = 45000, nextSeq = () => 1) {
  if (!samples.length && !events.length) return [];
  const out = [];

  function emit(s, e) {
    if (!s.length && !e.length) return;
    const data = JSON.stringify({ s, e });
    const tStart = minTime(s, e);
    const probe = { seq: 999999, tStart, data };
    if (chunkPayloadBytes(probe) <= maxBytes || (s.length + e.length <= 1)) {
      out.push({ seq: nextSeq(), tStart, data });
      return;
    }
    if (s.length > 0 && e.length > 0) {
      // Time-partition samples and events together so consecutive chunks keep monotonic tStart.
      if (s.length >= e.length) {
        const mid = Math.max(1, Math.floor(s.length / 2));
        const cutT = s[mid].t;
        const e1 = e.filter(x => typeof x?.t !== 'number' || x.t < cutT);
        const e2 = e.filter(x => typeof x?.t === 'number' && x.t >= cutT);
        if (e1.length + mid < s.length + e.length && (s.length - mid + e2.length) < s.length + e.length) {
          emit(s.slice(0, mid), e1);
          emit(s.slice(mid), e2);
        } else {
          emit(s.slice(0, mid), []);
          emit(s.slice(mid), e);
        }
      } else {
        const mid = Math.max(1, Math.floor(e.length / 2));
        const cutT = e[mid].t;
        const s1 = s.filter(x => typeof x?.t !== 'number' || x.t < cutT);
        const s2 = s.filter(x => typeof x?.t === 'number' && x.t >= cutT);
        if (s1.length + mid < s.length + e.length && (s2.length + e.length - mid) < s.length + e.length) {
          emit(s1, e.slice(0, mid));
          emit(s2, e.slice(mid));
        } else {
          emit(s, e.slice(0, mid));
          emit([], e.slice(mid));
        }
      }
      return;
    }
    if (s.length > 1) {
      const mid = Math.floor(s.length / 2);
      emit(s.slice(0, mid), []);
      emit(s.slice(mid), []);
      return;
    }
    const mid = Math.floor(e.length / 2);
    emit([], e.slice(0, mid));
    emit([], e.slice(mid));
  }

  emit(samples, events);
  return out;
}

/**
 * Manages buffered samples/events and an async FIFO upload queue without race drops.
 */
export function createChunkQueue({
  maxBytes = 45000,
  writeChunk,
  sendBeacon,
  loadPending = () => [],
  savePending = () => {},
  nextSeq = () => 1,
  onStatus = () => {},
}) {
  const buf = { s: [], e: [] };
  let pending = [...(loadPending() || [])];
  let flushPromise = null;
  let resealRequested = false;

  function seal() {
    if (!buf.s.length && !buf.e.length) return 0;
    const s = buf.s;
    const e = buf.e;
    buf.s = [];
    buf.e = [];
    const chunks = splitIntoChunks(s, e, maxBytes, nextSeq);
    pending.push(...chunks);
    savePending(pending);
    return chunks.length;
  }

  function flush() {
    if (flushPromise) {
      resealRequested = true;
      return flushPromise;
    }
    seal();
    if (!pending.length) return Promise.resolve(true);

    flushPromise = (async () => {
      try {
        while (true) {
          while (pending.length) {
            const item = pending[0];
            await writeChunk(item);
            if (pending[0] === item) pending.shift();
            savePending(pending);
            onStatus(true);
          }
          // نعيد الختم فقط إذا طُلب flush صريح أثناء الرفع الجاري (مثل endSession)، لا لكل نبضة 25ms أثناء الإرسال.
          if (!resealRequested) return true;
          resealRequested = false;
          seal();
          if (!pending.length) return true;
        }
      } catch (err) {
        onStatus(false, err);
        return false;
      } finally {
        resealRequested = false;
        flushPromise = null;
      }
    })();

    return flushPromise;
  }

  function flushOnUnload() {
    seal();
    if (!pending.length || !sendBeacon) return 0;
    let sent = 0;
    while (pending.length) {
      const ok = sendBeacon(pending[0]);
      if (!ok) break;
      pending.shift();
      sent++;
    }
    savePending(pending);
    return sent;
  }

  function reloadPending() {
    if (!pending.length) pending = [...(loadPending() || [])];
    return pending.length;
  }

  function clear() {
    buf.s = [];
    buf.e = [];
    pending = [];
    savePending(pending);
  }

  const pendingCount = () => pending.length + (buf.s.length || buf.e.length ? 1 : 0);

  return {
    buf,
    seal,
    flush,
    flushOnUnload,
    reloadPending,
    clear,
    pendingCount,
    getPending: () => pending,
  };
}
