/**
 * Dedicated Web Worker for RemoveLayer.
 * Keeps browser UI thread 100% responsive (60fps) on mobile & desktop even for 12MP-48MP photos.
 */
import { processImageBuffer } from './engine.js?v=4';

self.onmessage = async (e) => {
  const { id, buffer, filename, mimeType, presetKey, options } = e.data;
  try {
    const raw = new Uint8Array(buffer);
    const { outputBytes, outputMime, report } = await processImageBuffer(
      raw,
      filename,
      mimeType,
      presetKey,
      options || {}
    );
    const outBuf = outputBytes.buffer.slice(
      outputBytes.byteOffset,
      outputBytes.byteOffset + outputBytes.byteLength
    );
    self.postMessage(
      { id, ok: true, outputBuffer: outBuf, outputMime, report },
      [outBuf]
    );
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message ? err.message : err) });
  }
};
