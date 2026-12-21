/**
 * Dedicated Web Worker for RemoveLayer (v11).
 * Streams real per-stage progress updates + zero-copy output buffers & cleaned thumbnails.
 */
import { processImageBuffer, applyManualRemovalToBuffer } from './engine.js?v=11';

self.onmessage = async (e) => {
  const { id, type = 'process', buffer, filename, mimeType, presetKey, options, clickX, clickY } = e.data;
  try {
    const raw = new Uint8Array(buffer);
    if (type === 'manual_remove') {
      const { outputBytes, outputMime, manualResult } = await applyManualRemovalToBuffer(
        raw,
        filename,
        mimeType,
        clickX,
        clickY
      );
      const outBuf = outputBytes.buffer.slice(
        outputBytes.byteOffset,
        outputBytes.byteOffset + outputBytes.byteLength
      );
      self.postMessage(
        { id, kind: 'done', ok: true, outputBuffer: outBuf, outputMime, manualResult },
        [outBuf]
      );
      return;
    }

    const { outputBytes, outputMime, afterThumbBytes, report } = await processImageBuffer(
      raw,
      filename,
      mimeType,
      presetKey,
      options || {},
      (pct, stage) => {
        self.postMessage({ id, kind: 'progress', pct, stage });
      }
    );
    const outBuf = outputBytes.buffer.slice(
      outputBytes.byteOffset,
      outputBytes.byteOffset + outputBytes.byteLength
    );
    const transfers = [outBuf];
    let thumbBuf = null;
    if (afterThumbBytes && afterThumbBytes.length) {
      thumbBuf = afterThumbBytes.buffer.slice(
        afterThumbBytes.byteOffset,
        afterThumbBytes.byteOffset + afterThumbBytes.byteLength
      );
      transfers.push(thumbBuf);
    }
    self.postMessage(
      { id, kind: 'done', ok: true, outputBuffer: outBuf, outputMime, afterThumbBuffer: thumbBuf, report },
      transfers
    );
  } catch (err) {
    self.postMessage({ id, kind: 'done', ok: false, error: String(err && err.message ? err.message : err) });
  }
};
