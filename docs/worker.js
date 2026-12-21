/**
 * Dedicated Web Worker for RemoveLayer (v10).
 * Supports parallel multi-core WorkerPool processing + 1-click surgical manual spot removal.
 */
import { processImageBuffer, applyManualRemovalToBuffer } from './engine.js?v=10';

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
        { id, ok: true, outputBuffer: outBuf, outputMime, manualResult },
        [outBuf]
      );
      return;
    }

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
