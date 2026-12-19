import { createHash } from 'crypto';

/**
 * Stable fingerprint of a session summary's content, used for dedupe.
 *
 * Mirrors computeObservationContentHash but spans every narrative field,
 * because summaries have no single title/narrative pair that identifies them.
 * Hashing ALL fields is deliberately conservative: two summaries that differ in
 * any field stay distinct, so a session that is legitimately re-summarized as
 * work progresses still records each distinct summary. Only byte-identical
 * repeats collapse — which is exactly what a transcript replay produces.
 */
export function computeSummaryContentHash(
  memorySessionId: string,
  summary: {
    request: string | null;
    investigated: string | null;
    learned: string | null;
    completed: string | null;
    next_steps: string | null;
    notes?: string | null;
  }
): string {
  return createHash('sha256')
    .update([
      memorySessionId || '',
      summary.request || '',
      summary.investigated || '',
      summary.learned || '',
      summary.completed || '',
      summary.next_steps || '',
      summary.notes || ''
    ].join('\x00'))
    .digest('hex')
    .slice(0, 16);
}
