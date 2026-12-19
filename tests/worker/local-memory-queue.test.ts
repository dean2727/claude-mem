import { afterEach, beforeEach, describe, expect, test } from 'bun:test';
import { Database } from 'bun:sqlite';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { clipMemoryText, LocalMemoryQueue } from '../../src/services/worker/LocalMemoryQueue.js';

describe('local memory queue', () => {
  let directory: string;
  let db: Database;
  let queue: LocalMemoryQueue;
  const observation = (toolUseId: string, prompt_number = 1) => ({
    type: 'observation' as const, toolUseId, prompt_number, tool_name: 'Bash', tool_response: 'outcome',
  });
  const stop = { type: 'summarize' as const, prompt_number: 1, last_assistant_message: 'Verified the fix.' };

  beforeEach(() => {
    directory = mkdtempSync(join(tmpdir(), 'local-memory-test-'));
    db = new Database(join(directory, 'memory.sqlite'));
    db.exec('CREATE TABLE sdk_sessions (id INTEGER PRIMARY KEY); INSERT INTO sdk_sessions VALUES (1), (2)');
    queue = new LocalMemoryQueue(db);
  });

  afterEach(() => {
    db.close();
    rmSync(directory, { recursive: true });
  });

  test('persists evidence until Stop and suppresses retransmission after commit', () => {
    queue.enqueue(1, 'claude', observation('tool-1'));
    queue.enqueue(1, 'claude', observation('tool-1'));
    expect(queue.readySessions()).toEqual([]);
    db.close();
    db = new Database(join(directory, 'memory.sqlite'));
    queue = new LocalMemoryQueue(db);
    queue.enqueue(1, 'claude', stop);
    queue.enqueue(1, 'claude', observation('tool-2'));
    const batch = queue.nextBatch(1);
    expect(batch.map(event => event.type)).toEqual(['observation', 'observation', 'summarize']);
    db.transaction(() => queue.confirm(1, batch))();
    queue.enqueue(1, 'claude', stop);
    queue.enqueue(1, 'claude', observation('tool-1'));
    expect(queue.depth()).toBe(0);
  });

  test('flushes large evidence and leaves later turns separate', () => {
    for (const id of ['large-1', 'large-2', 'large-3', 'large-4', 'large-5']) {
      queue.enqueue(1, 'codex', { ...observation(id), tool_response: 'x'.repeat(8000) });
    }
    expect(queue.readySessions()).toEqual([1]);
    const first = queue.nextBatch(1);
    expect(first.length).toBe(4);
    queue.confirm(1, first);
    queue.enqueue(1, 'codex', stop);
    queue.enqueue(1, 'codex', observation('next-turn', 2));
    const final = queue.nextBatch(1);
    expect(final.map(event => event.prompt_number)).toEqual([1, 1]);
    queue.confirm(1, final);
    expect(queue.readySessions()).toEqual([]);
    expect(queue.depth()).toBe(1);
  });

  test('keeps imports immediately eligible and retains events on rollback', () => {
    queue.enqueue(2, 'codex', { ...observation('historical'), occurred_at_epoch: 123 });
    const batch = queue.nextBatch(2);
    expect(batch[0]._originalTimestamp).toBe(123);
    expect(() => db.transaction(() => {
      queue.confirm(2, batch);
      throw new Error('write failed');
    })()).toThrow('write failed');
    expect(queue.depth()).toBe(1);
  });

  test('bounds non-ASCII evidence in UTF-8 bytes', () => {
    const text = clipMemoryText('界'.repeat(500), 211);
    expect(Buffer.byteLength(text)).toBeLessThanOrEqual(211);
    expect(text).toContain('[content elided]');
    expect(text).not.toContain('\uFFFD');
  });
});
