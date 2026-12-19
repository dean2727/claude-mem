import type { Database } from 'bun:sqlite';
import type { PendingMessageWithId, PendingMessage } from '../worker-types.js';
import { SettingsDefaultsManager } from '../../shared/SettingsDefaultsManager.js';
import { USER_SETTINGS_PATH } from '../../shared/paths.js';
import { resolveOpenRouterChatCompletionsUrl } from '../../shared/openrouter-base-url.js';
import { normalizePlatformSource } from '../../shared/platform-source.js';

export const LOCAL_MEMORY_OUTPUT_TOKENS = 4096;
// Decide when to process a turn from the evidence we captured. The provider
// applies a separate, tighter wire limit when it selects excerpts to send.
const EVIDENCE_BYTES = 20_000;

export function isLoopbackEndpoint(url: string): boolean {
  try {
    return ['localhost', '127.0.0.1', '[::1]'].includes(new URL(url).hostname);
  } catch {
    return false;
  }
}

export function isLocalMemoryEnabled(): boolean {
  const settings = SettingsDefaultsManager.loadFromFile(USER_SETTINGS_PATH);
  return settings.CLAUDE_MEM_PROVIDER === 'openrouter' && isLoopbackEndpoint(
    resolveOpenRouterChatCompletionsUrl(settings.CLAUDE_MEM_OPENROUTER_BASE_URL || process.env.OPENROUTER_BASE_URL || '')
  );
}

export function clipMemoryText(text: string, bytes: number): string {
  const input = Buffer.from(text);
  if (input.length <= bytes) return text;
  const marker = '\n[content elided]\n';
  if (bytes <= marker.length) return '';
  const head = Math.floor((bytes - marker.length) * 0.65);
  const tail = bytes - marker.length - head;
  return input.subarray(0, head).toString().replace(/\uFFFD$/, '') + marker
    + input.subarray(-tail).toString().replace(/^\uFFFD+/, '');
}

interface EventRow {
  id: number;
  payload: string;
  timestamp: number;
  prompt_number: number;
  bytes: number;
  boundary: number;
  immediate: number;
}

export class LocalMemoryQueue {
  constructor(private readonly db: Database) {
    db.exec(`
      CREATE TABLE IF NOT EXISTS local_memory_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL REFERENCES sdk_sessions(id) ON DELETE CASCADE,
        prompt_number INTEGER NOT NULL,
        event_key TEXT,
        payload TEXT NOT NULL,
        timestamp INTEGER NOT NULL,
        bytes INTEGER NOT NULL,
        boundary INTEGER NOT NULL,
        immediate INTEGER NOT NULL,
        UNIQUE(session_id, event_key)
      );
      CREATE INDEX IF NOT EXISTS local_memory_events_session ON local_memory_events(session_id, id);
      CREATE TABLE IF NOT EXISTS local_memory_completed_turns (
        session_id INTEGER NOT NULL REFERENCES sdk_sessions(id) ON DELETE CASCADE,
        prompt_number INTEGER NOT NULL,
        PRIMARY KEY(session_id, prompt_number)
      );
      CREATE TABLE IF NOT EXISTS local_memory_completed_tools (
        session_id INTEGER NOT NULL REFERENCES sdk_sessions(id) ON DELETE CASCADE,
        event_key TEXT NOT NULL,
        PRIMARY KEY(session_id, event_key)
      );
    `);
  }

  enqueue(sessionId: number, platform: string, message: PendingMessage): void {
    const boundary = message.type === 'summarize';
    const promptNumber = message.prompt_number ?? 0;
    const source = normalizePlatformSource(platform);
    const immediate = message.occurred_at_epoch !== undefined || (source !== 'claude' && source !== 'codex');
    // Keep structured file evidence and bound large request and result bodies.
    const rawInput = JSON.stringify(message.tool_input) ?? '';
    const toolInput = Buffer.byteLength(rawInput) <= 4000 ? message.tool_input : {
      ...(message.tool_input?.file_path ? { file_path: message.tool_input.file_path } : {}),
      excerpt: clipMemoryText(rawInput, 4000),
    };
    const payload = JSON.stringify({
      ...message,
      tool_input: toolInput,
      tool_response: clipMemoryText(JSON.stringify(message.tool_response) ?? '', 4000),
      last_assistant_message: message.last_assistant_message
        ? clipMemoryText(message.last_assistant_message, 2400) : undefined,
    });
    const bytes = boundary ? 0 : Math.min(Buffer.byteLength(payload), EVIDENCE_BYTES);
    const eventKey = boundary && !immediate && promptNumber > 0 ? `stop:${promptNumber}`
      : message.toolUseId ? `tool:${message.toolUseId}` : null;
    this.db.query(`
      INSERT OR IGNORE INTO local_memory_events
        (session_id, prompt_number, event_key, payload, timestamp, bytes, boundary, immediate)
      SELECT ?, ?, ?, ?, ?, ?, ?,
        (? OR EXISTS (SELECT 1 FROM local_memory_completed_turns WHERE session_id = ? AND prompt_number = ?))
      WHERE NOT EXISTS (
        SELECT 1 FROM local_memory_completed_tools WHERE session_id = ? AND event_key = ?
      ) AND (? = 0 OR NOT EXISTS (
        SELECT 1 FROM local_memory_completed_turns WHERE session_id = ? AND prompt_number = ?
      ))
    `).run(sessionId, promptNumber, eventKey, payload, message.occurred_at_epoch ?? Date.now(),
      bytes, Number(boundary), Number(immediate), sessionId, promptNumber,
      sessionId, eventKey, Number(boundary && !immediate), sessionId, promptNumber);
  }

  readySessions(): number[] {
    return this.db.query<{ session_id: number }, [number]>(`
      SELECT session_id FROM local_memory_events GROUP BY session_id
      HAVING MAX(boundary) = 1 OR MAX(immediate) = 1 OR SUM(bytes) >= ? OR MIN(prompt_number) < MAX(prompt_number)
      ORDER BY MIN(id)
    `).all(EVIDENCE_BYTES).map(row => row.session_id);
  }

  nextBatch(sessionId: number): PendingMessageWithId[] {
    const rows = this.db.query<EventRow, [number]>(`
      SELECT id, payload, timestamp, prompt_number, bytes, boundary, immediate
      FROM local_memory_events WHERE session_id = ? ORDER BY prompt_number, boundary, id
      LIMIT 256
    `).all(sessionId);
    const batch: PendingMessageWithId[] = [];
    let bytes = 0;
    let promptNumber: number | undefined;
    for (const row of rows) {
      // A new prompt also closes an interrupted turn whose Stop never arrived.
      if (promptNumber !== undefined && row.prompt_number !== promptNumber) return batch;
      if (!row.boundary && batch.length && bytes + row.bytes > EVIDENCE_BYTES) return batch;
      promptNumber = row.prompt_number;
      batch.push({ ...JSON.parse(row.payload), _persistentId: row.id, _originalTimestamp: row.timestamp });
      bytes += row.bytes;
      if (row.boundary || row.immediate) return batch;
    }
    return bytes >= EVIDENCE_BYTES ? batch : [];
  }

  confirm(sessionId: number, batch: PendingMessageWithId[]): void {
    const last = batch.at(-1);
    if (last?.type === 'summarize' && last.occurred_at_epoch === undefined && last.prompt_number) {
      this.db.query('INSERT OR IGNORE INTO local_memory_completed_turns VALUES (?, ?)')
        .run(sessionId, last.prompt_number);
      this.db.query('UPDATE local_memory_events SET immediate = 1 WHERE session_id = ? AND prompt_number = ?')
        .run(sessionId, last.prompt_number);
    }
    const remove = this.db.query('DELETE FROM local_memory_events WHERE id = ? AND session_id = ?');
    const remember = this.db.query('INSERT OR IGNORE INTO local_memory_completed_tools VALUES (?, ?)');
    for (const event of batch) {
      if (event.toolUseId) remember.run(sessionId, `tool:${event.toolUseId}`);
      remove.run(event._persistentId, sessionId);
    }
  }

  depth(sessionId?: number): number {
    return sessionId === undefined
      ? this.db.query<{ count: number }, []>('SELECT COUNT(*) AS count FROM local_memory_events').get()!.count
      : this.db.query<{ count: number }, [number]>('SELECT COUNT(*) AS count FROM local_memory_events WHERE session_id = ?').get(sessionId)!.count;
  }
}
