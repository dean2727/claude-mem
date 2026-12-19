import { describe, expect, it } from 'bun:test';
import { Database } from 'bun:sqlite';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { QdrantSync, pointId, qdrantFilter, redactIndexText } from '../../../src/services/sync/QdrantSync.js';

const config = {
  CLAUDE_MEM_QDRANT_URL:'http://127.0.0.1:16333',
  CLAUDE_MEM_QDRANT_API_KEY:'',
  CLAUDE_MEM_QDRANT_COLLECTION:'test'
};
describe('Qdrant index', () => {
  it('maps field IDs deterministically without conflating facts, prompts and summaries', () => {
    const ids = ['obs_1_fact_0','obs_1_fact_1','prompt_1','summary_1_request'].map(pointId);
    expect(new Set(ids).size).toBe(4);
    expect(ids[0]).toEqual(pointId('obs_1_fact_0'));
    expect(ids[0]).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-8[0-9a-f]{3}-a[0-9a-f]{3}-[0-9a-f]{12}$/);
  });
  it('requires TLS and credentials outside loopback', () => {
    for (const url of ['http://external.example','https://external.example','http://localhost/?key=x']) {
      expect(() => new QdrantSync({...config,CLAUDE_MEM_QDRANT_URL:url})).toThrow();
    }
  });
  it('retains scope when combining project, platform and row filters', () => {
    const f = qdrantFilter({$and:[{$or:[{project:'p'},{merged_into_project:'p'}]},
      {platform_source:'codex'},{sqlite_id:{$in:[1,2]}}]});
    expect(f.must[0].should[1].must[0]).toEqual({key:'merged_into_project',match:{value:'p'}});
    expect(f.must[1].must[0].match.value).toBe('codex');
    expect(f.must[2].must[0].match.any).toEqual([1,2]);
    expect(() => qdrantFilter({project:{$ne:'p'}})).toThrow();
  });
  it('masks credentials without dropping ordinary words', () => {
    expect(redactIndexText('QDRANT_API_KEY='+'A'.repeat(32))).toBe('QDRANT_API_KEY=[REDACTED]');
    expect(redactIndexText('sk-'+'x'.repeat(25))).toBe('[REDACTED]');
    expect(redactIndexText('B5 project')).toBe('B5 project');
  });
  it('retries a failed page, never skips an older record on live success and separates destinations',async () => {
    const dir = mkdtempSync(join(tmpdir(),'qdrant-replay-'));
    const db = new Database(':memory:');
    db.exec(`CREATE TABLE sdk_sessions(id INTEGER,project TEXT,memory_session_id TEXT,platform_source TEXT);
      CREATE TABLE observations(id INTEGER,memory_session_id TEXT);
      CREATE TABLE session_summaries(id INTEGER,memory_session_id TEXT);
      CREATE TABLE user_prompts(id INTEGER,session_db_id INTEGER,prompt_text TEXT);
      INSERT INTO sdk_sessions VALUES(1,'p','sid','codex');
      INSERT INTO user_prompts VALUES(1,1,'first'),(2,1,'second')`);
    const writes:string[]=[];
    let fail = true;
    class Fake extends QdrantSync {
      override async ensureCollectionExists() {}
      override async addDocuments(docs:any[]) {
        if (fail) throw new Error('failed page');
        writes.push(...docs.map(d=>d.id));
        return docs.length;
      }
    }
    try {
      const sync = new Fake(config,dir);
      await expect(sync.replay({db})).rejects.toThrow('failed page');
      fail = false;
      await sync.syncUserPrompt(3,'sid','p','third',3,1,'codex');
      await sync.replay({db});
      await new Fake(config,dir).replay({db});
      expect(writes).toEqual(['prompt_3','prompt_1','prompt_2']);
      await new Fake({...config,CLAUDE_MEM_QDRANT_COLLECTION:'other'},dir).replay({db});
      expect(writes.length).toBe(5);
    } finally { db.close(); rmSync(dir,{recursive:true,force:true}); }
  });
});
