import { createHash } from 'node:crypto';
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { createInterface } from 'node:readline';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { SessionStore } from '../sqlite/SessionStore.js';
import { ChromaSync, type ChromaDocument, type MergedIntoProjectTarget } from './ChromaSync.js';
import { DATA_DIR, getPackageRoot } from '../../shared/paths.js';
import type { SettingsDefaults } from '../../shared/SettingsDefaultsManager.js';
import { logger } from '../../utils/logger.js';

type Config = Pick<SettingsDefaults, 'CLAUDE_MEM_QDRANT_URL' | 'CLAUDE_MEM_QDRANT_API_KEY' | 'CLAUDE_MEM_QDRANT_COLLECTION'>;
type Filter = Record<string, any>;
const hash = (value: string) => createHash('sha256').update(value).digest('hex');

// Stable, versioned point IDs make a replay safe, even after a partial write.
export function pointId(id: string): string {
  const hex = hash('claude-mem/v1/' + id);
  return [hex.slice(0,8),hex.slice(8,12),'8'+hex.slice(13,16),'a'+hex.slice(17,20),hex.slice(20,32)].join('-');
}

export function qdrantFilter(where: Filter): Filter {
  const must = Object.entries(where).map(([key, value]): Filter => {
    if (key === '$and' || key === '$or') {
      if (!Array.isArray(value) || !value.length) throw new Error('Empty vector filter');
      return { [key === '$and' ? 'must' : 'should']: value.map(qdrantFilter) };
    }
    if (key.startsWith('$')) throw new Error('Unsupported vector filter');
    if (typeof value === 'object') {
      if (Array.isArray(value?.$in) && Object.keys(value).length === 1) return { key, match: { any: value.$in } };
      throw new Error('Unsupported vector condition');
    }
    return { key, match: { value } };
  });
  if (must.length === 1 && (must[0].should || must[0].must)) return must[0];
  return { must };
}

export function redactIndexText(text: string): string {
  return text.replace(/\b(?:sk-[\w-]{20,}|ck-[\w-]{32,}|qdrant_[\w-]{20,}|gh[pousr]_\w{30,}|github_pat_\w{50,}|(?:AKIA|ASIA)[A-Z0-9]{16}|xox[baprs]-[\w-]{10,}|AIza[\w-]{35}|sbp_\w{36,}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]+)/g, '[REDACTED]')
    .replace(/\b([A-Z0-9_]*(?:SECRET|PASSWORD|TOKEN|API_?KEY|PRIVATE_?KEY)[A-Z0-9_]*)["']?\s*[=:]\s*["']?[\w.+/-]{16,}/g, '$1=[REDACTED]');
}

// Only one embedding request at a time. The child exits on EOF or worker shutdown.
class Embedder {
  private child?: ChildProcessWithoutNullStreams;
  private queue = Promise.resolve();
  private pending?: { resolve: (value: number[][]) => void; reject: (e: Error) => void };
  constructor(private directory: string) {}

  private start() {
    const root = getPackageRoot();
    const script = join(existsSync(join(root,'scripts/qdrant-embed.py')) ? root : join(root,'../plugin'),'scripts/qdrant-embed.py');
    const child = spawn(join(this.directory,'venv/bin/python'), ['-u',script,join(this.directory,'minilm-v1.sqlite')]);
    this.child = child;
    child.stderr.resume();
    const failed = () => {
      if (this.child !== child) return;
      this.child = undefined;
      this.pending?.reject(new Error('MiniLM unavailable. Check the Qdrant Python environment and model files.'));
    };
    child.once('error',failed);
    child.once('close',failed);
    child.stdin.once('error',failed);
    createInterface({ input: child.stdout }).on('line', line => {
      if (this.child !== child) return;
      try {
        const vectors = JSON.parse(line);
        if (!Array.isArray(vectors)) throw new Error();
        this.pending?.resolve(vectors);
      } catch { this.pending?.reject(new Error('MiniLM embedding failed')); }
    });
    return child;
  }

  encode(texts: string[]): Promise<number[][]> {
    const request = this.queue.then(async () => {
      const child = this.child ?? this.start();
      const timer = setTimeout(() => child.kill(), 60000);
      try {
        const result = await new Promise<number[][]>((resolve,reject) => {
          this.pending = { resolve,reject };
          child.stdin.write(JSON.stringify(texts)+'\n');
        });
        if (result.length !== texts.length || result.some(v => v.length !== 384 || !v.every(Number.isFinite))) {
          throw new Error('Invalid MiniLM output');
        }
        return result;
      } finally { clearTimeout(timer); this.pending = undefined; }
    });
    this.queue = request.then(() => {}, () => {});
    return request;
  }
  close() { this.child?.kill(); }
}

export class QdrantSync extends ChromaSync {
  override readonly backend = 'qdrant' as const;
  private readonly base: string;
  private readonly state: string;
  private readonly embedder: Embedder;
  private ready?: Promise<void>;
  private syncing?: Promise<void>;
  private timer?: ReturnType<typeof setInterval>;
  private stopped = false;
  private lastWrite?: string;
  private failure?: string;
  private backfillError?: string;

  constructor(private config: Config, directory = join(DATA_DIR,'qdrant')) {
    super('claude-mem');
    const url = new URL(config.CLAUDE_MEM_QDRANT_URL);
    const local = ['127.0.0.1','localhost','[::1]'].includes(url.hostname);
    if (url.username || url.password || url.pathname !== '/' || url.search || url.hash ||
        (url.protocol !== 'https:' && !(local && url.protocol === 'http:')) ||
        (!local && !config.CLAUDE_MEM_QDRANT_API_KEY) || !/^[\w.-]+$/.test(this.getCollectionName()) ||
        /^\.{1,2}$/.test(this.getCollectionName())) throw new Error('Invalid Qdrant endpoint, credentials or collection');
    this.base = url.origin + '/collections/' + this.getCollectionName();
    mkdirSync(directory,{recursive:true,mode:0o700});
    this.state = join(directory,hash(this.base).slice(0,24)+'-v1.json');
    this.embedder = new Embedder(directory);
  }
  override getCollectionName() { return this.config.CLAUDE_MEM_QDRANT_COLLECTION || 'cm__claude-mem'; }

  private async request(path: string, method = 'GET', body?: unknown, allowed: number[] = []): Promise<any> {
    const response = await fetch(this.base+path, {
      method, redirect:'error', signal: AbortSignal.timeout(30000),
      headers: { 'api-key': this.config.CLAUDE_MEM_QDRANT_API_KEY, 'content-type':'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body)
    });
    if (allowed.includes(response.status)) return null;
    if (!response.ok) throw new Error('Qdrant '+method+' '+path+' returned HTTP '+response.status);
    const reply = await response.json() as any;
    if (reply.status !== 'ok') throw new Error('Invalid Qdrant response');
    return reply.result;
  }

  override async ensureCollectionExists() {
    this.ready ??= this.initializeIndex().catch(error => { this.ready = undefined; throw error; });
    await this.ready;
  }

  private async initializeIndex() {
    let info = await this.request('', 'GET', undefined, [404]);
    if (!info) {
      await this.request('', 'PUT', {vectors:{size:384,distance:'Cosine',on_disk:true},on_disk_payload:true},[409]);
      info = await this.request('');
    }
    const vector = info.config.params.vectors;
    if (vector.size !== 384 || vector.distance !== 'Cosine') throw new Error('Qdrant collection requires 384-dimensional cosine MiniLM vectors');
    if (!info.points_count) this.saveProgress({});
    for (const [field_name,field_schema] of Object.entries({
      project:'keyword',merged_into_project:'keyword',platform_source:'keyword',doc_type:'keyword',
      sqlite_id:'integer',created_at_epoch:'integer',archive_only:'bool',
      document:{type:'text',tokenizer:'word',lowercase:true,min_token_len:1}
    })) {
      if (!info.payload_schema?.[field_name]) await this.request('/index?wait=true','PUT',{field_name,field_schema});
    }
  }

  // Live writes never advance a cursor past an older in-flight or failed row.
  protected override recordLiveWrite() {}

  override async addDocuments(documents: ChromaDocument[]) {
    if (!documents.length) return 0;
    try {
      await this.ensureCollectionExists();
      for (let i=0;i<documents.length;i+=128) {
        const batch = documents.slice(i,i+128);
        const texts = batch.map(d => redactIndexText(d.document));
        const vectors = await this.embedder.encode(texts);
        const points = batch.map((doc,j) => ({
          id: pointId(doc.id), vector:vectors[j], payload: {
            ...Object.fromEntries(Object.entries(doc.metadata).filter(([,v]) => v != null && v !== '')
              .map(([k,v]) => [k,typeof v === 'string' ? redactIndexText(v) : v])),
            document_id:doc.id, document:texts[j]
          }
        }));
        const result = await this.request('/points?wait=true','PUT',{points});
        if (result.status !== 'completed') throw new Error('Unconfirmed Qdrant upsert');
        this.lastWrite = new Date().toISOString();
      }
      this.failure = undefined;
      return documents.length;
    } catch (error) {
      this.ready = undefined;
      this.failure = 'Index write failed';
      throw error;
    }
  }

  override async queryChroma(query:string, limit:number, where?:Filter) {
    await this.ensureCollectionExists();
    const [vector] = await this.embedder.encode([query]);
    const filter = {...(where ? qdrantFilter(where) : {}),must_not:[{key:'archive_only',match:{value:true}}]};
    const {points} = await this.request('/points/query','POST',{
      query:vector,limit,filter,with_payload:{exclude:['document']},with_vector:false
    });
    return this.deduplicateQueryResults({
      ids:[points.map((p:any) => p.payload.document_id)],
      metadatas:[points.map((p:any) => p.payload)],
      distances:[points.map((p:any) => 1-p.score)]
    });
  }

  override async updateMergedIntoProject(targets:MergedIntoProjectTarget[], project:string) {
    await this.ensureCollectionExists();
    for (const type of ['observation','session_summary']) {
      const ids = targets.filter(t => t.docType === type).map(t => t.sqliteId);
      for(let i=0;i<ids.length;i+=100) {
        const filter = qdrantFilter({doc_type:type, sqlite_id:{$in:ids.slice(i,i+100)}});
        await this.request('/points/payload?wait=true','POST',{filter,payload:{merged_into_project:project}});
      }
    }
  }

  private saveProgress(progress: Record<string,number>) {
    const temp = this.state+'.'+process.pid+'.tmp';
    writeFileSync(temp,JSON.stringify(progress),{mode:0o600});
    renameSync(temp,this.state);
  }

  async replay(store: Pick<SessionStore,'db'>, reset=false) {
    if (!this.syncing) this.syncing = this.scan(store,reset).then(() => {
      this.backfillError = undefined;
    }).catch(error => {
      this.ready = undefined;
      this.backfillError = 'Backfill incomplete';
      throw error;
    }).finally(() => { this.syncing = undefined; });
    return this.syncing;
  }

  private async scan(store: Pick<SessionStore,'db'>,reset:boolean) {
    await this.ensureCollectionExists();
    const progress = !reset && existsSync(this.state) ? JSON.parse(readFileSync(this.state,'utf8')) : {};
    if (reset) this.saveProgress(progress);
    const source = "COALESCE(NULLIF(s.platform_source,''),'claude') AS platform_source";
    for (const table of ['observations','session_summaries','user_prompts']) {
      const join = table === 'user_prompts' ? 's.id=t.session_db_id' : 's.memory_session_id=t.memory_session_id';
      const extra = table === 'user_prompts' ? ',s.project,s.memory_session_id' : '';
      const stmt = store.db.prepare(`SELECT t.*,${source}${extra} FROM ${table} t
        LEFT JOIN sdk_sessions s ON ${join} WHERE t.id>? ORDER BY t.id LIMIT 96`);
      while (!this.stopped) {
        const rows = stmt.all(progress[table] ?? 0) as any[];
        if (!rows.length) break;
        const docs = rows.flatMap(r => table === 'observations' ? this.formatObservationDocs(r) :
          table === 'session_summaries' ? this.formatSummaryDocs(r) : [this.formatUserPromptDoc(r)]);
        await this.addDocuments(docs);
        progress[table] = rows[rows.length-1].id;
        this.saveProgress(progress);
      }
    }
  }
  override async ensureBackfilled(_project:string,store:SessionStore) { await this.replay(store); }
  start(store: SessionStore) {
    const run = () => this.replay(store).catch(error => logger.error('DB','Qdrant replay failed, retrying in 60s',{},error));
    void run();
    this.timer = setInterval(run,60000);
    this.timer.unref();
  }
  close() {
    this.stopped = true;
    clearInterval(this.timer);
    this.embedder.close();
  }
  async status(deep:boolean) {
    const info = await this.request('');
    if (deep) await this.queryChroma('memory health check',1);
    return {backend:this.backend,connected:true,status:this.failure || this.backfillError ? 'degraded' : 'healthy',
      points:info.points_count,lastWrite:this.lastWrite ?? null,
      writeStatus:this.failure ? 'failed' : this.lastWrite ? 'confirmed' : 'unverified',
      error:this.failure ?? this.backfillError ?? null,
      syncing:!!this.syncing,deep};
  }
}
