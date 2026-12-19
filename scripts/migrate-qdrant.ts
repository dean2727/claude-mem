/** Run with bun scripts/migrate-qdrant.ts SETTINGS [CHROMA_ARCHIVE] [--rebuild] */
import { Database } from 'bun:sqlite';
import { readFileSync } from 'node:fs';
import { QdrantSync } from '../src/services/sync/QdrantSync.js';
import { DB_PATH } from '../src/shared/paths.js';

const [settings,archive] = process.argv.slice(2).filter(x => !x.startsWith('--'));
if (!settings) throw new Error('Provide a settings file with Qdrant endpoint and API key');
const sync = new QdrantSync(JSON.parse(readFileSync(settings,'utf8')));
const db = new Database(DB_PATH,{readonly:true});
try {
  await sync.replay({db},process.argv.includes('--rebuild'));
  if (archive) {
    const old = new Database(archive,{readonly:true});
    const tables = {observation:'observations',session_summary:'session_summaries',user_prompt:'user_prompts'};
    let archived = 0;
    for (const [type,table] of Object.entries(tables)) {
      const local = new Map<number,Set<string>>();
      for (const row of db.query('SELECT * FROM '+table).iterate() as Iterable<any>) {
        const id = row.id;
        const keys = new Set<string>();
        if (type === 'observation') {
          for (const field of ['text','narrative']) if (row[field]) keys.add('obs_'+id+'_'+field);
          JSON.parse(row.facts || '[]').forEach((_:unknown,i:number) => keys.add('obs_'+id+'_fact_'+i));
        } else if (type === 'session_summary') {
          for (const field of ['request','investigated','learned','completed','next_steps','notes']) {
            if (row[field]) keys.add('summary_'+id+'_'+field);
          }
        } else keys.add('prompt_'+id);
        local.set(id,keys);
      }
      const rows = old.query("SELECT id,document,metadata FROM docs WHERE json_extract(metadata,'$.doc_type')=?");
      let docs = [];
      for (const row of rows.iterate(type) as Iterable<any>) {
        const metadata = JSON.parse(row.metadata);
        const fields = local.get(metadata.sqlite_id);
        if (fields?.has(row.id)) continue;
        // An older field of a still-existing record must not enter reconstruction.
        if (fields) {
          metadata.original_doc_type = metadata.doc_type;
          metadata.doc_type = 'archived_field';
        }
        docs.push({id:row.id,document:row.document,metadata:{...metadata,archive_only:true}});
        if (docs.length === 128) { archived += await sync.addDocuments(docs); docs = []; }
      }
      archived += await sync.addDocuments(docs);
    }
    old.close();
    console.log('Cloud-only fields preserved:',archived);
  }
  console.log(await sync.status(true));
} finally { sync.close(); db.close(); }
