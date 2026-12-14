export const meta = {
  name: 'astro-label-passages',
  description: 'Label which library passages contain each key fact, so lookup methods can be scored offline',
  phases: [{ title: 'Label', detail: 'one labeller per packet of 6 questions' }],
}
const ROOT = '/Users/sriramvanga/Documents/cosmothon slm'
const SCHEMA = { type: 'object', required: ['rows'], properties: { rows: { type: 'array', items: { type: 'object',
  required: ['item', 'facts'], properties: { item: { type: 'string' }, facts: { type: 'array', items: { type: 'object',
    required: ['fact', 'full', 'part'], properties: { fact: { type: 'string' }, full: { type: 'array', items: { type: 'string' } }, part: { type: 'array', items: { type: 'string' } } } } } } } } } }
const files = Array.from({ length: args.n }, (_, i) => `${args.dir}/p${String(i).padStart(2, '0')}.json`)
const out = await pipeline(files, f => agent(`Read the JSON file ${ROOT}/${f} with the Read tool (the path contains a space; read it in parts with offset/limit until you have seen ALL of it). It lists questions, each with numbered key_facts (F1, F2...) and numbered passages (P1, P2...).
For every question and every key fact, read all of its passages and return:
- full: passage numbers that state the fact, or from which a beginner reading only that passage would learn it directly (same meaning counts, wording may differ; numbers must agree).
- part: passage numbers that give a meaningful part of the fact but not all of it.
Merely being on the same topic is neither. Judge by what the passage text says, not by what you know. Use empty lists when nothing qualifies. Return every question and every fact, none skipped. Label by reading; do not use scripts or keyword matching.`,
  { label: f.split('/').pop(), phase: 'Label', schema: SCHEMA }))
const rows = out.filter(Boolean).flatMap(o => o.rows)
log(`${rows.length} questions labelled, ${out.filter(o => !o).length} packets failed`)
return { rows }
