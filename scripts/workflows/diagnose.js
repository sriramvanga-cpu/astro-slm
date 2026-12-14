export const meta = {
  name: 'astro-diagnose',
  description: 'For each graded answer, find whether the notes held the key fact and why the answer went wrong',
  phases: [{ title: 'Diagnose', detail: 'one judge per packet of ~14 answers' }],
}
const ROOT = '/Users/sriramvanga/Documents/cosmothon slm'
const FILES = args.files
const SCHEMA = { type: 'object', required: ['rows'], properties: { rows: { type: 'array', items: { type: 'object',
  required: ['item', 'verdict', 'hallucination', 'notes_cover', 'failure', 'note'], properties: {
  item: { type: 'string' }, verdict: { type: 'string', enum: ['correct', 'partial', 'incorrect'] }, hallucination: { type: 'boolean' },
  notes_cover: { type: 'string', enum: ['all', 'some', 'none'] },
  failure: { type: 'string', enum: ['none', 'ignored_notes', 'contradicted_notes', 'notes_missing_fact', 'notes_off_topic_distracted', 'reasoning_error', 'swallowed_false_premise', 'wrong_without_notes_help', 'cut_off', 'other'] },
  note: { type: 'string' } } } } } }
const RUBRIC = `You are an expert astronomy grader doing a diagnosis. Read the JSON file with the Read tool (the path contains a space). Each item has a question, reference_answer, key_facts, common_errors, notes_given_to_model (reference passages the model saw) and the model's answer.
For EVERY item return:
- verdict: correct = states every key fact, nothing contradicting reference or matching a common error (false-premise questions must correct the premise); partial = core right but misses a key fact or has a minor inaccuracy; incorrect = misses the point, contradicts reference, matches a common error, or goes along with a false premise.
- hallucination: true if the answer asserts a specific false fact (wrong number, name, date, mechanism). Extra true facts fine.
- notes_cover: do the notes_given_to_model contain the key facts needed for a correct answer? all / some / none. Judge the notes text only, not the answer.
- failure (use "none" if verdict is correct): ignored_notes = notes had the fact but the answer did not use it; contradicted_notes = the answer says the opposite of what the notes say; notes_missing_fact = the fact was not in the notes and the model supplied a wrong one; notes_off_topic_distracted = unrelated notes pulled the answer off course; reasoning_error = notes fine but the model drew a wrong conclusion; swallowed_false_premise = accepted a false premise; wrong_without_notes_help = notes irrelevant and model simply wrong; cut_off = answer stops mid-sentence; other.
- note: at most 15 words.
Return one row per item, none skipped.`
phase('Diagnose')
const out = await parallel(FILES.map(f => () => agent(`${RUBRIC}\n\nFile: ${ROOT}/${f}`, { label: f.split('/').pop(), phase: 'Diagnose', schema: SCHEMA })))
const rows = out.filter(Boolean).flatMap(o => o.rows)
return { n: rows.length, rows }
