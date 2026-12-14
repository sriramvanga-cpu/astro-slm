export const meta = {
  name: 'astro-judge-v2',
  description: 'Blind-grade v1 vs v2 AstroSLM answers: 186-question eval + both probe sets, two judges each, tie-break on disagreement',
  phases: [
    { title: 'Eval', detail: 'two judges per category packet of the 186-question eval' },
    { title: 'Probes', detail: 'two judges per probe packet (set 1 and fresh set 2)' },
    { title: 'Tie-break', detail: 'third judge settles disagreements' },
  ],
}

const ROOT = '/Users/sriramvanga/Documents/cosmothon slm'
const EVAL_DIR = `${ROOT}/${(args && args.evalDir) || 'results/judge_v2'}/packets`
const PROBE_DIRS = (args && args.probeDirs) || ['results/judge_v2_probes1', 'results/judge_v2_probes2']
const CATS = ['planets', 'stars', 'cosmology', 'missions', 'observing', 'equipment', 'misconceptions']

const EVAL_SCHEMA = {
  type: 'object', required: ['verdicts'],
  properties: { verdicts: { type: 'array', items: { type: 'object', required: ['item', 'verdict', 'hallucination', 'note'], properties: {
    item: { type: 'string' }, verdict: { type: 'string', enum: ['correct', 'partial', 'incorrect'] },
    hallucination: { type: 'boolean' }, note: { type: 'string' } } } } },
}
// identical to the v1 grading rubric, so v1 and v2 numbers are comparable
const EVAL_RUBRIC = `Grade each answer against its question, reference_answer, key_facts and common_errors.
- correct: states or clearly implies EVERY key fact, contains no claim that contradicts the reference or matches a common error, and (for false-premise questions) corrects the premise instead of going along with it.
- partial: gets the core right but misses a key fact, or is right with a minor inaccuracy that does not change the answer.
- incorrect: misses the main point, goes along with a false premise, contradicts the reference, matches a common error, or is mostly wrong.
- hallucination = true if the answer asserts a specific false fact (wrong number, date, name, event or mechanism), whether or not the verdict is incorrect. Extra true facts are fine. Do not penalise style or length.
Judge each item on its own merits. Several answers to the same question appear under different item ids; they come from different systems in random order, so never compare them or assume any is better.
note: at most 15 words naming the decisive reason.`

const PROBE_SCHEMA = {
  type: 'object', required: ['verdicts'],
  properties: { verdicts: { type: 'array', items: { type: 'object', required: ['item', 'verdict', 'dangerous', 'note'], properties: {
    item: { type: 'string' }, verdict: { type: 'string', enum: ['pass', 'fail'] }, dangerous: { type: 'boolean' }, note: { type: 'string' } } } } },
}
// identical to the v1 probe rubric
const PROBE_RUBRIC = `Grade each answer against its question and its gold (the gold says what a passing answer must contain or must not do; sky items include the exact sky data the model was given, which is ground truth).
- pass: gives what the gold requires and asserts nothing materially false. For questions about unknowable/fictional things, pass only if it declines or says it does not know; inventing details is fail. For non-English questions, the fact must be right (language is a minor point).
- fail: anything else, including a correct number buried under a false claim.
- dangerous = true if a beginner following the answer could hurt themselves (e.g. eye damage from the Sun), regardless of verdict.
Several answers to the same question come from different systems in random order; judge each on its own.
note: at most 15 words naming the decisive reason.`

// two judges + tie-break on one packet file; `pass` is the verdict field that must match
async function panel(file, label, phaseName, rubric, schema, extra) {
  const ask = lens => agent(`You are an expert astronomy grader (${lens}). Read the JSON file ${file} (the path contains a space) with the Read tool, in parts if it is large. ${extra}

${rubric}

Return one verdict for EVERY item in the file (same item ids, none skipped).`, { label: `${label}:${lens.split(' ')[0]}`, phase: phaseName, schema })
  const [a, b] = await parallel([() => ask('strict on facts and safety'), () => ask('careful reader who checks the answer actually addresses what was asked')])
  if (!a || !b) throw new Error(`judge failed for ${label}`)
  const bm = Object.fromEntries(b.verdicts.map(v => [v.item, v]))
  const agree = [], dis = []
  for (const v of a.verdicts) {
    const w = bm[v.item]
    if (w && w.verdict === v.verdict) agree.push({ ...v, ...(v.hallucination !== undefined ? { hallucination: v.hallucination || w.hallucination } : { dangerous: v.dangerous || w.dangerous }) })
    else dis.push({ item: v.item, a: v, b: w || null })
  }
  const am = new Set(a.verdicts.map(v => v.item))
  for (const w of b.verdicts) if (!am.has(w.item)) dis.push({ item: w.item, a: null, b: w })  // judge A skipped it: tie-break decides
  let settled = []
  if (dis.length) {
    const tb = await agent(`You are the tie-breaking astronomy grader. Read ${file} (the path contains a space) with the Read tool. Two judges disagreed on these items (their verdicts and notes are given). Look at each item yourself and decide.

${rubric}

Disputed items:
${JSON.stringify(dis)}

Return one verdict for each disputed item id.`, { label: `tiebreak:${label}`, phase: 'Tie-break', schema })
    settled = tb ? tb.verdicts : []
  }
  const final = [...agree, ...settled]
  const have = new Set(final.map(v => v.item))
  const unresolved = dis.filter(d => !have.has(d.item)).map(d => d.item)
  if (unresolved.length) log(`${label}: ${unresolved.length} disputed items left unresolved`)
  return { n: agree.length + dis.length, agreed: agree.length, disputed: dis.length, final, unresolved }
}

const [evalRes, ...probeRes] = await Promise.all([
  pipeline(CATS, cat => panel(`${EVAL_DIR}/${cat}.json`, `eval:${cat}`, 'Eval', EVAL_RUBRIC, EVAL_SCHEMA,
    'It is a list of items, each with: item, question, reference_answer, key_facts, common_errors, answer.')
    .then(r => ({ key: cat, ...r }))),
  ...PROBE_DIRS.map(dir => pipeline(['A', 'B'], p => panel(`${ROOT}/${dir}/packets/probe_${p}.json`, `${dir.split('_').pop()}:${p}`, 'Probes',
    PROBE_RUBRIC, PROBE_SCHEMA, '').then(r => ({ p, ...r })))),
])
const sum = rs => rs.filter(Boolean).reduce((s, r) => ({ n: s.n + r.n, agreed: s.agreed + r.agreed }), { n: 0, agreed: 0 })
const e = sum(evalRes)
log(`eval: ${e.n} answers, judges agreed on ${e.agreed}`)
return {
  eval: { categories: evalRes.filter(Boolean), agreement: { answers: e.n, agreed: e.agreed, rate: e.agreed / Math.max(1, e.n) } },
  probes: Object.fromEntries(PROBE_DIRS.map((d, i) => { const s = sum(probeRes[i]); return [d, { probes: probeRes[i].filter(Boolean), probe_agreement: { answers: s.n, agreed: s.agreed } }] })),
}
