const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const out = path.join(root, 'outputs', 'reference_review_v1');
const mumaRoot = process.env.REFERENCE_MUMA_ROOT || 'D:/dataset/MuMA-ToM';
const intentRoot = process.env.REFERENCE_INTENT_ROOT || 'D:/dataset/IntentBench';
const studentFile = `${root}/outputs/intentbench_defects_v2/diagnosis_records.jsonl`;
const controlFile = 'C:/Users/86150/RSI-gemini/outputs_pilot_2wrong_1correct/correct_control.json';
const batchFile = `${root}/outputs/rsi_v1_batch1/qa_all.jsonl`;
const read = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const readLines = file => fs.readFileSync(file, 'utf8').split(/\r?\n/).filter(Boolean).map(JSON.parse);
const referenceOnly = { evaluation_only: true, training_eligible: false };

function tally(rows, key) {
  const counts = {};
  for (const row of rows) counts[row[key]] = (counts[row[key]] || 0) + 1;
  return counts;
}

function optionsOf(options) {
  return Object.fromEntries((options || []).map(option => {
    const match = option.match(/^([A-Z])[).]\s*(.*)$/s);
    if (!match) throw new Error(`Unrecognized option: ${option}`);
    return [match[1], match[2]];
  }));
}

function spaced(rows, count) {
  if (rows.length < count) throw new Error(`Sample needs ${count} rows, found ${rows.length}`);
  return Array.from({ length: count }, (_, index) => rows[Math.floor(index * (rows.length - 1) / Math.max(count - 1, 1))]);
}

function uniqueVideos(rows) {
  const seen = new Set();
  return rows.filter(row => {
    if (seen.has(row.video_id)) return false;
    seen.add(row.video_id);
    return true;
  });
}

function buildMuma() {
  const questionFile = `${mumaRoot}/questions.json`;
  const textFile = `${mumaRoot}/texts.json`;
  const text = read(textFile);
  const all = Object.entries(read(questionFile)).flatMap(([videoId, episode]) =>
    Object.entries(episode.questions).map(([questionId, rawQuestion]) => {
      const parts = rawQuestion.split(/\r?\n(?=[A-Z][).])/);
      const originalAnswer = episode.answers[questionId];
      return {
        id: `muma_${videoId}_q${questionId}`, dataset: 'MuMA-ToM', ...referenceOnly,
        video_id: videoId, video_path: `${mumaRoot}/videos/video_${videoId}.mp4`, question_id: questionId,
        question: parts[0], options: optionsOf(parts.slice(1)), original_question: rawQuestion,
        answer: originalAnswer.match(/^([A-Z])[).]/)?.[1], original_answer: originalAnswer,
        original_capability_label: episode.labels[questionId], problem_type: 'multiple choice',
        original_input: { benchmark_text: text[videoId] },
        reference_material: { description: episode.description, filtered_description: episode.filtered_description },
        provenance: { question_file: questionFile, text_file: textFile, video_split: 'benchmark/videos' },
      };
    }));
  const identifiers = ['42_q1', '42_q3', '135_q2', '144_q3', '4005_q1', '4017_q3', '4018_q1', '4023_q3'];
  const selected = identifiers.map(id => all.find(row => row.id === `muma_${id}`));
  const used = new Set(selected.map(row => row.video_id));
  for (const [label, indices] of Object.entries({ belief_of_goal: ['1', '2', '3', '4'],
    belief: ['1', '2', '1', '2'], social_goal: ['3', '4', '3', '4'] })) {
    indices.forEach((questionId, index) => {
      const pool = all.filter(row => row.original_capability_label === label && row.question_id === questionId && !used.has(row.video_id));
      const item = pool[Math.floor((index + 1) * pool.length / 5)];
      selected.push(item);
      used.add(item.video_id);
    });
  }
  return { all_count: all.length, label_counts: tally(all, 'original_capability_label'), selected };
}

const screening = {
  intention: ['6tAfdCTnToY_q3_0', '17PtS1Qx8kU_q1_3', '72ltfGTYqpQ_q15_0', 'ACPPfJtYCVc_q3_3',
    'UUukBV82P9A_q4_9', 'ahcAFnY6iAY_q9_0', 'X0jMZoxUL2A_q2_0', 'shL1gWm9qdg_q10_0'],
  belief: ['Tfw2mq2wJls_q6_0', '2ZkzLAQszHA_q4_0', '1a4Gx6UHdI8_q1_4', 'SWNXZbasPvQ_q8_9',
    'VsSGubvfPiA_q3_0', 'MlteErDn4to_q11_0', 'Vwn_QS9vB1g_q26_0', 'gAPPzmRb4r0_q11_3'],
  knowledge: ['wu9D9hdwOQ8_q2_0', 'FWBCTZiijEM_q3_0', '2c_nei61mQQ_q6_7', 'FositxHjuUk_q1_1'],
};

function buildIntent() {
  const questionFile = `${intentRoot}/qa.json`;
  const raw = read(questionFile);
  const records = readLines(studentFile);
  const byId = new Map(raw.filter(row => row.qid).map(row => [row.qid, row]));
  const bad = new Map();
  for (const record of records) {
    const source = record.source_record;
    const original = byId.get(source.question_id);
    if (!original || original.problem !== source.question || original.video !== source.video_id ||
        original.answer !== source.ground_truth || JSON.stringify(original.options) !== JSON.stringify(source.options)) {
      throw new Error(`Student join mismatch: ${source.question_id}`);
    }
    bad.set(source.question_id, record);
  }
  const control = fs.existsSync(controlFile) ? read(controlFile) : null;
  const all = raw.map((row, index) => {
    const record = bad.get(row.qid);
    const student = record?.source_record;
    const isControl = control?.qid === row.qid && control?.gold === row.answer && control?.prediction === row.answer;
    return {
      id: `intentbench_${row.qid || `${row.source}_${index}`}`, dataset: 'IntentBench', ...referenceOnly,
      question_id: row.qid || null, video_id: row.video, video_path: `${intentRoot}/videos/${row.video}`,
      question: row.problem, options: optionsOf(row.options), original_options: row.options || null,
      answer: row.answer, original_capability_label: row.Type, original_subdataset: row.source,
      problem_type: row.problem_type, data_type: row.data_type,
      reference_material: {
        solution: row.solution, emotion_labels: row.clean_list,
        interview_metadata: row.source === 'MDPE' ? Object.fromEntries(
          ['Question order', 'Question id', 'Interviewer evaluation', 'Self evaluation of interviewee'].map(key => [key, row[key]])) : undefined,
      },
      student_prediction: student?.prediction ?? (isControl ? control.prediction : undefined),
      student_raw_output: student?.raw_output, student_status: student?.status ?? (isControl ? 'correct' : undefined),
      student_score: student?.score ?? (isControl ? 1 : undefined),
      provenance: { question_file: questionFile, row_index: index, student: record?.provenance || (isControl ? controlFile : undefined) },
    };
  });
  const originals = new Map(all.filter(row => row.question_id).map(row => [row.question_id, row]));
  const selectedBad = Object.entries(screening).flatMap(([focus, ids]) => ids.map(id => {
    const record = bad.get(id);
    if (!record || record.source_record.status !== 'wrong') throw new Error(`Missing wrong case ${id}`);
    return { ...originals.get(id), id: `intentbench_bad_${id}`, case_id: record.case_id,
      dataset: 'IntentBench Student Bad Cases', screening_focus: focus, auto_quality: record.diagnosis };
  }));
  const excluded = new Set(selectedBad.map(row => row.video_id));
  const selected = [];
  const correct = all.find(row => row.student_status === 'correct' && !excluded.has(row.video_id));
  if (correct) selected.push(correct);
  const social = all.filter(row => row.original_subdataset === 'Socialiq' && !excluded.has(row.video_id));
  for (const [type, quota] of Object.entries({ what: 3, why: 4, how: 4, other: 3, 'who/which': 2, when: 2 })) {
    const used = new Set(selected.map(row => row.video_id));
    const count = quota - selected.filter(row => row.original_capability_label === type).length;
    const pool = uniqueVideos(social.filter(row => row.original_capability_label === type && !used.has(row.video_id)));
    selected.push(...spaced(pool, count));
  }
  const emotion = all.filter(row => row.original_subdataset === 'EMER');
  selected.push(...spaced(uniqueVideos(emotion.filter(row => !row.answer.includes(','))), 3));
  selected.push(...spaced(uniqueVideos(emotion.filter(row => row.answer.includes(','))), 3));
  for (const answer of ['Yes', 'No']) {
    selected.push(...spaced(uniqueVideos(all.filter(row => row.original_subdataset === 'MDPE' && row.answer === answer)), 3));
  }
  return {
    intentbench: { all_count: all.length, source_counts: tally(all, 'original_subdataset'),
      type_counts: tally(all, 'original_capability_label'), selected },
    bad_cases: { all_count: records.length, selected: selectedBad },
  };
}

function buildBatch() {
  const annotationFile = `${mumaRoot}/training_set/annotation.json`;
  const annotation = read(annotationFile);
  return readLines(batchFile).sort((first, second) => first.qa_id.localeCompare(second.qa_id)).map(row => ({
    id: `batch1_${row.qa_id}`, dataset: 'Batch 1', ...referenceOnly,
    question_id: row.qa_id, video_id: row.video.video_id, video_path: row.video.path, duration_s: row.video.duration_s,
    question: row.question, options: row.options, answer: row.answer, problem_type: 'multiple choice',
    original_capability_label: row.target_capability,
    reference_material: { annotation: annotation[row.video.video_id] },
    auto_quality: { verdict: row.auto_verdict, reject_reasons: row.reject_reasons, subtype: row.subtype,
      defect_basis: row.defect_basis, evidence: row.evidence, episode: row.episode, quality_checks: row.quality_checks,
      distractor_roles: row.distractor_roles, cot: row.cot },
    provenance: { question_file: batchFile, annotation_file: annotationFile, video_split: 'training_set' },
  }));
}

const reviewFields = {
  difficulty: ['simple', 'medium', 'hard'],
  capability: ['action_recognition', 'next_action_prediction', 'goal_inference', 'mental_state_reasoning', 'other', 'unsure'],
  media_dependency: ['question_only', 'text_context', 'visual', 'audio', 'visual_and_audio', 'mixed_or_unsure'],
  language_shortcut: ['none', 'possible', 'present', 'unsure'],
  next_action_shortcut: ['none', 'possible', 'present', 'unsure'],
  evidence_sufficiency: ['sufficient', 'partial', 'insufficient', 'unsure'],
  episode_scope: ['single_event', 'cross_event', 'unsure'],
  tom_demand: ['none', 'belief', 'knowledge', 'intention', 'other_mental_state', 'mixed', 'unsure'],
  answer_uniqueness: ['unique', 'multiple_defensible', 'no_correct_option', 'unsure'],
  distractor_quality: ['strong', 'mixed', 'weak', 'na', 'unsure'],
  social_complexity: ['low', 'medium', 'high', 'unsure'],
  student_defect_match: ['match', 'partial', 'mismatch', 'na', 'unsure'],
};

const data = { schema_version: 'reference-review-v1', ...referenceOnly, review_fields: reviewFields,
  muma: buildMuma(), ...buildIntent(), batch1: { selected: buildBatch() } };
const selected = [data.muma, data.intentbench, data.bad_cases, data.batch1].flatMap(section => section.selected);
if (new Set(selected.map(item => item.id)).size !== 76 || selected.length !== 76) throw new Error('Unexpected sample IDs/count');
for (const item of selected) {
  if (!fs.statSync(item.video_path).isFile()) throw new Error(`Missing video: ${item.id}`);
  const choices = item.problem_type === 'judge' ? ['Yes', 'No'] : Object.keys(item.options);
  if (!item.answer || !item.answer.split(',').every(answer => choices.includes(answer.trim()))) throw new Error(`Unexpected answer: ${item.id}`);
}
fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(path.join(out, 'review_data.json'), JSON.stringify(data, null, 2) + '\n', 'utf8');
const blankFields = Object.fromEntries(Object.keys(reviewFields).map(field => [field, null]));
fs.writeFileSync(path.join(out, 'human_review_template.jsonl'), selected.map(item => JSON.stringify({
  item_id: item.id, dataset: item.dataset, ...referenceOnly, ...blankFields, notes: '', reviewer: null,
})).join('\n') + '\n', 'utf8');
console.log(JSON.stringify({ samples: [data.muma, data.intentbench, data.bad_cases, data.batch1].map(section => section.selected.length),
  intent_sources: data.intentbench.source_counts }));
