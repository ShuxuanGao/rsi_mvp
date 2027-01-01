const fs = require('fs');
const path = require('path');
const http = require('http');
const { URL } = require('url');
const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'outputs', 'reference_review_v1');
const DATA_FILE = path.join(OUT, 'review_data.json');
const REVIEW_FILE = process.env.REFERENCE_REVIEW_FILE || path.join(OUT, 'human_review.jsonl');
const PAGE = path.join(__dirname, 'reference_review.html');
const portArg = process.argv.indexOf('--port');
const PORT = portArg >= 0 ? Number(process.argv[portArg + 1]) : 8771;

function readData() { return JSON.parse(fs.readFileSync(DATA_FILE, 'utf8')); }
function allItems(data) { return [...data.muma.selected, ...data.intentbench.selected, ...data.bad_cases.selected, ...data.batch1.selected]; }
function publicItem(item) {
  const { id, dataset, video_id, video_path, duration_s, question, question_id, options, problem_type,
    original_capability_label, original_subdataset, translation_zh } = item;
  return { id, dataset, video_id, video_path, duration_s, question, question_id, options, problem_type,
    original_capability_label, original_subdataset, translation_zh, has_text_context: Boolean(item.original_input) };
}
function readReviews() {
  if (!fs.existsSync(REVIEW_FILE)) return {};
  const map = Object.create(null);
  for (const line of fs.readFileSync(REVIEW_FILE, 'utf8').split(/\r?\n/).filter(Boolean)) {
    try { const x = JSON.parse(line); if (x.item_id) map[x.item_id] = x; } catch {}
  }
  return map;
}
function send(res, status, body, type='application/json; charset=utf-8') {
  res.writeHead(status, {'Content-Type': type, 'Cache-Control': 'no-store'}); res.end(body);
}
function json(res, value, status=200) { send(res, status, JSON.stringify(value), 'application/json; charset=utf-8'); }
function videoPath(item) { return item?.video_path && path.isAbsolute(item.video_path) ? item.video_path : null; }
function serveVideo(req, res, item) {
  const file = videoPath(item);
  if (!file || !fs.existsSync(file)) return send(res, 404, 'video unavailable', 'text/plain; charset=utf-8');
  const stat = fs.statSync(file);
  const range = req.headers.range;
  let start = 0;
  let end = stat.size - 1;
  let status = 200;
  if (range) {
    const match = range.match(/^bytes=(\d*)-(\d*)$/);
    if (match?.[1]) {
      start = Number(match[1]);
      if (match[2]) end = Math.min(end, Number(match[2]));
    } else if (match?.[2]) {
      start = Math.max(0, stat.size - Number(match[2]));
    }
    if (!match || (!match[1] && !match[2]) || start > end || start >= stat.size) {
      res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
      return res.end();
    }
    status = 206;
  }
  const headers = { 'Content-Type': 'video/mp4', 'Accept-Ranges': 'bytes', 'Content-Length': end - start + 1 };
  if (status === 206) headers['Content-Range'] = `bytes ${start}-${end}/${stat.size}`;
  res.writeHead(status, headers);
  if (req.method === 'HEAD') return res.end();
  const stream = fs.createReadStream(file, { start, end });
  res.on('close', () => stream.destroy());
  stream.on('error', () => res.destroy());
  stream.pipe(res);
}
async function body(req) {
  const chunks = [];
  let length = 0;
  for await (const chunk of req) {
    length += chunk.length;
    if (length > 65536) throw new Error('body too large');
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

function reviewRecord(value, item, fields) {
  if (!item || typeof value.reviewer !== 'string' || !value.reviewer.trim() || value.reviewer.length > 120) {
    throw new Error('Unknown item or missing reviewer');
  }
  const notes = value.notes ?? '';
  if (typeof notes !== 'string' || notes.length > 5000) throw new Error('Notes must be at most 5000 characters');
  const choices = item.problem_type === 'judge' ? ['Yes', 'No'] : Object.keys(item.options);
  const humanAnswer = value.human_answer;
  if (!Array.isArray(humanAnswer) || !humanAnswer.length || new Set(humanAnswer).size !== humanAnswer.length ||
      (humanAnswer.length > 1 && (item.problem_type !== 'emer_ov_mc' || humanAnswer.includes('cannot_determine'))) ||
      humanAnswer.some(answer => !choices.includes(answer) && answer !== 'cannot_determine')) {
    throw new Error('Invalid human answer');
  }
  const dimensions = Object.fromEntries(Object.entries(fields).map(([field, values]) => {
    const selection = value[field] || null;
    if (selection !== null && !values.includes(selection)) throw new Error(`Invalid ${field}`);
    return [field, selection];
  }));
  return { schema_version: 'reference-human-review-v1', item_id: item.id, dataset: item.dataset,
    question_id: item.question_id, video_id: item.video_id, reviewer: value.reviewer.trim(), human_answer: humanAnswer,
    text_context_opened_before_answer: value.text_context_opened_before_answer === true,
    answered_before_reveal: value.answered_before_reveal === true, ...dimensions, notes,
    evaluation_only: true, training_eligible: false, saved_at: new Date().toISOString() };
}

const server = http.createServer(async (req, res) => {
  try {
    const u = new URL(req.url, `http://${req.headers.host}`), data = readData(), items = allItems(data), byId = new Map(items.map(x => [x.id, x]));
    if (u.pathname === '/' || u.pathname === '/index.html') return send(res, 200, fs.readFileSync(PAGE, 'utf8'), 'text/html; charset=utf-8');
    if (u.pathname === '/reference_review_client.js') return send(res, 200, fs.readFileSync(path.join(__dirname, 'reference_review_client.js'), 'utf8'), 'text/javascript; charset=utf-8');
    if (u.pathname === '/api/data') return json(res, {schema_version:data.schema_version, generated_at:data.generated_at, review_fields:data.review_fields, sections:{muma:data.muma.selected.map(publicItem), intentbench:data.intentbench.selected.map(publicItem), bad_cases:data.bad_cases.selected.map(publicItem), batch1:data.batch1.selected.map(publicItem)}});
    if (u.pathname === '/api/reviews') return json(res, readReviews());
    if (u.pathname === '/api/context' || u.pathname === '/api/reveal') {
      const item = byId.get(u.searchParams.get('id'));
      if (!item) return json(res, { error: 'Unknown item' }, 404);
      return json(res, u.pathname === '/api/context' ? item.original_input || {} : item);
    }
    if (u.pathname === '/video') { const item = byId.get(u.searchParams.get('id')); return serveVideo(req, res, item); }
    if (u.pathname === '/api/review' && req.method === 'POST') {
      let record;
      try {
        const value = await body(req);
        record = reviewRecord(value, byId.get(value?.item_id), data.review_fields);
      } catch (error) {
        return json(res, { error: error.message }, 400);
      }
      fs.appendFileSync(REVIEW_FILE, JSON.stringify(record) + '\n', 'utf8'); return json(res, {ok:true, record});
    }
    send(res, 404, 'not found', 'text/plain; charset=utf-8');
  } catch (error) {
    console.error(error);
    json(res, { error: 'Local review request failed' }, 500);
  }
});
server.listen(PORT, '127.0.0.1', () => {
  console.log(`Reference review: http://127.0.0.1:${server.address().port}/`);
});
