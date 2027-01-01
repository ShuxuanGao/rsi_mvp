'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
let LIST = null, CASE = null, IDX = 0, T0 = Date.now();
const CAT_ZH = {visual_perception: '视觉感知', audio_understanding: '音频理解', event_tracking: '事件追踪', social_reasoning: '社会推理',
  option_shortcut: '选项捷径', benchmark_defect: 'Benchmark 缺陷（题目/标签问题）', translation_or_asr: '翻译/ASR 导致无法判断', other: '其他', unknown: '未知'};
const MOD_ZH = {speech_content: '话语内容', prosody: '语气/语调', face: '面部表情', gesture_body: '动作/姿态', scene_context: '场景',
  other_people_reaction: '他人反应', on_screen_text: '屏幕文字', music_or_sound: '音乐/声音', question_options_only: '仅题干选项'};
const IV_ZH = {options_only: '只给选项', question_options_only: '只给题干+选项', transcript_only: '只给字幕文本', mute_audio: '静音',
  video_only_no_audio: '仅画面', shuffle_options: '打乱选项', replace_distractors: '替换干扰项', clip_window: '截取关键片段',
  paraphrase_question: '改写题干', other: '其他'};

async function api(p, body) {
  const r = await fetch(p, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.status);
  return j;
}
const bi = (en, zh) => `<span class="bi"><span class="en">${esc(en)}</span><span class="zh">${esc(zh || '（无译文）')}</span></span>`;
const radios = (name, opts, labels, val, dis) => opts.map(o =>
  `<label><input type="radio" name="${name}" value="${o}" ${val === o ? 'checked' : ''} ${dis}> ${esc(labels[o] || o)}</label>`).join('');
const checks = (name, opts, labels, vals, dis) => opts.map(o =>
  `<label><input type="checkbox" name="${name}" value="${o}" ${(vals || []).includes(o) ? 'checked' : ''} ${dis}> ${esc(labels[o] || o)}</label>`).join('');
const ta = (name, val, dis, ph = '') => `<textarea name="${name}" placeholder="${esc(ph)}" ${dis}>${esc(val || '')}</textarea>`;

function evBox(id, list, dis) {
  const rows = (list || []).map(e => evRow(e, dis)).join('');
  return `<div class="row"><span class="k">关键证据及时间戳</span><div id="${id}">${rows}</div>
    ${dis ? '' : `<button type="button" onclick="addEv('${id}')">＋ 记录当前时刻</button>`}
    <span class="muted">起止秒、模态、说明</span></div>`;
}
function evRow(e, dis) {
  return `<div class="ev"><input type="number" step="0.1" class="s" value="${e.start_s ?? ''}" ${dis}><input type="number" step="0.1" class="e" value="${e.end_s ?? ''}" ${dis}>
  <span style="display:flex;gap:4px"><select class="m" ${dis}><option value=""></option>${Object.keys(MOD_ZH).map(m => `<option value="${m}" ${e.modality === m ? 'selected' : ''}>${MOD_ZH[m]}</option>`).join('')}</select>
  <input class="n" value="${esc(e.note || '')}" placeholder="说明" ${dis}></span>${dis ? '' : '<button type="button" onclick="this.parentNode.remove()">×</button>'}</div>`;
}
window.addEv = id => {
  const t = +$('#vid').currentTime.toFixed(1);
  $('#' + id).insertAdjacentHTML('beforeend', evRow({start_s: t, end_s: t}, ''));
};
function readEv(id) {
  return [...document.querySelectorAll(`#${id} .ev`)].map(r => ({start_s: r.querySelector('.s').value, end_s: r.querySelector('.e').value || r.querySelector('.s').value,
    modality: r.querySelector('.m').value, note: r.querySelector('.n').value})).filter(e => e.start_s !== '');
}
function form(n) {
  const f = $(`#f${n}`), g = k => f.querySelector(`[name=${k}]:checked`)?.value || '',
    m = k => [...f.querySelectorAll(`[name=${k}]:checked`)].map(x => x.value), t = k => f.querySelector(`[name=${k}]`)?.value || '';
  const o = {evidence: readEv(`ev${n}`), translation_issues: t('translation_issues'), seconds_spent: String(Math.round((Date.now() - T0) / 1000))};
  if (n === 1) Object.assign(o, {answer: g('answer'), confidence: g('confidence'), cannot_reason: t('cannot_reason'), reasoning_note: t('reasoning_note'), modalities_needed: m('modalities_needed')});
  if (n === 2) Object.assign(o, {answerable: g('answerable'), gt_judgement: g('gt_judgement'), other_defensible_options: m('other_defensible_options'), label_note: t('label_note')});
  if (n === 3) Object.assign(o, {student_choice_defensible: g('student_choice_defensible'), candidate_causes: m('candidate_causes'), cause_note: t('cause_note')});
  if (n === 4) {
    const chk = {}; f.querySelectorAll('.chk').forEach(c => { chk[c.dataset.i] = c.querySelector('input:checked')?.value || ''; });
    Object.assign(o, {attribution_verdict: g('attribution_verdict'), evidence_sufficiency: g('evidence_sufficiency'), checks: chk,
      attribution_note: t('attribution_note'), competing_categories: m('competing_categories'), competing_attributions: t('competing_attributions'),
      candidate_shared_mechanism: t('candidate_shared_mechanism'), new_qa_evidence_conditions: t('new_qa_evidence_conditions'),
      suggested_interventions: m('suggested_interventions'), intervention_note: t('intervention_note')});
  }
  return o;
}
async function submit(n) {
  const reviewer = $('#reviewer').value.trim();
  if (!reviewer) return alert('请先填写审核者');
  localStorage.setItem('reviewer', reviewer);
  if (!confirm(`提交 Stage ${n} 后将锁定本阶段答案，并揭示下一阶段信息。确认提交？`)) return;
  try { await api('/api/submit', {case_id: CASE.case_id, stage: n, reviewer, fields: form(n)}); T0 = Date.now(); await load(IDX); }
  catch (e) { alert('提交失败：' + e.message); }
}
async function addNote() {
  const reviewer = $('#reviewer').value.trim();
  if (!reviewer) return alert('请先填写审核者');
  try { await api('/api/submit', {case_id: CASE.case_id, stage: 'note', reviewer, note: $('#notetxt').value, translation_issues: $('#notetr').value, evidence: readEv('evN')}); await load(IDX); }
  catch (e) { alert('保存失败：' + e.message); }
}
window.submit = submit; window.addNote = addNote;

function stageBox(n, title, inner, sub) {
  const locked = !!sub, dis = locked ? 'disabled' : '';
  return `<div class="panel stage ${locked ? 'locked' : ''}" id="f${n}"><h2>Stage ${n}：${title}${locked ? `<span class="lockinfo">已提交并锁定 ${esc(sub.saved_at)}</span>` : ''}</h2>
    ${inner(dis, sub || {})}
    ${evBox('ev' + n, sub?.evidence, dis)}
    <div class="row"><span class="k">翻译问题（可选）</span>${ta('translation_issues', sub?.translation_issues, dis, '哪句字幕/选项译得不对，或 ASR 听错')}</div>
    ${locked ? '' : `<button class="primary" onclick="submit(${n})">提交 Stage ${n} 并揭示下一步</button>`}</div>`;
}
function render() {
  const c = CASE, M = c.material, S = c.submitted, s1 = M['1'];
  $('#prog').textContent = `第 ${IDX + 1}/${LIST.cases.length} 条 · 已完成 ${c.stages_done}/4 阶段`;
  const v = $('#vid'); if (v.dataset.id !== c.case_id) { v.src = '/video/' + encodeURIComponent(c.case_id); v.dataset.id = c.case_id; }
  const sus = new Set(s1.asr_suspect || []);
  $('#subs').innerHTML = s1.subtitles.length ? s1.subtitles.map((x, i) => `<div class="sub ${sus.has(i) ? 'suspect' : ''}" data-s="${x.start}" data-e="${x.end}">
    <span class="t">${x.start.toFixed(1)}–${x.end.toFixed(1)}</span><span><span class="en">${esc(x.text)}</span>${$('#showzh').checked ? `<br><span class="zh">${esc(x.zh)}</span>` : ''}</span></div>`).join('')
    : '<div class="muted">ASR 未检测到语音</div>';
  document.querySelectorAll('.sub').forEach(d => d.onclick = () => { v.currentTime = +d.dataset.s; v.play(); });
  let h = `<div class="panel"><h2>题目 <span class="muted">${esc(c.case_id)}</span></h2>
    <div class="row">${bi(s1.question, s1.question_zh)}</div>
    ${s1.options.map((o, i) => `<div class="opt"><b>${'ABCD'[i]}</b>${bi(o.replace(/^[A-D]\./, ''), s1.options_zh[i])}</div>`).join('')}
    ${s1.asr_note ? `<div class="warn">ASR/翻译提示：${esc(s1.asr_note)}</div>` : ''}${s1.translator_notes ? `<div class="muted">译者说明：${esc(s1.translator_notes)}</div>` : ''}
    <div class="muted">ASR 语言：${esc(s1.asr_language)} · 时长 ${s1.duration_s}s</div></div>`;
  h += stageBox(1, '独立作答（看视频、字幕、题目）', (dis, r) => `
    <div class="row"><span class="k">你的答案</span>${radios('answer', ['A', 'B', 'C', 'D', 'cannot_determine'], {cannot_determine: '无法判断'}, r.answer, dis)}</div>
    <div class="row"><span class="k">无法判断的原因（选"无法判断"时必填）</span>${ta('cannot_reason', r.cannot_reason, dis, '例如：关键台词听不清 / 翻译不可靠 / 视频信息不足 / 题意不清')}</div>
    <div class="row"><span class="k">置信度</span>${radios('confidence', ['high', 'medium', 'low'], {high: '高', medium: '中', low: '低'}, r.confidence, dis)}</div>
    <div class="row"><span class="k">所需模态</span>${checks('modalities_needed', LIST.enums.mods, MOD_ZH, r.modalities_needed, dis)}</div>
    <div class="row"><span class="k">作答理由</span>${ta('reasoning_note', r.reasoning_note, dis)}</div>`, S['1']);
  if (M['2']) h += stageBox(2, `揭示标准答案：<span class="tag">GT = ${esc(M['2'].gt)}</span>`, (dis, r) => `
    <div class="row"><span class="k">题目可答性</span>${radios('answerable', ['yes', 'partly', 'no', 'unsure'], {yes: '可答', partly: '部分可答', no: '不可答', unsure: '不确定'}, r.answerable, dis)}</div>
    <div class="row"><span class="k">标准答案是否合理</span>${radios('gt_judgement', ['reasonable', 'other_option_defensible', 'no_correct_option', 'gt_wrong', 'unsure'], {reasonable: '合理', other_option_defensible: '另有可辩护选项', no_correct_option: '没有正确选项', gt_wrong: 'GT 错误', unsure: '不确定'}, r.gt_judgement, dis)}</div>
    <div class="row"><span class="k">其他可辩护的选项</span>${checks('other_defensible_options', ['A', 'B', 'C', 'D'], {}, r.other_defensible_options, dis)}</div>
    <div class="row"><span class="k">标签问题备注</span>${ta('label_note', r.label_note, dis)}</div>`, S['2']);
  if (M['3']) h += stageBox(3, `揭示 Student 答案：<span class="tag">Student = ${esc(M['3'].student_prediction)}</span>`, (dis, r) => `
    <div class="row"><span class="k">Student 的选择是否也说得通</span>${radios('student_choice_defensible', ['yes', 'partly', 'no', 'unsure'], {yes: '说得通', partly: '部分', no: '说不通', unsure: '不确定'}, r.student_choice_defensible, dis)}</div>
    <div class="row"><span class="k">你认为的候选错因（可多选）</span>${checks('candidate_causes', LIST.enums.cats, CAT_ZH, r.candidate_causes, dis)}</div>
    <div class="row"><span class="k">错因说明</span>${ta('cause_note', r.cause_note, dis, 'Student 可能在哪一步出错？依据是什么？')}</div>`, S['3']);
  if (M['4']) {
    const t = M['4'];
    h += stageBox(4, '揭示 Teacher 归因（Teacher 假设，未经证实）', (dis, r) => `
      <div class="row"><span class="tag">主类：${esc(CAT_ZH[t.primary_category] || t.primary_category)}</span>${t.secondary_categories.map(x => `<span class="tag">次类：${esc(CAT_ZH[x] || x)}</span>`).join('')}
        <span class="tag">心智维度：${esc(t.fine_grained_capabilities.join(', '))}</span><span class="tag">Teacher 置信度：${esc(t.confidence)}</span></div>
      <div class="row"><span class="k">Teacher 的错因假设</span>${bi(t.hypothesis, t.hypothesis_zh)}</div>
      <div class="row"><span class="k">Teacher 列出的待核验条目（逐条判断）</span>
        ${t.checks.map((x, i) => `<div class="chk" data-i="${i}"><a href="#" onclick="document.getElementById('vid').currentTime=${x.start_s ?? 0};return false">[${x.start_s}–${x.end_s}s]</a> ${bi(x.check, x.zh)}
        <div>${radios('chk' + i, ['holds', 'fails', 'unclear'], {holds: '成立', fails: '不成立', unclear: '看不清'}, (r.teacher_checks || {})[i], dis)}</div></div>`).join('') || '<span class="muted">无</span>'}</div>
      <details class="row"><summary>Teacher 盲答证据（参考）</summary>${t.evidence.map(e => `<div class="chk">[${e.start_s}–${e.end_s}s · ${esc(e.modality)}] ${bi(e.observation, e.zh)}</div>`).join('')}</details>
      <div class="row"><span class="k">归因合理性</span>${radios('attribution_verdict', ['plausible', 'partly_plausible', 'implausible', 'cannot_judge'], {plausible: '合理', partly_plausible: '部分合理', implausible: '不合理', cannot_judge: '无法判断'}, r.attribution_verdict, dis)}</div>
      <div class="row"><span class="k">Teacher 证据是否充分</span>${radios('evidence_sufficiency', ['sufficient', 'partial', 'insufficient', 'unsure'], {sufficient: '充分', partial: '部分', insufficient: '不充分', unsure: '不确定'}, r.evidence_sufficiency, dis)}</div>
      <div class="row"><span class="k">归因说明</span>${ta('attribution_note', r.attribution_note, dis)}</div>
      <div class="row"><span class="k">竞争性错误归因（类别）</span>${checks('competing_categories', LIST.enums.cats, CAT_ZH, r.competing_categories, dis)}</div>
      <div class="row"><span class="k">竞争性错误归因（说明）</span>${ta('competing_attributions', r.competing_attributions, dis, '还有哪些解释同样能说明 Student 为什么选错？')}</div>
      <div class="row"><span class="k">候选共同失败机制（可留空）</span>${ta('candidate_shared_mechanism', r.candidate_shared_mechanism, dis, '如果能概括成可迁移的机制，写在这里；不能就留空')}</div>
      <div class="row"><span class="k">生成同机制新 QA 所需的视频证据条件（可留空）</span>${ta('new_qa_evidence_conditions', r.new_qa_evidence_conditions, dis, '例如：字面友好但语气冷淡、有他人反应可对照、台词本身不点破')}</div>
      <div class="row"><span class="k">建议的 Student 干预实验</span>${checks('suggested_interventions', LIST.enums.interventions, IV_ZH, r.suggested_interventions, dis)}${ta('intervention_note', r.intervention_note, dis, '实验设计与预期')}</div>`, S['4']);
  }
  h += `<div class="panel"><h2>补充备注（任何阶段都可追加，不改动已提交内容）</h2>
    ${c.notes.map(n => `<div class="muted">[${esc(n.saved_at)} · Stage ${n.after_stage} 后] ${esc(n.note)} ${n.translation_issues ? '｜翻译：' + esc(n.translation_issues) : ''}</div>`).join('')}
    ${ta('notetxt', '', '', '自由备注')}<div class="row">${ta('notetr', '', '', '翻译问题')}</div>${evBox('evN', [], '')}
    <button onclick="addNote()">保存备注</button></div>`;
  $('#right').innerHTML = h;
  $('#right').querySelectorAll('textarea[name=notetxt]').forEach(x => x.id = 'notetxt');
  $('#right').querySelectorAll('textarea[name=notetr]').forEach(x => x.id = 'notetr');
}
async function load(i) {
  IDX = (i + LIST.cases.length) % LIST.cases.length;
  $('#pick').value = IDX;
  CASE = await api('/api/case?id=' + encodeURIComponent(LIST.cases[IDX].case_id));
  render();
}
async function init() {
  $('#reviewer').value = localStorage.getItem('reviewer') || '';
  LIST = await api('/api/list');
  $('#pick').innerHTML = LIST.cases.map((c, i) => `<option value="${i}">${i + 1}. ${esc(c.case_id)} ${c.stages_done === 4 ? '✓' : `(${c.stages_done}/4)`}</option>`).join('');
  $('#pick').onchange = e => { T0 = Date.now(); load(+e.target.value); };
  $('#prev').onclick = () => { T0 = Date.now(); load(IDX - 1); };
  $('#next').onclick = () => { T0 = Date.now(); load(IDX + 1); };
  $('#showzh').onchange = render;
  const v = $('#vid');
  v.ontimeupdate = () => {
    $('#now').textContent = v.currentTime.toFixed(1);
    document.querySelectorAll('.sub').forEach(d => {
      const on = v.currentTime >= +d.dataset.s && v.currentTime < +d.dataset.e;
      if (on && !d.classList.contains('on') && $('#follow').checked) d.scrollIntoView({block: 'nearest'});
      d.classList.toggle('on', on);
    });
  };
  await load(0);
}
init().catch(e => document.body.insertAdjacentHTML('afterbegin', `<p class="err">加载失败：${esc(e.message)}</p>`));
