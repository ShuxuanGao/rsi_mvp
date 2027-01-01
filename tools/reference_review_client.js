const labels = {
  muma: 'MuMA-ToM 原始 QA', intentbench: 'IntentBench 原始 QA',
  bad_cases: 'IntentBench Student Bad Cases', batch1: 'Batch 1 合成 QA',
};
const dimensions = {
  difficulty: ['难度', ['简单', '中等', '困难']],
  capability: ['主要能力', ['动作识别', '下一步预测', '目标推断', '心智状态推理', '其他', '不确定']],
  media_dependency: ['作答所需输入', ['仅题干与选项', '文字上下文', '画面', '声音', '画面与声音', '混合或不确定']],
  language_shortcut: ['语言捷径', ['无', '可能有', '存在', '不确定']],
  next_action_shortcut: ['下一步动作捷径', ['无', '可能有', '存在', '不确定']],
  evidence_sufficiency: ['证据充分性', ['充分', '部分充分', '不足', '不确定']],
  episode_scope: ['事件范围', ['单事件', '跨事件', '不确定']],
  tom_demand: ['ToM 心智状态需求', ['无', '信念', '知识', '意图', '其他心智状态', '混合', '不确定']],
  answer_uniqueness: ['答案唯一性', ['唯一答案或唯一选项组合', '多个答案或组合可辩护', '无正确答案', '不确定']],
  distractor_quality: ['干扰项合理性', ['合理', '部分合理', '不合理', '不适用', '不确定']],
  social_complexity: ['社会互动复杂度', ['低', '中', '高', '不确定']],
  student_defect_match: ['Student 缺陷匹配', ['匹配', '部分匹配', '不匹配', '不适用', '不确定']],
};
const state = { section: 'muma', index: 0, drafts: new Map(), reviews: {}, data: null };
const element = id => document.getElementById(id);
const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);
const items = () => state.data.sections[state.section];
const current = () => items()[state.index];

async function request(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

function draftFor(item) {
  if (!state.drafts.has(item.id)) state.drafts.set(item.id, { ...state.reviews[item.id] });
  return state.drafts.get(item.id);
}

function renderNavigation() {
  element('tabs').innerHTML = Object.entries(labels).map(([key, label]) =>
    `<button class="tab ${state.section === key ? 'on' : ''}" data-section="${key}">${label} (${state.data.sections[key].length})</button>`).join('');
  element('sidebar').innerHTML = items().map((item, index) =>
    `<button class="itemlink ${index === state.index ? 'active' : ''} ${state.reviews[item.id] ? 'done' : ''}" data-index="${index}">${index + 1}. ${escapeHtml(item.question_id || item.video_id)}<br><span class="small">${escapeHtml(item.original_capability_label || '')}</span></button>`).join('');
}

function choicesFor(item, draft) {
  const choices = item.problem_type === 'judge' ? [['Yes', 'Yes'], ['No', 'No']] : Object.entries(item.options);
  choices.push(['cannot_determine', '无法判断']);
  const type = item.problem_type === 'emer_ov_mc' ? 'checkbox' : 'radio';
  return choices.map(([key, text]) => `<label class="option"><input type="${type}" name="human_answer" value="${escapeHtml(key)}" ${draft.human_answer?.includes(key) ? 'checked' : ''}> ${key === 'cannot_determine' || item.problem_type === 'judge' ? '' : `<b>${escapeHtml(key)}</b> `}${escapeHtml(text)}</label>`).join('');
}

function reviewFields(draft) {
  return Object.entries(state.data.review_fields).map(([key, values]) => {
    const [name, display] = dimensions[key];
    return `<div class="field"><label for="${key}">${name}</label><select id="${key}" data-dimension="${key}"><option value="">未选择</option>${values.map((value, index) => `<option value="${value}" ${draft[key] === value ? 'selected' : ''}>${display[index]}</option>`).join('')}</select></div>`;
  }).join('');
}

function details(title, data) {
  if (!data || (typeof data === 'object' && !Object.keys(data).length)) return '';
  const text = typeof data === 'string' ? data : JSON.stringify(data, null, 2);
  return `<details><summary>${title}</summary><pre class="pre">${escapeHtml(text)}</pre></details>`;
}

function renderDisclosures(draft) {
  const item = draft.revealed;
  element('context').innerHTML = draft.context ? `<div class="pre">${escapeHtml(draft.context)}</div>` : '';
  if (!item) return;
  const answer = item.original_answer || item.answer.split(',').map(value => {
    const key = value.trim();
    return item.options[key] ? `${key} · ${item.options[key]}` : key;
  }).join('\n');
  const student = item.student_prediction !== undefined || item.student_status
    ? `<p><b>Student</b> ${escapeHtml(item.student_prediction ?? '无可解析答案')} · ${escapeHtml(item.student_status || '')}${item.student_score == null ? '' : ` · score ${item.student_score}`}</p>${details('Student 原始输出', item.student_raw_output)}` : '';
  element('reveal').innerHTML = `<div class="answer" style="white-space:pre-wrap"><b>参考答案</b> ${escapeHtml(answer)}</div>${student}${item.screening_focus ? `<p>复核主题（后验筛选） ${escapeHtml(item.screening_focus)}</p>` : ''}${details('原始说明与标注', item.reference_material)}${details('既有自动评估与生成证据', item.auto_quality)}${details('来源记录', item.provenance)}`;
}

function render() {
  renderNavigation();
  const item = current();
  const draft = draftFor(item);
  const label = item.original_subdataset ? '原始题型标签' : state.section === 'batch1' ? '生成目标标签' : '原始能力标签';
  const format = item.problem_type === 'judge' ? '判断题 · 原始记录无选项列表' : item.problem_type === 'emer_ov_mc' ? '情绪选择 · 可多选' : '单选';
  element('main').innerHTML = `<section class="card"><video class="video" controls preload="metadata" src="/video?id=${encodeURIComponent(item.id)}"></video>
    <p class="meta">${escapeHtml(item.original_subdataset || item.dataset)} · ${label} ${escapeHtml(item.original_capability_label || '未提供')} · ${format}</p>
    <details class="meta"><summary>视频路径</summary>${escapeHtml(item.video_path)}</details>
    <div class="q">${escapeHtml(item.question)}</div>${item.translation_zh ? `<div class="translation">${escapeHtml(item.translation_zh)}</div>` : ''}
    <fieldset id="choices"><legend>我的答案</legend>${choicesFor(item, draft)}</fieldset>
    ${item.has_text_context ? '<div class="disclosure"><button id="openContext" class="button">展开原始文本输入</button><div id="context"></div></div>' : '<div id="context"></div>'}
    <div class="disclosure"><button id="openReveal" class="button">展开参考答案与既有评测</button><div id="reveal"></div></div></section>
    <section class="card"><h3>人工标记</h3><div class="grid">${reviewFields(draft)}</div><div class="field"><label for="notes">人工备注</label><textarea id="notes" maxlength="5000">${escapeHtml(draft.notes || '')}</textarea></div>
    <div class="actions"><button id="save" class="button primary">保存人工结果</button><button id="prev" class="button" ${state.index === 0 ? 'disabled' : ''}>上一题</button><button id="next" class="button" ${state.index + 1 === items().length ? 'disabled' : ''}>下一题</button><span id="status" class="meta" role="status">${state.reviews[item.id] ? '已保存' : '未保存'}</span></div></section>`;
  renderDisclosures(draft);
  if (draft.revealed) {
    element('openReveal').hidden = true;
    element('choices').disabled = true;
  }
  if (draft.context && element('openContext')) element('openContext').hidden = true;
  element('choices').onchange = event => {
    const changed = event.target;
    const fields = [...element('choices').querySelectorAll('input')];
    if (changed.type === 'checkbox' && changed.checked) {
      for (const choice of fields) {
        if (choice !== changed && (changed.value === 'cannot_determine' || choice.value === 'cannot_determine')) choice.checked = false;
      }
    }
    if (draft.text_context_opened_before_answer == null && fields.some(choice => choice.checked)) {
      draft.text_context_opened_before_answer = Boolean(draft.context);
    }
    draft.human_answer = fields.filter(choice => choice.checked).map(choice => choice.value);
  };
  element('main').oninput = event => {
    const key = event.target.dataset.dimension || (event.target.id === 'notes' ? 'notes' : null);
    if (key) draft[key] = event.target.value;
  };
  element('openContext')?.addEventListener('click', () => disclose(item, draft, 'context'));
  element('openReveal').onclick = () => disclose(item, draft, 'reveal');
  element('save').onclick = () => save(item, draft);
  element('prev').onclick = () => { state.index -= 1; render(); };
  element('next').onclick = () => { state.index += 1; render(); };
}

async function disclose(item, draft, kind) {
  const button = element(kind === 'context' ? 'openContext' : 'openReveal');
  if (kind === 'reveal' && !draft.human_answer?.length) {
    element('status').textContent = '请先选择答案或「无法判断」';
    element('choices').querySelector('input').focus();
    return;
  }
  button.disabled = true;
  try {
    const result = await request(`/api/${kind}?id=${encodeURIComponent(item.id)}`);
    if (kind === 'context') draft.context = result.benchmark_text;
    else {
      draft.revealed = result;
      draft.answered_before_reveal = true;
    }
    if (current().id !== item.id) return;
    button.hidden = true;
    if (kind === 'reveal') element('choices').disabled = true;
    renderDisclosures(draft);
  } catch (error) {
    button.disabled = false;
    if (current().id === item.id) element('status').textContent = error.message;
  }
}

async function save(item, draft) {
  const status = element('status');
  const reviewer = element('reviewer').value.trim();
  if (!reviewer || !draft.human_answer?.length) {
    status.textContent = '请填写审核人并选择答案';
    return;
  }
  const dimensions = Object.fromEntries(Object.keys(state.data.review_fields).map(key => [key, draft[key]]));
  const body = { item_id: item.id, reviewer, notes: draft.notes, human_answer: draft.human_answer,
    answered_before_reveal: draft.revealed ? draft.answered_before_reveal : true,
    text_context_opened_before_answer: draft.text_context_opened_before_answer, ...dimensions };
  const button = element('save');
  button.disabled = true;
  try {
    const { record } = await request('/api/review', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    state.reviews[item.id] = record;
    localStorage.setItem('reference_reviewer', reviewer);
    status.textContent = '已保存';
    renderNavigation();
  } catch (error) {
    status.textContent = `保存失败 · ${error.message}`;
  } finally {
    button.disabled = false;
  }
}

async function init() {
  [state.data, state.reviews] = await Promise.all([request('/api/data'), request('/api/reviews')]);
  element('reviewer').value = localStorage.getItem('reference_reviewer') || '';
  element('tabs').onclick = event => {
    const section = event.target.dataset.section;
    if (section) { state.section = section; state.index = 0; render(); }
  };
  element('sidebar').onclick = event => {
    const button = event.target.closest('[data-index]');
    if (button) { state.index = Number(button.dataset.index); render(); }
  };
  render();
}

init().catch(error => { element('main').textContent = `加载失败 · ${error.message}`; });
