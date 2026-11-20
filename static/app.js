const $ = id => document.getElementById(id);
const svgNS = 'http://www.w3.org/2000/svg';
let noteId;
let note;
let files = [];
let selection = null;
let firstPoint;
let selectedBlock;
let selectedCandidate;
let timer;
let lastSavedMarkdown = '';
let lastSavedConfirmed = false;

// Keep UI translations separate from user-authored note content.
const translations = {
  '把课堂内容，': 'Turn classroom content', '整理成笔记。': 'into notes.',
  '上传黑板、白板或手写笔记照片，对照原图校订文字，再导出为你需要的格式。': 'Upload photos of a blackboard, whiteboard, or handwritten notes. Review against the original and export in your preferred format.',
  '添加照片': 'Add photos', '支持 JPG、PNG 和 HEIC，可一次选择多张。可以在上传前调整顺序。': 'Choose multiple JPG, PNG, or HEIC photos and reorder them before uploading.',
  '选择照片': 'Choose photos', '尚未选择照片': 'No photos selected', '这些照片拍自同一块板': 'These photos show the same board', '开始识别': 'Start recognition',
  '打开历史笔记': 'Open saved notes', '校订笔记': 'Review notes', '识别框会显示在原图上，点击框可查看对应文字。': 'Recognition boxes appear on the original photo. Select one to view its content.',
  '保存修改': 'Save changes', '导出格式': 'Export format', '导出': 'Export', '原始照片': 'Original photo', '选择照片': 'Choose photos',
  '上传的笔记照片': 'Uploaded note photo', '识别区域': 'Recognition regions', '重试本页': 'Retry this page', '标记四角': 'Mark four corners', '补圈内容类型': 'Region type',
  '公式': 'Formula', '图形': 'Figure', '文字': 'Text', '补圈': 'Select region', '查找公式候选': 'Find formula candidates', '识别选中候选': 'Recognize selected candidate',
  '选择识别框查看文字': 'Select a recognition box to view its content', '笔记内容': 'Note content', '编辑笔记内容': 'Edit note content', '识别结果将出现在这里': 'Recognition results will appear here',
  '已确认内容': 'Content confirmed', '查看原文摘录': 'View source excerpts', '插入识别稿': 'Insert recognition draft', '笔记图片预览': 'Note image previews',
  '可以直接修改文字，公式可用 $...$ 或 $$...$$ 输入。': 'Edit the text directly. Enter formulas using $...$ or $$...$$.',
  '纸张': 'Paper', '白板': 'Whiteboard', '黑板': 'Blackboard', '上移': 'Move up',
  '每次最多 12 张，每张不超过 20 MB。': 'Choose up to 12 photos, each no larger than 20 MB.', '正在上传照片…': 'Uploading photos…',
  '识别已中断，可以重试本页。': 'Recognition was interrupted. You can retry this page.', '请核对识别结果。': 'Please review the recognition results.',
  '点击识别框查看来源和内容。': 'Select a recognition box to view its source and content.', ' · 已合并的重复内容': ' · Merged duplicate', ' · 疑似改写，已保留': ' · Possible revision, retained',
  '依次点击照片中板面或纸页的四个角。': 'Select the four corners of the board or page in the photo.', '点击选区左上角和右下角。': 'Select the top-left and bottom-right corners of the region.',
  '正在查找公式候选区域…': 'Finding formula candidates…', '未找到公式候选，请使用手动补圈。': 'No formula candidates found. Select a region manually.',
  '笔记图片': 'Note image', '修改已保存。': 'Changes saved.', '暂无可追溯的原文摘录。': 'No traceable source excerpts are available.',
  '笔记不存在': 'Note not found', '图片不存在': 'Image not found', '多图配准失败，已保留各页内容。': 'Image alignment failed; all page content was retained.',
  '这份笔记正在识别': 'This note is being recognized', '图片超过 20 MB': 'Image exceeds 20 MB', '仅支持 JPEG、PNG 和 HEIC': 'Only JPEG, PNG, and HEIC are supported', '图片超过 4000 万像素': 'Image exceeds 40 megapixels',
  '角点超出照片': 'Corner is outside the photo', '请标记四个不同的角，围成足够大的区域': 'Mark four distinct corners enclosing a sufficiently large region', '区域超出照片': 'Region is outside the photo',
  '请在整页识别完成后补圈': 'Wait for page recognition to finish before selecting a region', '请等待整页识别完成': 'Wait for page recognition to finish',
  '请按照 README 安装可选的公式候选检测环境': 'Follow the README to install the optional formula candidate detection environment', '公式候选检测超时': 'Formula candidate detection timed out',
  '请先确认并保存笔记': 'Confirm and save the note first', '不支持此格式': 'Unsupported format', '请安装 Pandoc 并将其加入 PATH': 'Install Pandoc and add it to PATH',
  'PDF 导出需要安装 Typst Python 包': 'PDF export requires the Typst Python package', '请移除文件访问或宏定义类 LaTeX 命令': 'Remove LaTeX file access or macro definition commands', '文档转换超时': 'Document conversion timed out',
  'SNAP_OCR_SIZE 必须为 small 或 medium': 'SNAP_OCR_SIZE must be small or medium', '版面模型：': 'Layout model: ', '公式模型：': 'Formula model: ',
  '公式候选检测失败：': 'Formula candidate detection failed: ', '笔记中引用的图片不存在：': 'Images referenced in the note are missing: ', '导出失败，请检查公式或图片：': 'Export failed; check formulas or images: ', 'PDF 排版失败：': 'PDF layout failed: ',
};
let language = localStorage.getItem('snap-language') === 'en' ? 'en' : 'zh';
function translate(text) {
  if (language !== 'en' || !text) return text;
  if (translations[text]) return translations[text];
  let value = text;
  const patterns = [
    [/正在识别 · (\d+\/\d+)/g, 'Recognizing · $1'],
    [/找到 (\d+) 个候选，请点击原图中的橙色区域核对。/g, 'Found $1 candidates. Select an orange region in the photo to review it.'],
    [/公式候选 · 置信度 ([\d.]+)% · 请确认区域内容/g, 'Formula candidate · Confidence $1% · Check the region'],
    [/已标记 (\d+)\/4 个角。/g, 'Marked $1/4 corners.'],
    [/图片 (.*?) 无法读取：/g, 'Could not read image $1: '],
    [/(.*?) 的表面类型/g, 'Surface type for $1'],
  ];
  for (const [pattern, replacement] of patterns) value = value.replace(pattern, replacement);
  for (const [zh, en] of Object.entries(translations).sort((a, b) => b[0].length - a[0].length)) value = value.replaceAll(zh, en);
  return value;
}
const staticNodes = [];
const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
while (walker.nextNode()) {
  const node = walker.currentNode;
  if (node.parentElement.closest('script, #selected, #status, #block-info, #excerpts')) continue;
  if (/[\u4e00-\u9fff]/.test(node.nodeValue)) staticNodes.push([node, node.nodeValue]);
}
const staticAttributes = [...document.querySelectorAll('[aria-label], [placeholder], [alt]')]
  .flatMap(element => ['aria-label', 'placeholder', 'alt'].filter(attr => /[\u4e00-\u9fff]/.test(element.getAttribute(attr) || '')).map(attr => [element, attr, element.getAttribute(attr)]));
let statusText = '';
let blockInfoText = '选择识别框查看文字';
function setBlockInfo(text) { blockInfoText = text; $('block-info').textContent = translate(text); }
function setLanguage(next) {
  language = next;
  localStorage.setItem('snap-language', language);
  document.documentElement.lang = language === 'en' ? 'en' : 'zh-CN';
  $('language').textContent = language === 'en' ? '中文' : 'English';
  $('language').setAttribute('aria-label', language === 'en' ? '切换到中文' : 'Switch to English');
  for (const [node, original] of staticNodes) node.nodeValue = original.replace(/\S[\s\S]*\S|\S/g, translate);
  for (const [element, attr, original] of staticAttributes) element.setAttribute(attr, translate(original));
  if ($('history').options.length) $('history').options[0].textContent = translate('打开历史笔记');
  $('status').textContent = translate(statusText);
  $('block-info').textContent = translate(blockInfoText);
  renderFiles();
  if ($('excerpts').textContent === '暂无可追溯的原文摘录。' || $('excerpts').textContent === translations['暂无可追溯的原文摘录。']) {
    $('excerpts').textContent = translate('暂无可追溯的原文摘录。');
  }
  if (noteId && note && !$('workspace').hidden) previewFigures();
}
$('language').onclick = () => setLanguage(language === 'en' ? 'zh' : 'en');


async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === 'string' ? body.detail : response.statusText);
  }
  return response;
}

const json = (method, data) => ({
  method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data),
});
const message = text => { statusText = text; $('status').textContent = translate(text); };
const report = action => async (...args) => {
  try { await action(...args); } catch (error) { message(error.message); }
};
const endpoint = suffix => `/api/notes/${noteId}${suffix}`;
const pageEndpoint = suffix => endpoint(`/pages/${$('page').value}${suffix}`);

function encode(item) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({name: item.file.name, surface: item.surface, data: reader.result.split(',')[1]});
    reader.onerror = reject;
    reader.readAsDataURL(item.file);
  });
}

function renderFiles() {
  const list = $('selected');
  list.replaceChildren();
  if (!files.length) list.textContent = translate('尚未选择照片');
  files.forEach((item, index) => {
    const row = document.createElement('div');
    row.className = 'file-row';
    const name = document.createElement('span');
    name.textContent = item.file.name;
    const surface = document.createElement('select');
    surface.setAttribute('aria-label', translate(`${item.file.name} 的表面类型`));
    surface.append(new Option(translate('纸张'), 'paper'), new Option(translate('白板'), 'whiteboard'), new Option(translate('黑板'), 'blackboard'));
    surface.value = item.surface;
    surface.onchange = () => { item.surface = surface.value; };
    const up = document.createElement('button');
    up.textContent = translate('上移');
    up.className = 'secondary';
    up.disabled = index === 0;
    up.onclick = () => {
      [files[index - 1], files[index]] = [files[index], files[index - 1]];
      renderFiles();
    };
    row.append(name, surface, up);
    list.append(row);
  });
  $('start').disabled = !files.length;
}

$('files').onchange = () => {
  files = [...$('files').files].map(file => ({file, surface: 'paper'}));
  renderFiles();
};
$('start').onclick = report(async () => {
  if (files.length > 12 || files.some(item => item.file.size > 20 * 1024 * 1024)) {
    throw new Error('每次最多 12 张，每张不超过 20 MB。');
  }
  $('start').disabled = true;
  message('正在上传照片…');
  try {
    if (noteId && !$('workspace').hidden && isDirty()) await save();
    const images = await Promise.all(files.map(encode));
    const result = await request('/api/notes', json('POST', {images, same_board: $('same-board').checked}));
    await openNote((await result.json()).id);
    await loadHistory();
  } finally {
    $('start').disabled = !files.length;
  }
});

async function loadHistory() {
  const history = await (await request('/api/notes')).json();
  $('history').replaceChildren(new Option(translate('打开历史笔记'), ''),
    ...history.map(item => new Option(item.name, item.id)));
  $('history').value = noteId || '';
}

async function openNote(id, page = 0) {
  clearTimeout(timer);
  noteId = id;
  $('excerpts').replaceChildren();
  const result = await (await request(endpoint(''))).json();
  if (id !== noteId) return;
  note = result;
  const active = ['queued', 'processing'].includes(note.status);
  $('workspace').hidden = active;
  if (active) {
    const finished = note.pages.filter(item => Object.hasOwn(item, 'error')).length;
    message(`正在识别 · ${finished}/${note.pages.length}`);
    timer = setTimeout(report(() => openNote(id, page)), 1400);
    return;
  }
  const notices = note.pages.flatMap(item => [item.error, ...(item.warnings || [])].filter(Boolean).map(text => `${item.name} · ${text}`));
  message([note.status === 'interrupted' ? '识别已中断，可以重试本页。' : '请核对识别结果。', note.warning, ...notices].filter(Boolean).join('\n'));
  $('page').replaceChildren(...note.pages.map((item, index) => new Option(item.name, index)));
  $('page').value = page;
  $('markdown').value = note.markdown;
  $('confirmed').checked = Boolean(note.confirmed);
  lastSavedMarkdown = note.markdown;
  lastSavedConfirmed = Boolean(note.confirmed);
  previewMath();
  previewFigures();
  showPage();
}

function showPage(highlight = null) {
  selection = null;
  selectedBlock = null;
  selectedCandidate = null;
  $('accept-formula').hidden = true;
  const page = note.pages[Number($('page').value)];
  $('image').src = pageEndpoint('');
  $('boxes').setAttribute('viewBox', `0 0 ${page.width} ${page.height}`);
  $('boxes').replaceChildren();
  setBlockInfo('点击识别框查看来源和内容。');
  for (const block of page.blocks) {
    const shape = document.createElementNS(svgNS, 'polygon');
    shape.setAttribute('points', block.polygon.map(point => point.join(',')).join(' '));
    if (block.polygon === highlight) shape.classList.add('highlight');
    shape.onclick = () => {
      if (selection) return;
      const status = block.duplicate_of ? ' · 已合并的重复内容' : block.possible_revision_of ? ' · 疑似改写，已保留' : '';
      selectedBlock = block;
      setBlockInfo((block.text || block.kind || '文字') + status);
      const search = block.text;
      const offset = search ? $('markdown').value.indexOf(search) : -1;
      if (offset >= 0) $('markdown').setSelectionRange(offset, offset + search.length);
    };
    $('boxes').append(shape);
  }
}

function imagePoint(event) {
  const svg = $('boxes');
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const page = note.pages[Number($('page').value)];
  return [Math.max(0, Math.min(page.width - 1, Math.round(point.x))),
    Math.max(0, Math.min(page.height - 1, Math.round(point.y)))];
}

$('corners').onclick = () => {
  selection = {corners: []};
  setBlockInfo('依次点击照片中板面或纸页的四个角。');
};
$('region').onclick = () => {
  selection = {kind: $('region-kind').value};
  firstPoint = null;
  setBlockInfo('点击选区左上角和右下角。');
};
$('find-formulas').onclick = report(async () => {
  const button = $('find-formulas');
  button.disabled = true;
  message('正在查找公式候选区域…');
  try {
    const pageIndex = Number($('page').value);
    const requestedNote = noteId;
    const candidates = await (await request(pageEndpoint('/formula-candidates'))).json();
    if (requestedNote !== noteId || pageIndex !== Number($('page').value)) return;
    showPage();
    for (const candidate of candidates) {
      const shape = document.createElementNS(svgNS, 'polygon');
      shape.setAttribute('points', candidate.polygon.map(point => point.join(',')).join(' '));
      shape.classList.add('candidate');
      shape.onclick = event => {
        event.stopPropagation();
        selectedCandidate = candidate;
        $('boxes').querySelectorAll('.candidate').forEach(item => item.classList.remove('highlight'));
        shape.classList.add('highlight');
        $('accept-formula').hidden = false;
        setBlockInfo(`公式候选 · 置信度 ${(candidate.score * 100).toFixed(1)}% · 请确认区域内容`);
      };
      $('boxes').append(shape);
    }
    message(candidates.length ? `找到 ${candidates.length} 个候选，请点击原图中的橙色区域核对。` : '未找到公式候选，请使用手动补圈。');
  } finally {
    button.disabled = false;
  }
});
$('accept-formula').onclick = report(async () => {
  const button = $('accept-formula');
  if (!selectedCandidate || button.disabled) return;
  const page = note.pages[Number($('page').value)];
  const points = selectedCandidate.polygon;
  const xs = points.map(point => point[0]);
  const ys = points.map(point => point[1]);
  const box = [Math.max(0, Math.floor(Math.min(...xs))), Math.max(0, Math.floor(Math.min(...ys))),
    Math.min(page.width, Math.ceil(Math.max(...xs))), Math.min(page.height, Math.ceil(Math.max(...ys)))];
  button.disabled = true;
  try {
    await insertRegion('formula', box);
  } finally {
    button.disabled = false;
  }
});
$('boxes').onclick = report(async event => {
  if (!selection) return;
  const point = imagePoint(event);
  if (selection.corners) {
    selection.corners.push(point);
    setBlockInfo(`已标记 ${selection.corners.length}/4 个角。`);
    if (selection.corners.length === 4) {
      const corners = selection.corners;
      selection = null;
      await retry(corners);
    }
    return;
  }
  if (!firstPoint) {
    firstPoint = point;
    return;
  }
  const [x, y] = firstPoint;
  const [right, bottom] = point;
  const kind = selection.kind;
  selection = null;
  const box = [Math.min(x, right), Math.min(y, bottom), Math.max(x, right) + 1, Math.max(y, bottom) + 1];
  await insertRegion(kind, box);
});

async function insertRegion(kind, box) {
  const requestedNote = noteId;
  const pageIndex = Number($('page').value);
  const result = await (await request(pageEndpoint('/region'), json('POST', {kind, box}))).json();
  // 推理期间可以切换照片或笔记。始终归档到原照片，仅在仍打开原笔记时插入正文。
  if (requestedNote !== noteId) return;
  note.pages[pageIndex].blocks.push(result);
  insert(result.markdown);
  await save();
  if (requestedNote === noteId && pageIndex === Number($('page').value)) showPage();
}

function previewMath() {
  const source = $('markdown').value;
  const expressions = [...source.matchAll(/\$\$([\s\S]+?)\$\$|\$([^$\n]+)\$/g)].slice(0, 12);
  $('math-preview').replaceChildren(...expressions.map(match => {
    const preview = document.createElement('span');
    const expression = (match[1] || match[2]).trim();
    if (window.katex) window.katex.render(expression, preview, {throwOnError: false, trust: false});
    else preview.textContent = expression;
    return preview;
  }));
}

function previewFigures() {
  const matches = [...$('markdown').value.matchAll(/!\[([^\]]*)\]\(assets\/([a-f0-9]{32}\.jpg)\)/g)];
  $('figure-preview').replaceChildren(...matches.map(match => {
    const figure = document.createElement('figure');
    const image = document.createElement('img');
    image.src = endpoint(`/assets/${match[2]}`);
    image.alt = match[1] || translate('笔记图片');
    const caption = document.createElement('figcaption');
    caption.textContent = match[1];
    figure.append(image, caption);
    return figure;
  }));
}

function insert(text) {
  if (!text) return;
  const editor = $('markdown');
  editor.setRangeText(`\n\n${text}\n\n`, editor.selectionStart, editor.selectionEnd, 'end');
  $('confirmed').checked = false;
  previewMath();
  previewFigures();
}

async function save() {
  // 记录请求提交时的内容，避免等待期间的新编辑被视为已保存。
  const markdown = $('markdown').value;
  const confirmed = $('confirmed').checked;
  await request(endpoint(''), json('PUT', {markdown, confirmed}));
  lastSavedMarkdown = markdown;
  lastSavedConfirmed = confirmed;
  message('修改已保存。');
}
function isDirty() {
  return $('markdown').value !== lastSavedMarkdown || $('confirmed').checked !== lastSavedConfirmed;
}
async function retry(corners = null) {
  const index = Number($('page').value);
  if (isDirty()) await save();
  await request(pageEndpoint('/retry'), json('POST', {corners}));
  await openNote(noteId, index);
}

$('markdown').oninput = () => { $('confirmed').checked = false; previewMath(); previewFigures(); };
$('history').onchange = report(async () => {
  const selected = $('history').value;
  if (!selected || selected === noteId) return;
  try {
    // 切换历史笔记前先保存当前编辑，保存失败时继续留在当前笔记。
    if (noteId && !$('workspace').hidden && isDirty()) await save();
    await openNote(selected);
  } catch (error) {
    $('history').value = noteId || '';
    throw error;
  }
});
window.addEventListener('beforeunload', event => {
  if (noteId && !$('workspace').hidden && isDirty()) {
    event.preventDefault();
    event.returnValue = '';
  }
});
$('page').onchange = () => showPage();
$('save').onclick = report(save);
$('retry').onclick = report(() => retry());
$('draft').onclick = () => insert(note.draft);
$('summary').onclick = report(async () => {
  await save();
  const excerpts = await (await request(endpoint('/summary'))).json();
  $('excerpts').replaceChildren(...excerpts.map(item => {
    const button = document.createElement('button');
    button.className = 'secondary';
    button.textContent = item.text;
    button.onclick = () => {
      $('page').value = item.page;
      showPage(note.pages[item.page].blocks.find(block => JSON.stringify(block.polygon) === JSON.stringify(item.polygon))?.polygon);
    };
    return button;
  }));
  if (!excerpts.length) $('excerpts').textContent = translate('暂无可追溯的原文摘录。');
});
$('export').onclick = report(async () => {
  await save();
  const response = await request(endpoint(`/export/${$('format').value}`));
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement('a');
  link.href = url;
  link.download = response.headers.get('Content-Disposition').match(/filename="([^"]+)"/)[1];
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
setLanguage(language);
report(loadHistory)();
