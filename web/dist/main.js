"use strict";
const SLIDERS = ['hotels', 'evidence', 'k1', 'b', 'topk'];
const RESULT_TITLES = {
    recommend: '推薦飯店',
    avoid: '避雷名單:以下是被提到這個問題的飯店',
    all: '相關飯店',
};
/** 超過這個字數的評論預設收合。 */
const LONG_REVIEW = 220;
function byId(id) {
    const element = document.getElementById(id);
    if (!element)
        throw new Error(`找不到元素 #${id}`);
    return element;
}
function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className)
        node.className = className;
    if (text !== undefined)
        node.textContent = text;
    return node;
}
const form = byId('search-form');
const queryBox = byId('query');
const exampleButton = byId('example-button');
const submitButton = form.querySelector('button[type="submit"]');
const statusLine = byId('status');
const termsPanel = byId('terms-panel');
const termsSummary = byId('terms-summary');
const termsBody = byId('terms-body');
const results = byId('results');
const districtBox = byId('districts');
let hasSearched = false;
let requestSerial = 0;
function currentMode() {
    return new FormData(form).get('mode') ?? 'recommend';
}
function slider(name) {
    return byId(name);
}
function showSliderValue(name) {
    const value = Number(slider(name).value);
    byId(`${name}-value`).textContent =
        name === 'k1' || name === 'b' ? value.toFixed(2) : String(value);
}
function setStatus(message, isError = false) {
    statusLine.textContent = message;
    statusLine.classList.toggle('error', isError);
}
async function getJson(url, init) {
    const response = await fetch(url, init);
    if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
            const body = await response.json();
            if (body.error)
                detail = body.error;
        }
        catch { /* 回應不是 JSON 時沿用狀態碼 */ }
        throw new Error(detail);
    }
    return await response.json();
}
/** 把評論中與查詢相同的詞標示出來;以文字節點組裝,不經過 innerHTML。 */
function highlighted(content, terms) {
    const lowered = content.toLowerCase();
    const source = lowered.length === content.length ? lowered : content;
    const marked = new Array(content.length).fill(false);
    for (const term of terms) {
        let start = source.indexOf(term);
        while (start !== -1) {
            marked.fill(true, start, start + term.length);
            start = source.indexOf(term, start + 1);
        }
    }
    const fragment = document.createDocumentFragment();
    let i = 0;
    while (i < content.length) {
        let j = i;
        while (j < content.length && marked[j] === marked[i])
            j++;
        const piece = content.slice(i, j);
        fragment.append(marked[i] ? el('mark', undefined, piece) : document.createTextNode(piece));
        i = j;
    }
    return fragment;
}
function renderReview(review, terms) {
    const box = el('div', 'review');
    const meta = el('div', 'review-meta');
    const stars = el('span', 'stars', '★'.repeat(review.stars) + '☆'.repeat(Math.max(0, 5 - review.stars)));
    stars.setAttribute('aria-label', `${review.stars} 星`);
    meta.append(stars, `・${review.date}・評論分數 ${review.score.toFixed(2)}・${review.review_id}`);
    const body = el('p');
    body.append(highlighted(review.content, terms));
    box.append(meta, body);
    if (review.content.length > LONG_REVIEW) {
        box.classList.add('collapsed');
        const toggle = el('button', 'toggle', '展開全文');
        toggle.type = 'button';
        toggle.addEventListener('click', () => {
            const collapsed = box.classList.toggle('collapsed');
            toggle.textContent = collapsed ? '展開全文' : '收合';
        });
        box.append(toggle);
    }
    return box;
}
function renderHotel(hotel, terms) {
    const card = el('article', 'panel hotel');
    const head = el('div', 'hotel-head');
    head.append(el('h3', undefined, `${hotel.rank}. ${hotel.name}`));
    for (const [value, label] of [[hotel.score.toFixed(1), '分數'], [hotel.matched.toLocaleString(), '命中評論']]) {
        const metric = el('div', 'metric');
        metric.append(el('b', undefined, value), el('span', undefined, label));
        head.append(metric);
    }
    let note = `${hotel.district}・共 ${hotel.n_reviews.toLocaleString()} 則評論`;
    if (hotel.partial)
        note += '・評論未爬完';
    card.append(head, el('p', 'muted hotel-note', note));
    for (const review of hotel.evidence)
        card.append(renderReview(review, terms));
    return card;
}
function renderTerms(terms) {
    const known = terms.filter(term => term.idf !== null).length;
    termsSummary.textContent = `查詢斷詞:${terms.length} 個詞,其中 ${known} 個出現在語料中`;
    termsBody.replaceChildren(...terms.map(term => {
        const row = el('tr');
        row.append(el('td', undefined, term.term), el('td', undefined, String(term.qtf)), el('td', undefined, term.idf === null ? '—' : term.idf.toFixed(2)), el('td', undefined, term.df.toLocaleString()), el('td', undefined, `${(term.ratio * 100).toFixed(1)}%`));
        return row;
    }));
    termsPanel.hidden = terms.length === 0;
}
async function search() {
    const query = queryBox.value.trim();
    if (!query) {
        setStatus('請先輸入住宿需求。', true);
        queryBox.focus();
        return;
    }
    const serial = ++requestSerial;
    hasSearched = true;
    submitButton.disabled = true;
    setStatus('搜尋中…');
    const body = {
        query,
        mode: currentMode(),
        districts: Array.from(districtBox.querySelectorAll('input:checked'), box => box.value),
        ...Object.fromEntries(SLIDERS.map(name => [name, Number(slider(name).value)])),
    };
    try {
        const started = performance.now();
        const data = await getJson('/api/search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (serial !== requestSerial)
            return; // 已有更新的查詢,丟棄舊結果
        renderTerms(data.terms);
        const terms = data.terms.filter(term => term.idf !== null).map(term => term.term);
        results.replaceChildren();
        if (data.hotels.length === 0) {
            setStatus('沒有命中任何評論。可以換個說法、改成「不分星等」,或放寬行政區。');
            return;
        }
        results.append(el('h2', undefined, RESULT_TITLES[data.mode]), ...data.hotels.map(hotel => renderHotel(hotel, terms)));
        setStatus(`找到 ${data.hotels.length} 間飯店,耗時 ${Math.round(performance.now() - started)} 毫秒。`);
    }
    catch (error) {
        if (serial !== requestSerial)
            return;
        setStatus(`搜尋失敗:${error instanceof Error ? error.message : String(error)}。請確認後端仍在執行。`, true);
    }
    finally {
        if (serial === requestSerial)
            submitButton.disabled = false;
    }
}
/** 已經搜尋過之後,調整模式、篩選或參數會自動重新搜尋。 */
function refreshIfSearched() {
    if (hasSearched && queryBox.value.trim())
        void search();
}
async function fillExample() {
    exampleButton.disabled = true;
    try {
        const polarity = currentMode() === 'avoid' ? 'negative' : 'positive';
        const data = await getJson(`/api/example?polarity=${polarity}`);
        if (!data.query) {
            setStatus('找不到查詢集,無法取得範例。', true);
            return;
        }
        queryBox.value = data.query;
        await search();
    }
    catch (error) {
        setStatus(`取得範例失敗:${error instanceof Error ? error.message : String(error)}`, true);
    }
    finally {
        exampleButton.disabled = false;
    }
}
async function init() {
    try {
        const meta = await getJson('/api/meta');
        byId('corpus-note').textContent =
            `以 BM25 檢索 Google Maps 評論:${meta.hotels.toLocaleString()} 間飯店、` +
                `${meta.reviews.toLocaleString()} 則評論。排名只反映評論的字面相符程度。`;
        for (const district of meta.districts) {
            const label = el('label');
            const box = el('input');
            box.type = 'checkbox';
            box.value = district;
            box.addEventListener('change', refreshIfSearched);
            label.append(box, district);
            districtBox.append(label);
        }
        for (const name of SLIDERS) {
            slider(name).value = String(meta.defaults[name]);
            showSliderValue(name);
        }
    }
    catch (error) {
        setStatus(`無法連上後端:${error instanceof Error ? error.message : String(error)}`, true);
    }
}
for (const name of SLIDERS) {
    slider(name).addEventListener('input', () => showSliderValue(name));
    slider(name).addEventListener('change', refreshIfSearched);
}
form.querySelectorAll('input[name="mode"]').forEach(radio => radio.addEventListener('change', refreshIfSearched));
form.addEventListener('submit', event => {
    event.preventDefault();
    void search();
});
queryBox.addEventListener('keydown', event => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        void search();
    }
});
exampleButton.addEventListener('click', () => void fillExample());
void init();
