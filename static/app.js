/**
 * app.js — OSTİM RAG Chatbot (Gemini-style UI)
 */

const chatArea = document.getElementById('chatArea');
const chatForm = document.getElementById('chatForm');
const questionInput = document.getElementById('questionInput');
const sendBtn = document.getElementById('sendBtn');
const messagesContainer = document.getElementById('messages');
const welcome = document.getElementById('welcome');
const sourcesBtn = document.getElementById('sourcesBtn');
const sourcesModal = document.getElementById('sourcesModal');
const closeModal = document.getElementById('closeModal');
const sourcesList = document.getElementById('sourcesList');
const clearBtn = document.getElementById('clearBtn');
const sidebar = document.getElementById('sidebar');
const sidebarToggle = document.getElementById('sidebarToggle');
const menuBtn = document.getElementById('menuBtn');

let isStreaming = false;

marked.setOptions({ breaks: true, gfm: true });

// ===== Event Listeners =====

chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const q = questionInput.value.trim();
    if (q && !isStreaming) sendMessage(q);
});

questionInput.addEventListener('input', () => {
    sendBtn.disabled = !questionInput.value.trim() || isStreaming;
});

document.querySelectorAll('.suggestion-card').forEach(btn => {
    btn.addEventListener('click', () => {
        const q = btn.dataset.question;
        if (q && !isStreaming) {
            questionInput.value = q;
            sendMessage(q);
        }
    });
});

sourcesBtn.addEventListener('click', () => {
    sourcesModal.classList.add('active');
    loadSources();
});

closeModal.addEventListener('click', () => sourcesModal.classList.remove('active'));
sourcesModal.addEventListener('click', (e) => {
    if (e.target === sourcesModal) sourcesModal.classList.remove('active');
});

clearBtn.addEventListener('click', () => {
    messagesContainer.innerHTML = '';
    welcome.style.display = '';
    questionInput.value = '';
    sendBtn.disabled = true;
});

sidebarToggle.addEventListener('click', () => {
    sidebar.classList.toggle('collapsed');
});

menuBtn.addEventListener('click', () => {
    sidebar.classList.toggle('open');
});

// ===== Chat =====

function sendMessage(question) {
    welcome.style.display = 'none';
    addUserMessage(question);
    questionInput.value = '';
    sendBtn.disabled = true;
    const msgEl = addAssistantMessage();
    streamResponse(question, msgEl);
}

function addUserMessage(text) {
    const div = document.createElement('div');
    div.className = 'message msg-user';
    div.innerHTML = `<div class="msg-user-bubble">${esc(text)}</div>`;
    messagesContainer.appendChild(div);
    scrollDown();
}

function addAssistantMessage() {
    const div = document.createElement('div');
    div.className = 'message msg-assistant';
    div.innerHTML = `
        <div class="msg-avatar">
            <svg viewBox="0 0 24 24"><path d="M12 2L14.5 9.5L22 12L14.5 14.5L12 22L9.5 14.5L2 12L9.5 9.5L12 2Z"/></svg>
        </div>
        <div class="msg-body">
            <div class="msg-text">
                <div class="typing-dots"><span></span><span></span><span></span></div>
            </div>
        </div>
    `;
    messagesContainer.appendChild(div);
    scrollDown();
    return div;
}

async function streamResponse(question, msgEl) {
    isStreaming = true;
    sendBtn.disabled = true;
    const textEl = msgEl.querySelector('.msg-text');
    let fullText = '';
    let sources = [];

    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question }),
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buf += decoder.decode(value, { stream: true });
            const lines = buf.split('\n');
            buf = lines.pop();

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const raw = line.slice(6).trim();
                if (raw === '[DONE]') continue;

                try {
                    const d = JSON.parse(raw);
                    if (d.type === 'status') {
                        textEl.innerHTML = `<div class="search-status"><span class="search-spinner"></span>${esc(d.content)}</div>`;
                        scrollDown();
                    } else if (d.type === 'token') {
                        fullText += d.content;
                        textEl.innerHTML = marked.parse(fullText);
                        scrollDown();
                    } else if (d.type === 'sources') {
                        sources = d.sources || [];
                    }
                } catch (_) { }
            }
        }

        textEl.innerHTML = marked.parse(fullText || 'Yanıt alınamadı.');

        if (sources.length > 0) {
            const chips = document.createElement('div');
            chips.className = 'msg-sources';
            sources.forEach(s => {
                const a = document.createElement('a');
                a.className = 'source-chip';
                a.href = s.url;
                a.target = '_blank';
                a.rel = 'noopener noreferrer';
                a.innerHTML = `
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>
                        <polyline points="15 3 21 3 21 9"/>
                        <line x1="10" y1="14" x2="21" y2="3"/>
                    </svg>
                    ${esc(s.title || s.url)}`;
                chips.appendChild(a);
            });
            msgEl.querySelector('.msg-body').appendChild(chips);
        }

    } catch (err) {
        console.error(err);
        textEl.innerHTML = `<span style="color:#f28b82;">Bir hata oluştu. Lütfen tekrar deneyin.</span>`;
    }

    isStreaming = false;
    sendBtn.disabled = !questionInput.value.trim();
    scrollDown();
}

// ===== Sources Modal =====

async function loadSources() {
    sourcesList.innerHTML = '<p class="modal-loading">Yükleniyor...</p>';
    try {
        const res = await fetch('/api/sources');
        const data = await res.json();
        if (data.sources?.length > 0) {
            sourcesList.innerHTML = data.sources.map(s => `
                <div class="src-item">
                    <div class="src-icon">🔗</div>
                    <div class="src-info">
                        <div class="src-title">${esc(s.title || 'Başlıksız')}</div>
                        <div class="src-url"><a href="${esc(s.url)}" target="_blank">${esc(s.url)}</a></div>
                    </div>
                </div>
            `).join('');
        } else {
            sourcesList.innerHTML = '<p class="modal-loading">Henüz taranan sayfa yok.</p>';
        }
    } catch (_) {
        sourcesList.innerHTML = '<p class="modal-loading">Yüklenemedi.</p>';
    }
}

// ===== Utilities =====

function scrollDown() { chatArea.scrollTop = chatArea.scrollHeight; }

function esc(t) {
    const d = document.createElement('div');
    d.textContent = t;
    return d.innerHTML;
}
