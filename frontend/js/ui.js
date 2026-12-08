const $ = (id) => document.getElementById(id);

export const els = {
    uploadScreen: $("upload-screen"),
    chatScreen: $("chat-screen"),
    dropZone: $("drop-zone"),
    fileInput: $("file-input"),
    dzIdle: $("dz-idle"),
    dzSelected: $("dz-selected"),
    selName: $("sel-name"),
    uploadBtn: $("upload-btn"),
    progress: $("upload-progress"),
    progressText: $("progress-text"),
    uploadErr: $("upload-err"),
    uploadErrTxt: $("upload-err-text"),
    headerName: $("header-name"),
    headerBadge: $("header-badge"),
    messages: $("messages"),
    chatForm: $("chat-form"),
    qInput: $("q-input"),
    sendBtn: $("send-btn"),
    fatalBanner: $("fatal-banner"),
    fatalText: $("fatal-text"),
    newChatBtn: $("new-chat-btn"),
    topFilenameDisplay: $("top-filename-display"),
};

export function esc(s) {
    const d = document.createElement("div");
    d.textContent = s;
    return d.innerHTML;
}

export function fmt(s) {
    let h = esc(s);
    h = h.replace(/\*\*(.*?)\*\*/g, '<strong class="font-semibold text-[#ededed]">$1</strong>');
    h = h.replace(
        /`(.*?)`/g,
        '<code class="px-1.5 py-0.5 rounded bg-[#0a0a0a] text-[#ededed] text-xs font-mono border border-[#262626]">$1</code>'
    );
    h = h.replace(/\n/g, "<br>");
    return h;
}

export function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
}

export function showProgress(text) {
    els.progress.classList.remove("state-hidden");
    els.progressText.textContent = text;
}

export function hideProgress() {
    els.progress.classList.add("state-hidden");
}

export function showUploadErr(text) {
    els.uploadErr.classList.remove("state-hidden");
    els.uploadErrTxt.textContent = text;
}

export function hideUploadErr() {
    els.uploadErr.classList.add("state-hidden");
}

export function removeEl(id) {
    document.getElementById(id)?.remove();
}

export function renderSources(sources) {
    if (!sources || !sources.length) return "";

    const items = sources.map((src, idx) => {
        if (src !== null && typeof src === "object") {
            const page = src.page ?? src.page_number ?? idx + 1;
            const score = src.score !== undefined ? Number(src.score).toFixed(4) : null;
            const chunkText = src.text || src.content || src.chunk || "";
            const chunkLabel =
                src.chunk_id !== null && src.chunk_id !== undefined
                    ? `<span class="font-mono text-[10px] text-[#71717a]">chunk #${esc(String(src.chunk_id))}</span>`
                    : "";

            return `
            <details class="border border-[#262626] rounded bg-[#0a0a0a]">
                <summary class="flex items-center justify-between px-2.5 py-1.5 cursor-pointer text-xs text-[#ededed] hover:bg-[#1a1a1a]">
                    <span class="flex items-center gap-2">
                        <svg class="chevron w-3 h-3 text-[#a1a1aa] transition-transform" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                            <path stroke-linecap="round" stroke-linejoin="round" d="M9 5l7 7-7 7" />
                        </svg>
                        <span class="font-mono text-[11px]">Page ${esc(String(page))}</span>
                        ${chunkLabel}
                    </span>
                    ${score !== null ? `<span class="font-mono text-[11px] text-[#a1a1aa]">score: ${esc(score)}</span>` : ""}
                </summary>
                ${chunkText ? `<div class="px-2.5 py-2 border-t border-[#262626] text-xs text-[#a1a1aa] leading-relaxed whitespace-pre-wrap">${esc(chunkText)}</div>` : ""}
            </details>`;
        }

        return `
        <div class="flex items-center justify-between px-2.5 py-1.5 border border-[#262626] rounded bg-[#0a0a0a] text-xs">
            <span class="font-mono text-[11px] text-[#ededed]">Page ${esc(String(src))}</span>
            <span class="font-mono text-[11px] text-[#a1a1aa]">ref #${idx + 1}</span>
        </div>`;
    }).join("");

    return `
    <details class="mt-3 border border-[#262626] rounded-md bg-[#141414]">
        <summary class="flex items-center justify-between px-3 py-2 cursor-pointer text-xs text-[#a1a1aa] hover:text-[#ededed]">
            <span class="flex items-center gap-2">
                <svg class="chevron w-3 h-3 transition-transform" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                    <path stroke-linecap="round" stroke-linejoin="round" d="M9 5l7 7-7 7" />
                </svg>
                <span class="font-medium">Sources</span>
            </span>
            <span class="font-mono text-[11px]">${sources.length} ${sources.length === 1 ? "source" : "sources"}</span>
        </summary>
        <div class="p-2 pt-0 space-y-1.5 border-t border-[#262626] mt-0 pt-2">
            ${items}
        </div>
    </details>`;
}

export function appendMsg(role, text, sources = []) {
    const wrap = document.createElement("div");
    wrap.className = "max-w-[768px] mx-auto w-full mb-5";

    if (role === "user") {
        wrap.innerHTML = `
        <div class="flex justify-end">
            <div class="max-w-[85%] px-3.5 py-2.5 rounded-md bg-[#141414] border border-[#262626] text-[#ededed] text-sm leading-relaxed">
                ${esc(text)}
            </div>
        </div>`;
    } else if (role === "ai") {
        wrap.innerHTML = `
        <div class="space-y-1.5">
            <div class="flex items-center gap-2">
                <span class="text-xs font-medium text-[#ededed]">Assistant</span>
            </div>
            <div class="px-4 py-3 rounded-md bg-[#141414] border border-[#262626] text-sm text-[#ededed] leading-relaxed">
                <div>${fmt(text)}</div>
                ${renderSources(sources)}
            </div>
        </div>`;
    } else if (role === "error") {
        wrap.innerHTML = `
        <div class="px-3.5 py-2 rounded-md bg-[#141414] border border-red-500/40 text-xs text-red-400">
            ${esc(text)}
        </div>`;
    }

    els.messages.appendChild(wrap);
    els.messages.scrollTop = els.messages.scrollHeight;
}

export function appendTyping() {
    const id = "typ-" + Date.now();
    const el = document.createElement("div");
    el.id = id;
    el.className = "max-w-[768px] mx-auto w-full mb-5";
    el.innerHTML = `
    <div class="space-y-1.5">
        <div class="flex items-center gap-2">
            <span class="text-xs font-medium text-[#ededed]">Assistant</span>
        </div>
        <div class="inline-block px-4 py-2.5 rounded-md bg-[#141414] border border-[#262626] text-xs font-mono text-[#a1a1aa]">
            Retrieving context…
        </div>
    </div>`;
    els.messages.appendChild(el);
    els.messages.scrollTop = els.messages.scrollHeight;
    return id;
}

export function showSelectedFile(filename) {
    hideUploadErr();
    els.dzIdle.classList.add("state-hidden");
    els.dzSelected.classList.remove("state-hidden");
    els.selName.textContent = filename;
    els.uploadBtn.classList.remove("state-hidden");
    els.uploadBtn.disabled = false;
}

export function enterChatUI(filename, cached) {
    els.uploadScreen.classList.add("state-hidden");
    els.chatScreen.classList.remove("state-hidden");

    els.headerName.textContent = filename;
    if (els.topFilenameDisplay) els.topFilenameDisplay.textContent = filename;

    if (cached) {
        els.headerBadge.textContent = "Cached";
        els.headerBadge.className =
            "inline-block px-1.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider bg-[#141414] text-[#a1a1aa] border border-[#262626]";
    } else {
        els.headerBadge.textContent = "Indexed";
        els.headerBadge.className =
            "inline-block px-1.5 py-0.5 rounded text-[10px] font-mono uppercase tracking-wider bg-[#141414] text-[#3b82f6] border border-[#3b82f6]/40";
    }

    els.messages.innerHTML = "";
    appendMsg("ai", `Indexed **${filename}**. Ask any question about its contents.`);

    els.qInput.disabled = false;
    els.qInput.focus();
}

export function lockSessionUI(msg) {
    els.qInput.disabled = true;
    els.sendBtn.disabled = true;

    els.fatalBanner.classList.remove("state-hidden");
    els.fatalText.textContent = msg;

    els.newChatBtn.classList.remove("bg-[#141414]", "hover:bg-[#1f1f1f]", "text-[#ededed]", "border-[#262626]");
    els.newChatBtn.classList.add("bg-red-600", "hover:bg-red-700", "border-red-500", "text-white");
}

export function resetChatUI() {
    els.chatScreen.classList.add("state-hidden");
    els.uploadScreen.classList.remove("state-hidden");

    if (els.topFilenameDisplay) els.topFilenameDisplay.textContent = "No document";

    els.fileInput.value = "";
    els.dzIdle.classList.remove("state-hidden");
    els.dzSelected.classList.add("state-hidden");
    els.uploadBtn.classList.add("state-hidden");
    els.uploadBtn.disabled = true;
    hideProgress();
    hideUploadErr();

    els.messages.innerHTML = "";
    els.qInput.value = "";
    els.qInput.disabled = false;
    els.sendBtn.disabled = true;
    els.fatalBanner.classList.add("state-hidden");

    els.newChatBtn.classList.remove("bg-red-600", "hover:bg-red-700", "border-red-500", "text-white");
    els.newChatBtn.classList.add("bg-[#141414]", "hover:bg-[#1f1f1f]", "text-[#ededed]", "border-[#262626]");
}
