import { resetSession, sendChatQuery, uploadPdf } from "./api.js";
import {
    appendMsg,
    appendTyping,
    els,
    enterChatUI,
    hideProgress,
    hideUploadErr,
    lockSessionUI,
    removeEl,
    resetChatUI,
    showProgress,
    showSelectedFile,
    showUploadErr,
    sleep,
} from "./ui.js";

if (window.tailwind) {
    window.tailwind.config = {
        theme: {
            extend: {
                fontFamily: {
                    sans: ['"Inter"', "system-ui", "-apple-system", "sans-serif"],
                    mono: ['"JetBrains Mono"', "monospace"],
                },
            },
        },
    };
}

const state = {
    pdfHash: null,
    filename: null,
    locked: false,
};

function onFileChosen() {
    const file = els.fileInput.files[0];
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
        showUploadErr("Please select a PDF file.");
        return;
    }
    showSelectedFile(file.name);
}

async function handleUpload() {
    const file = els.fileInput.files[0];
    if (!file) return;

    els.uploadBtn.disabled = true;
    hideUploadErr();
    showProgress("Uploading PDF document…");

    try {
        showProgress("Checking vector cache & embeddings…");
        const { res, data } = await uploadPdf(file);

        if (!res.ok || !data || data.error) {
            showUploadErr((data && (data.message || data.detail)) || `Upload failed with status ${res.status}`);
            els.uploadBtn.disabled = false;
            hideProgress();
            return;
        }

        showProgress(
            data.cached
                ? "Cached embeddings found — opening chat…"
                : "Embeddings indexed — opening chat…"
        );
        await sleep(400);

        state.pdfHash = data.pdf_hash;
        state.filename = data.filename;
        state.locked = false;
        enterChatUI(state.filename, data.cached);
    } catch (err) {
        showUploadErr(`Upload error: ${err.message || "Is the FastAPI server running?"}`);
        els.uploadBtn.disabled = false;
        hideProgress();
    }
}

async function handleSend(e) {
    e.preventDefault();
    const q = els.qInput.value.trim();
    if (!q || state.locked) return;

    appendMsg("user", q);
    els.qInput.value = "";
    els.sendBtn.disabled = true;

    const typingId = appendTyping();

    try {
        const { res, data } = await sendChatQuery(state.pdfHash, q, 5);
        removeEl(typingId);

        if (!data) {
            state.locked = true;
            lockSessionUI(`Server error (HTTP ${res.status}): ${res.statusText || "Empty response"}`);
            return;
        }

        if (data.fatal_session_end || res.status === 402 || res.status === 403 || res.status === 429) {
            state.locked = true;
            lockSessionUI(data.message || `Session terminated due to engine error (HTTP ${res.status})`);
            return;
        }

        if (data.error || !res.ok) {
            appendMsg("error", data.message || `Request failed (${res.status})`);
            return;
        }

        appendMsg("ai", data.answer, data.sources);
    } catch (err) {
        removeEl(typingId);
        state.locked = true;
        lockSessionUI(`Network error — unable to reach the server. ${err.message}`);
    }
}

async function handleNewChat() {
    await resetSession();
    state.pdfHash = null;
    state.filename = null;
    state.locked = false;
    resetChatUI();
}

function bindEvents() {
    els.dropZone.addEventListener("click", () => els.fileInput.click());
    els.fileInput.addEventListener("change", onFileChosen);

    els.dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        els.dropZone.classList.add("drop-active");
    });
    els.dropZone.addEventListener("dragleave", () => {
        els.dropZone.classList.remove("drop-active");
    });
    els.dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        els.dropZone.classList.remove("drop-active");
        if (e.dataTransfer.files.length) {
            els.fileInput.files = e.dataTransfer.files;
            onFileChosen();
        }
    });

    els.uploadBtn.addEventListener("click", handleUpload);
    els.chatForm.addEventListener("submit", handleSend);
    els.qInput.addEventListener("input", () => {
        els.sendBtn.disabled = !els.qInput.value.trim() || state.locked;
    });
    els.newChatBtn.addEventListener("click", handleNewChat);

    document.querySelectorAll(".prompt-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
            if (state.locked) return;
            const text = btn.dataset.prompt || "";
            els.qInput.value = text;
            els.sendBtn.disabled = !text.trim();
            els.qInput.focus();
        });
    });
}

bindEvents();
