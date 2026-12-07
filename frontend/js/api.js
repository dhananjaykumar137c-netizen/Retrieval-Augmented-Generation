const API = (window.location.protocol === "file:" || window.location.origin === "null")
    ? "http://127.0.0.1:8000"
    : "";

export async function uploadPdf(file) {
    const body = new FormData();
    body.append("file", file);

    const res = await fetch(`${API}/api/upload`, { method: "POST", body });
    const data = await res.json().catch(() => null);
    return { res, data };
}

export async function sendChatQuery(pdfHash, question, topK = 5) {
    const res = await fetch(`${API}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pdf_hash: pdfHash, question, top_k: topK }),
    });
    const data = await res.json().catch(() => null);
    return { res, data };
}

export async function resetSession() {
    try {
        await fetch(`${API}/api/reset`, { method: "POST" });
    } catch (_) {
        /* ignore network errors on reset */
    }
}
