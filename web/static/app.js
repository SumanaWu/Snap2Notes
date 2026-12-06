const el = id => document.getElementById(id);
let files = [], current = null, timer, requestId = 0;
let ready = false, submitting = false;
const maxPhotos = 12;
const dropzone = el("dropzone");

async function api(url, options) {
    const response = await fetch(url, options);
    if (response.ok) return response.json();
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "The request failed.");
}

async function checkSetup() {
    try {
        const setup = await api("/api/readiness");
        ready = setup.ready;
        el("setup").hidden = ready;
        if (!ready) {
            const missing = setup.missing.join(", ");
            el("setup").textContent = missing.includes("README.md") ? missing
                : "Recognition setup required. Check " + missing + " in the README.md setup instructions.";
        }
    } catch (error) {
        el("setup").hidden = false;
        el("setup").textContent = error.message;
    }
    updateStart();
}

function updateStart() {
    el("start").disabled = submitting || !ready || !files.length;
    el("start").querySelector("span").textContent = submitting ? "Uploading…" : "Generate notes";
}

function selectionMessage(message = "") {
    el("selection-message").textContent = message;
    el("selection-message").hidden = !message;
}

function addFiles(incoming) {
    const additions = Array.from(incoming);
    if (!additions.length) return;
    if (files.length + additions.length > maxPhotos) {
        selectionMessage("Choose up to 12 photos per run. Remove a photo or select a smaller batch.");
        return;
    }
    const oversized = additions.find(file => file.size > 20 * 1024 * 1024);
    if (oversized) {
        selectionMessage(oversized.name + " exceeds the 20 MB limit.");
        return;
    }
    files.push(...additions);
    selectionMessage();
    drawSelection();
}

function drawSelection() {
    el("count").textContent = files.length + " / " + maxPhotos + " photos";
    el("selection").replaceChildren(...files.map((file, i) => {
        const row = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = file.name;
        const group = document.createElement("div");
        group.className = "order";
        for (const [action, symbol, delta] of [["Move up", "↑", -1], ["Move down", "↓", 1], ["Remove", "×", 0]]) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = symbol;
            button.title = action;
            button.dataset.action = action;
            button.setAttribute("aria-label", action + " · " + file.name);
            const target = i + delta;
            button.disabled = target < 0 || target >= files.length;
            button.onclick = () => {
                if (delta) [files[i], files[target]] = [files[target], files[i]];
                else files.splice(i, 1);
                selectionMessage();
                drawSelection();
                const rowAfter = el("selection").children[Math.min(target, files.length - 1)];
                const next = rowAfter?.querySelector(`[data-action="${action}"]:enabled`)
                    || rowAfter?.querySelector("button:enabled") || el("files");
                next.focus();
            };
            group.append(button);
        }
        row.append(name, group);
        return row;
    }));
    updateStart();
}

function endpoint(id) { return "/api/notes/" + id; }
function photo() {
    if (!current) return;
    const index = el("pages").value;
    el("photo").alt = "Original photo: " + current.files[index];
    el("photo").src = endpoint(current.id) + "/photos/" + index;
    showNotes();
}

// Draw the notes PDF with pdf.js, so every browser can scroll it to a page.
let pdfjs, rendered = null;
async function renderNotes(url) {
    pdfjs ||= import("/static/vendor/pdfjs/pdf.min.mjs").then(lib => {
        lib.GlobalWorkerOptions.workerSrc = "/static/vendor/pdfjs/pdf.worker.min.mjs";
        return lib;
    });
    const lib = await pdfjs;
    const pdf = await lib.getDocument({url}).promise;
    const width = el("preview").clientWidth * (window.devicePixelRatio || 1);
    const canvases = [];
    for (let number = 1; number <= pdf.numPages; number++) {
        const page = await pdf.getPage(number);
        const viewport = page.getViewport({scale: width / page.getViewport({scale: 1}).width});
        const canvas = document.createElement("canvas");
        canvas.width = Math.floor(viewport.width);
        canvas.height = Math.floor(viewport.height);
        canvas.dataset.page = number;
        await page.render({canvas, viewport}).promise;
        canvases.push(canvas);
    }
    return canvases;
}

// Show the notes PDF at the page where the selected photo's notes begin.
async function showNotes() {
    if (!["complete", "partial"].includes(current?.status)) return;
    const job = current, preview = el("preview");
    const url = endpoint(job.id) + "/export/preview";
    if (rendered?.url !== url) {
        rendered = {url, ready: renderNotes(url)};
        preview.replaceChildren();
        try {
            const canvases = await rendered.ready;
            if (rendered.url !== url) return;
            preview.replaceChildren(...canvases);
        } catch (error) {
            if (rendered.url === url) preview.textContent = "Could not display the PDF. Use Open PDF instead.";
            return;
        }
    } else {
        await rendered.ready.catch(() => {});
    }
    if (current !== job) return;
    const page = job.photo_pages?.[el("pages").value];
    const target = page && preview.querySelector(`canvas[data-page="${page}"]`);
    if (target) preview.scrollTo({top: target.offsetTop - parseFloat(getComputedStyle(preview).paddingTop), behavior: "smooth"});
}

function display(job) {
    const changed = current?.id !== job.id;
    current = job;
    const done = ["complete", "partial"].includes(job.status);
    const old = job.status === "legacy";
    const messages = {
        queued: "Waiting to start…", processing: "Recognizing text, equations, and layout…",
        complete: "Notes are ready.", partial: "Some photos failed: " + (job.failed || []).join(", "),
        legacy: "Saved note from the earlier web app."
    };
    el("status").textContent = messages[job.status] || job.error || "Recognition failed.";
    el("result").hidden = false;
    if (changed) {
        el("pages").replaceChildren(...job.files.map((name, i) => new Option(name, i)));
        photo();
    }
    const base = endpoint(job.id) + "/export/";
    for (const [id, kind, show] of [["pdf", "pdf", done], ["tex", "tex", done], ["docx", "docx", done], ["md", "md", done || old], ["open-pdf", "preview", done]]) {
        el(id).hidden = !show;
        el(id).href = base + kind;
    }
    el("retry").hidden = !["error", "partial", "interrupted"].includes(job.status);
    el("legacy").hidden = !old;
    el("legacy").textContent = old ? job.markdown : "";
    el("empty").hidden = done || old;
    el("preview").hidden = !done;
    if (!done) {
        rendered = null;
        el("preview").replaceChildren();
    } else if (rendered?.url !== base + "preview") showNotes();
}

async function refreshHistory() {
    const notes = await api("/api/notes");
    el("history").replaceChildren(new Option("Recent runs", ""),
        ...notes.map(note => new Option(note.files.join(", "), note.id)));
    if (!notes.length) {
        const empty = new Option("No runs yet", "");
        empty.disabled = true;
        el("history").add(empty);
    }
}

async function poll(id, sequence = ++requestId, reveal = false) {
    clearTimeout(timer);
    try {
        const job = await api(endpoint(id));
        if (sequence !== requestId) return;
        display(job);
        if (reveal) el("status").scrollIntoView({block: "start"});
        if (["queued", "processing"].includes(job.status)) timer = setTimeout(() => poll(id, sequence), 1500);
    } catch (error) {
        if (sequence === requestId) el("status").textContent = error.message;
    }
}

el("files").onchange = event => {
    addFiles(event.target.files);
    event.target.value = "";
};
dropzone.addEventListener("dragover", event => {
    event.preventDefault();
    dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", event => {
    if (!dropzone.contains(event.relatedTarget)) dropzone.classList.remove("dragging");
});
dropzone.addEventListener("drop", event => {
    event.preventDefault();
    dropzone.classList.remove("dragging");
    addFiles(event.dataTransfer.files);
});
el("pages").onchange = photo;
el("history").onchange = event => {
    if (event.target.value) poll(event.target.value, ++requestId, true);
    event.target.selectedIndex = 0;
};
el("upload").onsubmit = async event => {
    event.preventDefault();
    if (submitting || !ready || !files.length) return;
    submitting = true;
    updateStart();
    el("status").textContent = "Uploading photos…";
    const body = new FormData();
    for (const file of files) body.append("files", file);
    try {
        const job = await api("/api/notes", {method: "POST", body});
        await poll(job.id, ++requestId, true);
        await refreshHistory();
    } catch (error) {
        el("status").textContent = error.message;
    } finally {
        submitting = false;
        updateStart();
    }
};
el("retry").onclick = async () => {
    const id = current.id;
    el("retry").disabled = true;
    try {
        await api(endpoint(id) + "/retry", {method: "POST"});
        await poll(id);
    } catch (error) {
        el("status").textContent = error.message;
    } finally {
        el("retry").disabled = false;
    }
};

checkSetup();
refreshHistory().catch(error => { el("status").textContent = error.message; });
