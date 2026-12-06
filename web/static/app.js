const el = id => document.getElementById(id);
let files = [], current = null, timer, requestId = 0;
let ready = false;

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
        el("setup").textContent = ready ? "" : "Recognition setup required: " + setup.missing.join(", ") + ". See README.md.";
    } catch (error) {
        el("setup").hidden = false;
        el("setup").textContent = error.message;
    }
    updateStart();
}

function updateStart() {
    el("start").disabled = !ready || !files.length || files.length > 12;
}

function drawSelection() {
    el("selection").replaceChildren(...files.map((file, i) => {
        const row = document.createElement("li");
        const name = document.createElement("span");
        name.textContent = (i + 1) + ". " + file.name;
        const group = document.createElement("div");
        group.className = "order";
        for (const [label, delta] of [["Move up", -1], ["Move down", 1]]) {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = label;
            const target = i + delta;
            button.disabled = target < 0 || target >= files.length;
            button.onclick = () => {
                [files[i], files[target]] = [files[target], files[i]];
                drawSelection();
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
    if (current) el("photo").src = endpoint(current.id) + "/photos/" + el("pages").value;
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
    for (const [id, kind, show] of [["pdf", "pdf", done], ["tex", "tex", done], ["md", "md", old], ["open-pdf", "preview", done]]) {
        el(id).hidden = !show;
        el(id).href = base + kind;
    }
    el("retry").hidden = !["error", "partial", "interrupted"].includes(job.status);
    el("legacy").hidden = !old;
    el("legacy").textContent = old ? job.markdown : "";
    el("empty").hidden = done || old;
    el("preview").hidden = !done;
    if (done) el("preview").src = base + "preview";
    else el("preview").removeAttribute("src");
    el("history").value = job.id;
}

async function refreshHistory() {
    const notes = await api("/api/notes");
    el("history").replaceChildren(new Option("Recent runs", ""),
        ...notes.map(note => new Option(note.files.join(", "), note.id)));
    if (current) el("history").value = current.id;
}

async function poll(id, sequence = ++requestId) {
    clearTimeout(timer);
    try {
        const job = await api(endpoint(id));
        if (sequence !== requestId) return;
        display(job);
        if (["queued", "processing"].includes(job.status)) timer = setTimeout(() => poll(id, sequence), 1500);
    } catch (error) {
        if (sequence === requestId) el("status").textContent = error.message;
    }
}

el("files").onchange = event => { files = Array.from(event.target.files); drawSelection(); };
el("pages").onchange = photo;
el("history").onchange = event => { if (event.target.value) poll(event.target.value); };
el("upload").onsubmit = async event => {
    event.preventDefault();
    el("start").disabled = true;
    el("status").textContent = "Uploading photos…";
    const body = new FormData();
    for (const file of files) body.append("files", file);
    try {
        const job = await api("/api/notes", {method: "POST", body});
        await refreshHistory();
        await poll(job.id);
    } catch (error) {
        el("status").textContent = error.message;
    } finally {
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
