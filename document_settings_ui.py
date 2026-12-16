"""Processing configuration controls within the existing preparation/settings domains."""

SETTINGS_HTML = """
      <div class="card" id="processing-settings">
        <h2>Processing &amp; AI profiles</h2>
        <p class="note">Editable settings for this archive only. Saving does not download models,
        restart Ollama, or change other software. Larger contexts and images use more memory.
        One inference request runs at a time.</p>
        <details>
          <summary>Help for Local AI settings</summary>
          <p><strong>Endpoint:</strong> The base URL of the Ollama service used for model and
          embedding requests. The default, <code>http://127.0.0.1:11434</code>, connects to Ollama
          on this computer. Enter an HTTP(S) origin with an optional port, not an API path.</p>
          <p><strong>Settings file:</strong> Settings are stored in the catalogue database, not in
          a separate file. The default database is
          <code>data/document_library/catalogue.sqlite3</code> under the application folder, in its
          <code>processing_configuration</code> table. If Archive It was started with
          <code>--database</code>, use that database path instead. Change settings here rather than
          editing the database directly.</p>
          <p><strong>Saving:</strong> Edit a value to enable Save. “Use recommended defaults”
          changes the draft; select Save to persist it. Saving affects this archive only and does
          not install models, reconfigure Ollama, or restart services.</p>
          <p><strong>Thinking:</strong> Each task's Thinking setting applies only where that task
          runs. The Answer setting affects focused questions on Ask documents. “Review matching
          items” always runs the Preparation model with thinking off. Summaries and comparisons run
          the Answer model with thinking off, except DeepSeek-R1 models, which think. Planning and
          Vision use their own settings. Each result names the model used and whether thinking was
          on. Thinking can take minutes per request on a small local model and may use the whole
          output budget before an answer is written.</p>
          <ul>
            <li>Search chunk or embedding changes require rebuilding the search index.</li>
            <li>OCR and preparation changes require preparing the affected documents again.</li>
            <li>Answer-only settings affect future answers and do not require re-preparation.</li>
          </ul>
          <p><strong>Privacy:</strong> A non-local endpoint receives the model requests and
          document text sent to it. Use only a service you trust.</p>
        </details>
        <div id="processing-setting-controls"></div>
        <div class="buttons">
          <button type="button" class="button primary icon-button" id="save-processing-settings" disabled aria-label="Save processing settings" data-tooltip="Save processing settings" data-tooltip-align="start">{{icon:save}}</button>
          <button type="button" id="reset-processing-settings" class="button icon-button" aria-label="Use recommended defaults" data-tooltip="Use recommended defaults">{{icon:reset}}</button>
        </div>
        <p id="processing-settings-status" class="note" role="status"></p>
        <p class="note">Sampling options are accepted by the installed integration; runner-specific
        behavior still needs qualification. Presence penalty is not exposed by this integration.
        Search chunk/embedding changes require the existing Rebuild search index option.
        OCR and preparation changes require preparation again; answer-only changes do not.</p>
        <details><summary>Advanced configuration / custom profiles</summary>
          <p class="note">All settings, including profile definitions, labels and budgets, are editable.
          Use this JSON editor to add a document profile. Model tags need not come from a fixed list.
          Automatic profile selection is a filename suggestion, not verified classification.</p>
          <textarea id="processing-settings-json" rows="14" aria-label="Processing configuration JSON"></textarea>
          <button class="button" type="button" id="apply-processing-json">{{icon:braces}}Apply JSON to controls</button>
        </details>
        <datalist id="processing-model-tags"></datalist>
        <datalist id="processing-vision-tags"></datalist>
        <datalist id="processing-embedding-tags"></datalist>
      </div>
"""

PROFILE_HTML = """
      <div class="card">
        <h2>Document preparation profile</h2>
        <p class="note">Choose a profile before preparation. Changing it preserves originals and
        existing evidence, but requires preparation again. Financial candidates are not confirmed facts.</p>
        <label>Document <select id="processing-profile-document"></select></label>
        <label>Profile <select id="processing-profile-choice"></select></label>
        <div class="buttons">
          <button type="button" class="button" id="assign-processing-profile">{{icon:sliders}}Apply document profile</button>
          <button type="button" class="button" id="inspect-prepared-data">{{icon:eye}}Review prepared data</button>
        </div>
        <p id="processing-profile-status" class="note" role="status"></p>
        <pre id="prepared-data-output" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre>
        <div id="prepared-fact-candidates"></div>
        <details><summary>Source text for a new fact</summary>
          <label>Source segment <select id="fact-source-segment"></select></label>
          <textarea id="fact-source-text" rows="8" readonly aria-label="Select an exact supporting source quotation"></textarea>
          <button class="button" type="button" id="new-source-fact">{{icon:plus}}Create fact from highlighted source text</button>
        </details>
        <h3>Confirmed facts &amp; exact calculations</h3>
        <button class="button" type="button" id="load-prepared-facts">{{icon:list}}Load saved facts</button>
        <div id="prepared-facts-list"></div>
        <label>Calculation <select id="prepared-facts-operation">
          <option value="sum">Sum selected amounts</option><option value="count">Count selected facts</option>
          <option value="sort">Sort selected facts</option><option value="compare">Compare two facts</option>
        </select></label>
        <div class="buttons">
          <button class="button" type="button" id="preview-prepared-facts">{{icon:eye}}Preview calculation &amp; checks</button>
          <button class="button" type="button" id="calculate-prepared-facts" disabled>{{icon:calculator}}Calculate previewed selection</button>
        </div>
        <pre id="prepared-facts-output" style="white-space:pre-wrap"></pre>
      </div>
      <dialog id="prepared-fact-editor">
        <h2>Adopt a source-linked fact</h2>
        <p class="note">Check the original, not just extracted text. Saving creates your fact;
        confirmation records your review, never a model verdict.</p>
        <label>Name <input id="prepared-fact-name"></label>
        <label>Kind <select id="prepared-fact-kind"><option value="money">Money</option>
          <option value="date">Date (YYYY-MM-DD)</option><option value="quantity">Quantity</option>
          <option value="text">Text</option></select></label>
        <label>Value <input id="prepared-fact-value"></label>
        <label>Currency <input id="prepared-fact-currency"></label>
        <label>Unit (quantities only) <input id="prepared-fact-unit"></label>
        <label>Period (money only) <select id="prepared-fact-period">
          <option value="once">Once</option><option value="daily">Daily</option><option value="weekly">Weekly</option>
          <option value="monthly">Monthly</option><option value="yearly">Yearly</option></select></label>
        <label>Conditions <input id="prepared-fact-conditions"></label>
        <label>Uncertainty <input id="prepared-fact-uncertainty"></label>
        <pre id="prepared-fact-quote" style="white-space:pre-wrap"></pre>
        <button type="button" id="prepared-fact-original" class="button icon-button" data-tooltip-align="start" aria-label="Open original page" data-tooltip="Open original page">{{icon:eye}}</button>
        <label><input type="checkbox" id="prepared-fact-confirm">I checked the value, currency, period and conditions against the original.</label>
        <div class="buttons"><button class="button primary icon-button" type="button" id="save-prepared-fact" aria-label="Save fact" data-tooltip="Save fact" data-tooltip-align="start">{{icon:save}}</button>
          <button type="button" id="cancel-prepared-fact" class="button icon-button" aria-label="Cancel" data-tooltip="Cancel">{{icon:close}}</button></div>
        <p id="prepared-fact-status" role="status"></p>
      </dialog>
"""

SETTINGS_SCRIPT = """
<script>
(() => {
  let saved = null, draft = null, dirty = false, saving = false, recommended = null, documents = [];
  let structured = null, factDraft = null, factsPreview = null;
  const controls = document.querySelector("#processing-setting-controls");
  const status = document.querySelector("#processing-settings-status");
  const jsonEditor = document.querySelector("#processing-settings-json");
  const docSelect = document.querySelector("#processing-profile-document");
  const profileSelect = document.querySelector("#processing-profile-choice");
  const saveButton = document.querySelector("#save-processing-settings");
  const copy = value => JSON.parse(JSON.stringify(value));
  function sameSettings(left, right) {
    if (left === right) return true;
    if (!left || !right || typeof left !== "object" || typeof right !== "object"
        || Array.isArray(left) !== Array.isArray(right)) return false;
    const keys = Object.keys(left), other = Object.keys(right);
    return keys.length === other.length && keys.every(key =>
      Object.hasOwn(right, key) && sameSettings(left[key], right[key]));
  }
  window.updateProcessingSaveState = () => {
    saveButton.disabled = !dirty || saving || (typeof activeRequest !== "undefined" && !!activeRequest);
  };
  function updateDirty() {
    dirty = !!saved && !sameSettings(draft, saved.config);
    window.updateProcessingSaveState();
  }
  const labelText = value => value.replaceAll("_", " ").replace(/\\b\\w/g, letter => letter.toUpperCase());
  function syncJSON() { jsonEditor.value = JSON.stringify(draft, null, 2); }
  function renderFields(object, parent, path = []) {
    for (const [key, value] of Object.entries(object)) {
      const nextPath = [...path, key];
      if (value !== null && typeof value === "object" && !Array.isArray(value)) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = labelText(key); details.append(summary);
        renderFields(value, details, nextPath); parent.append(details);
        continue;
      }
      const label = document.createElement("label");
      label.textContent = labelText(key);
      let input;
      if (key === "thinking" || key === "ocr_psm") {
        input = document.createElement("select");
        const choices = key === "thinking" ? [["false", "Off"], ["true", "On"], ["null", "Model default"]]
          : [["null", "Inherit OCR default"], ...Array.from({length:11}, (_, index) => [String(index + 3), String(index + 3)])];
        for (const [val, text] of choices) {
          const option = document.createElement("option");
          option.value = val; option.textContent = text; input.append(option);
        }
        input.value = String(value);
      } else if (Array.isArray(value) || key === "instructions") {
        input = document.createElement("textarea"); input.rows = 3;
        input.value = Array.isArray(value) ? value.join("\\n") : value;
      } else {
        input = document.createElement("input");
        input.type = typeof value === "boolean" ? "checkbox" : typeof value === "number" ? "number" : "text";
        if (typeof value === "boolean") input.checked = value;
        else input.value = String(value);
        if (typeof value === "number") input.step = "any";
        if (key === "model") input.setAttribute("list", path[0] === "embedding"
          ? "processing-embedding-tags" : path.includes("vision") ? "processing-vision-tags" : "processing-model-tags");
      }
      input.setAttribute("aria-label", nextPath.join(" / "));
      const update = () => {
        let target = draft;
        for (const part of path) target = target[part];
        target[key] = key === "thinking" || key === "ocr_psm" ? JSON.parse(input.value)
          : Array.isArray(value) ? input.value.split("\\n").map(word => word.trim()).filter(Boolean)
          : typeof value === "boolean" ? input.checked
          : typeof value === "number" ? Number(input.value) : input.value;
        updateDirty(); syncJSON();
        status.textContent = dirty ? "Unsaved processing settings." : "Settings match the saved values.";
      };
      input.addEventListener("input", update);
      input.addEventListener("change", update);
      label.append(input); parent.append(label);
    }
  }
  function showDraft() { controls.replaceChildren(); renderFields(draft, controls); syncJSON(); }
  function selectedProfile() {
    const entry = documents.find(item => item.id === docSelect.value);
    profileSelect.value = entry?.profile_explicit ? entry.processing_profile : "";
  }
  function clearStructured() {
    structured = null;
    document.querySelector("#prepared-fact-candidates").replaceChildren();
    document.querySelector("#prepared-data-output").textContent = "";
    document.querySelector("#fact-source-text").value = "";
    document.querySelector("#fact-source-segment").replaceChildren();
  }
  window.renderProcessingSettings = data => {
    if (!data.processing_settings) return;
    documents = data.documents;
    recommended = data.processing_defaults;
    const selected = docSelect.value;
    docSelect.replaceChildren();
    for (const entry of documents) {
      const option = document.createElement("option"); option.value = entry.id;
      option.textContent = `${entry.filename} — ${entry.processing_profile_name}`;
      docSelect.append(option);
    }
    if (documents.some(entry => entry.id === selected)) docSelect.value = selected;
    if (structured) {
      const entry = documents.find(item => item.id === structured.document_id);
      if (!entry || entry.id !== docSelect.value || !entry.processing.state.startsWith("ready")) clearStructured();
    }
    if (!dirty) {
      saved = data.processing_settings; draft = copy(saved.config); showDraft();
      updateDirty();
      status.textContent = `Saved revision ${saved.revision}. Runtime performance is not yet certified.`;
    }
    profileSelect.replaceChildren();
    const auto = document.createElement("option"); auto.value = "";
    auto.textContent = "Automatic filename suggestion"; profileSelect.append(auto);
    for (const [key, profile] of Object.entries(data.processing_settings.config.profiles)) {
      const option = document.createElement("option"); option.value = key;
      option.textContent = profile.name; profileSelect.append(option);
    }
    selectedProfile();
    if (typeof optionsLoaded !== "undefined" && !optionsLoaded) {
      document.querySelector("#bulk-budget").value = data.processing_settings.config.preparation.max_seconds;
    }
  };
  async function request(action, extra = {}) {
    if (typeof activeRequest !== "undefined" && activeRequest) throw new Error("Wait for the current request to finish.");
    const id = crypto.randomUUID();
    const response = await fetch("/api/query", {method:"POST", headers:{
      "Content-Type":"application/json", "X-Archive-It-Request":"1", "X-Archive-It-Request-Id":id},
      body:JSON.stringify({document_ids:[], action, model:"auto", presentation:"prose", question:"", ...extra})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Request failed.");
    return data;
  }
  saveButton.addEventListener("click", async () => {
    if (!dirty || saving) return;
    const submitted = copy(draft);
    try {
      if (!saved) throw new Error("Load settings before saving.");
      saving = true; window.updateProcessingSaveState();
      const data = await request("save_processing_settings", {settings:submitted, revision:saved.revision});
      saved = {config:submitted, revision:saved.revision + 1};
      updateDirty(); await loadOptions();
      status.textContent = dirty ? "Settings saved; newer edits are unsaved." : data.formatted;
      document.querySelector("#bulk-budget").value = draft.preparation.max_seconds;
    } catch (error) { status.textContent = error.message; }
    finally { saving = false; window.updateProcessingSaveState(); }
  });
  document.querySelector("#reset-processing-settings").addEventListener("click", () => {
    if (!recommended) return;
    draft = copy(recommended); updateDirty(); showDraft();
    status.textContent = dirty ? "Recommended defaults selected. Save to apply; existing model choices will change."
      : "Recommended defaults match the saved settings.";
  });
  document.querySelector("#apply-processing-json").addEventListener("click", () => {
    try {
      const value = JSON.parse(jsonEditor.value);
      if (!value || Array.isArray(value) || typeof value !== "object") throw new Error("Enter a configuration object.");
      draft = value; updateDirty(); showDraft();
      status.textContent = dirty ? "JSON applied locally. Save to validate and persist."
        : "JSON matches the saved settings.";
    } catch (error) { status.textContent = error.message; }
  });
  docSelect.addEventListener("change", () => {
    selectedProfile(); clearStructured(); factsPreview = null;
    document.querySelector("#prepared-facts-list").replaceChildren();
    document.querySelector("#calculate-prepared-facts").disabled = true;
  });
  document.querySelector("#assign-processing-profile").addEventListener("click", async () => {
    const node = document.querySelector("#processing-profile-status");
    try {
      const data = await request("set_document_profile", {document_ids:[docSelect.value], profile:profileSelect.value || null});
      await loadOptions(); node.textContent = data.formatted;
    } catch (error) { node.textContent = error.message; }
  });
  document.querySelector("#inspect-prepared-data").addEventListener("click", async () => {
    const node = document.querySelector("#processing-profile-status");
    try {
      const data = await request("inspect_structured", {document_ids:[docSelect.value]});
      document.querySelector("#prepared-data-output").textContent = data.formatted;
      structured = data.coverage.structured_result;
      const candidates = document.querySelector("#prepared-fact-candidates"); candidates.replaceChildren();
      for (const field of structured.fields) candidateButton(candidates, field.name, field.value, field.support);
      for (const row of structured.rows) for (const kind of ["debit", "credit"]) {
        if (row[kind] !== null) candidateButton(candidates, `${kind}: ${row.description}`, row[kind], row.support);
      }
      const segments = document.querySelector("#fact-source-segment"); segments.replaceChildren();
      structured.source_segments.forEach((segment, index) => {
        const option = document.createElement("option"); option.value = index;
        option.textContent = `Segment ${index + 1} — ${JSON.stringify(segment.location)}`;
        segments.append(option);
      });
      showSourceSegment();
      node.textContent = "Candidates are unreviewed. Check originals before adopting and confirming facts.";
    } catch (error) { node.textContent = error.message; }
  });
  window.updateProcessingModelTags = models => {
    for (const [id, capability] of [["processing-model-tags", "completion"],
      ["processing-vision-tags", "vision"], ["processing-embedding-tags", "embedding"]]) {
      const list = document.querySelector(`#${id}`); list.replaceChildren();
      for (const model of models.filter(model => model.capabilities.includes(capability))) {
        const option = document.createElement("option"); option.value = model.model;
        option.label = `${model.model} (${model.capabilities.join(", ")})`; list.append(option);
      }
    }
  };
  function candidateButton(parent, name, value, support) {
    const button = addIconButton(parent, "eye", `Review fact: ${name} = ${value}`);
    button.addEventListener("click", () => openFact(name, value, support, "money"));
  }
  function openFact(name, value, support, kind) {
    factDraft = {document_id:structured.document_id, version_id:structured.version_id, support:[support]};
    for (const [key, text] of Object.entries({name, value, kind, currency:saved.config.validation.currency,
      unit:"", period:"once", conditions:"", uncertainty:""})) document.querySelector(`#prepared-fact-${key}`).value = text;
    document.querySelector("#prepared-fact-confirm").checked = false;
    document.querySelector("#prepared-fact-quote").textContent = support.quote;
    document.querySelector("#prepared-fact-status").textContent = "";
    document.querySelector("#prepared-fact-editor").showModal();
  }
  function showSourceSegment() {
    const number = Number(document.querySelector("#fact-source-segment").value);
    document.querySelector("#fact-source-text").value = structured?.source_segments[number]?.text || "";
  }
  document.querySelector("#fact-source-segment").addEventListener("change", showSourceSegment);
  document.querySelector("#new-source-fact").addEventListener("click", () => {
    const source = document.querySelector("#fact-source-text");
    const node = document.querySelector("#processing-profile-status");
    if (!structured || source.selectionStart === source.selectionEnd) {
      node.textContent = "Load prepared data, then highlight an exact source quotation."; return;
    }
    openFact("", "", {segment:Number(document.querySelector("#fact-source-segment").value) + 1,
      char_start:Array.from(source.value.slice(0, source.selectionStart)).length,
      char_end:Array.from(source.value.slice(0, source.selectionEnd)).length,
      quote:source.value.slice(source.selectionStart, source.selectionEnd)}, "text");
  });
  document.querySelector("#prepared-fact-original").addEventListener("click", () => {
    const support = factDraft.support[0];
    const location = structured.source_segments[support.segment - 1].location;
    document.querySelector("#prepared-fact-editor").close();
    openOriginalSource(factDraft.document_id, location.page || 1, factDraft.version_id);
  });
  document.querySelector("#cancel-prepared-fact").addEventListener("click", () => document.querySelector("#prepared-fact-editor").close());
  document.querySelector("#save-prepared-fact").addEventListener("click", async () => {
    const node = document.querySelector("#prepared-fact-status");
    try {
      const fact = {...factDraft, candidate_id:""};
      for (const key of ["name", "kind", "value", "currency", "unit", "period", "conditions", "uncertainty"])
        fact[key] = document.querySelector(`#prepared-fact-${key}`).value.trim();
      if (fact.kind !== "money") fact.currency = fact.period = "";
      if (fact.kind !== "quantity") fact.unit = "";
      const data = await request("save_fact", {document_ids:[fact.document_id], fact,
        confirm:document.querySelector("#prepared-fact-confirm").checked});
      document.querySelector("#prepared-fact-editor").close();
      document.querySelector("#processing-profile-status").textContent = `Fact saved: ${data.coverage.facts_result.decision}.`;
      await loadFacts();
    } catch (error) { node.textContent = error.message; }
  });
  async function loadFacts() {
    const data = await request("list_facts", {document_ids:[docSelect.value]});
    const list = document.querySelector("#prepared-facts-list"); list.replaceChildren();
    factsPreview = null; document.querySelector("#calculate-prepared-facts").disabled = true;
    for (const record of data.coverage.facts_result.records) {
      const label = document.createElement("label"), checkbox = document.createElement("input");
      checkbox.type = "checkbox"; checkbox.value = record.fact_id; checkbox.className = "prepared-fact-selection";
      checkbox.addEventListener("change", () => { factsPreview = null; document.querySelector("#calculate-prepared-facts").disabled = true; });
      label.append(checkbox, document.createTextNode(`${record.payload.name}: ${record.payload.value} ${record.payload.currency} — ${record.decision}${record.stale ? " (stale)" : ""}`));
      list.append(label);
      const details = document.createElement("details"), summary = document.createElement("summary");
      summary.textContent = "Source, conditions & review"; details.append(summary);
      const text = document.createElement("pre");
      text.textContent = JSON.stringify({conditions:record.payload.conditions, uncertainty:record.payload.uncertainty,
        support:record.payload.support}, null, 2); details.append(text);
      if (!record.stale) for (const decision of ["confirmed", "rejected", "unreviewed"]) {
        const button = addIconButton(details, {confirmed:"check", rejected:"close", unreviewed:"reset"}[decision],
          decision === "confirmed" ? "Confirm after checking original" : decision);
        button.addEventListener("click", async () => {
          try {
            await request("review_fact", {document_ids:[docSelect.value], fact_id:record.fact_id, fact_revision:record.revision, decision});
            await loadFacts();
          } catch (error) { document.querySelector("#prepared-facts-output").textContent = error.message; }
        });
      }
      list.append(details);
    }
  }
  document.querySelector("#load-prepared-facts").addEventListener("click", () => loadFacts().catch(
    error => document.querySelector("#prepared-facts-output").textContent = error.message));
  document.querySelector("#prepared-facts-operation").addEventListener("change", () => {
    factsPreview = null; document.querySelector("#calculate-prepared-facts").disabled = true;
  });
  document.querySelector("#preview-prepared-facts").addEventListener("click", async () => {
    try {
      const ids = [...document.querySelectorAll(".prepared-fact-selection:checked")].map(input => input.value);
      const operation = document.querySelector("#prepared-facts-operation").value;
      const data = await request("preview_facts", {document_ids:[docSelect.value], fact_ids:ids, facts_operation:operation});
      factsPreview = {ids, operation, preview:data.coverage.facts_result, document:docSelect.value};
      document.querySelector("#prepared-facts-output").textContent = data.formatted;
      document.querySelector("#calculate-prepared-facts").disabled = !factsPreview.preview.ready;
    } catch (error) { document.querySelector("#prepared-facts-output").textContent = error.message; }
  });
  document.querySelector("#calculate-prepared-facts").addEventListener("click", async () => {
    try {
      if (!factsPreview) throw new Error("Preview the current selection first.");
      const data = await request("calculate_facts", {document_ids:[factsPreview.document], fact_ids:factsPreview.ids,
        facts_operation:factsPreview.operation, preview_token:factsPreview.preview.preview_token});
      document.querySelector("#prepared-facts-output").textContent = data.formatted;
    } catch (error) { document.querySelector("#prepared-facts-output").textContent = error.message; }
  });
})();
</script>
"""
