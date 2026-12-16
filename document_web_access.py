"""Local login and lightweight account-management views."""

from document_web_icons import ICON_CSS, icon_sprite, render_icons

LOGIN_PAGE = render_icons(r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign in — Archive It</title><style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;background:#f4f6f1;color:#25392d;font:16px system-ui}
main{width:min(420px,calc(100% - 32px));padding:32px;background:white;border:1px solid #dce3d9;border-radius:16px}
h1{margin-top:0}label{display:block;margin:18px 0}input{display:block;width:100%;padding:12px;border:1px solid #aab6a7;border-radius:8px;font:inherit}
.show-password{display:flex;align-items:center;gap:8px}.show-password input{width:auto;margin:0}
button{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;padding:12px;border:0;border-radius:8px;background:#345e41;color:white;font:inherit;cursor:pointer}
button:disabled{opacity:.6}p{line-height:1.5}#login-status{color:#8a3024}
""" + ICON_CSS + r"""
</style></head><body>""" + icon_sprite(["sign-in"]) + r"""<main>
<h1>Archive It</h1><p>Sign in to your local document library.</p>
<form id="login-form"><label>Username<input id="login-username" autocomplete="username" required maxlength="64" autofocus></label>
<label>Password<input id="login-password" type="password" autocomplete="current-password" required maxlength="1024"></label>
<label class="show-password"><input id="show-login-password" type="checkbox">Show password</label>
<button id="login-submit">{{icon:sign-in}}Sign in</button></form>
<p id="login-status" role="status" aria-live="polite"></p>
<p>Accounts and passwords stay on this computer. For access or a forgotten password, contact your archive administrator.</p>
</main><script>
(() => {
const sessionKey = "archive-it-session";
const statusNode = document.querySelector("#login-status");
document.querySelector("#show-login-password").addEventListener("change", event => {
  document.querySelector("#login-password").type = event.target.checked ? "text" : "password";
});
async function openArchive(token) {
  const response = await fetch("/app", {headers: {Authorization: `Bearer ${token}`}});
  if (response.status === 401) {
    sessionStorage.removeItem(sessionKey);
    throw new Error("Your session ended. Please sign in again.");
  }
  if (!response.ok) throw new Error("Could not open the archive. Please retry.");
  const html = await response.text();
  document.open(); document.write(html); document.close();
}
document.querySelector("#login-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = document.querySelector("#login-submit");
  const password = document.querySelector("#login-password");
  button.disabled = true; statusNode.textContent = "Signing in locally...";
  try {
    const response = await fetch("/api/login", {method: "POST",
      headers: {"Content-Type": "application/json", "X-Archive-It-Request": "1"},
      body: JSON.stringify({username: document.querySelector("#login-username").value, password: password.value})});
    const data = await response.json();
    password.value = "";
    if (!response.ok) throw new Error(data.error || "Sign-in failed.");
    sessionStorage.setItem(sessionKey, data.token);
    await openArchive(data.token);
  } catch (error) {statusNode.textContent = error.message;}
  finally {button.disabled = false; password.value = "";}
});
try {
  const token = sessionStorage.getItem(sessionKey);
  if (token) openArchive(token).catch(error => {statusNode.textContent = error.message;});
} catch (error) {statusNode.textContent = "Browser session storage is unavailable. Enable it to sign in securely.";}
})();
</script></body></html>""")

ACCESS_HTML = r"""
<section data-view="access" hidden aria-labelledby="access-heading">
  <p class="eyebrow">Administration</p><h1 id="access-heading" tabindex="-1">People &amp; roles</h1>
  <p class="note">Everyone shares this archive. Roles control what people can do, not which documents they can read. Only Administrators manage access.</p>
  <p id="access-status" role="status" aria-live="polite"></p>
  <div class="card"><h2>Add a user</h2><form id="create-user-form">
    <label>Local username<input id="new-username" required maxlength="64" pattern="[a-z0-9][a-z0-9_.-]*" autocomplete="off"></label>
    <label>Initial password<input id="new-user-password" type="password" required minlength="12" maxlength="1024" autocomplete="new-password"></label>
    <label>Role<select id="new-user-role"></select></label><button class="button primary icon-button" aria-label="Create user" data-tooltip="Create user" data-tooltip-align="start">{{icon:user-plus}}</button>
  </form></div>
  <div class="card"><h2>Users</h2><p class="note">Save role/status changes below. Password resets sign the user out. Keep at least one enabled Administrator.</p><div id="access-users"></div></div>
  <div class="card"><h2 id="role-editor-heading">Create a role</h2><form id="role-form">
    <input id="role-id" type="hidden"><label>Role name<input id="role-name" required maxlength="64" autocomplete="off"></label>
    <fieldset id="role-permissions"><legend>Allowed actions</legend></fieldset>
    <div class="buttons"><button class="button primary icon-button" aria-label="Save role" data-tooltip="Save role" data-tooltip-align="start">{{icon:save}}</button><button type="button" id="new-role" class="button icon-button" aria-label="New role" data-tooltip="New role">{{icon:plus}}</button></div>
  </form><p class="note">Document access is required. The Administrator role always has full access and cannot be edited or deleted.</p></div>
  <div class="card"><h2>Roles</h2><div id="access-roles"></div></div>
</section>
<dialog id="password-dialog" aria-labelledby="password-heading">
  <h2 id="password-heading">Change your password</h2><form id="password-form">
    <label>Current password<input id="current-password" type="password" required maxlength="1024" autocomplete="current-password"></label>
    <label>New password<input id="new-password" type="password" required minlength="12" maxlength="1024" autocomplete="new-password"></label>
    <label>Confirm new password<input id="confirm-password" type="password" required minlength="12" maxlength="1024" autocomplete="new-password"></label>
    <p id="password-status" role="status"></p><div class="buttons"><button class="button primary icon-button" aria-label="Change password" data-tooltip="Change password" data-tooltip-align="start">{{icon:check}}</button>
      <button type="button" id="password-close" class="button icon-button" aria-label="Cancel" data-tooltip="Cancel">{{icon:close}}</button></div>
  </form>
</dialog>
"""

ACCESS_SCRIPT = r"""<script id="archive-access-script">
const archiveSessionKey = "archive-it-session";
const nativeArchiveFetch = window.fetch.bind(window);
let archiveAccount = null;
const pagePermissions = {overview:"read", documents:"read", import:"import", processing:"prepare",
  ask:"query", synthesis:"query", visual:"query", settings:"settings", access:"access"};
window.archiveCanNavigate = page => !archiveAccount || archiveAccount.permissions.includes(pagePermissions[page]);
window.fetch = async (input, init = {}) => {
  const url = new URL(typeof input === "string" ? input : input.url, location.href);
  if (url.origin !== location.origin) throw new Error("Archive requests must stay on this computer.");
  const headers = new Headers(init.headers || (typeof input === "object" ? input.headers : undefined));
  const token = sessionStorage.getItem(archiveSessionKey);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await nativeArchiveFetch(input, {...init, headers});
  if (response.status === 401) {
    sessionStorage.removeItem(archiveSessionKey);
    location.replace("/");
    throw new Error("Your session ended. Sign in again.");
  }
  if (response.status === 403 && archiveAccount && url.pathname === "/api/query") {
    void window.loadArchiveAccount().catch(error => {document.querySelector("#status").textContent = error.message;});
  }
  return response;
};
const archiveImages = new WeakMap();
window.archiveLoadImage = async (image, url) => {
  const previous = archiveImages.get(image);
  if (previous) previous.controller.abort();
  const state = {controller:new AbortController(), url:previous?.url};
  archiveImages.set(image, state);
  try {
    const response = await fetch(url, {signal:state.controller.signal});
    if (!response.ok) throw new Error("Could not load the original page.");
    const blob = await response.blob();
    if (state.controller.signal.aborted) return;
    if (state.url) URL.revokeObjectURL(state.url);
    state.url = URL.createObjectURL(blob); image.src = state.url;
  } catch (error) {
    if (!state.controller.signal.aborted) image.dispatchEvent(new Event("error"));
  }
};
async function accessRequest(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {method:"POST",
    headers:{"Content-Type":"application/json","X-Archive-It-Request":"1"}, body:JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The local request failed.");
  return data;
}
window.loadArchiveAccount = async () => {
  const first = !archiveAccount;
  archiveAccount = await accessRequest("/api/account");
  document.querySelector("#account-label").textContent = `${archiveAccount.username} · ${archiveAccount.role_name}`;
  for (const node of document.querySelectorAll("[data-page],[data-go]")) {
    node.hidden = !window.archiveCanNavigate(node.dataset.page || node.dataset.go);
  }
  for (const heading of document.querySelectorAll(".nav-heading")) {
    let next = heading.nextElementSibling, visible = false;
    while (next && !next.classList.contains("nav-heading")) {
      if (next.matches("[data-page]") && !next.hidden) visible = true;
      next = next.nextElementSibling;
    }
    heading.hidden = !visible;
  }
  if (!first && typeof navigate === "function" && !window.archiveCanNavigate(currentPage)) navigate("overview");
  if (!first) return;
  document.querySelector("#change-password").addEventListener("click", () => document.querySelector("#password-dialog").showModal());
  document.querySelector("#sign-out").addEventListener("click", async () => {
    try {await accessRequest("/api/logout", {}); sessionStorage.removeItem(archiveSessionKey); location.replace("/");}
    catch (error) {document.querySelector("#status").textContent = error.message;}
  });
  if (archiveAccount.permissions.includes("access")) await loadAccess();
};
function accessText(parent, tag, text) {
  const node = document.createElement(tag); node.textContent = text; parent.append(node); return node;
}
function roleSelect(roles, selected) {
  const select = document.createElement("select");
  for (const role of roles) {const option = new Option(role.name, role.id); option.selected = role.id === selected; select.add(option);}
  return select;
}
async function manageAccess(payload) {
  const data = await accessRequest("/api/access", payload);
  if (data.signed_out) {sessionStorage.removeItem(archiveSessionKey); location.replace("/"); return;}
  renderAccess(data);
  document.querySelector("#access-status").textContent = "Changes saved locally.";
}
function accessButton(parent, icon, label, accessibleName, action) {
  const button = addIconButton(parent, icon, label, "button", {iconOnly: true, accessibleName});
  button.setAttribute("data-tooltip-align", "start");
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {await action();} catch (error) {document.querySelector("#access-status").textContent = error.message;}
    finally {button.disabled = false;}
  });
  return button;
}
function renderAccess(data) {
  const choices = roleSelect(data.roles, "researcher");
  document.querySelector("#new-user-role").replaceChildren(...choices.options);
  const users = document.querySelector("#access-users"); users.replaceChildren();
  for (const user of data.users) {
    const row = accessText(users, "div", ""); row.className = "card";
    accessText(row, "h3", user.username);
    const roleLabel = accessText(row, "label", "Role"); const select = roleSelect(data.roles, user.role); roleLabel.append(select);
    const enabledLabel = accessText(row, "label", "Account enabled "); const enabled = document.createElement("input");
    enabled.type = "checkbox"; enabled.checked = user.enabled; enabledLabel.append(enabled);
    const userActions = accessText(row, "div", ""); userActions.className = "buttons";
    accessButton(userActions, "save", "Save access", `Save access for ${user.username}`, () => manageAccess({action:"update_user", username:user.username, role:select.value, enabled:enabled.checked}));
    const resetLabel = accessText(row, "label", "Reset password");
    const password = document.createElement("input"); password.type = "password"; password.autocomplete = "new-password";
    password.minLength = 12; password.maxLength = 1024; resetLabel.append(password);
    accessButton(row, "key", "Set new password", `Set new password for ${user.username}`, async () => {
      await manageAccess({action:"reset_password", username:user.username, password:password.value}); password.value = "";
    });
  }
  const permissions = document.querySelector("#role-permissions"); permissions.replaceChildren();
  accessText(permissions, "legend", "Allowed actions");
  for (const [key, text] of Object.entries(data.permissions)) {
    if (key === "access") continue;
    const label = accessText(permissions, "label", text + " "); const box = document.createElement("input");
    box.type = "checkbox"; box.value = key; box.checked = key === "read"; box.disabled = key === "read"; label.append(box);
  }
  document.querySelector("#role-id").value = ""; document.querySelector("#role-name").value = "";
  document.querySelector("#role-editor-heading").textContent = "Create a role";
  const roles = document.querySelector("#access-roles"); roles.replaceChildren();
  for (const role of data.roles) {
    const row = accessText(roles, "div", ""); row.className = "card";
    accessText(row, "h3", role.name); accessText(row, "p", role.permissions.map(key => data.permissions[key]).join("; "));
    if (role.id === "administrator") continue;
    const actions = accessText(row, "div", ""); actions.className = "buttons";
    accessButton(actions, "pencil", "Edit role", `Edit role ${role.name}`, async () => {
      document.querySelector("#role-id").value = role.id; document.querySelector("#role-name").value = role.name;
      document.querySelector("#role-editor-heading").textContent = "Edit role";
      for (const box of permissions.querySelectorAll("input")) box.checked = role.permissions.includes(box.value);
      document.querySelector("#role-name").focus();
    });
    accessButton(actions, "trash", "Delete role", `Delete role ${role.name}`, async () => {
      if (confirm(`Delete role "${role.name}"? Assigned users must be moved to another role first.`)) await manageAccess({action:"delete_role", role:role.id});
    });
  }
}
async function loadAccess() {renderAccess(await accessRequest("/api/access"));}
document.addEventListener("DOMContentLoaded", () => {
  document.querySelector("#create-user-form").addEventListener("submit", async event => {
    event.preventDefault();
    try {
      await manageAccess({action:"create_user", username:document.querySelector("#new-username").value,
        password:document.querySelector("#new-user-password").value, role:document.querySelector("#new-user-role").value});
      event.target.reset();
    } catch (error) {document.querySelector("#access-status").textContent = error.message;}
  });
  document.querySelector("#role-form").addEventListener("submit", async event => {
    event.preventDefault();
    const id = document.querySelector("#role-id").value;
    const payload = {action:id ? "update_role" : "create_role", name:document.querySelector("#role-name").value,
      permissions:[...document.querySelectorAll("#role-permissions input:checked")].map(box => box.value)};
    if (id) payload.role = id;
    try {await manageAccess(payload);} catch (error) {document.querySelector("#access-status").textContent = error.message;}
  });
  document.querySelector("#new-role").addEventListener("click", () => loadAccess().catch(error => {document.querySelector("#access-status").textContent = error.message;}));
  const dialog = document.querySelector("#password-dialog");
  const clearPasswords = () => {document.querySelector("#password-form").reset(); document.querySelector("#password-status").textContent = "";};
  dialog.addEventListener("close", clearPasswords);
  document.querySelector("#password-close").addEventListener("click", () => dialog.close());
  document.querySelector("#password-form").addEventListener("submit", async event => {
    event.preventDefault();
    const password = document.querySelector("#new-password").value;
    if (password !== document.querySelector("#confirm-password").value) {document.querySelector("#password-status").textContent = "New passwords do not match."; return;}
    try {
      await accessRequest("/api/password", {current_password:document.querySelector("#current-password").value, new_password:password});
      clearPasswords(); sessionStorage.removeItem(archiveSessionKey); location.replace("/");
    } catch (error) {document.querySelector("#password-status").textContent = error.message;}
  });
});
</script>"""
