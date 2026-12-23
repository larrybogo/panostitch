// ---- update check ---------------------------------------------------------
const UPDATE_FOLDER_KEY = "panostitch.updateFolder";
function rememberedUpdateFolder() {
  try { return localStorage.getItem(UPDATE_FOLDER_KEY) || ""; }
  catch (error) { return ""; }
}
function rememberUpdateFolder(folder) {
  try { localStorage.setItem(UPDATE_FOLDER_KEY, folder); } catch (error) { /* private mode */ }
}
let updateLatest = null;
function setUpdateResult(summary, command, latest) {
  updateLatest = latest || null;
  $("updateSummary").textContent = summary;
  $("updateCommand").textContent = command || "";
  $("updateCommand").hidden = !command;
  $("updateCopy").hidden = !command;
  if ($("updateInstall")) $("updateInstall").hidden = !updateLatest;
}
async function installUpdate() {
  if (!updateLatest) return;
  const requested = updateLatest;
  $("updateInstall").disabled = true;
  setUpdateResult(`Installing ${updateLatest.version}… a password dialog may appear.`, "");
  try {
    const response = await fetch("/api/update-install", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({package: requested})});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const failure = new Error(data.error || "The update could not be installed.");
      failure.command = data.command || "";
      throw failure;
    }
    setUpdateResult(data.message || "Installed. Quit and reopen Panostitch to use it.", "");
  } catch (error) {
    // Keep the exact terminal command visible and copyable when the
    // graphical installer cannot complete.
    setUpdateResult(error.message || "The update could not be installed.",
                    error.command || "", error.command ? requested : null);
  } finally {
    $("updateInstall").disabled = false;
  }
}
async function fetchUpdateCheck(folder) {
  const response = await fetch("/api/update-check?folder=" + encodeURIComponent(folder || ""));
  const data = await response.json().catch(() => ({}));
  if (!response.ok || (data.error && !data.needs_folder)) {
    throw new Error(data.error || "Could not check for updates.");
  }
  return data;
}
async function checkForUpdates(pickFolder = false) {
  $("checkUpdates").disabled = true;
  $("updateFolder").disabled = true;
  $("updatePanel").hidden = false;
  setUpdateResult("Checking the build folder…", "");
  try {
    let folder = rememberedUpdateFolder();
    let data = null;
    if (!pickFolder) {
      // The server remembers the folder from an earlier run, so the dialog is
      // only needed the first time.
      data = await fetchUpdateCheck(folder);
    }
    if (pickFolder || !data || data.needs_folder || data.error) {
      const start = (data && data.folder) || folder;
      folder = await choosePath("choose-folder", start || "");
      $("updatePanel").hidden = false;
      if (!folder) return setUpdateResult("No build folder selected.", "");
      data = await fetchUpdateCheck(folder);
    }
    if (data.folder) rememberUpdateFolder(data.folder);
    if (data.newer && data.latest) {
      setUpdateResult(`Panostitch ${data.latest.version} is ready in ${data.folder}. You are running ${data.current}.`, data.command, data.latest);
    } else if (data.latest) {
      setUpdateResult(`Up to date: ${data.current}. The newest package in ${data.folder} is ${data.latest.version}.`, "");
    } else {
      setUpdateResult(`No panostitch_*.deb package was found in ${data.folder}.`, "");
    }
  } catch (error) {
    setUpdateResult(error.message || "Could not check for updates.", "");
  } finally {
    $("checkUpdates").disabled = false;
    $("updateFolder").disabled = false;
  }
}
if ($("updateInstall")) {
  $("updateInstall").onclick = installUpdate;
}
if ($("checkUpdates")) {
  $("checkUpdates").onclick = () => checkForUpdates(false);
  $("updateFolder").onclick = () => checkForUpdates(true);
  $("updateClose").onclick = () => { $("updatePanel").hidden = true; };
  $("updateCopy").onclick = async () => {
    const command = $("updateCommand").textContent;
    try {
      await navigator.clipboard.writeText(command);
      $("updateCopy").textContent = "Copied";
      setTimeout(() => { $("updateCopy").textContent = "Copy install command"; }, 1500);
    } catch (error) {
      $("updateSummary").textContent = "Select the command above and copy it by hand.";
    }
  };
}
