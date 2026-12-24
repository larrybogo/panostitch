// ---- update check ---------------------------------------------------------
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
async function fetchUpdateCheck() {
  const response = await fetch("/api/update-check");
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "Could not check GitHub for updates.");
  return data;
}
async function checkForUpdates() {
  $("checkUpdates").disabled = true;
  $("updatePanel").hidden = false;
  setUpdateResult("Checking GitHub for the latest release…", "");
  try {
    const data = await fetchUpdateCheck();
    if (data.error && !data.latest) throw new Error(data.error);
    if (data.newer && data.latest) {
      setUpdateResult(`Panostitch ${data.latest.version} is ready on GitHub. You are running ${data.current}.`, data.command, data.latest);
    } else if (data.latest) {
      setUpdateResult(`Up to date: ${data.current}. The latest GitHub release is ${data.latest.version}.`, "");
    } else {
      setUpdateResult("No released package was found on GitHub.", "");
    }
  } catch (error) {
    setUpdateResult(error.message || "Could not check GitHub for updates.", "");
  } finally {
    $("checkUpdates").disabled = false;
  }
}
if ($("updateInstall")) {
  $("updateInstall").onclick = installUpdate;
}
if ($("checkUpdates")) {
  $("checkUpdates").onclick = checkForUpdates;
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
