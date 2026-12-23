function showSelected() {
  const pair = reports[selectedIndex];
  const name = pair && (viewMode === "warp" ? pair.warp : viewMode === "points" ? pair.control || pair.overlay : pair.overlay);
  const display = Boolean(pair?.verified && name && pair.has_overlay !== false);
  $("pairTitle").textContent = pair ? `Frames ${pair.i + 1} and ${pair.j + 1}` : "Overlap";
  $("viewerImg").hidden = !display;
  $("viewerEmpty").hidden = display;
  $("viewerEmpty").textContent = !pair ? "No pairs match this filter. Include unverified pairs to inspect them." :
    pair.verified ? "This pair has no saved overlay. Inspect it in the control-point editor." :
    "This pair could not be verified. Check the frame order or add matching control points.";
  const count = pair?.visible_labels ? `${pair.visible_labels} shown. ` : "";
  $("viewHint").textContent = display && pair.refined ?
    "Original alignment. Open Control points to inspect the refined matches." : display ? {
    points: `${count}Matching numbers identify the same feature in both frames.`,
    matches: "Green: RANSAC inliers. Red: rejected matches.",
    warp: "The right frame is warped onto the left frame.",
  }[viewMode] : pair?.status || "";
  for (const mode of ["matches", "points", "warp"]) {
    $(mode + "Mode").setAttribute("aria-pressed", String(viewMode === mode));
  }
  if (display) setImage($("viewerImg"), name);
  else $("viewerImg").removeAttribute("src");
}
function selectPair(index) {
  const changed = selectedIndex !== index;
  selectedIndex = index;
  for (const button of $("pairList").children) {
    const chosen = button.id === "pair-" + index;
    button.classList.toggle("selected", chosen);
    button.setAttribute("aria-pressed", String(chosen));
  }
  showSelected();
  if (changed) fitImage($("viewerImg"));
  selectSource(activeSource);
  const r = reports[index];
  const table = $("pairTable");
  table.hidden = !r;
  if (!r) return;
  const rows = [
    ["Pair", `${r.i + 1}–${r.j + 1}`], ["Status", r.status],
    ["Keypoints", `${r.keypoints_i ?? "—"} / ${r.keypoints_j ?? "—"}`], ["Raw KNN", `${r.raw_i ?? "—"} / ${r.raw_j ?? "—"}`],
    ["After Lowe", `${r.lowe_i ?? "—"} / ${r.lowe_j ?? "—"}`], ["Mutual", r.mutual],
    ["RANSAC inliers", r.inliers], ["Confidence", Number(r.confidence || 0).toFixed(2)],
  ];
  table.replaceChildren();
  for (const [label, value] of rows) {
    const row = table.insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = label;
    row.append(heading);
    row.insertCell().textContent = value ?? "—";
  }
}
function renderPairs(data, selected = reports[selectedIndex]) {
  reports = data.pairs || [];
  $("verified").textContent = `${data.verified || 0} / ${reports.length}`;
  $("best").textContent = data.best_inliers ?? "—";
  $("kept").textContent = data.kept_images ? `${data.kept_images.length} / ${data.images}` : "—";
  $("pairList").replaceChildren();
  const visible = [];
  reports.forEach((r, i) => {
    if (!r.verified && !r.manual_points && !$("showRejected").checked) return;
    visible.push(i);
    const button = document.createElement("button");
    button.id = "pair-" + i;
    button.className = r.verified ? "pair" : "pair bad";
    button.title = `${r.status} · ${r.inliers} inliers`;
    const number = document.createElement("small");
    number.textContent = r.inliers;
    button.append(`${r.i + 1}–${r.j + 1}`, number);
    button.onclick = () => selectPair(i);
    $("pairList").append(button);
  });
  const match = visible.find(i => reports[i].i === selected?.i && reports[i].j === selected?.j);
  selectPair(match ?? visible.find(i => reports[i].verified) ?? visible[0] ?? -1);
}
$("showRejected").onchange = () => renderPairs(lastState);
for (const mode of ["matches", "points", "warp"]) {
  $(mode + "Mode").onclick = $(mode + "Menu").onclick = () => {
    viewMode = mode;
    showView("alignment");
    showSelected();
    fitImage($("viewerImg"));
  };
}
function drawPanorama() {
  const overlay = Boolean(showPanoramaOverlay && panoramaOverlay);
  const img = $("panoImg");
  $("panoMapToggle").setAttribute("aria-pressed", String(overlay));
  $("mapHint").hidden = !overlay;
  $("panoEmpty").hidden = Boolean(panoramaBase);
  img.hidden = !panoramaBase || !$("sphereWrap").hidden;
  setImage(img, overlay ? panoramaOverlay : panoramaBase, lastState.preview_generation);
}
function setPanoMapVisible(on) {
  showPanoramaOverlay = on;
  drawPanorama();
}
$("panoMapToggle").onclick = () => setPanoMapVisible(!showPanoramaOverlay);
$("panoImg").onload = () => {
  sphere.source = null;
  if (!$("sphereWrap").hidden) sphereDraw();
};
function renderPanorama(data) {
  const current = Boolean(data.panorama && data.panorama_stage !== "stale" && !data.provisional);
  panoramaBase = current ? data.panorama : (data.completed_panorama || data.panorama || "");
  panoramaOverlay = current ? (data.panorama_overlay || "") : "";
  if (!panoramaOverlay) showPanoramaOverlay = false;
  const dims = current ? data.panorama_size : (data.completed_panorama_size || data.panorama_size);
  const full = current ? data.full_resolution : (data.completed_full_resolution ?? data.full_resolution);
  $("panoSize").textContent = dims
    ? `${dims[0]} × ${dims[1]} px · ${full ? "Full resolution" : "Preview"}` : "";
  $("patchCount").textContent = data.patch_count || 0;
  const report = data.optimizer;
  $("optimizer").textContent = report ?
    `${Number(report.rms_before).toFixed(2)} → ${Number(report.rms_after).toFixed(2)} px` : "—";
  drawPanorama();
}
function renderWarnings(data) {
  const messages = [];
  if (data.recovery_error) messages.push(data.recovery_error);
  if (data.unreadable?.length) messages.push(`Skipped unreadable files: ${data.unreadable.join(", ")}.`);
  if (data.panorama_stage === "stale" && data.panorama) messages.push("The panorama shows the previous stitch. Stitch again to apply edits.");
  if (data.provisional && !livePreviewQueued) messages.push("Temporary colour preview. Stitch again before exporting.");
  if (data.alignment_warning) messages.push(data.alignment_warning);
  if (!data.panorama && data.rejected_images?.length) {
    messages.push(`Check the overlaps for frames ${data.rejected_images.map(i => i + 1).join(", ")}.`);
  }
  if (data.pairs?.length && !data.can_preview) messages.push("No usable alignment. Check the layout, frame order and control points.");
  $("warningBar").hidden = messages.length === 0;
  $("warningText").textContent = messages[0] || "";
  $("warningText").title = messages.join("\n");
  $("warningDetails").onclick = () => dialog("Check this capture", messages.join("\n\n"));
}
