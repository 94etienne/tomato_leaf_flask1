"use strict";
const $ = id => document.getElementById(id);
const classLabels = {early_blight:"Early blight", healthy:"Healthy", late_blight:"Late blight", leaf_mold:"Leaf mold"};
const descriptions = {
  early_blight:"The model found features associated with early blight.",
  healthy:"The model found features associated with a healthy leaf.",
  late_blight:"The model found features associated with late blight.",
  leaf_mold:"The model found features associated with leaf mold."
};
const maxSize = 8 * 1024 * 1024;
let file = null;
let previewURL = null;
let activeRequest = null;
let actionVersion = 0;

function formatSize(bytes) {
  return bytes >= 1024*1024 ? (bytes/(1024*1024)).toFixed(1)+" MB" : Math.max(1, Math.round(bytes/1024))+" KB";
}
function state(name, badge, tone="neutral") {
  ["empty", "loading", "accepted", "rejected"].forEach(s => {
    $(s+"-result").hidden = s !== name;
  });
  const b = $("result-badge");
  b.textContent = badge;
  b.className = "result-badge "+tone;
}
function clearResult() {
  state("empty","Awaiting image");
  $("probability-list").replaceChildren();
  $("predicted-class").textContent = "";
  $("confidence").textContent = "";
  $("explanation-section").hidden = true;
  $("heatmap").removeAttribute("src");
  $("original-explanation").removeAttribute("src");
  $("explanation-warning").hidden = true;
}
function setBusy(busy) {
  $("analyze-button").disabled = busy || !file;
  $("analyze-label").textContent = busy ? "Analyzing…" : "Analyze leaf";
  $("analyze-icon").textContent = busy ? "…" : "→";
  $("explain").disabled = busy;
  $("reset-button").disabled = !file && !busy;
}
function cancelRequest() {
  if (activeRequest) activeRequest.abort();
  activeRequest = null;
  actionVersion++;
}
function removeFile() {
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null; file = null;
  $("preview").removeAttribute("src");
  $("file-input").value = "";
  $("preview-container").hidden = true;
  $("upload-placeholder").hidden = false;
  setBusy(false);
}
function reject(message, error=false) {
  // Clear any previously accepted result so rejected files never inherit old predictions.
  clearResult();
  $("reject-title").textContent = error ? "Analysis unavailable" : "Image not accepted";
  $("reject-message").textContent = message;
  state("rejected",error ? "Unavailable" : "Ignored","bad");
}
function selectFile(next) {
  cancelRequest(); removeFile(); clearResult();
  $("input-message").textContent = "";
  if (!next) return;
  const imageExt = /\.(jpe?g|png|webp)$/i.test(next.name);
  if ((!next.type.startsWith("image/") && !imageExt) ||
      (next.type && !["image/jpeg","image/png","image/webp"].includes(next.type) && !imageExt)) {
    reject("Choose a JPG, PNG or WebP photo.");
    return;
  }
  if (next.size === 0 || next.size > maxSize) {
    reject("Choose a non-empty image smaller than 8 MB.");
    return;
  }
  file = next;
  previewURL = URL.createObjectURL(next);
  $("preview").src = previewURL;
  $("filename").textContent = next.name;
  $("filesize").textContent = formatSize(next.size);
  $("preview-container").hidden = false;
  $("upload-placeholder").hidden = true;
  setBusy(false);
  // Decode failure is also checked by the server, not just file extension.
  $("preview").onerror = () => {
    if (file === next) $("input-message").textContent = "Preview is unavailable. The server will verify the file before analysis.";
  };
}
function showAccepted(data) {
  const label = classLabels[data.class];
  if (!label || !data.probabilities || typeof data.confidence !== "number") {
    reject("The server returned an invalid prediction.", true); return;
  }
  const banner = $("prediction-banner");
  banner.className = "prediction-banner"+(data.class === "healthy" ? " healthy" : "");
  $("predicted-class").textContent = label;
  $("prediction-description").textContent = descriptions[data.class];
  $("confidence").textContent = (data.confidence*100).toFixed(1)+"%";
  const list = $("probability-list");
  list.replaceChildren();
  Object.entries(classLabels).forEach(([key,name]) => {
    const v = Math.max(0,Math.min(1,Number(data.probabilities[key]) || 0));
    const row = document.createElement("div");
    row.className = "probability-row"+(key === data.class ? " top" : "");
    const labelEl = document.createElement("span"); labelEl.textContent = name;
    const bar = document.createElement("progress"); bar.max=1; bar.value=v;
    bar.setAttribute("aria-label",name+" model probability");
    const value = document.createElement("strong"); value.textContent=(v*100).toFixed(1)+"%";
    row.append(labelEl,bar,value); list.append(row);
  });
  if (typeof data.gradcam === "string" && data.gradcam.startsWith("data:image/png;base64,")) {
    $("original-explanation").src = previewURL;
    $("heatmap").src = data.gradcam;
    $("explanation-section").hidden = false;
  } else {
    $("explanation-section").hidden = true;
  }
  if (data.explanation_warning) {
    $("explanation-warning").textContent = data.explanation_warning;
    $("explanation-warning").hidden = false;
  }
  state("accepted","Input screened","good");
}
async function analyze() {
  if (!file) return;
  cancelRequest();
  const version = actionVersion;
  activeRequest = new AbortController();
  const controller = activeRequest;
  clearResult();
  $("input-message").textContent = "";
  state("loading","Processing","busy");
  setBusy(true);
  const form = new FormData();
  form.append("image",file);
  form.append("explain",String($("explain").checked));
  try {
    const response = await fetch("/api/predict",{method:"POST",body:form,signal:controller.signal});
    // Render may return an HTML gateway error if an inference worker dies.
    // Do not mistake failure to parse that response for a connection failure.
    let data;
    try { data = await response.json(); }
    catch (error) {
      if (version !== actionVersion) return;
      if (error.name === "AbortError") throw error;
      reject("The server returned HTTP " + response.status +
             " without a valid analysis response. Check the Render runtime logs and retry.", true);
      return;
    }
    if (version !== actionVersion) return;
    if (response.ok && data.status === "accepted") showAccepted(data);
    else reject(data.message || "The input could not be analyzed.", data.status === "error" || response.status >= 500);
  } catch(error) {
    if (error.name !== "AbortError" && version === actionVersion) reject("Cannot reach the analysis server. Check the Render runtime logs and retry.", true);
  } finally {
    if (version === actionVersion) { activeRequest=null; setBusy(false); }
  }
}
$("choose-file").addEventListener("click",()=> $("file-input").click());
$("change-file").addEventListener("click",()=> $("file-input").click());
$("file-input").addEventListener("change",event=> { const selected=event.target.files[0]; if(selected) selectFile(selected); });
$("reset-button").addEventListener("click",()=> {
  cancelRequest(); removeFile(); clearResult(); $("input-message").textContent="";
});
$("analyze-button").addEventListener("click",analyze);
const zone = $("drop-zone");
["dragenter","dragover"].forEach(event=>zone.addEventListener(event,e=>{e.preventDefault(); zone.classList.add("dragover");}));
["dragleave","drop"].forEach(event=>zone.addEventListener(event,e=>{e.preventDefault(); zone.classList.remove("dragover");}));
zone.addEventListener("drop",e=>{
  if(e.dataTransfer.files.length === 1) selectFile(e.dataTransfer.files[0]);
  else { cancelRequest(); removeFile(); reject("Drop exactly one image."); }
});
document.querySelectorAll(".sample-card").forEach(button=>button.addEventListener("click",async()=>{
  cancelRequest();
  const version=actionVersion;
  const key=button.dataset.sample;
  try {
    const response=await fetch("/static/samples/"+key+".jpg");
    if(!response.ok) throw new Error("Example unavailable");
    const blob=await response.blob();
    if(version===actionVersion) selectFile(new File([blob],key+"_example.jpg",{type:"image/jpeg"}));
  } catch(e) {
    if(version===actionVersion) {removeFile(); reject("Example image could not be loaded.",true);}
  }
}));
async function init() {
  try {
    const [health,model] = await Promise.all([fetch("/api/health"),fetch("/api/model")]);
    if (!health.ok || !model.ok) throw new Error("API unavailable");
    const info = await model.json();
    $("api-status").className="api-status online";
    $("api-status").lastChild.textContent=" API online";
    if(Number.isFinite(info.test_metrics?.accuracy)) {
      $("test-accuracy").textContent=(info.test_metrics.accuracy*100).toFixed(1)+"%";
      $("test-count").textContent=info.test_images+" test images · "+info.architecture;
    }
  } catch(e) {
    $("api-status").className="api-status offline";
    $("api-status").lastChild.textContent=" API unavailable";
  }
}
init();
