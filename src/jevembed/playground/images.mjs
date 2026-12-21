// Shared by Playground and Compare; limits come from the selected backends.
export function imageCapabilityState(model) {
  if (model?.input_capabilities_status === "unavailable") return "unknown";
  return model?.input_capabilities?.images ? "supported" : "unsupported";
}

export function canUploadImages(models) {
  const states = models.map(imageCapabilityState);
  return states.length > 0 && states.every(state => state !== "unsupported");
}

export function initImageUpload({onChange, onBusy}) {
  const $ = id => document.getElementById(id);
  const section = $("image-upload"), input = $("image-files"), drop = $("image-drop");
  const browse = $("image-browse"), clear = $("image-clear"), previews = $("image-previews");
  const message = $("image-message"), count = $("image-count"), hint = $("image-hint");
  let entries = [], models = [], selected = [], busy = false, locked = false, generation = 0;
  let maxBody = 2 * 1024 * 1024;
  const supported = () => selected.map(id => models.find(m => m.id === id)).filter(Boolean);
  const caps = () => supported().map(m => m.input_capabilities || {});
  const capabilityUnknown = () => supported().filter(m => imageCapabilityState(m) === "unknown");
  const canChooseImages = () => canUploadImages(supported());
  const maxImages = () => Math.min(10, ...caps().filter(c => c.images).map(c => c.max_images || 1));
  const imageLimit = () => maxImages() === 1 ? "1 image" : `${maxImages()} images`;
  const maxBytes = () => Math.min(10 * 1024 * 1024, ...caps().filter(c => c.images).map(c => c.max_image_bytes || 10 * 1024 * 1024));
  const types = () => ["image/png", "image/jpeg", "image/webp"].filter(type =>
    caps().filter(c => c.images).every(c => (c.image_mime_types || []).includes(type)));
  function incompatibility() {
    const unsupported = supported().filter(m => imageCapabilityState(m) === "unsupported");
    return unsupported.length ? `Images are not supported by ${unsupported.map(m => m.id).join(", ")}. Choose image-capable models or clear images.` : "";
  }
  function notice(text, error = false) {
    message.textContent = text;
    message.classList.toggle("error", error);
  }
  function render() {
    section.hidden = !entries.length && !canChooseImages();
    count.textContent = entries.length ? `${entries.length} / ${maxImages()}` : "";
    hint.textContent = `${types().map(type => type.split("/")[1].toUpperCase()).join(", ")} · up to ${imageLimit()} · ${(maxBody / 1024 / 1024).toFixed(1)} MiB total request`;
    input.accept = types().join(",");
    input.multiple = maxImages() > 1;
    clear.hidden = !entries.length;
    browse.disabled = locked || busy || !canChooseImages();
    clear.disabled = locked || busy;
    drop.classList.toggle("is-disabled", locked || busy || !canChooseImages());
    previews.replaceChildren(...entries.map((entry, index) => {
      const item = document.createElement("li");
      const img = document.createElement("img"); img.src = entry.dataUrl; img.alt = entry.name;
      const label = document.createElement("span"); label.textContent = `${index + 1}. ${entry.name}`; label.title = entry.name;
      const remove = document.createElement("button"); remove.type = "button"; remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove image ${index + 1}: ${entry.name}`); remove.disabled = locked || busy;
      remove.addEventListener("click", () => { entries.splice(index, 1); notice(""); render(); onChange(); });
      item.append(img, label, remove); return item;
    }));
    const problem = entries.length && (incompatibility() || (entries.length > maxImages() ? `The selected models accept at most ${imageLimit()}. Remove some images to continue.` : ""));
    if (problem) notice(problem, true);
    else if (capabilityUnknown().length && !busy) notice(`Image support is temporarily unknown for ${capabilityUnknown().map(model => model.id).join(", ")}. Refresh model status when the service is back online.`);
  }
  async function addFiles(files) {
    if (locked || busy) return;
    const incoming = [...files];
    if (!incoming.length) return;
    if (!canChooseImages()) { notice("Choose an image-capable model first.", true); return; }
    const sequence = ++generation;
    busy = true; onBusy(true); notice("Reading images…"); render();
    try {
      if (entries.length + incoming.length > maxImages()) throw Error(`You can attach up to ${imageLimit()}. No files were added.`);
      const accepted = types();
      const loaded = [];
      for (const file of incoming) {
        if (!accepted.includes(file.type)) throw Error(`${file.name}: choose a PNG, JPEG or WebP image.`);
        if (!file.size || file.size > maxBytes()) throw Error(`${file.name}: image is empty or exceeds the model's file size limit.`);
        if (file.size * 4 / 3 > maxBody) throw Error(`${file.name}: too large for this service. Use a smaller image.`);
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader(); reader.onload = () => resolve(reader.result);
          reader.onerror = () => reject(Error(`Could not read ${file.name}.`)); reader.readAsDataURL(file);
        });
        await new Promise((resolve, reject) => {
          const image = new Image(); image.onload = resolve; image.onerror = () => reject(Error(`${file.name}: invalid image.`)); image.src = dataUrl;
        });
        loaded.push({name: file.name, dataUrl});
      }
      if (sequence !== generation) return;
      if (new Blob([JSON.stringify([...entries, ...loaded].map(e => e.dataUrl))]).size > maxBody - 1024)
        throw Error("The selected images exceed the request size limit. Use fewer or smaller images.");
      entries = [...entries, ...loaded]; notice("Images are sent in the numbered order below."); onChange();
    } catch (error) { if (sequence === generation) notice(error.message, true); }
    finally { if (sequence === generation) { busy = false; input.value = ""; onBusy(false); render(); } }
  }
  browse.addEventListener("click", () => input.click());
  input.addEventListener("change", () => addFiles(input.files));
  clear.addEventListener("click", () => { entries = []; notice(""); render(); onChange(); });
  for (const event of ["dragenter", "dragover"]) drop.addEventListener(event, e => { e.preventDefault(); if (!locked && !busy) drop.classList.add("is-dragover"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("is-dragover"));
  drop.addEventListener("drop", e => { e.preventDefault(); drop.classList.remove("is-dragover"); addFiles(e.dataTransfer.files); });
  return {
    get images() { return entries.map(e => e.dataUrl); },
    snapshot() { return entries.map(e => ({...e})); },
    restore(value = []) { generation++; busy = false; entries = value.map(e => ({...e})); input.value = ""; notice(""); onBusy(false); render(); },
    configure(available, ids, maximum = maxBody) { models = available; selected = ids.filter(Boolean); maxBody = maximum; notice(""); render(); },
    setLocked(value) { locked = value; render(); },
    validate(request) {
      if (busy) throw Error("Wait for the images to finish loading.");
      if (entries.length) {
        if (incompatibility()) throw Error(incompatibility());
        if (entries.length > maxImages()) throw Error(`The selected models accept at most ${imageLimit()}.`);
        if (entries.some(e => (e.dataUrl.length - e.dataUrl.indexOf(",") - 1) * 3 / 4 > maxBytes() + 2))
          throw Error("One of the images exceeds the selected model's file size limit. Remove it or choose a smaller image.");
        if (entries.some(e => !types().some(type => e.dataUrl.startsWith(`data:${type};base64,`))))
          throw Error("One of the selected image formats is unsupported by this model.");
      }
      if (new Blob([JSON.stringify(request)]).size > maxBody) throw Error("Request is too large. Use fewer/smaller images or shorten the text.");
    },
  };
}
