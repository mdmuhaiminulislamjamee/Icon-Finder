// State and interaction regressions for the editor, without an external browser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "dashboard/static/app.js"), "utf8");

function editor() {
  const nodes = new Map();
  const drawing = new Proxy({measureText: () => ({width: 100})}, {
    get: (target, key) => key in target ? target[key] : () => {},
  });
  function element(id) {
    if (!nodes.has(id)) nodes.set(id, {
      value: id.startsWith("filter-") && id !== "filter-search" ? "all" : "",
      textContent: "", innerHTML: "", disabled: false, options: [], width: 100, height: 200,
      clientWidth: 100, clientHeight: 200,
      classList: {add() {}, remove() {}, toggle() {}}, style: {},
      listeners: {}, querySelectorAll: () => [],
      addEventListener(name, callback) {this.listeners[name] = callback;}, getContext: () => drawing,
      getBoundingClientRect: () => ({left: 0, top: 0, width: 100, height: 200}),
      add(option) {this.options.push(option);}, replaceChildren(...items) {this.options = items;},
    });
    return nodes.get(id);
  }
  const alerts = [];
  const context = vm.createContext({
    console, document: {addEventListener() {}, getElementById: element},
    window: {addEventListener() {}},
    Image: class {
      constructor() {this.complete = true; this.naturalWidth = 100; this.naturalHeight = 200;}
      set src(value) {this.url = value; this.onload?.();}
    },
    Option: class {constructor(text, value) {this.text = text; this.value = value;}},
    setTimeout: (callback) => {callback(); return 1;}, clearTimeout() {},
    setInterval() {}, clearInterval() {},
    alert: (message) => alerts.push(message), confirm: () => true,
    fetch: async () => ({ok: true, json: async () => []}),
  });
  const run = (code) => vm.runInContext(code, context);
  vm.runInContext(source, context);
  run('recordsDeviceKey = "unassigned";');
  run(`initCanvas(); allRecords = [{record_id:"sample", platform:"youtube", device:"tablet", content_format:"short_video", orientation:"portrait", curation_status:"raw", raw_annotations:[], effective_annotations:[{class:"save",xyxy:[10,20,40,60]},{class:"save",xyxy:[10,20,40,60]}], display_annotations:[{class:"save",xyxy:[10,20,40,60],source:"ios_xctest_accessibility"}], annotation_quality:{duplicates_removed:1}, image_url:"/sample.png"}]; openEditor("sample");`);
  element("draw-class-select").value = "save";
  return {context, run, element, alerts};
}

async function main() {
  let passed = 0;
  async function check(name, callback) {
    await callback();
    passed++;
    console.log(`PASS ${name}`);
  }
  await check("raw captures open in needs_review with a deduplicated display", () => {
    const e = editor();
    assert.equal(e.element("curation-status-select").value, "needs_review");
    assert.equal(e.run("currentAnnotations.length"), 1);
    assert.match(e.element("annotation-quality-message").textContent, /1 duplicate/);
  });
  await check("single and auto capture forward independent orientation and metadata", async () => {
    const e = editor();
    for (const [id, value] of Object.entries({"cap-platform":"youtube", "cap-device":"tablet",
      "cap-format":"full_video", "cap-state":"paused_controls_visible", "cap-orientation":"landscape_left",
      "cap-fullscreen":"false", "cap-theme":"dark", "cap-source":" https://www.youtube.com/watch?v=example "})) {
      e.element(id).value = value;
    }
    const calls = [];
    e.context.fetch = async (url, options) => {
      if (url === "/api/capture") calls.push(JSON.parse(options.body));
      return {ok:true, json:async () => url.startsWith("/api/records?") ? [] : ({success:false,message:"stop",log:"finished"})};
    };
    e.run("activeDevice={udid:'ipad'}; autoDeviceUdid='ipad';");
    await e.run("triggerSingleCapture()");
    e.run("isAutoCapturing=true");
    await e.run("runAutoCaptureIteration()");
    assert.equal(calls.length, 2);
    assert.deepEqual(calls[0], calls[1]);
    assert.equal(calls[0].capture_orientation, "landscape_left");
    assert.equal(calls[0].player_fullscreen, false);
    assert.equal(calls[0].capture_state, "paused_controls_visible");
    assert.equal(calls[0].content_url, "https://www.youtube.com/watch?v=example");
    assert.equal(calls[0].theme, "dark");
    assert.equal(calls[0].udid, "ipad");
  });
  await check("default details leave orientation and fullscreen inference to the runner", () => {
    const e = editor();
    const request = JSON.parse(e.run("JSON.stringify(captureRequest('ipad'))"));
    assert.equal(request.capture_orientation, null);
    assert.equal(request.player_fullscreen, null);
    assert.equal(request.theme, null);
    assert.equal(request.content_url, null);
  });
  await check("gallery displays native fullscreen labels independently from playback state", () => {
    const e = editor();
    e.run(`allRecords[0].capture_state='paused_controls_visible'; allRecords[0].player_fullscreen='false'; allRecords[0].theme='light'; renderGallery();`);
    assert.match(e.element("gallery-grid").innerHTML, /Full Screen Off/);
    assert.match(e.element("gallery-grid").innerHTML, />Light</);
    e.run("allRecords[0].capture_state='fullscreen_on'; renderGallery();");
    assert.match(e.element("gallery-grid").innerHTML, /Full Screen On/);
    assert.doesNotMatch(e.element("gallery-grid").innerHTML, /Full Screen Off/);
  });
  await check("autoplay shows both states without changing the annotation class", () => {
    for (const state of ["on", "off"]) {
      const e = editor();
      e.run(`currentProposals = [{class:"autoplay",xyxy:[55,5,81,25],autoplay_state:${JSON.stringify(state)}}]; renderSuggestions();`);
      assert.ok(e.element("suggestion-list").innerHTML.includes(`autoplay (${state})`));
      e.run("reviewSuggestion(0,true)");
      assert.ok(e.element("annotation-list").innerHTML.includes(`autoplay (${state})`));
      assert.equal(e.run("currentAnnotations.at(-1).class"), "autoplay");
    }
  });
  await check("drawing ignores duplicate boxes and resets approved status", () => {
    const e = editor();
    e.element("curation-status-select").value = "approved";
    e.run("onMouseDown({button:0,clientX:60,clientY:20}); onMouseUp({clientX:90,clientY:60});");
    assert.equal(e.run("currentAnnotations.length"), 2);
    assert.equal(e.run("Object.hasOwn(currentAnnotations[1], 'interaction_xyxy')"), false);
    assert.equal(e.element("curation-status-select").value, "needs_review");
    e.run("onMouseDown({button:0,clientX:60,clientY:20}); onMouseUp({clientX:90,clientY:60});");
    assert.equal(e.run("currentAnnotations.length"), 2);
  });
  await check("an existing box can be relabelled and resized", () => {
    const e = editor();
    e.run("editAnnotation(0)");
    e.element("draw-class-select").value = "share";
    e.element("box-x1").value = "15";
    e.element("box-x2").value = "45";
    e.run("applyBoxChanges()");
    assert.equal(e.run("currentAnnotations[0].class"), "share");
    assert.equal(e.run("currentAnnotations[0].xyxy.join(',')"), "15,20,45,60");
  });
  await check("accepted suggestions become reviewed boxes and rejections stay out", () => {
    const e = editor();
    e.run(`currentProposals=[{class:"like",xyxy:[60,70,90,100],proposal_id:"yes",review_required:true},{class:"pause",xyxy:[40,110,70,150],proposal_id:"no",review_required:true}]; proposalDecisions=currentProposals.map(p=>({...p,decision:"pending"})); reviewSuggestion(0,true); reviewSuggestion(0,false);`);
    assert.equal(e.run("currentAnnotations.length"), 2);
    assert.equal(e.run("currentAnnotations[1].review_required"), false);
    assert.equal(e.run("proposalDecisions.map(p=>p.decision).join(',')"), "accepted,rejected");
    assert.equal(e.run("currentProposals.length"), 0);
  });
  await check("pending saved suggestions reopen outside the annotation set", () => {
    const e = editor();
    e.run(`allRecords[0].proposal_review=[{class:"share",xyxy:[60,70,90,100],proposal_id:"pending",decision:"pending",review_required:true}]; openEditor("sample");`);
    assert.equal(e.run("currentProposals.length"), 1);
    assert.equal(e.run("currentAnnotations.length"), 1);
    assert.equal(e.run("currentProposals[0].class"), "share");
  });
  await check("native capture boxes require review and reopen from saved pending decisions", () => {
    const e = editor();
    e.run(`allRecords[0].display_annotations[0].review_required=true; openEditor("sample");`);
    assert.equal(e.run("currentAnnotations.length"), 0);
    assert.equal(e.run("currentProposals.length"), 1);
    assert.equal(e.run("currentProposals[0].proposal_kind"), "native_capture");
    e.run(`allRecords[0].display_annotations=[]; allRecords[0].proposal_review=proposalDecisions; openEditor("sample");`);
    assert.equal(e.run("currentProposals.length"), 1);
    assert.equal(e.run("currentAnnotations.length"), 0);
    e.run("reviewSuggestion(0,true)");
    assert.equal(e.run("currentAnnotations[0].review_required"), false);
    assert.equal(e.run("currentAnnotations[0].geometry_reviewed"), true);
  });
  await check("rejected native candidates stay rejected after reopening", () => {
    const e = editor();
    e.run(`allRecords[0].display_annotations[0].review_required=true; openEditor("sample"); reviewSuggestion(0,false); allRecords[0].proposal_review=proposalDecisions; openEditor("sample");`);
    assert.equal(e.run("currentAnnotations.length"), 0);
    assert.equal(e.run("currentProposals.length"), 0);
  });
  await check("opening a capture automatically recovers missing boxes without manual suggestion", async () => {
    const e = editor();
    const urls = [];
    e.context.fetch = async (url) => {
      urls.push(url);
      return {ok: true, json: async () => ({proposals:[{class:"volume_muted",xyxy:[60,70,90,100],proposal_id:"muted-auto",review_required:true}],warnings:[]})};
    };
    e.run(`allRecords[0].has_accessibility_snapshot=true; openEditor("sample");`);
    await new Promise(setImmediate);
    assert.deepEqual(urls, ["/api/detect/youtube/tablet/short_video/sample"]);
    assert.equal(e.run("currentProposals[0].class"), "volume_muted");
    assert.equal(e.run("currentAnnotations.length"), 1);
    assert.equal(e.run("proposalDecisions[0].decision"), "pending");
    assert.match(e.element("suggestion-message").textContent, /Recovered 1 additional/);
  });
  await check("automatic recovery preserves pending work and saved rejections", async () => {
    const e = editor();
    e.run(`allRecords[0].proposal_review=[{class:"like",xyxy:[60,70,90,100],proposal_id:"no",decision:"rejected"},{class:"share",xyxy:[60,110,90,140],proposal_id:"keep",decision:"pending"}];`);
    e.context.fetch = async () => ({ok:true,json:async()=>({proposals:[{class:"like",xyxy:[60,70,90,100],proposal_id:"no-again"}],warnings:[]})});
    e.run(`allRecords[0].has_accessibility_snapshot=true; openEditor("sample");`);
    await new Promise(setImmediate);
    assert.equal(e.run("currentProposals.map(p=>p.class).join(',')"), "share");
    assert.equal(e.run("proposalDecisions.map(p=>p.decision).join(',')"), "rejected,pending");
  });
  await check("ad recovery removes the stale fullscreen label and keeps the player and ad menus separate", async () => {
    const e = editor();
    e.run(`allRecords[0].display_annotations = [
      {class:"fullscreen",xyxy:[65,105,91,135],review_required:true},
      {class:"exit_fullscreen",xyxy:[65,105,91,135],review_required:true},
      {class:"more_options",xyxy:[22,110,26,124],review_required:true}
    ]; allRecords[0].has_accessibility_snapshot = true;`);
    e.context.fetch = async () => ({ok:true,json:async()=>({
      proposals: [
        {class:"exit_fullscreen",xyxy:[68,111,88,129],proposal_id:"exit",action:"replace_geometry",replaces:{class:"exit_fullscreen",xyxy:[65,105,91,135]}},
        {class:"more_options",xyxy:[83,6,89,24],proposal_id:"player-menu"},
        {class:"ad_more_options",xyxy:[20,108,28,126],proposal_id:"ad-menu"},
      ],
      superseded_proposals: [{class:"fullscreen",xyxy:[65,105,91,135]},{class:"more_options",xyxy:[22,110,26,124]}],
      warnings:[]
    })});
    e.run('openEditor("sample");');
    await new Promise(setImmediate);
    assert.equal(e.run("currentProposals.map(p=>p.class).join(',')"), "exit_fullscreen,more_options,ad_more_options");
    assert.equal(e.run("proposalDecisions.filter(p=>p.decision==='superseded').length"), 3);
    e.run("reviewSuggestion(0,true)");
    assert.equal(e.run("currentAnnotations.map(a=>a.class).join(',')"), "exit_fullscreen");
  });
  await check("automatic correction replaces an outdated pending box and Zoom isolates the new one", async () => {
    const e = editor();
    e.context.fetch = async () => ({ok:true,json:async()=>({proposals:[{
      class:"play",xyxy:[45,75,81,120],proposal_id:"corrected-play",action:"replace_geometry",
      replaces:{class:"play",xyxy:[29,54,92,109]},review_required:true
    }],warnings:[]})});
    e.run(`allRecords[0].display_annotations=[{class:"play",xyxy:[29,54,92,109],review_required:true}];
      allRecords[0].has_accessibility_snapshot=true; openEditor("sample");`);
    await new Promise(setImmediate);
    assert.equal(e.run("currentProposals.length"), 1);
    assert.equal(e.run("currentProposals[0].xyxy.join(',')"), "45,75,81,120");
    assert.equal(e.run("proposalDecisions.map(p=>p.decision).join(',')"), "superseded,pending");
    assert.equal(e.run("currentAnnotations.length"), 0);
    e.run("zoomToBox(0,true)");
    assert.equal(e.element("annotation-canvas").style.width, "200px");
    assert.equal(e.element("canvas-zoom-label").textContent, "play · 200%");
    e.run("reviewSuggestion(0,true); fitEditorImage();");
    assert.equal(e.run("currentAnnotations[0].xyxy.join(',')"), "45,75,81,120");
    assert.equal(e.element("annotation-canvas").style.width, "");
  });
  await check("empty automatic recovery leaves an approved capture clean", async () => {
    const e = editor();
    e.context.fetch = async () => ({ok:true,json:async()=>({proposals:[],warnings:[]})});
    e.run(`allRecords[0].curation_status="approved"; allRecords[0].has_accessibility_snapshot=true; openEditor("sample");`);
    await new Promise(setImmediate);
    assert.equal(e.run("editorDirty"), false);
    assert.equal(e.element("curation-status-select").value, "approved");
  });
  await check("a response cannot resurrect a native candidate accepted during automatic detection", async () => {
    const e = editor();
    let respond;
    e.context.fetch = () => new Promise(resolve => {respond=resolve;});
    e.run(`allRecords[0].display_annotations[0].review_required=true; allRecords[0].has_accessibility_snapshot=true; openEditor("sample"); reviewSuggestion(0,true);`);
    respond({ok:true,json:async()=>({proposals:[{class:"save",xyxy:[10,20,40,60],proposal_id:"same-save"}],warnings:[]})});
    await new Promise(setImmediate);
    assert.equal(e.run("currentProposals.length"), 0);
    assert.equal(e.run("currentAnnotations.length"), 1);
    assert.equal(e.run("proposalDecisions[0].decision"), "accepted");
  });
  await check("automatic results cannot attach to an editor closed while detection ran", async () => {
    const e = editor();
    let respond;
    e.context.fetch = () => new Promise(resolve => {respond=resolve;});
    e.run(`allRecords[0].has_accessibility_snapshot=true; openEditor("sample"); closeEditor(true);`);
    respond({ok:true,json:async()=>({proposals:[{class:"playhead",xyxy:[60,70,90,100]}],warnings:[]})});
    await new Promise(setImmediate);
    assert.equal(e.run("activeRecord"), null);
    assert.equal(e.run("currentProposals.length"), 0);
  });
  await check("refining preserves native candidates when no replacement is found", async () => {
    const e = editor();
    e.run(`allRecords[0].display_annotations[0].review_required=true; openEditor("sample");`);
    let input;
    e.context.fetch = async (url, options) => {
      input = JSON.parse(options.body);
      return {ok: true, json: async () => ({proposals: [], warnings: []})};
    };
    await e.run("refineIconBoxes()");
    assert.equal(input.annotations.length, 1);
    assert.equal(e.run("currentProposals.length"), 1);
    assert.equal(e.run("proposalDecisions[0].decision"), "pending");
  });
  await check("refining a pending native box accepts its replacement exactly once", async () => {
    const e = editor();
    e.run(`allRecords[0].display_annotations[0].review_required=true; openEditor("sample");`);
    e.context.fetch = async () => ({ok: true, json: async () => ({proposals: [{class:"save",xyxy:[15,25,35,50],action:"replace_geometry",replaces:{class:"save",xyxy:[10,20,40,60]},proposal_id:"native-refine"}], warnings: []})});
    await e.run("refineIconBoxes()");
    e.run("reviewSuggestion(1,true)");
    assert.equal(e.run("currentAnnotations.length"), 1);
    assert.equal(e.run("currentAnnotations[0].xyxy.join(',')"), "15,25,35,50");
    assert.equal(e.run("currentProposals.length"), 0);
    assert.equal(e.run("proposalDecisions.map(p=>p.decision).join(',')"), "superseded,accepted");
  });
  await check("auto capture stops on failure instead of repeatedly taking screenshots", async () => {
    const e = editor();
    e.context.fetch = async (url) => ({ok: true, json: async () => url.startsWith("/api/records?") ? [] : ({success:false,message:"No new capture was published",log:"run=1 fail=0"})});
    e.run("isAutoCapturing=true");
    await e.run("runAutoCaptureIteration()");
    assert.equal(e.run("isAutoCapturing"), false);
    assert.match(e.element("capture-status-title").textContent, /No new capture/);
    assert.equal(e.element("capture-log").textContent, "run=1 fail=0");
  });
  await check("icon refinement replaces the original tap box and keeps its provenance", () => {
    const e = editor();
    e.run(`currentProposals=[{class:"save",xyxy:[15,25,35,50],visual_xyxy:[15,25,35,50],interaction_xyxy:[10,20,40,60],action:"replace_geometry",replaces:{class:"save",xyxy:[10,20,40,60]},proposal_id:"refine",geometry_policy:"icon_only",review_required:true}]; proposalDecisions=currentProposals.map(p=>({...p,decision:"pending"})); reviewSuggestion(0,true);`);
    assert.equal(e.run("currentAnnotations.length"), 1);
    assert.equal(e.run("currentAnnotations[0].xyxy.join(',')"), "15,25,35,50");
    assert.equal(e.run("currentAnnotations[0].interaction_xyxy.join(',')"), "10,20,40,60");
    assert.equal(e.run("currentAnnotations[0].geometry_reviewed"), true);
  });
  await check("a stale refinement cannot replace a box changed while the request ran", () => {
    const e = editor();
    e.run(`currentAnnotations[0].xyxy=[11,20,40,60]; currentProposals=[{class:"save",xyxy:[15,25,35,50],action:"replace_geometry",replaces:{class:"save",xyxy:[10,20,40,60]},proposal_id:"refine"}]; reviewSuggestion(0,true);`);
    assert.match(e.alerts[0], /original box changed/);
    assert.equal(e.run("currentAnnotations[0].xyxy.join(',')"), "11,20,40,60");
    assert.equal(e.run("currentProposals.length"), 1);
  });
  await check("manual edits preserve tap regions and the Subscribe / Skip Ad policies", () => {
    const e = editor();
    e.run("editAnnotation(0)");
    e.element("draw-class-select").value = "skip_ad";
    e.run("applyBoxChanges()");
    assert.equal(e.run("currentAnnotations[0].geometry_policy"), "text_and_icon");
    assert.equal(e.run("currentAnnotations[0].interaction_xyxy.join(',')"), "10,20,40,60");
    e.element("draw-class-select").value = "subscribe";
    e.run("applyBoxChanges()");
    assert.equal(e.run("currentAnnotations[0].geometry_policy"), "visible_button");
  });
  await check("approval is blocked while suggestions remain pending", async () => {
    const e = editor();
    e.run(`currentProposals=[{class:"like",xyxy:[60,70,90,100]}];`);
    e.element("curation-status-select").value = "approved";
    await e.run("saveCuration()");
    assert.match(e.alerts[0], /remaining suggestions/);
    assert.equal(e.run("activeRecord.record_id"), "sample");
  });
  await check("regenerating suggestions supersedes old pending decisions", async () => {
    const e = editor();
    e.run(`proposalDecisions=[{proposal_id:"old",decision:"pending"}];`);
    e.context.fetch = async () => ({ok: true, json: async () => ({proposals: [{class: "like", xyxy: [60,70,90,100], proposal_id: "new"}], warnings: []})});
    await e.run("suggestAnnotations()");
    assert.equal(e.run("proposalDecisions[0].decision"), "superseded");
    assert.equal(e.run("proposalDecisions[1].decision"), "pending");
  });
  await check("late responses cannot attach suggestions to a closed editor", async () => {
    const e = editor();
    let respond;
    e.context.fetch = () => new Promise((resolve) => {respond = resolve;});
    const pending = e.run("suggestAnnotations()");
    e.run("closeEditor(true)");
    respond({ok: true, json: async () => ({proposals: [{class:"like",xyxy:[0,0,20,20]}], warnings: []})});
    await pending;
    assert.equal(e.run("activeRecord"), null);
    assert.equal(e.run("currentProposals.length"), 0);
  });
  await check("saving preserves review decisions and sends original pixel coordinates", async () => {
    const e = editor();
    const posts = [];
    e.context.fetch = async (url, options) => {
      if (options?.method === "POST") posts.push(JSON.parse(options.body));
      return {ok: true, json: async () => []};
    };
    e.run(`proposalDecisions=[{proposal_id:"checked",decision:"rejected"}];`);
    await e.run("saveCuration()");
    assert.deepEqual(posts[0].annotations[0].xyxy, [10,20,40,60]);
    assert.equal(posts[0].reviewed_proposals[0].decision, "rejected");
    assert.equal(posts[0].status, "needs_review");
    assert.equal(e.run("activeRecord"), null);
  });
  await check("gallery selection uses the current filter and can be cleared", () => {
    const e = editor();
    e.run(`setupEventListeners(); allRecords.push({...allRecords[0], record_id:"other", content_format:"full_video", capture_state:"fullscreen_on"}); renderGallery();`);
    assert.match(e.element("gallery-grid").innerHTML, /Full Screen On/);
    const checkbox = {classList: {contains: (cls) => cls === "frame-select"}, checked: true, value: "youtube/tablet/short_video/sample"};
    e.element("gallery-grid").listeners.change({target: checkbox});
    assert.equal(e.element("gallery-selection-count").textContent, "1 selected");
    e.element("btn-select-visible").listeners.click();
    assert.equal(e.element("gallery-selection-count").textContent, "2 selected");
    e.element("filter-format").value = "full_video";
    e.element("filter-format").listeners.change();
    assert.equal(e.run("Array.from(selectedFrameKeys).join()"), "youtube/tablet/full_video/other");
    e.element("btn-clear-selection").listeners.click();
    assert.equal(e.element("btn-delete-selected").disabled, true);
  });
  await check("gallery switches between physical devices and restores their records", async () => {
    const e = editor();
    const ios15 = {connected: true, name: "iPhone", model: "iPhone 15", device_key: "ios-first", udid: "first"};
    const ios16 = {connected: true, name: "iPhone", model: "iPhone 16", device_key: "ios-second", udid: "second"};
    const sample = e.run("allRecords[0]");
    let device = ios15;
    e.context.fetch = async (url) => ({ok: true, json: async () =>
      url === "/api/device" ? device : url.endsWith("ios-first") ? [sample] : []});
    await e.run("checkDevice()");
    assert.equal(e.run("allRecords[0].record_id"), "sample");
    e.run("selectVisibleFrames(true)");
    device = ios16;
    await e.run("checkDevice()");
    assert.equal(e.run("allRecords.length"), 0);
    assert.equal(e.run("selectedFrameKeys.size"), 0);
    device = ios15;
    await e.run("checkDevice()");
    assert.equal(e.run("allRecords[0].record_id"), "sample");
  });
  await check("gallery capture states save independently of the Capture Station", async () => {
    const e = editor();
    const station = e.element("cap-state");
    station.value = "playing_muted";
    station.options = [
      {value: "playing_muted", text: "Playing · Volume Muted"},
      {value: "paused_controls_visible", text: "Paused · Controls Visible"},
    ];
    e.run(`setupEventListeners(); allRecords[0].capture_state = "playing_muted"; allRecords.push({...allRecords[0], record_id:"other"}); renderGallery();`);
    const grid = e.element("gallery-grid");
    assert.match(grid.innerHTML, /Capture State for sample/);
    const requests = [];
    e.context.fetch = async (url, options) => {
      if (options?.method === "PATCH") {
        requests.push([url, JSON.parse(options.body)]);
        return {ok: true, json: async () => ({capture_state: "paused_controls_visible", capture_state_edited: true})};
      }
      return {ok: true, json: async () => e.run("allRecords")};
    };
    const feedback = {};
    await grid.listeners.change({target: {
      dataset: {framePath: "youtube/tablet/short_video/sample"},
      value: "paused_controls_visible", classList: {contains: (cls) => cls === "frame-capture-select"},
      closest: () => ({querySelector: () => feedback}),
    }});
    assert.deepEqual(requests, [
      ["/api/capture-state/youtube/tablet/short_video/sample", {capture_state: "paused_controls_visible"}],
    ]);
    assert.equal(station.value, "playing_muted");
    assert.equal(e.run("allRecords[1].capture_state"), "playing_muted");
    assert.match(grid.innerHTML, /value="paused_controls_visible" selected/);
    assert.match(grid.innerHTML, /State saved/);
  });
  await check("bulk deletion can be cancelled and retains failed frames after a partial result", async () => {
    const e = editor();
    e.run(`allRecords.push({...allRecords[0], record_id:"other"}); renderGallery(); selectVisibleFrames(true);`);
    const attempts = [];
    e.context.fetch = async (url, options) => {
      if (options?.method !== "DELETE") return {ok: true, json: async () => e.run("allRecords")};
      attempts.push(url);
      if (url.endsWith("/other")) return {ok: false, json: async () => ({detail: "File is locked"})};
      return {ok: true};
    };
    e.context.confirm = () => false;
    await e.run("deleteGalleryFrames(visibleRecords)");
    assert.equal(attempts.length, 0);
    e.context.confirm = () => true;
    await e.run("deleteGalleryFrames(visibleRecords)");
    assert.deepEqual(attempts, ["/api/record/youtube/tablet/short_video/sample", "/api/record/youtube/tablet/short_video/other"]);
    assert.equal(e.run("allRecords.map((record) => record.record_id).join()"), "other");
    assert.equal(e.element("gallery-selection-count").textContent, "1 selected");
    assert.match(e.alerts[0], /Deleted 1 of 2 frames.*\nother: File is locked/);
  });
  await check("non-array proposal_review still opens editor and allows manual drawing", () => {
    const e = editor();
    e.run(`allRecords[0].proposal_review = {}; activeRecord = null; openEditor("sample");`);
    assert.equal(e.run("activeRecord.record_id"), "sample");
    assert.equal(e.run("Array.isArray(proposalDecisions)"), true);
    assert.equal(e.run("proposalDecisions.length"), 0);
    assert.equal(e.run("currentProposals.length"), 0);
    e.run("onMouseDown({button:0,clientX:60,clientY:20}); onMouseUp({clientX:90,clientY:60});");
    assert.equal(e.run("currentAnnotations.length"), 2);
  });
  console.log(`${passed} dashboard interaction checks passed.`);
}

module.exports = {editor};
if (require.main === module) main().catch((error) => {console.error(error); process.exitCode = 1;});
