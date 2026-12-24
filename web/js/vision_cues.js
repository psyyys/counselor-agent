let stream = null, videoEl = null, landmarker = null, loadingLM = false;
let cuesEnabled = true, timer = null, activeUtter = false;
let frames = [], history = [];

const avg = xs => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;

async function ensureLandmarker() {
  if (landmarker || loadingLM) return landmarker;
  loadingLM = true;
  try {
    const { FilesetResolver, FaceLandmarker } = await import('/vendor/mediapipe/vision_bundle.mjs');
    const fs = await FilesetResolver.forVisionTasks('/vendor/mediapipe/wasm');
    landmarker = await FaceLandmarker.createFromOptions(fs, {
      baseOptions: { modelAssetPath: '/vendor/mediapipe/face_landmarker.task', delegate: 'GPU' },
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      runningMode: 'VIDEO',
      numFaces: 1,
    });
  } catch (e) {
    console.warn('MediaPipe 视觉线索不可用（仅保留本地预览）:', e);
    landmarker = null;
  } finally {
    loadingLM = false;
  }
  return landmarker;
}

function sampleFrame() {
  if (!stream || !cuesEnabled || !landmarker || !videoEl || videoEl.readyState < 2) return;
  try {
    const res = landmarker.detectForVideo(videoEl, performance.now());
    const cats = res?.faceBlendshapes?.[0]?.categories;
    if (!cats?.length) {
      window.Avatar3D?.setUserVision?.({ active: false });
      return;
    }
    const map = {};
    for (const c of cats) map[c.categoryName] = c.score;
    const brow = ((map.browDownLeft || 0) + (map.browDownRight || 0)) / 2;
    const smile = ((map.mouthSmileLeft || 0) + (map.mouthSmileRight || 0)) / 2;
    const press = ((map.mouthPressLeft || 0) + (map.mouthPressRight || 0)) / 2;
    const gazeAway = Math.max(
      map.eyeLookOutLeft || 0, map.eyeLookOutRight || 0,
      map.eyeLookInLeft || 0, map.eyeLookInRight || 0,
      map.eyeLookDownLeft || 0, map.eyeLookDownRight || 0,
    );
    let headDown = 0, headYaw = 0, headYawSigned = 0;
    const m = res?.facialTransformationMatrixes?.[0]?.data;
    if (m && m.length >= 12) {
      // 列主序 4x4 矩阵的 pitch / yaw 近似
      headDown = Math.max(0, -Math.asin(Math.max(-1, Math.min(1, m[6]))));
      headYawSigned = Math.atan2(m[2], m[10]);
      headYaw = Math.abs(headYawSigned);
    }
    const lookDown = headDown > 0.18 || gazeAway > 0.45 || headYaw > 0.35;
    const eyeContact = !lookDown && gazeAway < 0.32 && headYaw < 0.22 && headDown < 0.15;
    window.Avatar3D?.setUserVision?.({
      active: true,
      eyeContact,
      smile,
      brow,
      press,
      headYaw: headYawSigned,
      headDown,
      ts: performance.now(),
    });
    if (activeUtter) {
      frames.push({ brow, smile, press, gazeAway, lookDown });
    }
  } catch (e) {}
}

function startLoop() {
  if (timer) return;
  timer = setInterval(sampleFrame, 200);   // 5 fps，轻量不占资源
}

function stopLoop() {
  if (timer) clearInterval(timer);
  timer = null;
}

window.VisionCues = {
  async start(el, opts = {}) {
    videoEl = el;
    cuesEnabled = opts.enableCues !== false;
    if (!stream) {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 480, height: 360, facingMode: 'user' }, audio: false,
      });
      videoEl.srcObject = stream;
    }
    if (cuesEnabled) {
      ensureLandmarker();
      startLoop();
    }
    return true;
  },
  stop() {
    stopLoop();
    activeUtter = false;
    frames = [];
    window.Avatar3D?.setUserVision?.({ active: false });
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    if (videoEl) videoEl.srcObject = null;
  },
  setCuesEnabled(on) {
    cuesEnabled = !!on;
    if (cuesEnabled && stream) { ensureLandmarker(); startLoop(); }
    else {
      stopLoop();
      window.Avatar3D?.setUserVision?.({ active: false });
    }
  },
  beginUtterance() {
    frames = [];
    activeUtter = true;
  },
  finishUtterance() {
    activeUtter = false;
    const fs = frames;
    frames = [];
    if (!stream || !cuesEnabled || fs.length < 4) return null;
    const m = {
      frames: fs.length,
      brow: +avg(fs.map(f => f.brow)).toFixed(3),
      smile: +avg(fs.map(f => f.smile)).toFixed(3),
      press: +avg(fs.map(f => f.press)).toFixed(3),
      awayRatio: +avg(fs.map(f => (f.lookDown ? 1 : 0))).toFixed(2),
    };
    const prev = history.slice(-6);
    const base = prev.length >= 2 ? {
      brow: avg(prev.map(h => h.brow)),
      smile: avg(prev.map(h => h.smile)),
      awayRatio: avg(prev.map(h => h.awayRatio)),
    } : null;
    history.push(m);

    const notes = [];
    if (base) {
      if (m.brow - base.brow >= 0.12 && m.brow >= 0.25) notes.push('说话时眉头比平时皱得更明显');
      if (m.awayRatio - base.awayRatio >= 0.25 && m.awayRatio >= 0.45) notes.push('说到这里时多次低头或移开视线');
    } else {
      if (m.brow >= 0.35) notes.push('说话时眉头微皱');
      if (m.awayRatio >= 0.55) notes.push('说话时较多低头或移开视线');
    }
    if (m.press >= 0.32) notes.push('说话间有明显抿嘴停顿');
    if (m.smile >= 0.42) notes.push('说话时带着明显的微笑');
    return {
      summary: notes.join('；'),
      metrics: m,
      base: base && { brow: +base.brow.toFixed(2), smile: +base.smile.toFixed(2), awayRatio: +base.awayRatio.toFixed(2) },
    };
  },
  resetSession() { history = []; frames = []; activeUtter = false; },
  isOn: () => !!stream,
};
