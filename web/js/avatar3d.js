import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';
import { loadMixamoAnimation } from './mixamo_retarget.js';

const RUG_TOP_Y = 0.015;
const SOLE_THICKNESS = 0.042;

let renderer = null;
let scene = null;
let camera = null;
let vrm = null;
let chair = null;
let canvasEl = null;
let resizeObs = null;

// Base body mixer + dedicated head/neck overlay mixer (so nodding NEVER drops hands!)
let mixer = null;
let headMixer = null;
let activeAction = null;
let headAction = null;
let currentActionName = 'sit_idle';
let currentBaseName = 'sit_idle';
let returnTarget = null;
let headReturnTarget = null;

let clips = {};
let headClips = {};
let loadingClips = {};
let mocapGen = 0;

let lookTarget = null;
const curLookPos = new THREE.Vector3(0, 1.08, 1.72);
let saccadeTimer = 2.5;
let eyeJitterX = 0;
let eyeJitterY = 0;
let thinkGlanceUntil = 0;

let animFrameId = null;
let isPaused = false;
let clock = new THREE.Clock();

let state = 'idle'; // 'idle', 'listening', 'thinking', 'speaking', 'critique'
let userTalking = false;
let mouthLevel = 0;
let moodPreset = 'neutral'; // 'neutral', 'warm', 'empathy', 'sad_empathy', 'curious', 'happy'
let actionMoodOverride = null;
let ambientTimer = 38;
let talkRotateTimer = 19;
let nodRotateTimer = 7;

let seatedBaseY = 0;
let seatedHipsY = 0.48;
let currentSeatTopY = 0.415;

// Upper-body video-counseling framing (torso, shoulders, hands, chair backrest, upper trousers)
const DEFAULT_CFG = {
  seatTopY: 0.415,
  seatW: 0.72,
  seatD: 0.56,
  backH: 0.58,
  armH: 0.14,
  armOffset: 0.03,
  charOffsetY: 0.0,
  charOffsetZ: 0.08,
  legLift: 1.38,
  camDist: 1.72,
  camYOffset: 0.24,
  camX: 0.0,
};

let cfg = { ...DEFAULT_CFG };

const LOWER_BONE_NAMES = [
  'hips',
  'leftUpperLeg',
  'leftLowerLeg',
  'leftFoot',
  'leftToes',
  'rightUpperLeg',
  'rightLowerLeg',
  'rightFoot',
  'rightToes',
];

const HEAD_NECK_BONES = ['neck', 'head'];

// Curated, visually-verified catalog of real human mocap clips (Mixamo FBX + VRMA)
const MOCAP_CATALOG = [
  // A. 坐姿待机与俯身抬头倾听 (4)
  { id: 'sit_idle', label: '坐姿倾听·手放腿上', group: 'idle', kind: 'fbx', url: '/vendor/anims/fbx/Sitting_Idle_5.fbx', loop: true },
  { id: 'sit_idle_breath', label: '坐姿呼吸待机', group: 'idle', kind: 'fbx', url: '/vendor/anims/fbx/Sitting_Idle_3.fbx', loop: true },
  { id: 'sit_idle_still', label: '坐姿端坐安静', group: 'idle', kind: 'fbx', url: '/vendor/anims/fbx/Sitting_Idle_4.fbx', loop: true },
  { id: 'sit_lean_listen', label: '俯身抬头倾听', group: 'idle', kind: 'fbx', url: '/vendor/anims/fbx/Sitting_Idle_5.fbx', loop: true, leanForward: true },

  // B. 倾听点头与回应（头颈叠加层，绝不掉手！） (6)
  { id: 'sit_nod', label: '若有所思点头', group: 'nod', layer: 'head', kind: 'fbx', url: '/vendor/anims/fbx/Thoughtful_Head_Nod.fbx', loop: true },
  { id: 'nod_yes', label: '自然点头认可', group: 'nod', layer: 'head', kind: 'fbx', url: '/vendor/anims/fbx/Head_Nod_Yes.fbx', loop: true },
  { id: 'nod_lengthy', label: '持续耐心点头', group: 'nod', layer: 'head', kind: 'fbx', url: '/vendor/anims/fbx/Lengthy_Head_Nod.fbx', loop: true },
  { id: 'nod_ack', label: '微微颔首致意', group: 'nod', layer: 'head', kind: 'fbx', url: '/vendor/anims/fbx/Acknowledging.fbx', loop: false },
  { id: 'nod_agree', label: '赞同回应点头', group: 'nod', layer: 'head', kind: 'fbx', url: '/vendor/anims/fbx/Agreeing_2.fbx', loop: false },
  { id: 'head_shake_think', label: '若有所思轻摇头', group: 'nod', layer: 'head', kind: 'fbx', url: '/vendor/anims/fbx/Thoughtful_Head_Shake.fbx', loop: false },

  // C. 思考与记录 (2)
  { id: 'sit_notes', label: '写字记录思考', group: 'think', layer: 'notes', loop: true, mood: 'curious' },
  { id: 'think_fbx', label: '真人沉思', group: 'think', kind: 'fbx', url: '/vendor/anims/fbx/Thinking.fbx', loop: true, mood: 'curious' },

  // D. 交谈与提问手势 (6)
  { id: 'sit_talk', label: '坐姿交谈', group: 'talk', kind: 'fbx', url: '/vendor/anims/fbx/sitting_talking.fbx', loop: true },
  { id: 'talk_ask', label: '温和提问', group: 'talk', kind: 'fbx', url: '/vendor/anims/fbx/Talking.fbx', loop: true },
  { id: 'talk_general', label: '日常对话手势', group: 'talk', kind: 'fbx', url: '/vendor/anims/fbx/Talking_2.fbx', loop: true },
  { id: 'talk_one_hand', label: '单手温柔提问', group: 'talk', kind: 'fbx', url: '/vendor/anims/fbx/Talking_4.fbx', loop: true },
  { id: 'talk_two_hands', label: '双手引导提问', group: 'talk', kind: 'fbx', url: '/vendor/anims/fbx/Talking_7.fbx', loop: true },
  { id: 'gesture_open', label: '双手前伸接纳', group: 'talk', kind: 'fbx', url: '/vendor/anims/fbx/Hands_Forward_Gesture.fbx', loop: false },

  // E. 共情与情绪回应 (3)
  { id: 'sit_empathy', label: '舒缓轻叹·关切', group: 'empathy', layer: 'sigh', loop: false, mood: 'empathy' },
  { id: 'empathy_thankful', label: '真诚感谢致意', group: 'empathy', kind: 'fbx', url: '/vendor/anims/fbx/Thankful.fbx', loop: false, mood: 'sincere' },
  { id: 'sit_laugh', label: '坐姿温和轻笑', group: 'empathy', kind: 'fbx', url: '/vendor/anims/fbx/Sitting_Laughing.fbx', loop: false, mood: 'happy' },

  // F. 打招呼与道别（单右手温和挥手叠加在真实坐姿之上） (2)
  { id: 'sit_greet', label: '温和挥手打招呼', group: 'greet', layer: 'wave', waveStyle: 'greet', loop: false, mood: 'warm' },
  { id: 'sit_bye', label: '温和挥手道别', group: 'greet', layer: 'wave', waveStyle: 'bye', loop: false, mood: 'warm' },
];

const CATALOG_MAP = new Map(MOCAP_CATALOG.map((item) => [item.id, item]));
const CORE_PRELOAD_IDS = [
  'sit_idle', 'sit_nod', 'nod_yes', 'sit_talk', 'talk_one_hand',
  'think_fbx', 'sit_lean_listen',
];

const IDLE_POOL = ['sit_idle', 'sit_idle_breath', 'sit_idle_still'];
const LEAN_POOL = ['sit_lean_listen'];
const NOD_POOL = ['sit_nod', 'nod_yes', 'nod_lengthy'];
const THINK_POOL = ['sit_notes'];
const TALK_POOL = ['sit_talk', 'talk_general', 'talk_one_hand', 'talk_two_hands', 'talk_ask'];

function pickRandom(arr, exclude) {
  const candidates = exclude && arr.length > 1 ? arr.filter((x) => x !== exclude) : arr;
  return candidates[Math.floor(Math.random() * candidates.length)];
}

const _v1 = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _e1 = new THREE.Euler();
const _q1 = new THREE.Quaternion();
const _UP = new THREE.Vector3(0, 1, 0);

let notebookGroup = null;
let penMesh = null;

let blinkTimer = 2.6;
let blinkProgress = -1;
let smoothMouth = 0;
let actionTime = 0;
let leanWeight = 0;
let curClearanceL = 0;
let curClearanceR = 0;

let waveActive = false;
let waveStyle = 'greet';
let waveTime = 0;
let waveEnv = 0;
let waveReturnTarget = 'sit_idle';

let notesActive = false;
let notesEnv = 0;
let notesTime = 0;

let sighActive = false;
let sighEnv = 0;
let sighTime = 0;
let sighReturnTarget = 'sit_idle';

let curNeckQ = null;
let curHeadQ = null;

function smoothstep(edge0, edge1, x) {
  const t = THREE.MathUtils.clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

const curExpr = { happy: 0, relaxed: 0, sad: 0, surprised: 0 };
const curFace = { brwFun: 0, brwSorrow: 0, brwSurp: 0, eyeFun: 0, eyeJoy: 0, eyeSorrow: 0, mthUp: 0, mthSorrow: 0 };
let faceMorphMeshes = [];
let userVision = { active: false, eyeContact: false, smile: 0, brow: 0, headYaw: 0, headDown: 0, lastTs: 0 };
let eyeContactDur = 0;
let eyeAckTimer = 0;
let eyeAckCooldown = 0;

function setFaceMorph(name, val) {
  for (const mesh of faceMorphMeshes) {
    const idx = mesh.morphTargetDictionary?.[name];
    if (idx !== undefined && mesh.morphTargetInfluences) {
      mesh.morphTargetInfluences[idx] = val;
    }
  }
}

function getBone(name) {
  if (!vrm || !vrm.humanoid) return null;
  return vrm.humanoid.getNormalizedBoneNode(name);
}

function getRawBone(name) {
  if (!vrm || !vrm.humanoid) return null;
  return vrm.humanoid.getRawBoneNode(name);
}

function setBoneEuler(name, x, y, z, order = 'XYZ') {
  const bone = getBone(name);
  if (!bone) return;
  _e1.set(x, y, z, order);
  bone.quaternion.setFromEuler(_e1);
}

function getBoneNodeNames(boneNames) {
  const set = new Set();
  for (const bName of boneNames) {
    const norm = getBone(bName);
    if (norm && norm.name) set.add(norm.name);
    const raw = getRawBone(bName);
    if (raw && raw.name) set.add(raw.name);
    set.add(bName);
    set.add(`Normalized_${bName}`);
  }
  return set;
}

function stripLowerBodyTracks(clip) {
  if (!clip || !vrm || !vrm.humanoid) return clip;
  const blocked = getBoneNodeNames(LOWER_BONE_NAMES);
  const kept = clip.tracks.filter((track) => {
    const dotIdx = track.name.indexOf('.');
    const nodeName = dotIdx >= 0 ? track.name.slice(0, dotIdx) : track.name;
    return !blocked.has(nodeName);
  });
  return new THREE.AnimationClip(clip.name, clip.duration, kept);
}

function extractHeadNeckTracks(clip) {
  if (!clip || !vrm || !vrm.humanoid) return clip;
  const allowed = getBoneNodeNames(HEAD_NECK_BONES);
  const kept = clip.tracks.filter((track) => {
    const dotIdx = track.name.indexOf('.');
    const nodeName = dotIdx >= 0 ? track.name.slice(0, dotIdx) : track.name;
    return allowed.has(nodeName);
  });
  return new THREE.AnimationClip(`${clip.name}_head`, clip.duration, kept);
}

function applyFlatSeatedLegs() {
  if (!vrm) return;
  const lift = cfg.legLift;
  // Natural closed-legs seated posture (no awkward wide splay)
  setBoneEuler('hips', -0.04, 0, 0, 'XYZ');
  setBoneEuler('leftUpperLeg', -lift, -0.02, -0.02, 'YXZ');
  setBoneEuler('leftLowerLeg', 1.50, 0, 0, 'XYZ');
  setBoneEuler('leftFoot', 0.06, 0, 0, 'XYZ');
  setBoneEuler('leftToes', 0, 0, 0, 'XYZ');

  setBoneEuler('rightUpperLeg', -lift, 0.02, 0.02, 'YXZ');
  setBoneEuler('rightLowerLeg', 1.50, 0, 0, 'XYZ');
  setBoneEuler('rightFoot', 0.06, 0, 0, 'XYZ');
  setBoneEuler('rightToes', 0, 0, 0, 'XYZ');
}

function measureLowestFootWorldY() {
  if (!vrm) return 0;
  vrm.scene.updateMatrixWorld(true);
  const footBones = ['leftFoot', 'rightFoot', 'leftToes', 'rightToes'];
  let minY = Infinity;
  for (const name of footBones) {
    const node = getRawBone(name) || getBone(name);
    if (node) {
      node.getWorldPosition(_v1);
      if (_v1.y < minY) minY = _v1.y;
    }
  }
  return Number.isFinite(minY) ? minY : 0;
}

function calibrateSeatedScene() {
  if (!vrm) return;
  vrm.scene.position.set(0, 0, cfg.charOffsetZ);
  applyFlatSeatedLegs();
  if (vrm.humanoid) vrm.humanoid.update();
  const seatMinY = measureLowestFootWorldY();
  seatedBaseY = RUG_TOP_Y - (seatMinY - SOLE_THICKNESS) + cfg.charOffsetY;
  vrm.scene.position.y = seatedBaseY;
  vrm.scene.updateMatrixWorld(true);

  const hipsNode = getRawBone('hips') || getBone('hips');
  if (hipsNode) {
    hipsNode.getWorldPosition(_v1);
    seatedHipsY = _v1.y;
  } else {
    seatedHipsY = 0.48;
  }

  currentSeatTopY = THREE.MathUtils.clamp(seatedHipsY - 0.065, 0.30, 0.56);
  cfg.seatTopY = Number(currentSeatTopY.toFixed(3));
  rebuildChair();
}

function buildRoom() {
  const wallGeo = new THREE.PlaneGeometry(14, 8);
  const wallMat = new THREE.MeshStandardMaterial({
    color: 0xf4ede2,
    roughness: 0.92,
    metalness: 0.0,
  });
  const wall = new THREE.Mesh(wallGeo, wallMat);
  wall.position.set(0, 3.2, -1.8);
  wall.receiveShadow = true;
  scene.add(wall);

  const floorGeo = new THREE.PlaneGeometry(14, 14);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0xdccbb5,
    roughness: 0.85,
    metalness: 0.02,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = 0;
  floor.receiveShadow = true;
  scene.add(floor);
}

function rebuildChair() {
  if (!scene) return;
  if (chair) {
    scene.remove(chair);
    chair.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
    });
    chair = null;
  }

  chair = new THREE.Group();
  const seatTopY = currentSeatTopY;
  const seatW = cfg.seatW;
  const seatD = cfg.seatD;
  const backH = cfg.backH;
  const armH = cfg.armH;
  const armOffset = cfg.armOffset;

  const fabricMat = new THREE.MeshStandardMaterial({
    color: 0xd6c7b2,
    roughness: 0.88,
    metalness: 0.02,
  });
  const cushionMat = new THREE.MeshStandardMaterial({
    color: 0xdfd2bf,
    roughness: 0.9,
    metalness: 0.02,
  });
  const woodMat = new THREE.MeshStandardMaterial({
    color: 0x9c7e62,
    roughness: 0.65,
    metalness: 0.05,
  });

  const cushionThick = 0.10;
  const baseThick = 0.08;
  const legH = Math.max(0.08, seatTopY - cushionThick - baseThick);

  const frameGeo = new THREE.BoxGeometry(seatW, baseThick, seatD);
  const frame = new THREE.Mesh(frameGeo, fabricMat);
  frame.position.set(0, legH + baseThick / 2, 0);
  frame.castShadow = true;
  frame.receiveShadow = true;
  chair.add(frame);

  const cushionGeo = new THREE.BoxGeometry(seatW - 0.04, cushionThick, seatD - 0.02);
  const cushion = new THREE.Mesh(cushionGeo, cushionMat);
  cushion.position.set(0, seatTopY - cushionThick / 2, 0.01);
  cushion.castShadow = true;
  cushion.receiveShadow = true;
  chair.add(cushion);

  const backThick = 0.12;
  const backGeo = new THREE.BoxGeometry(seatW, backH + cushionThick, backThick);
  const backrest = new THREE.Mesh(backGeo, fabricMat);
  backrest.position.set(0, seatTopY + (backH - cushionThick) / 2, -seatD / 2 + backThick / 2 - 0.04);
  backrest.rotation.x = -0.07;
  backrest.castShadow = true;
  backrest.receiveShadow = true;
  chair.add(backrest);

  const armW = 0.10;
  const armTotalH = armH + cushionThick;
  const armGeo = new THREE.BoxGeometry(armW, armTotalH, seatD - 0.06);
  for (const side of [-1, 1]) {
    const arm = new THREE.Mesh(armGeo, fabricMat);
    arm.position.set(
      side * (seatW / 2 + armW / 2 + armOffset),
      seatTopY - cushionThick + armTotalH / 2,
      -0.02
    );
    arm.castShadow = true;
    arm.receiveShadow = true;
    chair.add(arm);
  }

  const legGeo = new THREE.CylinderGeometry(0.024, 0.018, legH, 12);
  const lx = seatW / 2 - 0.06;
  const lz = seatD / 2 - 0.06;
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const leg = new THREE.Mesh(legGeo, woodMat);
      leg.position.set(sx * lx, RUG_TOP_Y + legH / 2, sz * lz);
      leg.castShadow = true;
      chair.add(leg);
    }
  }

  chair.position.set(0, 0, -0.04);
  scene.add(chair);
}

function buildProps() {
  // Clipboard & lined paper for sit_notes
  notebookGroup = new THREE.Group();
  const coverGeo = new THREE.BoxGeometry(0.20, 0.011, 0.24);
  const coverMat = new THREE.MeshStandardMaterial({ color: 0xc2a887, roughness: 0.75 });
  const cover = new THREE.Mesh(coverGeo, coverMat);
  notebookGroup.add(cover);

  const pageGeo = new THREE.BoxGeometry(0.18, 0.006, 0.215);
  const pageMat = new THREE.MeshStandardMaterial({ color: 0xfbf8f1, roughness: 0.85 });
  const pages = new THREE.Mesh(pageGeo, pageMat);
  pages.position.y = 0.0085;
  notebookGroup.add(pages);

  const lineMat = new THREE.MeshBasicMaterial({ color: 0xd5cec2 });
  for (let i = -2; i <= 3; i++) {
    const lineGeo = new THREE.PlaneGeometry(0.145, 0.002);
    const line = new THREE.Mesh(lineGeo, lineMat);
    line.rotation.x = -Math.PI / 2;
    line.position.set(0, 0.012, i * 0.026);
    notebookGroup.add(line);
  }

  // Metal clip cleanly at the TOP edge (-Z) so it never touches writing lines
  const clipGeo = new THREE.BoxGeometry(0.054, 0.006, 0.016);
  const clipMat = new THREE.MeshStandardMaterial({ color: 0x5c626b, roughness: 0.4, metalness: 0.55 });
  const clip = new THREE.Mesh(clipGeo, clipMat);
  clip.position.set(0, 0.0135, -0.108);
  notebookGroup.add(clip);

  notebookGroup.visible = false;
  scene.add(notebookGroup);

  // Pen group whose local +Y runs from metallic tip (y=0) to barrel top (y=0.13)
  penMesh = new THREE.Group();
  const tipGeo = new THREE.ConeGeometry(0.0038, 0.016, 10);
  const tipMat = new THREE.MeshStandardMaterial({ color: 0xc8cdd4, roughness: 0.35, metalness: 0.6 });
  const tip = new THREE.Mesh(tipGeo, tipMat);
  tip.rotation.x = Math.PI;
  tip.position.y = 0.008;
  penMesh.add(tip);

  const barrelGeo = new THREE.CylinderGeometry(0.0044, 0.0038, 0.112, 10);
  const barrelMat = new THREE.MeshStandardMaterial({ color: 0x2f3640, roughness: 0.4, metalness: 0.3 });
  const barrel = new THREE.Mesh(barrelGeo, barrelMat);
  barrel.position.y = 0.074;
  penMesh.add(barrel);

  penMesh.visible = false;
  scene.add(penMesh);
}

async function ensureClipLoaded(id, gen = mocapGen) {
  if (!vrm) return null;
  const meta = CATALOG_MAP.get(id);
  if (!meta) return null;

  if (meta.layer === 'head' && headClips[id]) return headClips[id];
  if (meta.layer !== 'head' && clips[id]) return clips[id];
  if (loadingClips[id]) return loadingClips[id];

  const task = (async () => {
    try {
      let rawClip = null;
      if (meta.kind === 'fbx') {
        rawClip = await loadMixamoAnimation(meta.url, vrm, { keepHipsPosition: false, name: id });
      } else if (meta.kind === 'vrma') {
        const vrmaLoader = new GLTFLoader();
        vrmaLoader.register((parser) => new VRMAnimationLoaderPlugin(parser));
        const gltf = await vrmaLoader.loadAsync(meta.url);
        const vrmAnim = gltf.userData?.vrmAnimations?.[0];
        if (vrmAnim) {
          rawClip = createVRMAnimationClip(vrmAnim, vrm);
        }
      }
      if (gen !== mocapGen || !rawClip) return null;
      if (meta.layer === 'head') {
        const hClip = extractHeadNeckTracks(rawClip);
        headClips[id] = hClip;
        return hClip;
      }
      const upperOnly = stripLowerBodyTracks(rawClip);
      clips[id] = upperOnly;
      return upperOnly;
    } catch (err) {
      console.warn(`[Avatar3D] Failed to load mocap clip ${id} (${meta.url}):`, err);
      return null;
    } finally {
      delete loadingClips[id];
    }
  })();

  loadingClips[id] = task;
  return task;
}

async function preloadCoreClips(gen) {
  await ensureClipLoaded('sit_idle', gen);
  if (gen === mocapGen && currentActionName === 'sit_idle') {
    startBaseClipNow('sit_idle', true, null);
  }
  for (const id of CORE_PRELOAD_IDS) {
    if (gen !== mocapGen) return;
    if (id !== 'sit_idle') {
      await ensureClipLoaded(id, gen);
    }
  }
}

function updateCamera() {
  if (!camera) return;
  const targetY = 0.72 + cfg.camYOffset;
  camera.position.set(cfg.camX, targetY + 0.04, cfg.camDist);
  camera.lookAt(0, targetY, 0);
}

function startBaseClipNow(id, loop, ret) {
  if (!mixer || !clips[id]) return false;
  if (headAction) {
    headAction.fadeOut(0.25);
    headAction = null;
    headReturnTarget = null;
  }
  const clip = clips[id];
  const nextAction = mixer.clipAction(clip);
  nextAction.reset();
  nextAction.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
  nextAction.clampWhenFinished = !loop;
  nextAction.setEffectiveWeight(1.0);

  if (activeAction && activeAction !== nextAction) {
    activeAction.crossFadeTo(nextAction, 0.35, false);
  }
  nextAction.play();
  activeAction = nextAction;
  currentBaseName = id;
  returnTarget = ret;
  return true;
}

function startHeadOverlayNow(id, loop, ret) {
  if (!headMixer || !headClips[id]) return false;
  // Ensure a real seated body clip is running underneath so hands stay neatly on lap!
  if (!activeAction && clips.sit_idle) {
    const baseAct = mixer.clipAction(clips.sit_idle);
    baseAct.reset();
    baseAct.setLoop(THREE.LoopRepeat, Infinity);
    baseAct.setEffectiveWeight(1.0);
    baseAct.play();
    activeAction = baseAct;
    currentBaseName = 'sit_idle';
  }
  const clip = headClips[id];
  const nextHead = headMixer.clipAction(clip);
  nextHead.reset();
  nextHead.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, loop ? Infinity : 1);
  nextHead.clampWhenFinished = !loop;
  nextHead.setEffectiveWeight(1.0);

  if (headAction && headAction !== nextHead) {
    headAction.crossFadeTo(nextHead, 0.25, false);
  }
  nextHead.play();
  headAction = nextHead;
  headReturnTarget = ret;
  return true;
}

function applyHeadUpForwardLean(dt) {
  if (!vrm) return;
  const meta = CATALOG_MAP.get(currentBaseName);
  const targetLean = meta && meta.leanForward ? 1 : 0;
  leanWeight = THREE.MathUtils.lerp(leanWeight, targetLean, Math.min(1, dt * 4.5));
  if (leanWeight < 0.005) return;

  // Warm attentive forward lean on spine/chest, while compensating neck/head upward so eyes stay looking forward
  for (const [bName, pitchX] of [
    ['spine', 0.13 * leanWeight],
    ['chest', 0.08 * leanWeight],
    ['neck', -0.09 * leanWeight],
    ['head', -0.11 * leanWeight],
  ]) {
    const bone = getBone(bName);
    if (!bone) continue;
    _e1.set(pitchX, 0, 0, 'XYZ');
    _q1.setFromEuler(_e1);
    bone.quaternion.multiply(_q1);
  }
}

function enforceBodyClearance(dt) {
  if (!vrm) return;
  if (vrm.humanoid) vrm.humanoid.update();
  vrm.scene.updateMatrixWorld(true);

  const blend = Math.min(1, dt * 10);
  if (notesEnv > 0.2) {
    curClearanceL = THREE.MathUtils.lerp(curClearanceL, 0, blend);
    curClearanceR = THREE.MathUtils.lerp(curClearanceR, 0, blend);
    return;
  }

  const lapTopY = seatedHipsY + 0.062;

  for (const side of ['left', 'right']) {
    const handNode = getRawBone(`${side}Hand`) || getBone(`${side}Hand`);
    const armBone = getBone(`${side}UpperArm`);
    if (!handNode || !armBone) continue;

    handNode.getWorldPosition(_v1);
    const deficit = THREE.MathUtils.clamp(lapTopY - _v1.y, 0, 0.14);
    const targetLift = deficit * 1.20;

    if (side === 'left') {
      curClearanceL = THREE.MathUtils.lerp(curClearanceL, targetLift, blend);
      if (curClearanceL > 0.005) {
        _e1.set(-curClearanceL * 0.65, 0, curClearanceL * 0.75, 'XYZ');
        _q1.setFromEuler(_e1);
        armBone.quaternion.premultiply(_q1);
      }
    } else {
      curClearanceR = THREE.MathUtils.lerp(curClearanceR, targetLift, blend);
      if (curClearanceR > 0.005) {
        _e1.set(-curClearanceR * 0.65, 0, -curClearanceR * 0.75, 'XYZ');
        _q1.setFromEuler(_e1);
        armBone.quaternion.premultiply(_q1);
      }
    }
  }
}

function softAlignHeadForward(dt) {
  if (!vrm) return;
  // Prevent sudden downward torso slump across spine/chest/upperChest
  for (const [bName, maxPitch] of [
    ['spine', 0.16],
    ['chest', 0.14],
    ['upperChest', 0.12],
  ]) {
    const bone = getBone(bName);
    if (!bone) continue;
    _e1.setFromQuaternion(bone.quaternion, 'YXZ');
    if (_e1.x > maxPitch) {
      _e1.x = maxPitch;
      bone.quaternion.setFromEuler(_e1);
    }
  }

  // Clamp & smoothly slerp neck/head so clip transitions or nod ends never drop or snap suddenly
  const headBlend = Math.min(1, 1 - Math.exp(-dt * 11));
  for (const [boneName, yawFactor, yawMax, rollFactor, rollMax, pitchFactor, pitchMin, pitchMax] of [
    ['neck', 0.30, 0.14, 0.45, 0.12, 0.85, -0.14, 0.16],
    ['head', 0.30, 0.16, 0.45, 0.14, 0.85, -0.16, 0.18],
  ]) {
    const bone = getBone(boneName);
    if (!bone) continue;
    _e1.setFromQuaternion(bone.quaternion, 'YXZ');
    _e1.y = THREE.MathUtils.clamp(_e1.y * yawFactor, -yawMax, yawMax);
    _e1.z = THREE.MathUtils.clamp(_e1.z * rollFactor, -rollMax, rollMax);
    _e1.x = THREE.MathUtils.clamp(_e1.x * pitchFactor, pitchMin, pitchMax);
    _q1.setFromEuler(_e1);

    if (boneName === 'neck') {
      if (!curNeckQ) curNeckQ = _q1.clone();
      else curNeckQ.slerp(_q1, headBlend);
      bone.quaternion.copy(curNeckQ);
    } else {
      if (!curHeadQ) curHeadQ = _q1.clone();
      else curHeadQ.slerp(_q1, headBlend);
      bone.quaternion.copy(curHeadQ);
    }
  }
}

function applyWaveOverlay(dt) {
  if (!vrm || !waveActive) {
    waveEnv = 0;
    return;
  }
  const duration = waveStyle === 'bye' ? 2.1 : 1.9;
  waveTime += dt;
  const p = THREE.MathUtils.clamp(waveTime / duration, 0, 1);
  waveEnv = smoothstep(0, 0.24, p) * (1 - smoothstep(0.76, 1.0, p));
  const waveOsc = Math.sin(waveTime * (waveStyle === 'bye' ? 6.2 : 7.6)) * 0.20 * waveEnv;

  const rUpper = getBone('rightUpperArm');
  if (rUpper) {
    _e1.set(-0.14, 0.38, 0.50, 'XYZ');
    _q1.setFromEuler(_e1);
    rUpper.quaternion.slerp(_q1, waveEnv);
  }
  const rLower = getBone('rightLowerArm');
  if (rLower) {
    _e1.set(-1.35, 0.12, -1.42 + waveOsc, 'ZXY');
    _q1.setFromEuler(_e1);
    rLower.quaternion.slerp(_q1, waveEnv);
  }
  const rHand = getBone('rightHand');
  if (rHand) {
    _e1.set(0.04, 0, waveOsc * 0.4, 'XYZ');
    _q1.setFromEuler(_e1);
    rHand.quaternion.slerp(_q1, waveEnv);
  }

  if (p >= 1) {
    waveActive = false;
    waveEnv = 0;
    const next = waveReturnTarget || 'sit_idle';
    waveReturnTarget = 'sit_idle';
    if (next !== currentBaseName) {
      playAction(next, { loop: true });
    } else {
      currentActionName = currentBaseName;
      actionMoodOverride = null;
    }
  }
}

function applyNotesOverlay(dt) {
  if (!vrm) return;
  const targetEnv = notesActive ? 1 : 0;
  const lerpRate = notesActive ? 4.8 : 10.0;
  notesEnv = THREE.MathUtils.lerp(notesEnv, targetEnv, Math.min(1, dt * lerpRate));
  if (notesEnv < 0.01) {
    notesEnv = 0;
    return;
  }
  if (notesActive) notesTime += dt;

  const cycle = notesTime % 6.0;
  const isGlancing = cycle > 4.2;
  const writePhase = isGlancing ? 0 : cycle;
  const lineProgress = ((writePhase / 4.2) * 2) % 1;
  const microScribble = Math.sin(writePhase * 15.0) * 0.022;

  const slerpBone = (bName, x, y, z, order, w) => {
    const bone = getBone(bName);
    if (!bone) return;
    _e1.set(x, y, z, order);
    _q1.setFromEuler(_e1);
    bone.quaternion.slerp(_q1, w);
  };

  slerpBone('spine', isGlancing ? 0.03 : 0.07, 0, 0, 'XYZ', notesEnv * 0.7);
  slerpBone('chest', isGlancing ? 0.02 : 0.05, 0, 0, 'XYZ', notesEnv * 0.7);
  if (isGlancing) {
    slerpBone('neck', -0.01, 0, 0, 'XYZ', notesEnv * 0.85);
    slerpBone('head', -0.01, 0, 0, 'XYZ', notesEnv * 0.85);
  } else {
    slerpBone('neck', 0.11, 0, 0, 'XYZ', notesEnv * 0.85);
    slerpBone('head', 0.13, 0, 0, 'XYZ', notesEnv * 0.85);
  }

  // Left arm holds the left edge of the straight clipboard at mid-lap height
  slerpBone('leftShoulder', 0.02, 0, 0.04, 'XYZ', notesEnv);
  slerpBone('leftUpperArm', -0.28, -0.46, -0.45, 'XYZ', notesEnv);
  slerpBone('leftLowerArm', 0.92, -1.32, -0.18, 'XYZ', notesEnv);
  slerpBone('leftHand', 0.28, 0.10, -0.10, 'XYZ', notesEnv);

  // Right arm reaches inward & down so rightHand pinch sits directly over the lined paper
  slerpBone('rightShoulder', 0.04, 0.08, -0.06, 'XYZ', notesEnv);
  slerpBone('rightUpperArm', -0.28, 0.80 + (lineProgress - 0.5) * 0.08, 0.16, 'XYZ', notesEnv);
  slerpBone('rightLowerArm', 0.20 + microScribble * 0.35, 1.56 + (lineProgress - 0.5) * 0.10, -0.20, 'XYZ', notesEnv);
  slerpBone('rightHand', 0.18, 0.12, -0.16 + microScribble * 0.4, 'XYZ', notesEnv);
}

function updateNotesProps() {
  const show = notesEnv > 0.25 && Boolean(vrm);
  if (notebookGroup) {
    notebookGroup.visible = show;
    if (show) {
      if (vrm.humanoid) vrm.humanoid.update();
      vrm.scene.updateMatrixWorld(true);
      const lHand = getRawBone('leftHand') || getBone('leftHand');
      if (lHand) {
        lHand.getWorldPosition(_v1);
        // Anchor straight & level clipboard so its +X edge sits directly inside the left hand grip
        notebookGroup.position.set(_v1.x - 0.100, _v1.y + 0.024, _v1.z + 0.024);
        notebookGroup.rotation.set(0.32, 0, 0);
        notebookGroup.updateMatrixWorld(true);
      }
    }
  }
  if (penMesh) {
    penMesh.visible = show;
    if (show && notebookGroup) {
      const idxNode = getRawBone('rightIndexProximal') || getBone('rightIndexProximal');
      const thbNode = getRawBone('rightThumbProximal') || getBone('rightThumbProximal');
      const rHand = getRawBone('rightHand') || getBone('rightHand');
      if (rHand) {
        const cycle = notesTime % 6.0;
        const isGlancing = cycle > 4.2;
        const writePhase = isGlancing ? 0 : cycle;
        const lineIdx = Math.floor((writePhase / 4.2) * 2);
        const lineProgress = ((writePhase / 4.2) * 2) % 1;
        const sweepX = -0.042 + lineProgress * 0.064 + Math.sin(writePhase * 15.0) * 0.004;
        const lineZ = lineIdx === 0 ? 0.008 : 0.036;

        _v1.set(sweepX, 0.0145, lineZ);
        notebookGroup.localToWorld(_v1);
        if (isGlancing) _v1.y += 0.022;

        if (idxNode && thbNode) {
          idxNode.getWorldPosition(_v2);
          const _vTmp = new THREE.Vector3();
          thbNode.getWorldPosition(_vTmp);
          _v2.add(_vTmp).multiplyScalar(0.5);
        } else {
          rHand.getWorldPosition(_v2);
          _v2.y += 0.014;
          _v2.z += 0.006;
        }

        // If pinch is close to the tip, point pen from tip through pinch; otherwise anchor grip at pinch
        const dist = _v2.distanceTo(_v1);
        _v2.sub(_v1);
        if (_v2.y < 0.035) _v2.y = 0.035;
        _v2.normalize();
        if (dist > 0.095) {
          // Keep pen physically held inside the right-hand pinch rather than floating detached
          penMesh.position.copy(_v1).addScaledVector(_v2, Math.max(0, dist - 0.055));
        } else {
          penMesh.position.copy(_v1);
        }
        penMesh.quaternion.setFromUnitVectors(_UP, _v2);
      }
    }
  }
}

const FINGER_PROFILES = [
  ['Index', 0.30, 0.34, 0.20],
  ['Middle', 0.36, 0.40, 0.24],
  ['Ring', 0.42, 0.46, 0.28],
  ['Little', 0.48, 0.52, 0.32],
];

const TRIPOD_PEN_GRIP = [
  [0.78, 0.90, 0.45],
  [0.94, 1.02, 0.52],
  [1.15, 1.20, 0.65],
  [1.24, 1.26, 0.70],
];
const CLIPBOARD_HOLD_FINGERS = [
  [0.62, 0.78, 0.45],
  [0.68, 0.84, 0.50],
  [0.72, 0.88, 0.54],
  [0.76, 0.90, 0.56],
];

function applyOrganicFingers(t) {
  if (!vrm) return;
  const meta = CATALOG_MAP.get(currentActionName);
  const isSpeaking = state === 'speaking' || (meta && meta.group === 'talk');

  for (const side of ['left', 'right']) {
    const s = side === 'right' ? 1 : -1;
    const sideOff = side === 'right' ? 0 : 1.7;
    const isRightWave = side === 'right' && waveActive && waveEnv > 0.08;
    const isNotesMode = notesEnv > 0.1;

    for (let idx = 0; idx < FINGER_PROFILES.length; idx++) {
      const [fName, b1, b2, b3] = FINGER_PROFILES[idx];
      const mod = isSpeaking
        ? -smoothMouth * 0.10 + Math.sin(t * 2.5 + idx * 0.85 + sideOff) * 0.075
        : Math.sin(t * 1.15 + idx * 0.75 + sideOff) * 0.045;

      const joints = [
        [`${side}${fName}Proximal`, b1 + mod, 0],
        [`${side}${fName}Intermediate`, b2 + mod * 1.15, 1],
        [`${side}${fName}Distal`, b3 + mod * 0.6, 2],
      ];
      for (const [jName, ang, jIdx] of joints) {
        const bone = getBone(jName);
        if (!bone) continue;
        if (isRightWave) {
          _e1.set(0, 0, 0.05 * s, 'XYZ');
          _q1.setFromEuler(_e1);
          bone.quaternion.slerp(_q1, waveEnv);
        } else if (isNotesMode) {
          const targetAng = side === 'right'
            ? TRIPOD_PEN_GRIP[idx][jIdx]
            : CLIPBOARD_HOLD_FINGERS[idx][jIdx];
          _e1.set(0, 0, targetAng * s, 'XYZ');
          _q1.setFromEuler(_e1);
          bone.quaternion.slerp(_q1, notesEnv);
        } else {
          _e1.set(0, 0, Math.max(0.08, ang) * s, 'XYZ');
          _q1.setFromEuler(_e1);
          bone.quaternion.slerp(_q1, isSpeaking ? 0.55 : 0.72);
        }
      }
    }

    // Thumb adduction (-Y*s brings thumb inward toward index) + flexion (+X toward palm, +Z*s curl)
    for (const [jName, rx, ry, rz, nRx, nRy, nRz, lRx, lRy, lRz] of [
      [`${side}ThumbMetacarpal`, 0.28, -0.54, 0.18, 0.36, -0.62, 0.28, 0.24, -0.45, 0.20],
      [`${side}ThumbProximal`,   0.16, -0.18, 0.22, 0.22, -0.20, 0.30, 0.14, -0.15, 0.22],
      [`${side}ThumbDistal`,     0.10, -0.10, 0.24, 0.12, -0.10, 0.28, 0.08, -0.08, 0.18],
    ]) {
      const bone = getBone(jName);
      if (!bone) continue;
      if (isRightWave) {
        const wRx = jName.includes('Metacarpal') ? 0.08 : (jName.includes('Proximal') ? 0.04 : 0.02);
        const wRy = jName.includes('Metacarpal') ? -0.35 : (jName.includes('Proximal') ? -0.10 : -0.05);
        const wRz = jName.includes('Metacarpal') ? 0.06 : 0.08;
        _e1.set(wRx, wRy * s, wRz * s, 'YXZ');
        _q1.setFromEuler(_e1);
        bone.quaternion.slerp(_q1, waveEnv);
      } else if (isNotesMode && side === 'right') {
        _e1.set(nRx, nRy * s, nRz * s, 'YXZ');
        _q1.setFromEuler(_e1);
        bone.quaternion.slerp(_q1, notesEnv);
      } else if (isNotesMode && side === 'left') {
        _e1.set(lRx, lRy * s, lRz * s, 'YXZ');
        _q1.setFromEuler(_e1);
        bone.quaternion.slerp(_q1, notesEnv);
      } else {
        _e1.set(rx, ry * s, rz * s, 'YXZ');
        _q1.setFromEuler(_e1);
        bone.quaternion.slerp(_q1, 0.78);
      }
    }
  }
}

function updateExpressions(dt, t) {
  if (!vrm || !vrm.expressionManager) return;
  const em = vrm.expressionManager;

  // Natural blinking
  blinkTimer -= dt;
  if (blinkTimer <= 0 && blinkProgress < 0) {
    blinkProgress = 0;
    blinkTimer = 2.4 + Math.random() * 3.2;
  }
  let blinkVal = 0;
  if (blinkProgress >= 0) {
    blinkProgress += dt * 7.5;
    if (blinkProgress >= 1) {
      blinkProgress = -1;
      blinkVal = 0;
    } else {
      blinkVal = Math.sin(blinkProgress * Math.PI);
    }
  }
  em.setValue('blink', blinkVal);

  // Smooth multi-vowel lip-sync strictly when counselor is speaking
  const counselorSpeaking = state === 'speaking' || mouthLevel > 0.02;
  const targetMouth = counselorSpeaking ? Math.max(0.16, mouthLevel) : 0;
  smoothMouth = THREE.MathUtils.lerp(smoothMouth, targetMouth, Math.min(1, dt * 16));

  if (smoothMouth > 0.02) {
    const v1 = 0.5 + 0.5 * Math.sin(t * 9.5);
    const v2 = 0.5 + 0.5 * Math.cos(t * 13.0);
    em.setValue('aa', smoothMouth * (0.45 + 0.4 * v1));
    em.setValue('ih', smoothMouth * 0.35 * v2);
    em.setValue('oh', smoothMouth * 0.28 * (1 - v1));
    em.setValue('ee', smoothMouth * 0.18 * v2);
  } else {
    em.setValue('aa', 0);
    em.setValue('ih', 0);
    em.setValue('oh', 0);
    em.setValue('ee', 0);
  }

  const effectiveMood = moodPreset !== 'neutral' ? moodPreset : (actionMoodOverride || 'neutral');
  // Keep VRM mouth-opening presets (happy/relaxed/surprised) strictly 0 when not speaking!
  let tHappy = 0;
  let tRelaxed = 0;
  let tSad = 0;
  let tSurprised = 0;

  let tBrwFun = 0.04;
  let tBrwSorrow = 0;
  let tBrwSurp = 0;
  let tEyeFun = 0.06;
  let tEyeJoy = 0;
  let tEyeSorrow = 0;
  let tMthUp = 0.08;
  let tMthSorrow = 0;

  if (effectiveMood === 'sad_empathy') {
    tSad = 0.18;
    tBrwSorrow = 0.62 + 0.06 * Math.sin(t * 1.1);
    tEyeSorrow = 0.32;
    tMthSorrow = 0.24;
    tBrwFun = 0;
    tEyeFun = 0;
    tMthUp = 0;
  } else if (effectiveMood === 'empathy') {
    tBrwSorrow = 0.36;
    tEyeSorrow = 0.18;
    tMthSorrow = 0.14;
    tBrwFun = 0;
    tEyeFun = 0.05;
    tMthUp = 0;
  } else if (effectiveMood === 'sincere') {
    tBrwSorrow = 0.14;
    tEyeFun = 0.12;
    tMthUp = 0.06;
  } else if (effectiveMood === 'warm') {
    tBrwFun = 0.20;
    tEyeFun = 0.28;
    tMthUp = 0.34;
  } else if (effectiveMood === 'happy') {
    if (counselorSpeaking) tHappy = 0.15;
    tBrwFun = 0.28;
    tEyeFun = 0.22;
    tEyeJoy = 0.35;
    tMthUp = 0.45;
  } else if (effectiveMood === 'curious' || state === 'thinking' || state === 'critique') {
    tBrwSurp = 0.16 + 0.04 * Math.sin(t * 1.4);
    tEyeFun = 0.04;
    tMthUp = 0.04;
  } else if (state === 'listening' || userTalking) {
    tBrwFun = 0.10;
    tEyeFun = 0.14;
    tMthUp = 0.16;
  } else if (counselorSpeaking) {
    tBrwFun = 0.10;
    tEyeFun = 0.14;
    tMthUp = 0.14;
  }

  // Real-time visual reciprocity from local user camera (keeps mouth closed)
  const visionFresh = userVision.active && (performance.now() - userVision.lastTs < 1500);
  if (visionFresh) {
    if (userVision.eyeContact) {
      tEyeFun = Math.min(0.85, tEyeFun + 0.10);
      tMthUp = Math.min(0.85, tMthUp + 0.10);
    }
    if (userVision.smile > 0.15) {
      tEyeFun = Math.min(0.85, tEyeFun + userVision.smile * 0.24);
      tBrwFun = Math.min(0.85, tBrwFun + userVision.smile * 0.16);
      tMthUp = Math.min(0.85, tMthUp + userVision.smile * 0.26);
    }
    if (userVision.brow > 0.20) {
      tBrwSorrow = Math.min(0.85, tBrwSorrow + userVision.brow * 0.30);
      tEyeSorrow = Math.min(0.85, tEyeSorrow + userVision.brow * 0.14);
    }
  }

  const blend = Math.min(1, dt * 4.5);
  curExpr.happy = THREE.MathUtils.lerp(curExpr.happy, tHappy, blend);
  curExpr.relaxed = THREE.MathUtils.lerp(curExpr.relaxed, tRelaxed, blend);
  curExpr.sad = THREE.MathUtils.lerp(curExpr.sad, tSad, blend);
  curExpr.surprised = THREE.MathUtils.lerp(curExpr.surprised, tSurprised, blend);

  curFace.brwFun = THREE.MathUtils.lerp(curFace.brwFun, tBrwFun, blend);
  curFace.brwSorrow = THREE.MathUtils.lerp(curFace.brwSorrow, tBrwSorrow, blend);
  curFace.brwSurp = THREE.MathUtils.lerp(curFace.brwSurp, tBrwSurp, blend);
  curFace.eyeFun = THREE.MathUtils.lerp(curFace.eyeFun, tEyeFun, blend);
  curFace.eyeJoy = THREE.MathUtils.lerp(curFace.eyeJoy, tEyeJoy, blend);
  curFace.eyeSorrow = THREE.MathUtils.lerp(curFace.eyeSorrow, tEyeSorrow, blend);
  curFace.mthUp = THREE.MathUtils.lerp(curFace.mthUp, tMthUp, blend);
  curFace.mthSorrow = THREE.MathUtils.lerp(curFace.mthSorrow, tMthSorrow, blend);

  em.setValue('happy', curExpr.happy);
  em.setValue('relaxed', curExpr.relaxed);
  em.setValue('sad', curExpr.sad);
  em.setValue('surprised', curExpr.surprised);
}

function applyFineFaceMorphs() {
  if (!faceMorphMeshes.length) return;
  setFaceMorph('Fcl_BRW_Fun', curFace.brwFun);
  setFaceMorph('Fcl_BRW_Sorrow', curFace.brwSorrow);
  setFaceMorph('Fcl_BRW_Surprised', curFace.brwSurp);
  setFaceMorph('Fcl_EYE_Fun', curFace.eyeFun);
  setFaceMorph('Fcl_EYE_Joy', curFace.eyeJoy);
  setFaceMorph('Fcl_EYE_Sorrow', curFace.eyeSorrow);
  const counselorSpeaking = state === 'speaking' || mouthLevel > 0.02;
  setFaceMorph('Fcl_MTH_Up', counselorSpeaking ? 0 : curFace.mthUp);
  setFaceMorph('Fcl_MTH_Sorrow', counselorSpeaking ? 0 : curFace.mthSorrow);
}

function updateRandomizedBehaviors(dt) {
  if (!vrm) return;
  if (state === 'speaking') {
    talkRotateTimer -= dt;
    if (talkRotateTimer <= 0) {
      talkRotateTimer = 18 + Math.random() * 10;
      playAction(pickRandom(TALK_POOL, currentActionName), { loop: true });
    }
  } else if (userTalking && (state === 'listening' || state === 'idle')) {
    nodRotateTimer -= dt;
    if (nodRotateTimer <= 0) {
      nodRotateTimer = 6 + Math.random() * 3.5;
      if (Math.random() < 0.14) {
        playAction(pickRandom(LEAN_POOL, currentBaseName), { loop: true });
      } else if (!IDLE_POOL.includes(currentBaseName)) {
        playAction(pickRandom(IDLE_POOL), { loop: true });
      }
      playAction(pickRandom(NOD_POOL, currentActionName), { loop: true });
    }
  } else if (state === 'idle' || state === 'listening') {
    ambientTimer -= dt;
    if (ambientTimer <= 0) {
      ambientTimer = 36 + Math.random() * 20;
      const r = Math.random();
      const pool = r < 0.06 ? ['think_fbx'] : (r < 0.22 ? LEAN_POOL : IDLE_POOL);
      playAction(pickRandom(pool, currentBaseName), { loop: true });
    }
  }
}

function applySighOverlay(dt) {
  if (!vrm) return;
  const targetEnv = sighActive ? 1 : 0;
  sighEnv = THREE.MathUtils.lerp(sighEnv, targetEnv, Math.min(1, dt * 4.5));
  if (sighEnv < 0.01) {
    sighEnv = 0;
    return;
  }
  if (sighActive) sighTime += dt;

  const dur = 3.6;
  const env = smoothstep(0, 0.45, sighTime) * (1 - smoothstep(dur - 0.65, dur, sighTime));
  const inhale = smoothstep(0.1, 1.35, sighTime) * (1 - smoothstep(1.35, 3.2, sighTime));
  const settle = smoothstep(1.35, 2.5, sighTime) * (1 - smoothstep(2.8, dur, sighTime));
  const w = sighEnv * env;

  const slerpBone = (bName, x, y, z, order, weight) => {
    const bone = getBone(bName);
    if (!bone || weight <= 0.001) return;
    _e1.set(x, y, z, order);
    _q1.setFromEuler(_e1);
    bone.quaternion.slerp(_q1, weight);
  };

  // Gentle seated breath: chest & shoulders lift softly on inhale, then settle into warm empathy
  slerpBone('spine', -0.02 * inhale + 0.03 * settle, 0, 0, 'XYZ', w * 0.55);
  slerpBone('chest', -0.04 * inhale + 0.03 * settle, 0, 0, 'XYZ', w * 0.65);
  slerpBone('leftShoulder', 0, 0, 0.035 * inhale, 'XYZ', w * 0.5);
  slerpBone('rightShoulder', 0, 0, -0.035 * inhale, 'XYZ', w * 0.5);
  slerpBone('neck', 0.02 * settle, 0.02 * settle, 0.045 * env, 'XYZ', w * 0.6);
  slerpBone('head', 0.04 * settle, 0.03 * settle, 0.055 * env, 'XYZ', w * 0.65);

  if (sighActive && sighTime >= dur) {
    sighActive = false;
    const next = sighReturnTarget || 'sit_idle';
    if (next !== currentBaseName) {
      playAction(next, { loop: true });
    } else {
      currentActionName = next;
      actionMoodOverride = CATALOG_MAP.get(next)?.mood || null;
    }
  }
}

function animate() {
  animFrameId = requestAnimationFrame(animate);
  if (isPaused) return;

  const dt = Math.min(clock.getDelta(), 0.05);
  actionTime += dt;

  updateRandomizedBehaviors(dt);

  if (mixer) {
    mixer.update(dt);
  }
  if (headMixer && headAction) {
    headMixer.update(dt);
  }

  if (vrm) {
    vrm.scene.position.y = seatedBaseY;
    vrm.scene.position.z = cfg.charOffsetZ;
    applyFlatSeatedLegs();
    applyHeadUpForwardLean(dt);
    applyNotesOverlay(dt);
    applySighOverlay(dt);
    softAlignHeadForward(dt);

    // Real-time mutual eye-contact micro-nod acknowledgment
    const visionFresh = userVision.active && (performance.now() - userVision.lastTs < 1500);
    if (eyeAckCooldown > 0) eyeAckCooldown = Math.max(0, eyeAckCooldown - dt);
    if (visionFresh && userVision.eyeContact) {
      eyeContactDur += dt;
      if (eyeContactDur > 0.85 && eyeAckCooldown <= 0 && (state === 'idle' || state === 'listening') && !notesActive && !waveActive) {
        eyeAckTimer = 0.65;
        eyeAckCooldown = 8.5;
      }
    } else {
      eyeContactDur = Math.max(0, eyeContactDur - dt * 1.5);
    }
    if (eyeAckTimer > 0) {
      eyeAckTimer = Math.max(0, eyeAckTimer - dt);
      const ackPitch = Math.sin((1 - eyeAckTimer / 0.65) * Math.PI) * 0.055;
      const headNodeAck = getBone('head');
      if (headNodeAck) {
        _e1.set(ackPitch, 0, 0, 'XYZ');
        _q1.setFromEuler(_e1);
        headNodeAck.quaternion.multiply(_q1);
      }
    }

    enforceBodyClearance(dt);
    applyWaveOverlay(dt);
    applyOrganicFingers(actionTime);
    updateNotesProps();
    updateExpressions(dt, actionTime);

    // Realistic eye micro-saccades locked warmly toward the user's eyes (or down at notes when writing)
    if (vrm.lookAt && lookTarget && camera) {
      const headNode = getRawBone('head') || getBone('head');
      let eyeY = 1.08;
      if (headNode) {
        headNode.getWorldPosition(_v2);
        eyeY = _v2.y + 0.04;
      }

      const isWritingDown = notesActive && notesEnv > 0.3 && (notesTime % 6.0) <= 4.2;
      if (isWritingDown && notebookGroup) {
        notebookGroup.getWorldPosition(_v1);
        _v1.y += 0.02;
        curLookPos.lerp(_v1, Math.min(1, dt * 8));
        lookTarget.position.copy(curLookPos);
      } else {
        saccadeTimer -= dt;
        if (saccadeTimer <= 0) {
          saccadeTimer = 2.2 + Math.random() * 2.3;
          const isThinking = state === 'thinking' || state === 'critique' || currentActionName === 'think_fbx';
          if (isThinking && Math.random() < 0.45) {
            eyeJitterX = 0.18;
            eyeJitterY = 0.10;
            thinkGlanceUntil = actionTime + 0.9;
          } else {
            eyeJitterX = (Math.random() - 0.5) * 0.08;
            eyeJitterY = (Math.random() - 0.5) * 0.05;
          }
        }
        if (thinkGlanceUntil > 0 && actionTime > thinkGlanceUntil) {
          thinkGlanceUntil = 0;
          eyeJitterX = (Math.random() - 0.5) * 0.06;
          eyeJitterY = (Math.random() - 0.5) * 0.04;
        }
        if (notesActive && (notesTime % 6.0) > 4.2) {
          eyeJitterX = 0;
          eyeJitterY = 0;
        }

        let jx = eyeJitterX;
        let jy = eyeJitterY;
        let trackX = 0;
        if (visionFresh && userVision.eyeContact) {
          jx *= 0.25;
          jy *= 0.25;
          trackX = -THREE.MathUtils.clamp(userVision.headYaw * 0.14, -0.08, 0.08);
        }

        _v1.set(camera.position.x + jx + trackX, eyeY + jy, camera.position.z);
        curLookPos.lerp(_v1, Math.min(1, dt * 8));
        lookTarget.position.copy(curLookPos);
      }
    }

    vrm.update(dt);
    applyFineFaceMorphs();
  }

  if (renderer && scene && camera) {
    renderer.render(scene, camera);
  }
}

async function loadVRMModel(url) {
  if (!scene) return false;
  mocapGen += 1;
  const gen = mocapGen;

  if (vrm) {
    if (mixer) {
      mixer.stopAllAction();
      mixer = null;
    }
    if (headMixer) {
      headMixer.stopAllAction();
      headMixer = null;
    }
    scene.remove(vrm.scene);
    VRMUtils.deepDispose(vrm.scene);
    vrm = null;
  }
  clips = {};
  headClips = {};
  loadingClips = {};
  activeAction = null;
  headAction = null;
  curNeckQ = null;
  curHeadQ = null;
  waveActive = false;
  notesActive = false;
  notesEnv = 0;
  sighActive = false;
  sighEnv = 0;
  faceMorphMeshes = [];

  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));

  try {
    const gltf = await loader.loadAsync(`${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`);
    if (gen !== mocapGen) return false;

    vrm = gltf.userData.vrm;
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);

    vrm.scene.traverse((obj) => {
      if (obj.isMesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        obj.frustumCulled = false;
        if (obj.morphTargetDictionary && obj.morphTargetInfluences) {
          faceMorphMeshes.push(obj);
        }
      }
    });

    scene.add(vrm.scene);
    mixer = new THREE.AnimationMixer(vrm.scene);
    headMixer = new THREE.AnimationMixer(vrm.scene);

    mixer.addEventListener('finished', () => {
      if (returnTarget) {
        const next = returnTarget;
        returnTarget = null;
        playAction(next, { loop: true });
      }
    });

    headMixer.addEventListener('finished', () => {
      if (headAction) {
        headAction.fadeOut(0.25);
        headAction = null;
      }
      if (headReturnTarget) {
        const next = headReturnTarget;
        headReturnTarget = null;
        if (next !== currentBaseName) {
          playAction(next, { loop: true });
        }
      }
    });

    if (vrm.lookAt && lookTarget) {
      vrm.lookAt.target = lookTarget;
    }

    calibrateSeatedScene();
    updateCamera();
    preloadCoreClips(gen);
    return true;
  } catch (err) {
    console.error('[Avatar3D] Failed to load VRM:', err);
    return false;
  }
}

export function playAction(name, opts = {}) {
  const id = CATALOG_MAP.has(name) ? name : 'sit_idle';
  const meta = CATALOG_MAP.get(id);
  const loop = opts.loop !== undefined ? opts.loop : meta.loop;
  const ret = opts.returnTo !== undefined ? opts.returnTo : (loop ? null : 'sit_idle');

  currentActionName = id;
  actionMoodOverride = meta.mood || null;
  actionTime = 0;

  if (!mixer || !vrm) return false;

  if (meta.layer === 'notes') {
    if ((!activeAction || currentBaseName !== 'sit_idle') && clips.sit_idle) {
      startBaseClipNow('sit_idle', true, null);
    }
    waveActive = false;
    sighActive = false;
    notesActive = true;
    notesTime = 0;
    return true;
  }

  notesActive = false;

  if (meta.layer === 'sigh') {
    if ((!activeAction || currentBaseName !== 'sit_idle') && clips.sit_idle) {
      startBaseClipNow('sit_idle', true, null);
    }
    waveActive = false;
    sighActive = true;
    sighTime = 0;
    sighReturnTarget = ret || 'sit_idle';
    return true;
  }

  sighActive = false;

  if (meta.layer === 'wave') {
    if ((!activeAction || currentBaseName !== 'sit_idle') && clips.sit_idle) {
      startBaseClipNow('sit_idle', true, null);
    }
    waveActive = true;
    waveStyle = meta.waveStyle || 'greet';
    waveTime = 0;
    waveReturnTarget = ret || 'sit_idle';
    return true;
  }

  waveActive = false;

  if (meta.layer === 'head') {
    if (headClips[id]) {
      return startHeadOverlayNow(id, loop, ret);
    }
    const reqGen = mocapGen;
    ensureClipLoaded(id, reqGen).then((clip) => {
      if (clip && reqGen === mocapGen && currentActionName === id) {
        startHeadOverlayNow(id, loop, ret);
      }
    });
    return true;
  }

  if (clips[id]) {
    return startBaseClipNow(id, loop, ret);
  }

  const reqGen = mocapGen;
  ensureClipLoaded(id, reqGen).then((clip) => {
    if (clip && reqGen === mocapGen && currentActionName === id) {
      startBaseClipNow(id, loop, ret);
    }
  });
  return true;
}

export async function init(canvas, url = '/avatars/counselor.vrm') {
  canvasEl = canvas;
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf4ede2);

  const w = canvas.clientWidth || 640;
  const h = canvas.clientHeight || 480;
  camera = new THREE.PerspectiveCamera(34, w / h, 0.1, 30);

  const hemi = new THREE.HemisphereLight(0xfff8ee, 0xd8c8b4, 1.15);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xfff4e6, 1.35);
  keyLight.position.set(1.8, 3.4, 2.8);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.bias = -0.0005;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xf6efe6, 0.45);
  fillLight.position.set(-2.0, 2.0, 2.0);
  scene.add(fillLight);

  lookTarget = new THREE.Object3D();
  lookTarget.position.copy(curLookPos);
  scene.add(lookTarget);

  buildRoom();
  rebuildChair();
  buildProps();
  resize();

  if (typeof ResizeObserver !== 'undefined') {
    resizeObs = new ResizeObserver(() => resize());
    resizeObs.observe(canvas);
  }

  if (!animFrameId) {
    clock.start();
    animate();
  }

  return loadVRMModel(url);
}

export function reload(url = '/avatars/counselor.vrm') {
  return loadVRMModel(url);
}

export function getConfig() {
  return { ...cfg };
}

export function setConfig(partial) {
  Object.assign(cfg, partial || {});
  if (vrm) {
    calibrateSeatedScene();
    updateCamera();
  }
}

export function adjustZoom(delta) {
  cfg.camDist = THREE.MathUtils.clamp(cfg.camDist + delta, 1.1, 3.6);
  updateCamera();
}

export function getAvailableActions() {
  return MOCAP_CATALOG.map((item) => item.id);
}

export function getActionCatalog() {
  return MOCAP_CATALOG.map((item) => ({ ...item }));
}

export function setLegMode() {
  // Legs are kept neatly closed and flat-seated in upper-body video-call mode
}

export function setMoodPreset(preset) {
  moodPreset = preset || 'neutral';
}

export function setState(s) {
  state = s || 'idle';
  if (state === 'speaking') {
    talkRotateTimer = 18 + Math.random() * 10;
    playAction(pickRandom(TALK_POOL), { loop: true });
  } else if (state === 'thinking' || state === 'critique') {
    playAction(pickRandom(THINK_POOL), { loop: true });
  } else if (state === 'listening') {
    if (userTalking) {
      playAction(pickRandom(NOD_POOL), { loop: true });
    } else {
      playAction(pickRandom(IDLE_POOL), { loop: true });
    }
  } else {
    playAction('sit_idle', { loop: true });
  }
}

export function setTalking(v) {
  userTalking = Boolean(v);
  if (state === 'speaking' || state === 'thinking' || state === 'critique') return;
  if (userTalking) {
    nodRotateTimer = 6 + Math.random() * 3.5;
    if (Math.random() < 0.14) {
      playAction(pickRandom(LEAN_POOL), { loop: true });
    }
    playAction(pickRandom(NOD_POOL), { loop: true });
  } else {
    if (headAction) {
      headAction.fadeOut(0.25);
      headAction = null;
    }
    if (currentBaseName !== 'sit_idle') {
      playAction('sit_idle', { loop: true });
    }
  }
}

export function setMouth(level) {
  mouthLevel = THREE.MathUtils.clamp(Number(level) || 0, 0, 1);
}

export function setMoodFromThink(think) {
  const txt = String(think || '').toLowerCase();
  if (/难过|伤心|痛苦|哭|委屈|崩溃|绝望|无助|孤单|抑郁|失落|心疼|悲伤|低落|sad|cry|grief|pain|hurt|lonely|depressed/.test(txt)) {
    moodPreset = 'sad_empathy';
    if (!userTalking && (state === 'idle' || state === 'listening')) {
      playAction('sit_empathy', { loop: false, returnTo: 'sit_idle' });
    }
  } else if (/共情|抱抱|理解|焦虑|压力|疲惫|害怕|担心|empathy|anxious|stress|comfort/.test(txt)) {
    moodPreset = 'empathy';
  } else if (/开心|高兴|棒|鼓励|欣慰|温暖|happy|warm|proud/.test(txt)) {
    moodPreset = 'warm';
  } else if (/思考|记录|分析|探索|好奇|curious|think/.test(txt)) {
    moodPreset = 'curious';
  } else {
    moodPreset = 'neutral';
  }
}

export function resize() {
  if (!canvasEl || !renderer || !camera) return;
  const w = canvasEl.clientWidth || 640;
  const h = canvasEl.clientHeight || 480;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

export function pause() {
  isPaused = true;
}

export function resume() {
  isPaused = false;
  clock.getDelta();
}

export function setUserVision(v) {
  if (!v || !v.active) {
    userVision.active = false;
    return;
  }
  userVision.active = true;
  userVision.eyeContact = Boolean(v.eyeContact);
  userVision.smile = Number(v.smile) || 0;
  userVision.brow = Number(v.brow) || 0;
  userVision.headYaw = Number(v.headYaw) || 0;
  userVision.headDown = Number(v.headDown) || 0;
  userVision.lastTs = Number(v.ts) || performance.now();
}

export function isReady() {
  return Boolean(vrm);
}

window.Avatar3D = {
  init,
  reload,
  getConfig,
  setConfig,
  adjustZoom,
  playAction,
  getAvailableActions,
  getActionCatalog,
  setLegMode,
  setMoodPreset,
  setState,
  setTalking,
  setMouth,
  setMoodFromThink,
  setUserVision,
  resize,
  pause,
  resume,
  isReady,
};
