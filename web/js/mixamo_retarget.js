import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';

// Mixamo 标准骨骼名 -> VRM Humanoid 骨骼名（剥离 mixamorig / mixamorig1: 等前缀后匹配）
const RIG_MAP = {
  Hips: 'hips', Spine: 'spine', Spine1: 'chest', Spine2: 'upperChest',
  Neck: 'neck', Head: 'head',
  LeftShoulder: 'leftShoulder', LeftArm: 'leftUpperArm', LeftForeArm: 'leftLowerArm', LeftHand: 'leftHand',
  LeftHandThumb1: 'leftThumbMetacarpal', LeftHandThumb2: 'leftThumbProximal', LeftHandThumb3: 'leftThumbDistal',
  LeftHandIndex1: 'leftIndexProximal', LeftHandIndex2: 'leftIndexIntermediate', LeftHandIndex3: 'leftIndexDistal',
  LeftHandMiddle1: 'leftMiddleProximal', LeftHandMiddle2: 'leftMiddleIntermediate', LeftHandMiddle3: 'leftMiddleDistal',
  LeftHandRing1: 'leftRingProximal', LeftHandRing2: 'leftRingIntermediate', LeftHandRing3: 'leftRingDistal',
  LeftHandPinky1: 'leftLittleProximal', LeftHandPinky2: 'leftLittleIntermediate', LeftHandPinky3: 'leftLittleDistal',
  RightShoulder: 'rightShoulder', RightArm: 'rightUpperArm', RightForeArm: 'rightLowerArm', RightHand: 'rightHand',
  RightHandThumb1: 'rightThumbMetacarpal', RightHandThumb2: 'rightThumbProximal', RightHandThumb3: 'rightThumbDistal',
  RightHandIndex1: 'rightIndexProximal', RightHandIndex2: 'rightIndexIntermediate', RightHandIndex3: 'rightIndexDistal',
  RightHandMiddle1: 'rightMiddleProximal', RightHandMiddle2: 'rightMiddleIntermediate', RightHandMiddle3: 'rightMiddleDistal',
  RightHandRing1: 'rightRingProximal', RightHandRing2: 'rightRingIntermediate', RightHandRing3: 'rightRingDistal',
  RightHandPinky1: 'rightLittleProximal', RightHandPinky2: 'rightLittleIntermediate', RightHandPinky3: 'rightLittleDistal',
  LeftUpLeg: 'leftUpperLeg', LeftLeg: 'leftLowerLeg', LeftFoot: 'leftFoot', LeftToeBase: 'leftToes',
  RightUpLeg: 'rightUpperLeg', RightLeg: 'rightLowerLeg', RightFoot: 'rightFoot', RightToeBase: 'rightToes',
};

const normName = name => RIG_MAP[String(name || '').replace(/^mixamorig\d*:?/i, '')];

function findHipsNode(asset) {
  let found = null;
  asset.traverse(o => {
    if (!found && normName(o.name) === 'hips') found = o;
  });
  return found;
}

export async function loadMixamoAnimation(url, vrm, opts = {}) {
  const keepHipsPosition = opts.keepHipsPosition !== false;
  const armAbductRad = opts.armAbductRad ?? 0.11;
  const loader = new FBXLoader();
  const asset = await loader.loadAsync(url);
  const clip = THREE.AnimationClip.findByName(asset.animations, 'mixamo.com') || asset.animations?.[0];
  if (!clip) throw new Error('FBX 中没有动画轨道: ' + url);

  const tracks = [];
  const restRotInv = new THREE.Quaternion();
  const parentRestRot = new THREE.Quaternion();
  const qA = new THREE.Quaternion();
  const qAbductL = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), armAbductRad);
  const qAbductR = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -armAbductRad);

  const hipsNode = findHipsNode(asset);
  const motionHipsH = hipsNode ? Math.abs(hipsNode.position.y) : 0;
  const vrmHipsH = Math.abs(vrm.humanoid?.normalizedRestPose?.hips?.position?.[1] || 0.9);
  const hipsScale = motionHipsH > 0.001 ? (vrmHipsH / motionHipsH) : 0.01;
  const isVRM0 = vrm.meta?.metaVersion === '0';

  asset.updateMatrixWorld(true);

  for (const track of clip.tracks) {
    const dot = track.name.lastIndexOf('.');
    if (dot < 0) continue;
    const rawRig = track.name.slice(0, dot);
    const prop = track.name.slice(dot + 1);
    const vrmBone = normName(rawRig);
    if (!vrmBone) continue;
    const vrmNode = vrm.humanoid?.getNormalizedBoneNode(vrmBone);
    const mixNode = asset.getObjectByName(rawRig);
    if (!vrmNode || !mixNode) continue;

    if (track instanceof THREE.QuaternionKeyframeTrack && prop === 'quaternion') {
      mixNode.getWorldQuaternion(restRotInv).invert();
      if (mixNode.parent) mixNode.parent.getWorldQuaternion(parentRestRot);
      else parentRestRot.identity();

      const values = new Float32Array(track.values.length);
      for (let i = 0; i < track.values.length; i += 4) {
        qA.fromArray(track.values, i);
        qA.premultiply(parentRestRot).multiply(restRotInv);
        if (armAbductRad !== 0) {
          if (vrmBone === 'leftUpperArm') qA.premultiply(qAbductL);
          else if (vrmBone === 'rightUpperArm') qA.premultiply(qAbductR);
        }
        values[i] = isVRM0 ? -qA.x : qA.x;
        values[i + 1] = qA.y;
        values[i + 2] = isVRM0 ? -qA.z : qA.z;
        values[i + 3] = qA.w;
      }
      tracks.push(new THREE.QuaternionKeyframeTrack(`${vrmNode.name}.quaternion`, track.times, values));
    } else if (track instanceof THREE.VectorKeyframeTrack && prop === 'position' && keepHipsPosition && vrmBone === 'hips') {
      const values = track.values.map((v, i) => (isVRM0 && i % 3 !== 1 ? -v : v) * hipsScale);
      tracks.push(new THREE.VectorKeyframeTrack(`${vrmNode.name}.position`, track.times, values));
    }
  }

  return new THREE.AnimationClip(opts.name || 'mixamo', clip.duration, tracks);
}
