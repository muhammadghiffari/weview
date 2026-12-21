import { describe, expect, it } from 'vitest';
import {
  cameraActive, cameraConfidence, cameraPersons, fusedPersons, fusionMode, wifiPersons,
  type FusionPerson,
} from './appStore';
import {
  KP_NAMES, mediapipeToCoco, parseWifiPersons, setBackendUrl, startFusionEngine,
} from './fusionEngine';

describe('parseWifiPersons', () => {
  it('marks persons without keypoints from the server as placeholders', () => {
    parseWifiPersons({ estimated_persons: 2, persons: [{ id: 1 }, { id: 2 }] });
    expect(wifiPersons.value).toHaveLength(2);
    expect(wifiPersons.value.every(p => p.placeholder === true)).toBe(true);
  });

  it('does not mark persons that carry server keypoints', () => {
    const keypoints = KP_NAMES.map(name => ({ name, x: 100, y: 100, z: 0, confidence: 0.9 }));
    parseWifiPersons({ estimated_persons: 1, persons: [{ id: 7, keypoints }] });
    expect(wifiPersons.value[0].placeholder).toBeFalsy();
    expect(wifiPersons.value[0].keypoints[0].x).toBe(100);
  });
});

describe('fusion with placeholder WiFi persons', () => {
  it('keeps camera keypoints unchanged instead of blending them with a placeholder', () => {
    setBackendUrl('http://127.0.0.1:9'); // camera-hint POST fails fast and is ignored
    const cam: FusionPerson = {
      id: 1, source: 'camera', confidence: 0.5,
      keypoints: KP_NAMES.map(name => ({ name, x: 10, y: 20, z: 0, confidence: 0.5 })),
    };
    parseWifiPersons({ estimated_persons: 1, persons: [{ id: 1 }] });
    cameraPersons.value = [cam];
    cameraConfidence.value = 0.5; // blend zone
    cameraActive.value = true;
    startFusionEngine();
    expect(fusionMode.value).toBe('blend'); // 0.5 lies between the 0.30 and 0.70 thresholds
    const fused = fusedPersons.value[0];
    expect(fused.placeholder).toBeFalsy();
    expect(fused.keypoints[0].x).toBe(10);
    expect(fused.keypoints[0].y).toBe(20);
  });
});

describe('mediapipeToCoco', () => {
  it('maps the 33 MediaPipe landmarks to COCO-17 order', () => {
    const lms = Array.from({ length: 33 }, (_, i) => ({ x: i / 100, y: i / 100, z: 0, visibility: 1 }));
    const kps = mediapipeToCoco(lms);
    expect(kps).toHaveLength(17);
    // COCO 5 = left shoulder = MediaPipe 11; COCO 15 = left ankle = MediaPipe 27
    expect(kps[5].name).toBe('left_shoulder');
    expect(kps[5].y).toBeCloseTo(0.11 * 480);
    expect(kps[15].y).toBeCloseTo(0.27 * 480);
    // x is mirrored for the front-facing camera
    expect(kps[0].x).toBeCloseTo(640);
  });

  it('returns no keypoints for an incomplete landmark list', () => {
    expect(mediapipeToCoco([{ x: 0, y: 0, z: 0 }])).toEqual([]);
  });
});
