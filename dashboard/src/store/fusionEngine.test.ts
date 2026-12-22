import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  cameraActive, cameraConfidence, cameraPersons, fusedPersons, fusionMode, hintStatus, hintToken,
  wifiPersons, type FusionPerson,
} from './appStore';
import {
  KP_NAMES, hintEndpoint, mediapipeToCoco, parseWifiPersons, resetHintThrottle, sendCameraHint,
  setBackendUrl, startFusionEngine,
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

describe('sendCameraHint', () => {
  // Far-apart timestamps so the 500 ms throttle never links two tests.
  let clock = 10_000_000_000_000;
  const tick = (): number => (clock += 10_000);
  const respond = (status: number) =>
    vi.fn(async (_url: string, _init?: RequestInit) => new Response('{}', { status }));

  afterEach(() => {
    vi.unstubAllGlobals();
    hintToken.value = '';
    setBackendUrl('');
  });

  it('posts an integer count and a clamped confidence to the same-origin path', async () => {
    setBackendUrl('');
    const fetchMock = respond(200);
    vi.stubGlobal('fetch', fetchMock);
    expect(await sendCameraHint(2.4, 1.7, tick())).toBe('sent');
    expect(hintStatus.value).toBe('sent');
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('/api/v1/camera-hint');
    expect(JSON.parse(init.body as string)).toEqual({ person_count: 2, confidence: 1, source: 'mediapipe' });
    expect((init.headers as Record<string, string>).Authorization).toBeUndefined();
  });

  it('sends the token as a bearer header and reports a refusal', async () => {
    const fetchMock = respond(401);
    vi.stubGlobal('fetch', fetchMock);
    hintToken.value = '  test-token ';
    expect(await sendCameraHint(1, 0.9, tick())).toBe('unauthorized');
    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer test-token');
    expect(hintStatus.value).toBe('unauthorized');
  });

  it('reports rejected bodies and unreachable servers', async () => {
    vi.stubGlobal('fetch', respond(422));
    expect(await sendCameraHint(1, 0.9, tick())).toBe('rejected');
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    expect(await sendCameraHint(1, 0.9, tick())).toBe('unreachable');
    expect(hintStatus.value).toBe('unreachable');
  });

  it('throttles to one request per 500 ms and skips unusable input', async () => {
    const fetchMock = respond(200);
    vi.stubGlobal('fetch', fetchMock);
    const t0 = tick();
    expect(await sendCameraHint(1, 0.9, t0)).toBe('sent');
    expect(await sendCameraHint(1, 0.9, t0 + 499)).toBeNull();
    expect(await sendCameraHint(1, Number.NaN, tick())).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('sends the camera count, not the blended count, in blend mode', async () => {
    // The WiFi count already contains earlier hints; sending max(camera, WiFi)
    // would feed a wrong count back to the server and keep it there.
    vi.stubGlobal('fetch', respond(200));
    startFusionEngine();
    const cam: FusionPerson = {
      id: 1, source: 'camera', confidence: 0.55,
      keypoints: KP_NAMES.map(name => ({ name, x: 10, y: 20, z: 0, confidence: 0.55 })),
    };
    // Set the scene first: 1 person on camera, 2 reported by WiFi.
    cameraPersons.value = [cam];
    cameraConfidence.value = 0.55;
    cameraActive.value = true;
    parseWifiPersons({ estimated_persons: 2, persons: [{ id: 1 }, { id: 2 }] });
    // Then let exactly one fusion run send a hint.
    const fetchMock = respond(200);
    vi.stubGlobal('fetch', fetchMock);
    resetHintThrottle();
    cameraConfidence.value = 0.56;
    await Promise.resolve();
    expect(fusionMode.value).toBe('blend');
    expect(fusedPersons.value).toHaveLength(2);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const body = JSON.parse((fetchMock.mock.calls[0][1] as RequestInit).body as string);
    expect(body.person_count).toBe(1);
  });

  it('lets an explicit backend origin override the proxied path', () => {
    setBackendUrl('http://127.0.0.1:8080/');
    expect(hintEndpoint()).toBe('http://127.0.0.1:8080/api/v1/camera-hint');
  });
});
