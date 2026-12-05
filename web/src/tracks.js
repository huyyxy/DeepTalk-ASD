export const FPS = 25;
export const WINDOW = 9;
export const PIXELS = 112 * 112;

export class FaceTracks {
  visible = [];

  update(faces, time) {
    const previous = new Map(this.visible.map(track => [track.id, track]));
    this.visible = faces.map(({ id, nativeId, box, mouth }) => {
      let track = previous.get(id);
      if (!track || track.nativeId !== nativeId || time - track.seen > 0.35) {
        track = { id, nativeId, frames: [], score: null, scoredAt: -Infinity, segmentStart: time };
      }
      return Object.assign(track, { box, mouth, seen: time });
    });
  }
}

// Select actual camera images on the same 40 ms grid as the audio window.
// Small camera jitter is expected. A long gap invalidates the entire track window.
export function alignedFrames(history, start) {
  const selected = [];
  let index = 0;
  for (let i = 0; i < WINDOW; i++) {
    const target = start + i / FPS;
    while (index + 1 < history.length &&
           Math.abs(history[index + 1].time - target) < Math.abs(history[index].time - target)) index++;
    if (!history[index] || Math.abs(history[index].time - target) > 0.06) return null;
    selected.push(history[index].pixels);
  }
  return selected;
}
