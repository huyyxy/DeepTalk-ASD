// Match the Python Pikachu policy: cosine distance < 0.48, 60 seconds of history.
function cosine(a, b) {
  let dot = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    aa += a[i] ** 2;
    bb += b[i] ** 2;
  }
  return dot / Math.sqrt(aa * bb);
}

export class FaceHistory {
  nextId = 1;
  profiles = new Map();

  update(faces, time, extract) {
    const byNativeId = new Map();
    for (const [id, profile] of this.profiles) {
      if (time - profile.seen > 60) this.profiles.delete(id);
      else byNativeId.set(profile.nativeId, profile);
    }
    const assigned = faces.map(face => byNativeId.get(face.nativeId));
    const occupied = new Set(assigned.filter(Boolean));
    const candidates = [];
    const features = faces.map(({ quality = 0 }, i) => {
      const known = assigned[i];
      if (known?.feature && (quality <= known.quality || time - known.updated < 1)) return null;
      const feature = extract(i);
      if (feature && !assigned[i]) {
        for (const profile of this.profiles.values()) {
          if (occupied.has(profile) || !profile.feature) continue;
          const score = cosine(feature, profile.feature);
          if (score > 0.52) candidates.push({ score, i, profile });
        }
      }
      return feature;
    });
    for (const { i, profile } of candidates.sort((a, b) => b.score - a.score)) {
      if (assigned[i] || occupied.has(profile)) continue;
      assigned[i] = profile;
      occupied.add(profile);
    }
    return faces.map(({ nativeId, box, mouth, quality = 0 }, i) => {
      const profile = assigned[i] ?? { id: this.nextId++ };
      if (features[i] && (!profile.feature || quality >= profile.quality)) {
        Object.assign(profile, { feature: features[i], quality, updated: time });
      }
      Object.assign(profile, { nativeId, seen: time });
      this.profiles.set(profile.id, profile);
      return { id: profile.id, nativeId, box, mouth };
    });
  }
}
