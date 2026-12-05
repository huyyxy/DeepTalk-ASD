export const TURN_SILENCE = 0.25;

// All times use the media clock. Track objects identify a continuous face segment.
export class SpeakerHandoff {
  primary = null;
  pending = null;
  confirmed = false;
  voiced = 0;
  lastVoice = -Infinity;
  speaking = false;
  revision = 0;

  reset() {
    this.primary = this.pending = null;
    this.confirmed = this.speaking = false;
    this.voiced = 0;
    this.lastVoice = -Infinity;
    this.revision++;
  }

  observe(probability, end) {
    if (probability > 0.5) {
      if (end - this.lastVoice > TURN_SILENCE && this.voiced) this.reset();
      this.speaking = true;
      this.lastVoice = end;
      this.voiced += 0.032;
      this.confirmed ||= this.voiced >= 0.2;
    } else {
      if (this.speaking) this.revision++;
      this.speaking = false;
      this.pending = null;
      if (this.voiced && end - this.lastVoice >= TURN_SILENCE) this.reset();
    }
  }

  select(scores) {
    let winner = null;
    for (const [track, score] of scores) {
      if (winner === null || score > scores.get(winner)) winner = track;
    }
    if (winner === null || winner === this.primary) {
      this.pending = null;
      return;
    }
    const score = scores.get(winner);
    if (!this.primary) {
      if (score > 0) this.primary = winner;
      return;
    }
    const lead = score - (scores.get(this.primary) ?? 0);
    if (score > 0.2 && (lead >= 0.75 || (lead >= 0.5 && this.pending === winner))) {
      this.primary = winner;
      this.pending = null;
    } else {
      this.pending = score > 0.2 && lead >= 0.5 ? winner : null;
    }
  }
}
