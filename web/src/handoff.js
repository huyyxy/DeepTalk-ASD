export const TURN_SILENCE = 0.25;
export const EVIDENCE_TIMEOUT = 0.85;
const ENTRY_SCORE = 0.5;
const STRONG_SCORE = 0.75;
const EXIT_CHECKS = 3;

// All times use the media clock. Track objects identify a continuous face segment.
export class SpeakerHandoff {
  primary = null;
  pending = null;
  misses = 0;
  lastCheck = -Infinity;
  confirmed = false;
  voiced = 0;
  lastVoice = -Infinity;
  speaking = false;
  revision = 0;

  reset() {
    this.primary = this.pending = null;
    this.misses = 0;
    this.lastCheck = -Infinity;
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
      this.misses = 0;
      if (this.voiced && end - this.lastVoice >= TURN_SILENCE) this.reset();
    }
  }

  expire(time) {
    if (time - this.lastCheck >= EVIDENCE_TIMEOUT) {
      this.primary = this.pending = null;
      this.misses = 0;
    }
  }

  select(scores, end = this.lastVoice) {
    this.expire(end);
    this.lastCheck = end;
    let winner = null;
    let score = -Infinity;
    for (const [track, value] of scores) {
      if (Number.isFinite(value) && value > score) {
        winner = track;
        score = value;
      }
    }
    const current = scores.get(this.primary);
    const lead = score - (Number.isFinite(current) ? current : 0);
    const qualifies = this.primary === null ? score >= ENTRY_SCORE : score > 0.2 && lead >= 0.5;
    const strong = (this.primary === null ? score : lead) >= STRONG_SCORE;
    if (qualifies && (strong || winner === this.pending)) {
      this.primary = winner;
      this.pending = null;
      this.misses = 0;
      return;
    }
    this.pending = qualifies ? winner : null;
    const supported = Number.isFinite(current) && current > 0;
    this.misses = this.primary !== null && !supported ? this.misses + 1 : 0;
    if (this.misses >= EXIT_CHECKS) {
      this.primary = this.pending = null;
      this.misses = 0;
    }
  }
}
