export const TURN_SILENCE = 0.25;
export const EVIDENCE_TIMEOUT = 0.85;
const ENTRY_SCORE = 0.5;
const STRONG_SCORE = 0.75;
const CHALLENGER_MIN = 0.2;
const SWITCH_LEAD = 0.5;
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
    const first = this.lastCheck === -Infinity;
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
    const entering = this.primary === null;
    // Allow for rounding at the lead boundary (e.g. 0.7 - 0.4).
    const lead = score - (Number.isFinite(current) ? current : 0) + 1e-9;
    const entry = first ? score > 0 : score >= ENTRY_SCORE;
    const qualifies = entering ? entry : score > CHALLENGER_MIN && lead >= SWITCH_LEAD;
    const strong = entering ? first || score >= STRONG_SCORE : lead >= STRONG_SCORE;
    if (qualifies && (strong || winner === this.pending)) {
      this.primary = winner;
      this.pending = null;
      this.misses = 0;
      return;
    }
    this.pending = qualifies ? winner : null;
    const supported = Number.isFinite(current) && current > 0;
    this.misses = !entering && !supported ? this.misses + 1 : 0;
    if (this.misses >= EXIT_CHECKS) {
      // Only carry evidence that also qualifies for reentry.
      this.primary = null;
      if (score < ENTRY_SCORE) this.pending = null;
      this.misses = 0;
    }
  }
}
