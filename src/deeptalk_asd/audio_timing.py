"""Audio packets use end-exclusive timestamps on the video clock."""

# A few milliseconds of callback jitter should not split a continuous waveform.
AUDIO_JITTER_SECONDS = 0.005


def packet_start(end, duration, previous_end):
    start = end - duration
    if previous_end is not None and abs(start - previous_end) <= AUDIO_JITTER_SECONDS:
        return previous_end
    return start
