#!/bin/bash
# record_meeting.sh — Capture desktop audio + microphone into a Whisper-ready WAV file.
#
# Usage:
#   ./record_meeting.sh                    # auto-named  meeting_YYYYMMDD_HHMM.wav
#   ./record_meeting.sh my_standup.wav     # custom output name
#
# Channel layout:
#   Stereo (default) keeps the two sources apart so transcribe.py can label
#   each transcript segment [ME] (microphone) or [REMOTE] (desktop audio).
#   Set TRANSCRIBER_RECORD_CHANNELS=mono for the old single mixed stream.

OUTPUT_FILE="${1:-meeting_$(date +%Y%m%d_%H%M%S).wav}"
CHANNELS="${TRANSCRIBER_RECORD_CHANNELS:-stereo}"

echo "🔍 Searching for PipeWire/PulseAudio devices..."

# Auto-detect the default sink monitor (system/desktop audio) and mic
DESKTOP_SINK=$(pactl info | grep "Default Sink" | awk '{print $3}').monitor
MIC_SOURCE=$(pactl info | grep "Default Source" | awk '{print $3}')

if [ -z "$DESKTOP_SINK" ] || [ -z "$MIC_SOURCE" ]; then
    echo "❌ Error: Could not automatically detect audio devices."
    echo "   Run 'pactl list short sources' to inspect available sources manually."
    exit 1
fi

# Guard against the Dummy Output bug present in some Pop!_OS 24.04 / kernel 6.16+ installs.
# If PipeWire loses track of the hardware device it falls back to a null sink named
# 'auto_null' or 'dummy', which would produce a silent recording with no warning.
if echo "$DESKTOP_SINK $MIC_SOURCE" | grep -qiE "dummy|auto_null"; then
    echo "❌ Error: A dummy/null audio device was detected - your PipeWire session has"
    echo "   lost track of the hardware. Reset it with:"
    echo ""
    echo "   systemctl --user restart wireplumber pipewire pipewire-pulse"
    echo ""
    echo "   Then re-run this script. If the problem persists, check kernel version with"
    echo "   'uname -r' - kernel 6.16.x has a known HDA audio regression on Pop!_OS 24.04."
    exit 1
fi

if [ "$CHANNELS" != "mono" ] && [ "$CHANNELS" != "stereo" ]; then
    echo "⚠️  Ignoring invalid TRANSCRIBER_RECORD_CHANNELS='$CHANNELS' (use mono or stereo)."
    CHANNELS="stereo"
fi

echo "🎙️  Microphone   : $MIC_SOURCE"
echo "🔊  System audio : $DESKTOP_SINK"
echo "💾  Output file  : $OUTPUT_FILE"
if [ "$CHANNELS" = "stereo" ]; then
    echo "🧭  Channels     : stereo (left = system audio, right = microphone)"
    # Provenance marker written before ffmpeg starts: transcribe.py only
    # attributes speakers when this file exists next to the WAV.
    printf '{\n  "version": 1,\n  "left": "REMOTE",\n  "right": "ME"\n}\n' \
        > "${OUTPUT_FILE}.channels.json"
else
    echo "🧭  Channels     : mono (mixed, no speaker labels)"
    rm -f "${OUTPUT_FILE}.channels.json"
fi
echo "----------------------------------------------------"
echo "🛑  Press [CTRL+C] to stop recording."
echo "----------------------------------------------------"

# Record both streams simultaneously. 16 kHz is Whisper's native rate; keeping
# it here avoids a lossy resample at transcription time.
if [ "$CHANNELS" = "stereo" ]; then
    # aformat to mono first: Pulse sources are usually stereo, and amerge would
    # otherwise produce four channels. Left = desktop, right = microphone.
    ffmpeg -loglevel warning \
        -f pulse -i "$DESKTOP_SINK" \
        -f pulse -i "$MIC_SOURCE" \
        -filter_complex "[0:a]aformat=channel_layouts=mono[d];[1:a]aformat=channel_layouts=mono[m];[d][m]amerge=inputs=2[a]" \
        -map "[a]" -ac 2 -ar 16000 \
        "$OUTPUT_FILE"
else
    ffmpeg -loglevel warning \
        -f pulse -i "$DESKTOP_SINK" \
        -f pulse -i "$MIC_SOURCE" \
        -filter_complex "amix=inputs=2:duration=longest:dropout_transition=2" \
        -ac 1 -ar 16000 \
        "$OUTPUT_FILE"
fi

echo -e "\n💾 Recording saved -> $OUTPUT_FILE"