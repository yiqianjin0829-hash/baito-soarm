#!/bin/bash
# Run as ExecStopPost of the single local training service, including on errors.
set -u
sid=${1:?missing GNOME login session}
if [[ ! "$sid" =~ ^[a-zA-Z0-9_-]+$ ]] || [[ $(loginctl show-session "$sid" -p User --value) != "$(id -u)" ]]; then
    echo "Original desktop session is gone, skipping lock." >&2
    exit 1
fi
echo "V8 stopped (${SERVICE_RESULT:-unknown}). Locking desktop session $sid."
for attempt in 1 2 3; do
    if [[ $(loginctl show-session "$sid" -p LockedHint --value) == yes ]]; then
        echo "Session already locked."
        exit 0
    fi
    gdbus call --session --timeout 4 --dest org.gnome.ScreenSaver \
        --object-path /org/gnome/ScreenSaver --method org.gnome.ScreenSaver.Lock || true
    sleep 2
    if [[ $(loginctl show-session "$sid" -p LockedHint --value) != yes ]]; then
        loginctl lock-session "$sid" || true
        sleep 2
    fi
    if [[ $(loginctl show-session "$sid" -p LockedHint --value) == yes ]]; then
        echo "Desktop lock confirmed."
        exit 0
    fi
done
echo "Could not verify desktop lock." >&2
exit 1
