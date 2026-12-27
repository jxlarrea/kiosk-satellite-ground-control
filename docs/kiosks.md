# Kiosks

Navigate to **Kiosks** in the Ground Control app.

This page lists every kiosk running Kiosk Satellite that has connected to Ground Control. Each one shows its connection, its Kiosk Satellite version and what it is doing right now. Only Kiosk Satellite can connect. Each kiosk needs your approval before it can use Ground Control.

## Connecting a Kiosk

1. In Kiosk Satellite, go to **Settings > Ground Control** and turn on **Enable Ground Control**.
2. Kiosks on the same network discover Ground Control automatically. The kiosk signs in with the Home Assistant token it already has, so there is nothing else to enter.
3. The kiosk shows up on the Kiosks page with **Waiting for approval**. Open it and choose **Approve**.

Until it is approved, a kiosk gets no names, voices or faces and can't use Voice Match or Vision Match. Its status row in Kiosk Satellite shows **Waiting for approval**. **Decline** blocks the kiosk and its status row shows **Declined**. Renaming a kiosk in Kiosk Satellite updates its name on the Kiosks page and keeps its approval.

**Remove access** on an approved kiosk takes it back to waiting for approval. It stops using Voice Match and Vision Match until you approve it again.

**Delete kiosk** takes a kiosk you no longer use off the list and deletes its approval and look counts. Its sessions stay on the Sessions page until they expire. If the kiosk connects again, it shows up as **Waiting for approval**. To keep a kiosk that is still in use off the list, turn off **Enable Ground Control** on it before you delete it.

See [Ground Control](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/ground-control.md) in the Kiosk Satellite docs for the kiosk's side and every status.

## Kiosks on Another Network

Kiosks discover Ground Control over mDNS, which stays within one network unless your router relays it. If a kiosk is on another network, enter Ground Control's address, such as `192.168.1.10:10900`, under **Address** in Kiosk Satellite's Ground Control settings. You can copy the address to enter from **Settings > General > Kiosks** in the Ground Control app.

Ground Control advertises its address on the machine's main network, which is the one with the default route. If the machine has several networks, such as a VLAN for IoT devices, kiosks still get only that one address. If the kiosks can't reach it, set the address they get:

- **Home Assistant app:** the **mDNS address** option in the optional settings on the app's Configuration tab.
- **Docker:** the `MDNS_ADDRESS` environment variable.

Every kiosk that discovers Ground Control automatically then gets that address. A kiosk with the address entered by hand doesn't use mDNS at all.

## A Kiosk's Page

| Section | What it shows |
| --- | --- |
| Voice Match | The Voice Match features the kiosk has on, as the kiosk last reported: Recognition with who it answers, Trimming, Isolation, the Speaker sensor, Show who is talking and Allow enrollment here. Each is set on the kiosk in Kiosk Satellite under **Settings > Ground Control > Voice Match**. |
| Vision Match | The Vision Match features the kiosk has on, as the kiosk last reported: Vision Match, whether Face Detection and Hand Gestures run on Ground Control or on the kiosk, Face Recognition, Dismiss on face, Postpone on face and how many finger gestures are set up. Each is set on the kiosk in Kiosk Satellite under **Settings > Ground Control > Vision Match**, **Settings > Screensaver > Face Detection** and **Settings > Gestures**. |
| Who is talking | The person recognized and the voice scores of the current command over the last 10 seconds against the recognition and other voice thresholds. |
| What it sees | Who is recognized at the kiosk and each look of the current vision session over the last 10 seconds: a face looking at the kiosk or turned away, the hand and its finger count and Ground Control's time. |
| Looks | Each of the last 7 days: the kiosk's looks, the empty looks that found no face or hand and the vision sessions. |
| Events | What happened on the kiosk as it happens: a session starting, someone recognized or rejected, another voice, the end of speech, enrollments, vision sessions starting and ending, someone recognized by Face Recognition with the others in view, the screensaver dismissed or postponed, each finger gesture, the kiosk PIN or lockdown PIN skipped and Lockdown Mode turned off or on. |
| Recent sessions | The kiosk's latest sessions. Each opens on the [Sessions](sessions.md) page. |

### Allowed Users Ground Control Doesn't Have

A kiosk set to answer **Allowed users on this kiosk** sends Ground Control the linked people for the users allowed on that kiosk. If some of them aren't in this Ground Control, every command from them is rejected. This can happen after moving to another Ground Control or forgetting a person. The kiosk's page shows **Relink users** on the Recognition row, the Overview lists them as not on this Ground Control and the log names the kiosk.

To fix it, update each user's **Ground Control person** link in Kiosk Satellite under **Settings > Users & Roles**.
