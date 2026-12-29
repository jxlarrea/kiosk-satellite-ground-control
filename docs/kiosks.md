# Kiosks

Navigate to **Kiosks** in the Ground Control app.

This page has a tile for every kiosk running Kiosk Satellite that has connected to Ground Control. Each one shows its model, its connection and what it is doing right now. Only Kiosk Satellite can connect. Each kiosk needs your approval before it can use Ground Control.

## Connecting a Kiosk

1. In Kiosk Satellite, go to **Settings > Ground Control** and turn on **Enable Ground Control**.
2. Kiosks on the same network discover Ground Control automatically. The kiosk signs in with the Home Assistant token it already has, so there is nothing else to enter.
3. The kiosk shows up on the Overview and the Kiosks page as waiting for approval. Choose **Approve**.

Until it is approved, a kiosk gets no names, voices or faces and can't use Voice Match or Vision Match. Its status row in Kiosk Satellite shows **Waiting for approval**. **Decline** blocks the kiosk and its status row shows **Declined**. Renaming a kiosk in Kiosk Satellite updates its name on the Kiosks page and keeps its approval.

**Open remote admin** in the menu of a kiosk's page opens the kiosk's remote admin in a new tab. Ground Control goes by the address the kiosk connects from and port 2324. For a kiosk in a fleet with Settings Sync, it also uses the port, **Use HTTPS** and **Admin URL** set on the kiosk. The entry is missing if Ground Control doesn't know the address, such as when the kiosk connects through a reverse proxy.

**Remove access** in the menu of an approved kiosk's page stops it from using Voice Match and Vision Match until you approve it again.

**Delete kiosk** in the same menu takes a kiosk you no longer use off the list and deletes its approval and look counts. Its sessions stay on the Sessions page until they expire. If the kiosk connects again, it shows up as **Waiting for approval**. To keep a kiosk that is still in use off the list, turn off **Enable Ground Control** on it before you delete it.

See [Ground Control](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/ground-control.md) in the Kiosk Satellite docs for the kiosk's side and every status.

## Kiosks on Another Network

Kiosks discover Ground Control over mDNS, which stays within one network unless your router relays it. If a kiosk is on another network, enter Ground Control's address, such as `192.168.1.10:10900`, under **Address** in Kiosk Satellite's Ground Control settings. You can copy the address to enter from **Settings > System** in the Ground Control app. It is also shown next to **Missing a kiosk?** on the Kiosks page.

Ground Control advertises its address on the machine's main network, which is the one with the default route. If the machine has several networks, such as a VLAN for IoT devices, kiosks still get only that one address. If the kiosks can't reach it, set the address they get:

- **Home Assistant app:** the **mDNS address** option in the optional settings on the app's Configuration tab.
- **Docker:** the `MDNS_ADDRESS` environment variable.

Every kiosk that discovers Ground Control automatically then gets that address. A kiosk with the address entered by hand doesn't use mDNS at all.

## A Kiosk's Page

The page has four tabs:

| Tab | What it shows |
| --- | --- |
| Live | **Talking** shows the person recognized and the voice scores of the current command over the last 10 seconds against the recognition and other voice thresholds. **In view** shows who is recognized at the kiosk and each look over the last 10 seconds: a face looking at the kiosk or turned away, the hand with its finger count and how long the last look took. **Events** lists what happens on the kiosk while the page is open, such as someone recognized or rejected, another voice left out, a finger gesture or Lockdown Mode turned off. |
| Features | The Voice Match, Vision Match and Fleet Management features the kiosk has on. Change them on the kiosk under **Settings > Ground Control**, **Settings > Screensaver > Face Detection** and **Settings > Gestures**. A feature that also needs a switch here, such as Isolation, shows **Off in Ground Control** when that switch is off. |
| History | The kiosk's latest [sessions](sessions.md) and the camera looks of each of the last 7 days. Looks that found no face or hand are shown apart. |
| Backups | The saved copies of the kiosk's settings. **Back up now** asks the kiosk for a new one. Each can be downloaded or deleted. The kiosk needs **Enable Automatic Backups** on under **Settings > Ground Control > Fleet Management**. |

### Allowed Users Ground Control Doesn't Have

A kiosk set to answer **Allowed users on this kiosk** sends Ground Control the linked people for the users allowed on that kiosk. If some of them aren't in this Ground Control, every command from them is rejected. This can happen after moving to another Ground Control or forgetting a person. The Overview shows a notice, the **Features** tab of the kiosk's page shows **Link again** next to **Answers** and the log names the kiosk.

To fix it, update each user's **Ground Control person** link in Kiosk Satellite under **Settings > Users & Roles**.
